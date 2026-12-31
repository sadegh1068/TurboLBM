#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <new>
#include <random>
#include <system_error>

#include <xxhash.h>

#ifdef _MSC_VER
#include <process.h>
#else
#include <unistd.h>
#endif

#include "backend/cache.hpp"
#include "backend/detail.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"

namespace turbolbm::backend {

using detail::check;
using detail::Ctx;

struct Event::Impl {
    std::shared_ptr<Ctx> ctx;
    cl_event ev = nullptr;
    ~Impl() {
        if (ev != nullptr) clReleaseEvent(ev);
    }
};

struct Buffer::Impl {
    std::shared_ptr<Ctx> ctx;
    cl_mem mem = nullptr;
    std::uint64_t bytes = 0;
    void* host = nullptr;
    std::uint64_t host_bytes = 0;
    void* mapped = nullptr;
    std::shared_ptr<const char> alive = std::make_shared<const char>(0);
    static constexpr std::size_t kAlign = 4096;

    static void free_host(void* p) { ::operator delete(p, std::align_val_t(kAlign)); }
    static void CL_CALLBACK mem_destroyed(cl_mem, void* host_ptr) { free_host(host_ptr); }

    ~Impl() {
        if (mem != nullptr) clReleaseMemObject(mem);
    }
};

struct Kernel::Impl {
    cl_kernel kernel = nullptr;
    KernelSignature sig;
    std::vector<bool> bound;
    std::vector<std::uint64_t> value;
    std::vector<std::weak_ptr<const char>> buffer;

    ~Impl() {
        if (kernel != nullptr) clReleaseKernel(kernel);
    }

    std::size_t bind(std::string_view arg, ArgType value_type, const void* v, std::size_t size) {
        std::size_t index = sig.args.size();
        for (std::size_t i = 0; i < sig.args.size(); ++i)
            if (sig.args[i].first == arg) {
                index = i;
                break;
            }
        if (index == sig.args.size())
            throw BindError("kernel '" + sig.name + "': unknown argument '" + std::string(arg) + "'");
        const ArgType want = sig.args[index].second;
        const bool want_buffer = want == ArgType::buffer || want == ArgType::buffer_const;
        const bool have_buffer = value_type == ArgType::buffer;
        if (want_buffer ? !have_buffer : (want != value_type))
            throw BindError("kernel '" + sig.name + "': argument '" + std::string(arg) + "' has a different type than the value given");
        check(clSetKernelArg(kernel, static_cast<cl_uint>(index), size, v), "clSetKernelArg");
        bound[index] = true;
        std::memcpy(&value[index], v, size);
        return index;
    }
};

struct Program::Impl {
    std::shared_ptr<Ctx> ctx;
    cl_program program = nullptr;
    std::vector<KernelSignature> sigs;
    std::map<std::string, std::unique_ptr<Kernel>, std::less<>> kernels;
    std::string log, key;
    bool from_cache = false;

    ~Impl() {
        kernels.clear();
        if (program != nullptr) clReleaseProgram(program);
    }
};

struct Queue::Impl {
    std::shared_ptr<Ctx> ctx;
    cl_command_queue queue = nullptr;

    ~Impl() {
        if (queue != nullptr) {
            clFinish(queue);
            clReleaseCommandQueue(queue);
        }
    }

    static std::vector<cl_event> wait_list(Deps deps) {
        std::vector<cl_event> out;
        for (const Event& e : deps)
            if (e.impl_ && e.impl_->ev != nullptr) out.push_back(e.impl_->ev);
        return out;
    }

    Event wrap(cl_event ev) const {
        Event e;
        e.impl_ = std::make_shared<Event::Impl>();
        e.impl_->ctx = ctx;
        e.impl_->ev = ev;
        return e;
    }

    static void check_range(const Buffer& b, std::uint64_t off, std::uint64_t n, const char* what) {
        if (off > b.size() || n > b.size() - off)
            throw Error(ErrorKind::InvalidArgument, std::string(what) + ": range " + std::to_string(off) + "+" + std::to_string(n) +
                                                       " exceeds the buffer size " + std::to_string(b.size()));
    }

    template <class Enqueue>
    Event transfer(Deps deps, std::uint64_t n, std::atomic<std::uint64_t>& bytes, std::atomic<std::uint64_t>* calls, Enqueue&& enqueue) const {
        const std::vector<cl_event> wait = wait_list(deps);
        Event e = wrap(nullptr);   // before the command starts: an allocation that fails after it would leave a transfer to or from memory that the caller frees
        enqueue(static_cast<cl_uint>(wait.size()), wait.empty() ? nullptr : wait.data(), &e.impl_->ev);
        bytes.fetch_add(n);
        if (calls != nullptr) calls->fetch_add(1);
        return e;
    }

    Event write(cl_mem mem, std::uint64_t off, std::uint64_t n, const void* src, Deps deps, cl_bool blocking) const {
        return transfer(deps, n, ctx->to_device, &ctx->to_device_calls, [&](cl_uint nw, const cl_event* w, cl_event* ev) {
            check(clEnqueueWriteBuffer(queue, mem, blocking, static_cast<std::size_t>(off), static_cast<std::size_t>(n), src, nw, w, ev), "clEnqueueWriteBuffer");
        });
    }
};

struct Device::Impl {
    std::shared_ptr<Ctx> ctx;
};

namespace {

std::string trim_nul(std::string s) {
    const auto z = s.find('\0');
    if (z != std::string::npos) s.resize(z);
    return s;
}

std::string platform_string(cl_platform_id p, cl_platform_info what) {
    std::size_t n = 0;
    if (clGetPlatformInfo(p, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (clGetPlatformInfo(p, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    return trim_nul(std::move(s));
}

std::string device_string(cl_device_id d, cl_device_info what) {
    std::size_t n = 0;
    if (clGetDeviceInfo(d, what, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (clGetDeviceInfo(d, what, n, s.data(), nullptr) != CL_SUCCESS) return {};
    return trim_nul(std::move(s));
}

template <class T>
T device_value(cl_device_id d, cl_device_info what) {
    T v{};
    clGetDeviceInfo(d, what, sizeof(T), &v, nullptr);
    return v;
}

struct Found {
    cl_platform_id platform;
    cl_device_id device;
    DeviceInfo info;
};

std::vector<Found> enumerate_all() {
    prepare_process();
    std::vector<Found> out;
    cl_uint np = 0;
    if (clGetPlatformIDs(0, nullptr, &np) != CL_SUCCESS || np == 0) return out;
    std::vector<cl_platform_id> platforms(np);
    if (clGetPlatformIDs(np, platforms.data(), nullptr) != CL_SUCCESS) return out;
    for (std::uint32_t pi = 0; pi < platforms.size(); ++pi) {
        cl_platform_id p = platforms[pi];
        cl_uint nd = 0;
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, 0, nullptr, &nd) != CL_SUCCESS || nd == 0) continue;
        std::vector<cl_device_id> devices(nd);
        if (clGetDeviceIDs(p, CL_DEVICE_TYPE_ALL, nd, devices.data(), nullptr) != CL_SUCCESS) continue;
        const std::string plat_version = platform_string(p, CL_PLATFORM_VERSION);
        for (std::uint32_t di = 0; di < devices.size(); ++di) {
            cl_device_id d = devices[di];
            DeviceInfo info;
            info.platform_index = pi;
            info.device_index = di;
            info.name = device_string(d, CL_DEVICE_NAME);
            info.driver = device_string(d, CL_DRIVER_VERSION);
            info.platform = plat_version;
            info.mem_bytes = device_value<cl_ulong>(d, CL_DEVICE_GLOBAL_MEM_SIZE);
            info.max_alloc = std::min<std::uint64_t>(device_value<cl_ulong>(d, CL_DEVICE_MAX_MEM_ALLOC_SIZE), info.mem_bytes);
            info.half_storage = true;
            info.int64 = device_string(d, CL_DEVICE_PROFILE) == "FULL_PROFILE";
            info.cr_div_sqrt = (device_value<cl_device_fp_config>(d, CL_DEVICE_SINGLE_FP_CONFIG) & CL_FP_CORRECTLY_ROUNDED_DIVIDE_SQRT) != 0;
            info.unified_memory = device_value<cl_bool>(d, CL_DEVICE_HOST_UNIFIED_MEMORY) != CL_FALSE;
            info.is_cpu = (device_value<cl_device_type>(d, CL_DEVICE_TYPE) & CL_DEVICE_TYPE_CPU) != 0;
            info.est_gbs = 0.0;
            out.push_back(Found{p, d, std::move(info)});
        }
    }
    return out;
}

}

std::vector<DeviceInfo> enumerate() {
    std::vector<DeviceInfo> out;
    for (Found& f : enumerate_all()) out.push_back(std::move(f.info));
    return out;
}

Event::Event() = default;

void Event::wait() {
    if (!impl_ || impl_->ev == nullptr) return;
    check(clWaitForEvents(1, &impl_->ev), "clWaitForEvents");
}

bool Event::done() const {
    if (!impl_ || impl_->ev == nullptr) return true;
    cl_int status = 0;
    check(clGetEventInfo(impl_->ev, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof status, &status, nullptr), "clGetEventInfo");
    return status <= CL_COMPLETE;
}

double Event::elapsed_ms() const {
    if (!impl_ || impl_->ev == nullptr) return 0.0;
    check(clWaitForEvents(1, &impl_->ev), "clWaitForEvents");
    cl_ulong t0 = 0, t1 = 0;
    check(clGetEventProfilingInfo(impl_->ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr), "clGetEventProfilingInfo");
    check(clGetEventProfilingInfo(impl_->ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr), "clGetEventProfilingInfo");
    return static_cast<double>(t1 - t0) * 1e-6;
}

Buffer::Buffer(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Buffer::~Buffer() = default;

std::uint64_t Buffer::size() const { return impl_->bytes; }

void* Buffer::mirror() { return impl_->host; }

void* Buffer::map(Queue& q, bool write) {
    if (impl_->mapped != nullptr) throw Error(ErrorKind::InvalidArgument, "Buffer::map: the buffer is already mapped");
    cl_int err = CL_SUCCESS;
    void* p = clEnqueueMapBuffer(q.impl_->queue, impl_->mem, CL_TRUE, write ? CL_MAP_WRITE : CL_MAP_READ, 0, impl_->bytes, 0, nullptr,
                                 nullptr, &err);
    check(err, "clEnqueueMapBuffer");
    impl_->mapped = p;
    impl_->ctx->maps.fetch_add(1);
    if (!impl_->ctx->info.unified_memory) impl_->ctx->map_bytes.fetch_add(impl_->bytes);
    return p;
}

void Buffer::unmap(Queue& q) {
    if (impl_->mapped == nullptr) throw Error(ErrorKind::InvalidArgument, "Buffer::unmap: the buffer is not mapped");
    cl_event ev = nullptr;
    check(clEnqueueUnmapMemObject(q.impl_->queue, impl_->mem, impl_->mapped, 0, nullptr, &ev), "clEnqueueUnmapMemObject");
    impl_->mapped = nullptr;
    const cl_int werr = clWaitForEvents(1, &ev);
    clReleaseEvent(ev);
    check(werr, "clWaitForEvents");
}

Kernel::Kernel(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Kernel::~Kernel() = default;

void Kernel::set(std::string_view arg, float v) { impl_->bind(arg, ArgType::f32, &v, sizeof v); }
void Kernel::set(std::string_view arg, std::int32_t v) { impl_->bind(arg, ArgType::i32, &v, sizeof v); }
void Kernel::set(std::string_view arg, std::uint32_t v) { impl_->bind(arg, ArgType::u32, &v, sizeof v); }
void Kernel::set(std::string_view arg, std::uint64_t v) { impl_->bind(arg, ArgType::u64, &v, sizeof v); }
void Kernel::set(std::string_view arg, Buffer& b) {
    cl_mem m = b.impl_->mem;
    impl_->buffer[impl_->bind(arg, ArgType::buffer, &m, sizeof m)] = b.impl_->alive;
}

std::vector<std::string> Kernel::unbound() const {
    std::vector<std::string> out;
    for (std::size_t i = 0; i < impl_->sig.args.size(); ++i)
        if (!impl_->bound[i]) out.push_back(impl_->sig.args[i].first);
    return out;
}

Program::Program(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Program::~Program() = default;

Kernel& Program::kernel(std::string_view name) {
    if (auto it = impl_->kernels.find(name); it != impl_->kernels.end()) return *it->second;
    const auto sig = std::find_if(impl_->sigs.begin(), impl_->sigs.end(), [&](const KernelSignature& s) { return s.name == name; });
    if (sig == impl_->sigs.end()) throw BindError("program has no kernel '" + std::string(name) + "'");
    cl_int err = CL_SUCCESS;
    cl_kernel k = clCreateKernel(impl_->program, sig->name.c_str(), &err);
    check(err, "clCreateKernel");
    auto ki = std::make_unique<Kernel::Impl>();
    ki->kernel = k;
    ki->sig = *sig;
    ki->bound.assign(sig->args.size(), false);
    ki->value.assign(sig->args.size(), 0);
    ki->buffer.assign(sig->args.size(), {});
    auto kernel = std::unique_ptr<Kernel>(new Kernel(std::move(ki)));
    Kernel& ref = *kernel;
    impl_->kernels.emplace(sig->name, std::move(kernel));
    return ref;
}

void Program::replace(std::unique_ptr<Program> fresh) {
    Impl& f = *fresh->impl_;
    bool same = f.ctx == impl_->ctx && f.sigs.size() == impl_->sigs.size();
    for (std::size_t i = 0; same && i < f.sigs.size(); ++i) same = f.sigs[i].name == impl_->sigs[i].name && f.sigs[i].args == impl_->sigs[i].args;
    if (!same) throw BindError("Program::replace: the new program has other kernels or kernel arguments than the old one");
    std::vector<std::pair<Kernel::Impl*, Kernel::Impl*>> pairs;
    pairs.reserve(impl_->kernels.size());
    for (auto& [name, k] : impl_->kernels) {
        Kernel::Impl& o = *k->impl_;
        Kernel::Impl& n = *fresh->kernel(name).impl_;
        for (std::size_t i = 0; i < o.sig.args.size(); ++i) {
            const ArgType t = o.sig.args[i].second;
            const bool is_buffer = t == ArgType::buffer || t == ArgType::buffer_const;
            if (!o.bound[i] || (is_buffer && o.buffer[i].expired())) continue;
            const std::size_t size = is_buffer ? sizeof(cl_mem) : (t == ArgType::u64 ? 8u : 4u);
            check(clSetKernelArg(n.kernel, static_cast<cl_uint>(i), size, &o.value[i]), "clSetKernelArg");
        }
        pairs.emplace_back(&o, &n);
    }
    for (auto& [o, n] : pairs) {
        for (std::size_t i = 0; i < o->sig.args.size(); ++i)
            if (o->bound[i] && (o->sig.args[i].second == ArgType::buffer || o->sig.args[i].second == ArgType::buffer_const) && o->buffer[i].expired()) o->bound[i] = false;
        std::swap(o->kernel, n->kernel);
    }
    std::swap(impl_->program, f.program);
    impl_->key.swap(f.key);
    impl_->log.swap(f.log);
    std::swap(impl_->from_cache, f.from_cache);
}

const std::string& Program::log() const { return impl_->log; }
std::string Program::cache_key() const { return impl_->key; }
bool Program::from_cache() const { return impl_->from_cache; }

Queue::Queue(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Queue::~Queue() = default;

namespace {

/* The device has refused the work groups of a launch: their size, and what the device allows. */
std::string work_group_text(const std::string& kernel, cl_kernel k, cl_device_id device, const DeviceInfo& info, const Launch& l, cl_int err) {
    std::size_t limit = 0, items[3] = {0, 0, 0};
    (void)clGetKernelWorkGroupInfo(k, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof limit, &limit, nullptr);
    (void)clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizeof items, items, nullptr);
    std::uint64_t size = 1;
    std::string shape, most;
    for (std::uint32_t d = 0; d < l.dims; ++d) {
        size *= l.local[d];
        shape += (d ? " x " : "") + std::to_string(l.local[d]);
        most += (d ? " x " : "") + std::to_string(items[d]);
    }
    return "[ARCH-49] device " + info.name + " (driver " + info.driver + ") refuses the work groups of kernel '" + kernel + "': " + shape + " = " + std::to_string(size) + " work items, and the device allows " +
           std::to_string(limit) + " for this kernel, at most " + most + " along the axes (" + detail::error_name(err) + "). This device cannot run the simulation; choose another one with `devices`";
}

}

Event Queue::launch(Kernel& k, const Launch& l, Deps deps) {
    const std::vector<std::string> missing = k.unbound();
    if (!missing.empty()) {
        std::string msg = "kernel '" + k.impl_->sig.name + "': unbound arguments:";
        for (const std::string& m : missing) msg += " " + m;
        throw LaunchError(msg);
    }
    if (l.dims < 1 || l.dims > 3) throw LaunchError("kernel '" + k.impl_->sig.name + "': dims must be 1, 2 or 3");
    std::size_t global[3], local[3], offset[3];
    bool has_offset = false;
    for (std::uint32_t d = 0; d < l.dims; ++d) {
        global[d] = static_cast<std::size_t>(l.global[d]);
        offset[d] = static_cast<std::size_t>(l.offset[d]);
        has_offset = has_offset || offset[d] != 0;
        local[d] = static_cast<std::size_t>(l.local[d]);
        if (global[d] == 0 || local[d] == 0 || global[d] % local[d] != 0)
            throw LaunchError("kernel '" + k.impl_->sig.name + "': global size must be a positive multiple of the local size in dimension " +
                              std::to_string(d));
    }
    const std::vector<cl_event> wait = Impl::wait_list(deps);
    Event e = impl_->wrap(nullptr);   // before the command starts, as in transfer
    const cl_int err = clEnqueueNDRangeKernel(impl_->queue, k.impl_->kernel, l.dims, has_offset ? offset : nullptr, global, local, static_cast<cl_uint>(wait.size()),
                                              wait.empty() ? nullptr : wait.data(), &e.impl_->ev);
    if (err == CL_INVALID_WORK_GROUP_SIZE || err == CL_INVALID_WORK_ITEM_SIZE) throw LaunchError(work_group_text(k.impl_->sig.name, k.impl_->kernel, impl_->ctx->device, impl_->ctx->info, l, err));
    check(err, "clEnqueueNDRangeKernel");
    return e;
}

Event Queue::write(Buffer& b, std::uint64_t off, std::uint64_t n, const void* src, Deps deps) {
    Impl::check_range(b, off, n, "Queue::write");
    return impl_->write(b.impl_->mem, off, n, src, deps, CL_TRUE);
}

Event Queue::write_async(Buffer& b, std::uint64_t off, std::uint64_t n, const void* src, Deps deps) {
    Impl::check_range(b, off, n, "Queue::write_async");
    return impl_->write(b.impl_->mem, off, n, src, deps, CL_FALSE);
}

Event Queue::read(Buffer& b, std::uint64_t off, std::uint64_t n, void* dst, Deps deps) {
    Impl::check_range(b, off, n, "Queue::read");
    return impl_->transfer(deps, n, impl_->ctx->to_host, &impl_->ctx->to_host_calls, [&](cl_uint nw, const cl_event* w, cl_event* ev) {
        check(clEnqueueReadBuffer(impl_->queue, b.impl_->mem, CL_FALSE, static_cast<std::size_t>(off), static_cast<std::size_t>(n), dst, nw, w, ev), "clEnqueueReadBuffer");
    });
}

Event Queue::copy(Buffer& src, std::uint64_t src_off, Buffer& dst, std::uint64_t dst_off, std::uint64_t n, Deps deps) {
    Impl::check_range(src, src_off, n, "Queue::copy (source)");
    Impl::check_range(dst, dst_off, n, "Queue::copy (destination)");
    return impl_->transfer(deps, n, impl_->ctx->copies, nullptr, [&](cl_uint nw, const cl_event* w, cl_event* ev) {
        check(clEnqueueCopyBuffer(impl_->queue, src.impl_->mem, dst.impl_->mem, static_cast<std::size_t>(src_off), static_cast<std::size_t>(dst_off), static_cast<std::size_t>(n), nw, w, ev),
              "clEnqueueCopyBuffer");
    });
}

void Queue::flush() { check(clFlush(impl_->queue), "clFlush"); }
void Queue::finish() { check(clFinish(impl_->queue), "clFinish"); }

Device::Device(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
Device::~Device() = default;

namespace {

// PoCL 5.0 gives wrong sums with the cbs method that prepare_process() selects, and never finishes some kernels without it.
void refuse_old_pocl(const DeviceInfo& i) {
    std::size_t at = i.platform.find("PoCL ");
    if (at == std::string::npos) at = i.platform.find("pocl ");
    if (at == std::string::npos || std::atoi(i.platform.c_str() + at + 5) >= 7) return;
    throw Error(ErrorKind::Device, "[ARCH-49] device " + i.name + " (driver " + i.driver + "): PoCL older than 7 gives wrong results or hangs; install PoCL 7 or newer");
}

}

std::unique_ptr<Device> Device::open(const DeviceInfo& info) {
    std::unique_ptr<Device> device = open_unchecked(info);
    const std::vector<std::string> failed = detail::failed_probes_on(*device);
    if (!failed.empty()) {
        std::string names;
        for (const std::string& f : failed) names += (names.empty() ? "" : ", ") + f;
        const DeviceInfo& i = device->info();
        throw Error(ErrorKind::Device, "[ARCH-49] device " + i.name + " (driver " + i.driver + "): compiler probe " + names + " failed; the device is refused");
    }
    return device;
}

std::unique_ptr<Device> Device::open_unchecked(const DeviceInfo& info) {
    refuse_old_pocl(info);
    for (Found& f : enumerate_all()) {
        if (f.info.platform_index != info.platform_index || f.info.device_index != info.device_index) continue;
        if (f.info.name != info.name) throw DeviceError("Device::open (device name differs from the enumerated one)", CL_INVALID_DEVICE);
        auto ctx = std::make_shared<Ctx>();
        ctx->info = f.info;
        ctx->platform = f.platform;
        ctx->device = f.device;
        cl_int err = CL_SUCCESS;
        ctx->context = clCreateContext(nullptr, 1, &f.device, nullptr, nullptr, &err);
        check(err, "clCreateContext");
        auto impl = std::make_unique<Impl>();
        impl->ctx = std::move(ctx);
        return std::unique_ptr<Device>(new Device(std::move(impl)));
    }
    throw DeviceError("Device::open (no device at platform " + std::to_string(info.platform_index) + ", index " +
                          std::to_string(info.device_index) + ")",
                      CL_INVALID_DEVICE);
}

const DeviceInfo& Device::info() const { return impl_->ctx->info; }

std::unique_ptr<Buffer> Device::allocate(const BufferDesc& desc) {
    if (desc.bytes == 0) throw Error(ErrorKind::InvalidArgument, "Device::allocate: size 0");
    const std::shared_ptr<Ctx>& ctx = impl_->ctx;
    auto bi = std::make_unique<Buffer::Impl>();
    bi->ctx = ctx;
    bi->bytes = desc.bytes;
    cl_mem_flags flags = desc.device_read_only ? CL_MEM_READ_ONLY : CL_MEM_READ_WRITE;
    if (desc.host_mirror) {
        const std::uint64_t a = Buffer::Impl::kAlign;
        bi->host_bytes = (desc.bytes + a - 1) / a * a;
        bi->host = ::operator new(static_cast<std::size_t>(bi->host_bytes), std::align_val_t(Buffer::Impl::kAlign));
        std::memset(bi->host, 0, static_cast<std::size_t>(bi->host_bytes));
        flags |= CL_MEM_USE_HOST_PTR;
    }
    cl_int err = CL_SUCCESS;
    bi->mem = clCreateBuffer(ctx->context, flags, static_cast<std::size_t>(desc.bytes), bi->host, &err);
    if (err != CL_SUCCESS) {
        if (bi->host != nullptr) Buffer::Impl::free_host(bi->host);
        bi->host = nullptr;
        check(err, "clCreateBuffer");
    }
    if (bi->host != nullptr) {
        (void)clSetMemObjectDestructorCallback(bi->mem, &Buffer::Impl::mem_destroyed, bi->host);
    }
    return std::unique_ptr<Buffer>(new Buffer(std::move(bi)));
}

std::unique_ptr<Queue> Device::queue() {
    auto qi = std::make_unique<Queue::Impl>();
    qi->ctx = impl_->ctx;
    cl_int err = CL_SUCCESS;
    qi->queue = clCreateCommandQueue(impl_->ctx->context, impl_->ctx->device, CL_QUEUE_PROFILING_ENABLE, &err);
    check(err, "clCreateCommandQueue");
    return std::unique_ptr<Queue>(new Queue(std::move(qi)));
}

TransferStats Device::transfer_stats() const {
    const Ctx& c = *impl_->ctx;
    return TransferStats{c.to_device.load(), c.to_host.load(), c.copies.load(), c.maps.load(), c.map_bytes.load(), c.to_device_calls.load(), c.to_host_calls.load()};
}

namespace {

namespace fs = std::filesystem;

std::string program_build_log(cl_program p, cl_device_id d) {
    std::size_t n = 0;
    if (clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n) != CL_SUCCESS || n == 0) return {};
    std::string s(n, '\0');
    if (clGetProgramBuildInfo(p, d, CL_PROGRAM_BUILD_LOG, n, s.data(), nullptr) != CL_SUCCESS) return {};
    return trim_nul(std::move(s));
}

bool read_file(const fs::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return true;
}

void write_file_atomic(const fs::path& dir, const std::string& name, const std::string& data) {
    std::error_code ec;
    std::random_device rd;
#ifdef _MSC_VER
    const int pid = _getpid();
#else
    const int pid = static_cast<int>(::getpid());
#endif
    const fs::path path = dir / name;
    const fs::path tmp = dir / (name + "." + std::to_string(pid) + "." + std::to_string(rd()) + ".tmp");
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        if (!f) return;
        f.write(data.data(), static_cast<std::streamsize>(data.size()));
        if (!f) {
            f.close();
            fs::remove(tmp, ec);
            return;
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(path, ec);
        ec.clear();
        fs::rename(tmp, path, ec);
        if (ec) fs::remove(tmp, ec);
    }
}

constexpr std::size_t kBinHeader = 8 + 32 + 8 + 8;

std::string pack_binary(const std::string& key, const std::string& payload) {
    std::string out = "TLBMBIN1" + key;
    const std::uint64_t hash = XXH3_64bits(payload.data(), payload.size());
    const std::uint64_t size = payload.size();
    for (std::uint64_t v : {hash, size})
        for (int i = 0; i < 8; ++i) out += static_cast<char>((v >> (8 * i)) & 0xFF);
    return out + payload;
}

bool unpack_binary(const std::string& file, const std::string& key, std::string& payload) {
    if (file.size() < kBinHeader || file.compare(0, 8, "TLBMBIN1") != 0 || file.compare(8, 32, key) != 0) return false;
    std::uint64_t hash = 0, size = 0;
    for (int i = 0; i < 8; ++i) {
        hash |= static_cast<std::uint64_t>(static_cast<unsigned char>(file[40 + i])) << (8 * i);
        size |= static_cast<std::uint64_t>(static_cast<unsigned char>(file[48 + i])) << (8 * i);
    }
    if (size != file.size() - kBinHeader) return false;
    payload = file.substr(kBinHeader);
    return XXH3_64bits(payload.data(), payload.size()) == hash;
}

cl_program program_from_binary(const Ctx& ctx, const std::string& binary, const std::string& options) {
    const unsigned char* ptr = reinterpret_cast<const unsigned char*>(binary.data());
    const std::size_t len = binary.size();
    cl_int status = CL_SUCCESS, err = CL_SUCCESS;
    cl_program p = clCreateProgramWithBinary(ctx.context, 1, &ctx.device, &len, &ptr, &status, &err);
    if (err != CL_SUCCESS || status != CL_SUCCESS || p == nullptr) {
        if (p != nullptr) clReleaseProgram(p);
        return nullptr;
    }
    if (clBuildProgram(p, 1, &ctx.device, options.c_str(), nullptr, nullptr) != CL_SUCCESS) {
        clReleaseProgram(p);
        return nullptr;
    }
    return p;
}

}

std::unique_ptr<Program> Device::build(std::string_view source, std::span<const KernelSignature> kernels, const BuildOptions& options,
                                       const LineMap* lines) {
    const std::shared_ptr<Ctx>& ctx = impl_->ctx;
    const DeviceInfo& info = ctx->info;
    const std::string opts = build_option_string(info, options);
    const std::string key = backend::cache_key(CacheKeyInput{info.name, info.driver, info.platform, opts, options.f16s_variant, std::string(source)});
    const fs::path dir = cache_dir();
    const fs::path bin_path = dir / (key + ".bin"), log_path = dir / (key + ".log");

    auto make = [&](cl_program program, bool from_cache, std::string log) {
        auto pi = std::make_unique<Program::Impl>();
        pi->ctx = ctx;
        pi->program = program;
        pi->sigs.assign(kernels.begin(), kernels.end());
        pi->key = key;
        pi->from_cache = from_cache;
        pi->log = std::move(log);
        std::unique_ptr<Program> prog(new Program(std::move(pi)));
        for (const KernelSignature& s : kernels) prog->kernel(s.name);
        return prog;
    };

    std::string file, binary;
    if (read_file(bin_path, file)) {
        cl_program p = unpack_binary(file, key, binary) ? program_from_binary(*ctx, binary, opts) : nullptr;
        if (p != nullptr) {
            std::string log;
            read_file(log_path, log);
            try {
                return make(p, true, std::move(log));
            } catch (const DeviceError&) {
            }
        }
        std::error_code ec;
        fs::remove(bin_path, ec);
    }

    const char* text = source.data();
    const std::size_t len = source.size();
    cl_int err = CL_SUCCESS;
    cl_program p = clCreateProgramWithSource(ctx->context, 1, &text, &len, &err);
    check(err, "clCreateProgramWithSource");
    const cl_int build_err = clBuildProgram(p, 1, &ctx->device, opts.c_str(), nullptr, nullptr);
    const std::string log = program_build_log(p, ctx->device);
    if (build_err != CL_SUCCESS) {
        clReleaseProgram(p);
        if (build_err == CL_BUILD_PROGRAM_FAILURE || build_err == CL_COMPILE_PROGRAM_FAILURE || build_err == CL_INVALID_BUILD_OPTIONS)
            throw BuildError(lines != nullptr ? lines->remap_log(log) : log, log);
        throw DeviceError("clBuildProgram", build_err);
    }

    std::string stored;
    {
        std::size_t size = 0;
        if (clGetProgramInfo(p, CL_PROGRAM_BINARY_SIZES, sizeof size, &size, nullptr) == CL_SUCCESS && size > 0) {
            stored.assign(size, '\0');
            unsigned char* ptr = reinterpret_cast<unsigned char*>(stored.data());
            if (clGetProgramInfo(p, CL_PROGRAM_BINARIES, sizeof ptr, &ptr, nullptr) != CL_SUCCESS) stored.clear();
        }
    }
    std::unique_ptr<Program> prog = make(p, false, log);
    if (!stored.empty()) {
        std::error_code ec;
        fs::create_directories(dir, ec);
        write_file_atomic(dir, key + ".bin", pack_binary(key, stored));
        write_file_atomic(dir, key + ".log", log);
    }
    return prog;
}

}
