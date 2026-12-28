#include <ostream>

#include <doctest/doctest.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "backend/cache.hpp"
#include "backend/errors.hpp"
#include "backend/probe.hpp"
#include "base/error.hpp"
#include "l1_device.hpp"
#include "model/collision/mrt.hpp"
#include "reference/pair_rig.hpp"

using namespace turbolbm_m13b;

namespace {

namespace fs = std::filesystem;

struct LatRow {
    const char* name;
};

const LatSpec& spec_of(const char* name) { return lat_spec(name); }

std::vector<double> matrix(const char* lattice, double omega, md::MrtPreset preset) {
    md::MrtRates r;
    r.omega = omega;
    r.preset = preset;
    return md::mrt_collision_matrix(turbolbm::lattice(lattice), r);
}

md::ModelConfig mrt_cfg(const char* lattice, md::Elem storage, bool force, bool fold, const std::vector<double>& q) {
    Row r;
    r.lat = spec_of(lattice);
    r.coll = Coll::mrt;
    r.storage = storage;
    r.moving = true;
    md::ModelConfig cfg = config_of(r, "streaming.inplace", q);
    if (!force) {
        std::erase(cfg.modules, std::string("force.uniform"));
        cfg.params.erase("body_force");
    }
    cfg.params["mrt_q"].fold = fold;
    return cfg;
}

Fractions fractions() { return Fractions{0.15, 0.03, 0.03, 0.0, true}; }

std::size_t diff_bytes(const std::vector<std::byte>& a, const std::vector<std::byte>& b) { return differing(a, b); }

void adv(Side& s, std::uint64_t n) {
    if (n > 1) s.drv->run(n - 1);
    s.drv->run(1, "writing");
}

void check_same(Side& a, Side& b, const char* when) {
    INFO(when);
    CHECK(a.drv->step() == b.drv->step());
    CHECK(diff_bytes(a.drv->read_field("rho"), b.drv->read_field("rho")) == 0);
    CHECK(diff_bytes(a.drv->read_field("u"), b.drv->read_field("u")) == 0);
    CHECK(diff_bytes(a.drv->read_field("f"), b.drv->read_field("f")) == 0);
}

bool has_arg(const md::ProgramSource& s, const std::string& name) {
    for (const md::KernelInfo& k : s.kernels)
        for (const md::KernelArg& a : k.args)
            if (a.name == name) return true;
    return false;
}

std::size_t cache_entries(const fs::path& dir) {
    std::size_t n = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir, ec); it != fs::recursive_directory_iterator(); it.increment(ec))
        if (it->is_regular_file()) ++n;
    return n;
}

struct CacheDirGuard {
    fs::path old = be::cache_dir();
    ~CacheDirGuard() { be::set_cache_dir(old); }
};

turbolbm::ErrorKind kind_of(const std::function<void()>& f, std::string* what = nullptr) {
    try {
        f();
    } catch (const turbolbm::Error& e) {
        if (what) *what = e.what();
        return e.kind();
    } catch (const std::exception& e) {
        if (what) *what = e.what();
        return turbolbm::ErrorKind::Internal;
    }
    if (what) *what = "nothing thrown";
    return turbolbm::ErrorKind::Internal;
}

}

TEST_CASE("fold bit identical: folded and buffer matrix, then set_parameter(mrt_q) on both; D2Q9, D3Q15, D3Q19 x f32, f16s x with and without force") {
    for (const char* lattice : {"d2q9", "d3q15", "d3q19"})
        for (const md::Elem storage : {md::Elem::f32, md::Elem::f16s})
            for (const bool force : {true, false}) {
                INFO(lattice << " " << storage_name(storage) << (force ? " force" : " no force"));
                const std::vector<double> q1 = matrix(lattice, 1.6, md::MrtPreset::trt);
                const std::vector<double> q2 = matrix(lattice, 1.2, md::MrtPreset::unity);
                const HostState hs = make_state(spec_of(lattice), fractions());
                Side folded(mrt_cfg(lattice, storage, force, true, q1));
                Side buffer(mrt_cfg(lattice, storage, force, false, q1));
                Side control(mrt_cfg(lattice, storage, force, true, q1));
                CHECK_FALSE(has_arg(folded.built->source, "p_mrt_q"));
                CHECK(has_arg(buffer.built->source, "p_mrt_q"));
                CHECK(folded.built->source.text.find(force ? "mrt_collide.clh" : "mrt_collide_noforce.clh") != std::string::npos);
                for (Side* s : {&folded, &buffer, &control}) {
                    s->load(hs);
                    s->drv->setup();
                }
                check_same(folded, buffer, "after setup");
                adv(folded, 7);
                adv(buffer, 7);
                adv(control, 7);
                check_same(folded, buffer, "after 7 steps");

                const std::string key_f = folded.built->program->cache_key(), key_b = buffer.built->program->cache_key();
                folded.drv->set_parameter("mrt_q", q2);
                buffer.drv->set_parameter("mrt_q", q2);
                CHECK(folded.built->program->cache_key() != key_f);
                CHECK(buffer.built->program->cache_key() == key_b);
                CHECK(folded.built->config.params.at("mrt_q").v == q2);
                CHECK_FALSE(has_arg(folded.built->source, "p_mrt_q"));

                adv(folded, 1);
                adv(buffer, 1);
                adv(control, 1);
                check_same(folded, buffer, "the step after the change");
                adv(folded, 6);
                adv(buffer, 6);
                adv(control, 6);
                check_same(folded, buffer, "7 steps after the change");
                CHECK(diff_bytes(folded.drv->read_field("f"), control.drv->read_field("f")) > 0);
            }
}

TEST_CASE("rebuild observed: a new value builds once (a new cache entry), the same value builds nothing, the earlier value comes from the cache") {
    CacheDirGuard guard;
    const fs::path dir = be::fresh_cache_dir("perf_mrt_rebuild");
    const char* lattice = "d3q19";
    const std::vector<double> q1 = matrix(lattice, 1.6, md::MrtPreset::trt);
    const std::vector<double> q2 = matrix(lattice, 1.2, md::MrtPreset::unity);
    Side f(mrt_cfg(lattice, md::Elem::f32, true, true, q1));
    Side b(mrt_cfg(lattice, md::Elem::f32, true, false, q1));
    be::Program& prog = *f.built->program;
    be::Kernel* lean = &prog.kernel("fused_main_lean");
    const std::string key1 = prog.cache_key();
    CHECK_FALSE(prog.from_cache());
    const std::size_t n1 = cache_entries(dir);
    REQUIRE(n1 >= 1);
    const HostState hs = make_state(spec_of(lattice), fractions());
    f.load(hs);
    b.load(hs);
    f.drv->setup();
    b.drv->setup();

    const char* text_before = f.built->source.text.data();
    f.drv->set_parameter("mrt_q", q1);
    CHECK(prog.cache_key() == key1);
    CHECK_FALSE(prog.from_cache());
    CHECK(cache_entries(dir) == n1);
    CHECK(f.built->source.text.data() == text_before);

    f.drv->set_parameter("mrt_q", q2);
    const std::string key2 = prog.cache_key();
    CHECK(key2 != key1);
    CHECK_FALSE(prog.from_cache());
    CHECK(cache_entries(dir) > n1);
    const std::size_t n2 = cache_entries(dir);
    CHECK(f.built->program.get() == &prog);
    CHECK(&prog.kernel("fused_main_lean") == lean);
    CHECK(f.built->config.params.at("mrt_q").v == q2);
    CHECK(f.built->config.params.at("mrt_q").fold);

    f.drv->set_parameter("mrt_q", q2);
    CHECK(prog.cache_key() == key2);
    CHECK(cache_entries(dir) == n2);

    f.drv->set_parameter("mrt_q", q1);
    CHECK(prog.cache_key() == key1);
    CHECK(prog.from_cache());
    CHECK(cache_entries(dir) == n2);

    const std::string kb = b.built->program->cache_key();
    b.drv->set_parameter("mrt_q", q2);
    b.drv->set_parameter("mrt_q", q1);
    CHECK(b.built->program->cache_key() == kb);
    CHECK(cache_entries(dir) == n2);

    adv(f, 5);
    adv(b, 5);
    check_same(f, b, "after the round trip q1 -> q2 -> q1");
}

TEST_CASE("refusals on a folded matrix: a time table (folded or not), the wrong length, a non-finite entry, a folded vec3; nothing changes") {
    const char* lattice = "d2q9";
    const std::vector<double> q1 = matrix(lattice, 1.6, md::MrtPreset::trt);
    const std::vector<double> q2 = matrix(lattice, 1.2, md::MrtPreset::unity);
    md::ModelConfig cf = mrt_cfg(lattice, md::Elem::f32, true, true, q1);
    cf.params["body_force"].fold = true;
    md::ModelConfig cb = mrt_cfg(lattice, md::Elem::f32, true, false, q1);
    cb.params["body_force"].fold = true;
    Side f(cf), b(cb);
    const HostState hs = make_state(spec_of(lattice), fractions());
    f.load(hs);
    b.load(hs);
    f.drv->setup();
    b.drv->setup();
    adv(f, 3);
    adv(b, 3);
    const std::string key = f.built->program->cache_key();

    sm::ParamTable table;
    table.times = {0.0, 10.0};
    table.values = {q1, q2};
    std::vector<double> short_q = q1;
    short_q.pop_back();
    std::vector<double> nan_q = q1;
    nan_q[10] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> inf_q = q1;
    inf_q[3] = std::numeric_limits<double>::infinity();

    for (Side* s : {&f, &b}) {
        const std::string side = s == &f ? "folded matrix" : "buffer matrix";
        INFO(side);
        std::string what;
        CHECK((kind_of([&] { s->drv->set_parameter("mrt_q", table); }, &what) == turbolbm::ErrorKind::Configuration));
        CHECK_MESSAGE(what.find("mrt_q") != std::string::npos, what);
        CHECK((kind_of([&] { s->drv->set_parameter("mrt_q", short_q); }, &what) == turbolbm::ErrorKind::Configuration));
        CHECK_MESSAGE(what.find("mrt_q") != std::string::npos, what);
        CHECK((kind_of([&] { s->drv->set_parameter("mrt_q", nan_q); }, &what) == turbolbm::ErrorKind::Configuration));
        CHECK((kind_of([&] { s->drv->set_parameter("mrt_q", inf_q); }, &what) == turbolbm::ErrorKind::Configuration));
        CHECK((kind_of([&] { s->drv->set_parameter("body_force", {1e-5, 0.0, 0.0}); }, &what) == turbolbm::ErrorKind::Configuration));
        CHECK_MESSAGE(what.find("body_force") != std::string::npos, what);
        CHECK(s->built->config.params.at("mrt_q").v == q1);
    }
    CHECK(f.built->program->cache_key() == key);
    adv(f, 4);
    adv(b, 4);
    check_same(f, b, "after the refusals");
}

namespace {

std::string scale_source(const char* factor, bool extra_kernel = false) {
    std::string s = std::string(be::portability_prologue()) + "\n" +
                    "KERNEL void scale(GLOBAL float* out, const GLOBAL float* in, float a, uint n) {\n"
                    "  size_t i = get_global_id(0);\n"
                    "  if (i < n) out[i] = in[i] * a * " + factor + ";\n"
                    "}\n"
                    "KERNEL void fill(GLOBAL float* out, float v, uint n) {\n"
                    "  size_t i = get_global_id(0);\n"
                    "  if (i < n) out[i] = v + " + factor + ";\n"
                    "}\n";
    if (extra_kernel) s += "KERNEL void other(GLOBAL float* out) { out[get_global_id(0)] = 0.0f; }\n";
    return s;
}

std::vector<be::KernelSignature> scale_sigs() {
    return {{"scale", {{"out", turbolbm::ArgType::buffer}, {"in", turbolbm::ArgType::buffer_const}, {"a", turbolbm::ArgType::f32}, {"n", turbolbm::ArgType::u32}}},
            {"fill", {{"out", turbolbm::ArgType::buffer}, {"v", turbolbm::ArgType::f32}, {"n", turbolbm::ArgType::u32}}}};
}

constexpr std::uint32_t kN = 64;

be::Launch launch_n() {
    be::Launch l;
    l.dims = 1;
    l.global = {kN, 1, 1};
    l.local = {16, 1, 1};
    return l;
}

std::vector<float> read_all(be::Queue& q, be::Buffer& b) {
    std::vector<float> v(kN);
    q.read(b, 0, kN * 4u, v.data()).wait();
    return v;
}

}

TEST_CASE("Program::replace keeps the Kernel objects and their bound arguments; the new program text runs") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("perf_mrt_replace");
    auto prog = dev.build(scale_source("2.0f"), scale_sigs(), be::BuildOptions{});
    be::Kernel& k = prog->kernel("scale");
    auto q = dev.queue();
    auto in = dev.allocate(be::BufferDesc{kN * 4u, false});
    auto out = dev.allocate(be::BufferDesc{kN * 4u, false});
    std::vector<float> x(kN);
    for (std::uint32_t i = 0; i < kN; ++i) x[i] = static_cast<float>(i) + 0.5f;
    q->write(*in, 0, kN * 4u, x.data()).wait();
    k.set("out", *out);
    k.set("in", *in);
    k.set("a", 3.0f);
    k.set("n", kN);
    q->launch(k, launch_n()).wait();
    std::vector<float> r = read_all(*q, *out);
    for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == x[i] * 3.0f * 2.0f);
    const std::string key_old = prog->cache_key();

    prog->replace(dev.build(scale_source("5.0f"), scale_sigs(), be::BuildOptions{}));
    CHECK(&prog->kernel("scale") == &k);
    CHECK(k.unbound().empty());
    CHECK(prog->cache_key() != key_old);
    q->launch(k, launch_n()).wait();
    r = read_all(*q, *out);
    for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == x[i] * 3.0f * 5.0f);

    be::Kernel& fill = prog->kernel("fill");
    fill.set("out", *out);
    fill.set("v", 1.0f);
    fill.set("n", kN);
    q->launch(fill, launch_n()).wait();
    r = read_all(*q, *out);
    for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == 6.0f);

    k.set("a", 0.5f);
    prog->replace(dev.build(scale_source("4.0f"), scale_sigs(), be::BuildOptions{}));
    q->launch(k, launch_n()).wait();
    r = read_all(*q, *out);
    for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == x[i] * 0.5f * 4.0f);
    q->finish();
}

TEST_CASE("Program::replace leaves a released buffer unbound (LaunchError until bound again)") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("perf_mrt_replace_released");
    auto prog = dev.build(scale_source("2.0f"), scale_sigs(), be::BuildOptions{});
    be::Kernel& k = prog->kernel("scale");
    auto q = dev.queue();
    auto out = dev.allocate(be::BufferDesc{kN * 4u, false});
    auto in = dev.allocate(be::BufferDesc{kN * 4u, false});
    k.set("out", *out);
    k.set("in", *in);
    k.set("a", 1.0f);
    k.set("n", kN);
    CHECK(k.unbound().empty());
    q->finish();
    in.reset();
    prog->replace(dev.build(scale_source("3.0f"), scale_sigs(), be::BuildOptions{}));
    const std::vector<std::string> u = k.unbound();
    REQUIRE(u.size() == 1);
    CHECK(u[0] == "in");
    bool launch_error = false;
    try {
        (void)q->launch(k, launch_n());
    } catch (const be::LaunchError&) {
        launch_error = true;
    }
    CHECK(launch_error);
    auto in2 = dev.allocate(be::BufferDesc{kN * 4u, false});
    std::vector<float> x(kN, 2.0f);
    q->write(*in2, 0, kN * 4u, x.data()).wait();
    k.set("in", *in2);
    q->launch(k, launch_n()).wait();
    const std::vector<float> r = read_all(*q, *out);
    for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == 6.0f);
    q->finish();
}

TEST_CASE("Program::replace refuses another kernel set or signature (BindError) and leaves the program as it was") {
    be::Device& dev = be::test_device();
    be::fresh_cache_dir("perf_mrt_replace_refused");
    auto prog = dev.build(scale_source("2.0f"), scale_sigs(), be::BuildOptions{});
    be::Kernel& k = prog->kernel("scale");
    auto q = dev.queue();
    auto in = dev.allocate(be::BufferDesc{kN * 4u, false});
    auto out = dev.allocate(be::BufferDesc{kN * 4u, false});
    std::vector<float> x(kN, 1.5f);
    q->write(*in, 0, kN * 4u, x.data()).wait();
    k.set("out", *out);
    k.set("in", *in);
    k.set("a", 2.0f);
    k.set("n", kN);
    const std::string key = prog->cache_key();

    std::vector<be::KernelSignature> type_changed = scale_sigs();
    type_changed[0].args[2].second = turbolbm::ArgType::i32;
    std::vector<be::KernelSignature> name_changed = scale_sigs();
    name_changed[1].args[1].first = "w";
    std::vector<be::KernelSignature> one_more = scale_sigs();
    one_more.push_back({"other", {{"out", turbolbm::ArgType::buffer}}});
    std::vector<be::KernelSignature> one_less = scale_sigs();
    one_less.pop_back();
    struct Bad {
        const char* what;
        std::string src;
        std::vector<be::KernelSignature> sigs;
    };
    std::string src_int = scale_source("2.0f");
    const std::string from = "float a, uint n) {";
    src_int.replace(src_int.find(from), from.size(), "int a, uint n) {");
    std::string src_w = scale_source("2.0f");
    const std::string from_v = "float v, uint n";
    src_w.replace(src_w.find(from_v), from_v.size(), "float w, uint n");
    const std::string use_v = "out[i] = v + ";
    src_w.replace(src_w.find(use_v), use_v.size(), "out[i] = w + ");
    const Bad bad[] = {{"argument type", src_int, type_changed}, {"argument name", src_w, name_changed}, {"one kernel more", scale_source("2.0f", true), one_more}, {"one kernel less", scale_source("2.0f"), one_less}};
    for (const Bad& b : bad) {
        INFO(b.what);
        std::unique_ptr<be::Program> fresh = dev.build(b.src, b.sigs, be::BuildOptions{});
        bool bind_error = false;
        try {
            prog->replace(std::move(fresh));
        } catch (const be::BindError&) {
            bind_error = true;
        }
        CHECK(bind_error);
        CHECK(prog->cache_key() == key);
        CHECK(&prog->kernel("scale") == &k);
        CHECK(k.unbound().empty());
        q->launch(k, launch_n()).wait();
        const std::vector<float> r = read_all(*q, *out);
        for (std::uint32_t i = 0; i < kN; ++i) CHECK(r[i] == 1.5f * 2.0f * 2.0f);
    }
    q->finish();
}
