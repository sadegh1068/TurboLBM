#include "sim/refine/cell_order.hpp"

#include <string>

#include "base/error.hpp"
#include "base/util.hpp"
#include "model/assembler/bricks.hpp"

namespace turbolbm::sim::refine {

namespace {

constexpr std::uint32_t kWorkGroup = 256;

std::string source(const model::BlockGeometry& b) {
    const auto u = [](std::uint64_t v) { return std::to_string(v) + "u"; };
    std::string s = model::brick_index_text("brick_cell", b.owned, b.brick);
    s += "static inline uint stored(const uint i) { return brick_cell(i % " + u(b.owned[0]) + ", (i / " + u(b.owned[0]) + ") % " + u(b.owned[1]) + ", i / " + u(std::uint64_t{b.owned[0]} * b.owned[1]) + "); }\n";
    const char* const types[3][2] = {{"1", "uchar"}, {"2", "ushort"}, {"4", "uint"}};
    for (const auto& t : types)
        for (const bool plain : {true, false})
            s += std::string("__kernel void ") + (plain ? "to_plain_" : "to_bricks_") + t[0] + "(__global const " + t[1] + "* restrict from, __global " + t[1] + "* restrict to, const ulong first, const uint cells)\n{\n" +
                 "    const uint i = (uint)get_global_id(0);\n    if (i >= cells) return;\n    " + (plain ? "to[i] = from[first + stored(i)];" : "to[stored(i)] = from[first + i];") + "\n}\n";
    return s;
}

}

struct CellOrder::Impl {
    std::uint64_t cells = 0;
    std::uint32_t largest = 0;
    std::unique_ptr<backend::Program> prog;
    std::unique_ptr<backend::Buffer> one;
};

CellOrder::CellOrder(backend::Device& dev, const model::BlockGeometry& b, std::uint32_t largest) : impl_(std::make_unique<Impl>()) {
    using A = ArgType;
    impl_->cells = static_cast<std::uint64_t>(b.owned[0]) * b.owned[1] * b.owned[2];
    if (!model::has_bricks(b.brick) || impl_->cells >= 0xFFFFFFFFull - kWorkGroup) throw Error(ErrorKind::Internal, "a block without two orders");
    if (largest != 1 && largest != 2 && largest != 4) throw Error(ErrorKind::Internal, "a cell value of " + std::to_string(largest) + " bytes");
    impl_->largest = largest;
    std::vector<backend::KernelSignature> sigs;
    for (const char* t : {"1", "2", "4"})
        for (const char* k : {"to_plain_", "to_bricks_"}) sigs.push_back({std::string(k) + t, {{"from", A::buffer_const}, {"to", A::buffer}, {"first", A::u64}, {"cells", A::u32}}});
    impl_->prog = dev.build(source(b), sigs, backend::BuildOptions{});
    impl_->one = dev.allocate(backend::BufferDesc{impl_->cells * largest});
}

CellOrder::~CellOrder() = default;

void CellOrder::try_out(backend::Queue& q, backend::Buffer& field, std::uint32_t elem) {
    launch(q, field, elem, 0, true).wait();
}

backend::Event CellOrder::launch(backend::Queue& q, backend::Buffer& field, std::uint32_t elem, std::uint64_t first, bool to_plain) {
    if ((elem != 1 && elem != 2 && elem != 4) || elem > impl_->largest) throw Error(ErrorKind::Internal, "a cell value of " + std::to_string(elem) + " bytes");
    if (field.size() < (first + impl_->cells) * elem) throw Error(ErrorKind::Internal, "a field that is smaller than its block");
    backend::Kernel& k = impl_->prog->kernel((to_plain ? "to_plain_" : "to_bricks_") + std::to_string(elem));
    backend::Launch l;
    l.local = {kWorkGroup, 1, 1};
    l.global = {round_up(impl_->cells, kWorkGroup), 1, 1};
    k.set("from", field);
    k.set("to", *impl_->one);
    k.set("first", first);
    k.set("cells", static_cast<std::uint32_t>(impl_->cells));
    return q.launch(k, l);
}

void CellOrder::change(backend::Queue& q, backend::Buffer& field, std::uint32_t elem, std::uint32_t components, std::uint64_t stride, bool to_plain) {
    for (std::uint32_t c = 0; c < components; ++c) {
        (void)launch(q, field, elem, c * stride, to_plain);
        (void)q.copy(*impl_->one, 0, field, c * stride * elem, impl_->cells * elem);
    }
}

}
