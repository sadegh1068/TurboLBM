#pragma once

#include <cstdint>
#include <memory>

#include "backend/backend.hpp"
#include "model/model.hpp"

namespace turbolbm::sim::refine {

/* Moves the cells of all fields of a block with bricks into the plain order (x fastest, then y, then z) and back, one component after the other through a buffer of one component. */
class CellOrder {
public:
    CellOrder(backend::Device& dev, const model::BlockGeometry& block, std::uint32_t largest_elem);   /* bytes of the largest cell value of a component: 1, 2 or 4 */
    ~CellOrder();
    void try_out(backend::Queue& q, backend::Buffer& field, std::uint32_t elem_bytes);   /* writes the whole buffer once from a field with the largest cell value and waits, so that a lack of memory shows; no field changes */
    /* One field: `components` arrays of `stride` cells each. The launches follow all earlier ones in the queue. */
    void change(backend::Queue& q, backend::Buffer& field, std::uint32_t elem_bytes, std::uint32_t components, std::uint64_t stride, bool to_plain);

private:
    struct Impl;
    backend::Event launch(backend::Queue& q, backend::Buffer& field, std::uint32_t elem_bytes, std::uint64_t first, bool to_plain);
    std::unique_ptr<Impl> impl_;
};

}
