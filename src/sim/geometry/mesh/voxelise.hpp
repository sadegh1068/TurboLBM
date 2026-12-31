#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

#include "sim/geometry/mesh/mesh.hpp"
#include "sim/geometry/shapes.hpp"

namespace turbolbm::sim::mesh {

struct VoxelOptions {
    std::optional<int> axis;
    bool repair = false;
    std::optional<double> si_m;
    std::uint32_t threads = 0;
    std::array<std::int64_t, 3> first{0, 0, 0};   // `shape` is a window that starts at this cell of a larger grid, whose cells the vertices are given in; the result for a cell does not depend on the window
};
struct VoxelReport {
    int axis = 2;
    std::uint64_t odd_columns = 0;
    std::optional<std::array<std::uint32_t, 2>> first_odd;
};

/* The axis across which the vertices cover the fewest cells; ranges: the cells of the grid along each axis. */
int choose_axis(const std::vector<std::array<double, 3>>& vertices, const std::array<std::vector<geo::CellRange>, 3>& ranges);

std::vector<std::uint8_t> voxelise(const Mesh&, std::array<std::uint32_t, 3> shape, const VoxelOptions&, VoxelReport* = nullptr);

std::vector<float> volume_fraction(const Mesh&, std::array<std::uint32_t, 3> shape, std::uint32_t sub, const VoxelOptions&);

class PointTest {
public:
    PointTest(Mesh mesh, std::array<std::uint32_t, 3> shape, bool repair, std::optional<int> axis = {});
    bool inside(const std::array<double, 3>& p) const;

private:
    struct Axis {
        std::vector<std::array<double, 3>> P;
        std::array<std::int64_t, 2> n{};
        std::vector<std::uint64_t> offset;
        std::vector<std::uint32_t> list;
    };
    bool parity(int axis, const std::array<double, 3>& p, bool& odd) const;
    Mesh mesh_;
    int axis_ = 2;
    bool repair_ = false;
    std::array<Axis, 3> ax_;
    std::vector<std::uint32_t> all_;
};

}
