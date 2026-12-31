#pragma once

#include <array>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace turbolbm::sim::geo {

using Vec3 = std::array<double, 3>;

class Shape;
using ShapePtr = std::shared_ptr<const Shape>;

struct Bounds {
    static constexpr double kInf = std::numeric_limits<double>::infinity();
    Vec3 lo{-kInf, -kInf, -kInf}, hi{kInf, kInf, kInf};
};

struct CellRange {
    double first = 0.0;
    std::uint32_t n = 0;
};

struct Frame {
    std::array<std::uint32_t, 3> dims{};
    std::array<double, 3> origin{0.0, 0.0, 0.0}, step{1.0, 1.0, 1.0};
    std::optional<double> si_m;
    struct Whole {
        std::array<std::uint32_t, 3> dims{};
        std::array<double, 3> origin{};
        std::array<std::int64_t, 3> first{};
    };
    std::optional<Whole> whole = std::nullopt;       // this frame is a window of a larger grid of the same step: its cell i is cell first + i there. A mesh then gives every cell the class that it has in that grid, whichever window holds it
    std::array<std::vector<CellRange>, 3> ranges{};  // a grid rasterised in parts: the cells of all parts along each axis, in cells of this frame; a mesh takes one ray axis for the whole grid. Empty: this frame is the grid
};

struct MeshNote {  // a mesh of a shape and its ray columns with an odd number of crossings (0: watertight)
    std::string mesh;
    int axis = 2;
    std::uint64_t columns = 0;
    std::array<std::uint32_t, 2> first{};  // cells along the axes axis + 1 and axis + 2 (cyclic)
    bool repair = false;
    std::string text() const;
};

class Shape {
public:
    virtual ~Shape() = default;
    virtual double sd(const Vec3& p) const = 0;
    virtual bool inside(const Vec3& p, double tol) const { return sd(p) <= tol; }
    virtual Bounds bounds() const { return {}; }   // a box around the shape in its own units, infinite where none is known; inside() allows a tolerance, so leave a margin
    virtual ShapePtr framed(const Frame&) const { return nullptr; }
    virtual std::optional<std::vector<std::uint8_t>> raster(const Frame&, unsigned, std::vector<MeshNote>*) const { return std::nullopt; }
};

ShapePtr for_grid(const ShapePtr& s, const Frame& f);

ShapePtr sphere(Vec3 c, double r);
ShapePtr box(Vec3 lo, Vec3 hi);
ShapePtr cylinder(Vec3 c, double r, int axis, std::optional<double> length);
ShapePtr cone(Vec3 base, int axis, double r, double h);
ShapePtr torus(Vec3 c, int axis, double R, double r);
ShapePtr half_space(Vec3 point, Vec3 normal);
ShapePtr unite(ShapePtr, ShapePtr);
ShapePtr intersect(ShapePtr, ShapePtr);
ShapePtr subtract(ShapePtr a, ShapePtr b);

std::vector<std::uint8_t> rasterise(const Shape&, std::array<std::uint32_t, 3> shape, std::optional<double> si_m = {}, unsigned threads = 0);

std::vector<std::uint8_t> rasterise_mapped(const Shape&, std::array<std::uint32_t, 3> shape,
                                           std::array<double, 3> origin, std::array<double, 3> step,
                                           std::optional<double> si_m = {}, unsigned threads = 0, std::vector<MeshNote>* notes = nullptr,
                                           const std::array<std::vector<CellRange>, 3>& ranges = {}, const std::optional<Frame::Whole>& whole = {});

}
