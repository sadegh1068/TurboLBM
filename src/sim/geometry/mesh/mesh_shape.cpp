#include "sim/geometry/mesh/mesh_shape.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "sim/geometry/mesh/voxelise.hpp"

namespace turbolbm::sim::mesh {

namespace {

class GridMesh final : public geo::Shape {
public:
    GridMesh(std::shared_ptr<const Mesh> mesh, bool repair, std::string name, const geo::Frame& f) : repair_(repair), name_(std::move(name)), f_(f) {
        local_.triangles = mesh->triangles;
        local_.vertices = mesh->vertices;
        for (auto& p : local_.vertices) p = cell(p);
        std::array<std::vector<geo::CellRange>, 3> ranges = f_.ranges;
        for (std::size_t a = 0; a < 3; ++a)
            if (f_.whole) ranges[a] = {geo::CellRange{0.0, f_.whole->dims[a]}};
            else if (ranges[a].empty()) ranges[a] = {geo::CellRange{0.0, f_.dims[a]}};
        axis_ = choose_axis(local_.vertices, ranges);
    }
    double sd(const geo::Vec3& p) const override { return inside(p, 0.0) ? -1.0 : 1.0; }
    bool inside(const geo::Vec3& p, double) const override {
        std::call_once(once_, [&] { test_ = std::make_unique<PointTest>(local_, f_.whole ? f_.whole->dims : f_.dims, repair_, axis_); });
        geo::Vec3 q = cell(p);
        if (f_.si_m)
            for (double& x : q)
                if (std::abs(x - std::nearbyint(x)) < 1e-9) x = std::nearbyint(x);
        return test_->inside(q);
    }
    std::optional<std::vector<std::uint8_t>> raster(const geo::Frame&, unsigned threads, std::vector<geo::MeshNote>* notes) const override {
        VoxelOptions o;
        o.axis = axis_;
        o.repair = repair_;
        o.threads = threads;
        if (f_.whole) o.first = f_.whole->first;
        VoxelReport rep;
        std::vector<std::uint8_t> mask = voxelise(local_, f_.dims, o, &rep);
        if (notes) notes->push_back({name_, rep.axis, rep.odd_columns, rep.first_odd.value_or(std::array<std::uint32_t, 2>{}), repair_});
        return mask;
    }

private:
    geo::Vec3 cell(const geo::Vec3& p) const {
        const geo::Vec3& o = f_.whole ? f_.whole->origin : f_.origin;
        geo::Vec3 q;
        for (std::size_t a = 0; a < 3; ++a) q[a] = ((f_.si_m ? p[a] / *f_.si_m : p[a]) - o[a]) / f_.step[a];
        return q;
    }
    Mesh local_;
    bool repair_;
    std::string name_;
    geo::Frame f_;
    int axis_ = 2;
    mutable std::once_flag once_;
    mutable std::unique_ptr<PointTest> test_;
};

class MeshShape final : public geo::Shape {
public:
    MeshShape(Mesh mesh, bool repair, std::string name) : mesh_(std::make_shared<const Mesh>(std::move(mesh))), repair_(repair), name_(std::move(name)) {}
    double sd(const geo::Vec3&) const override { throw Error(ErrorKind::Internal, "IO-4: a mesh is tested in the cells of a grid (Shape::framed)"); }
    geo::ShapePtr framed(const geo::Frame& f) const override { return std::make_shared<GridMesh>(mesh_, repair_, name_, f); }
    geo::Bounds bounds() const override {
        geo::Bounds b;
        if (mesh_->vertices.empty()) return b;
        std::swap(b.lo, b.hi);
        for (const auto& p : mesh_->vertices)
            for (std::size_t a = 0; a < 3; ++a) {
                b.lo[a] = std::min(b.lo[a], static_cast<double>(p[a]));
                b.hi[a] = std::max(b.hi[a], static_cast<double>(p[a]));
            }
        return b;
    }

private:
    std::shared_ptr<const Mesh> mesh_;
    bool repair_;
    std::string name_;
};

}

geo::ShapePtr shape(Mesh mesh, bool repair, std::string name) { return std::make_shared<MeshShape>(std::move(mesh), repair, std::move(name)); }

}
