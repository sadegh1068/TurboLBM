#include "sim/geometry/shapes.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <functional>
#include <string>
#include <thread>
#include <utility>

#include "base/error.hpp"

namespace turbolbm::sim::geo {

namespace {

[[noreturn]] void bad(const std::string& msg) { throw Error(ErrorKind::InvalidArgument, "IO-1: " + msg); }

void check_axis(int axis) {
    if (axis < 0 || axis > 2) bad("axis must be 0, 1 or 2");
}
void check_vec(const Vec3& v, const char* what) {
    for (double x : v)
        if (!std::isfinite(x)) bad(std::string(what) + " must be finite");
}
void check_pos(double r, const char* what) {
    if (!(std::isfinite(r) && r > 0)) bad(std::string(what) + " must be finite and positive");
}

double perp(const Vec3& d, int axis) {
    const int a = (axis + 1) % 3, b = (axis + 2) % 3;
    return std::sqrt(d[a] * d[a] + d[b] * d[b]);
}

class Sphere final : public Shape {
public:
    Sphere(Vec3 c, double r) : c_(c), r_(r) {}
    double sd(const Vec3& p) const override {
        const double dx = p[0] - c_[0], dy = p[1] - c_[1], dz = p[2] - c_[2];
        return std::sqrt(dx * dx + dy * dy + dz * dz) - r_;
    }
    Bounds bounds() const override { return {{c_[0] - r_, c_[1] - r_, c_[2] - r_}, {c_[0] + r_, c_[1] + r_, c_[2] + r_}}; }

private:
    Vec3 c_;
    double r_;
};

class Box final : public Shape {
public:
    Box(Vec3 lo, Vec3 hi) : lo_(lo), hi_(hi) {}
    double sd(const Vec3& p) const override {
        double m = std::max(lo_[0] - p[0], p[0] - hi_[0]);
        for (int a = 1; a < 3; ++a) m = std::max(m, std::max(lo_[a] - p[a], p[a] - hi_[a]));
        return m;
    }
    Bounds bounds() const override { return {lo_, hi_}; }

private:
    Vec3 lo_, hi_;
};

class Cylinder final : public Shape {
public:
    Cylinder(Vec3 c, double r, int axis, std::optional<double> length) : c_(c), r_(r), axis_(axis), length_(length) {}
    double sd(const Vec3& p) const override {
        const Vec3 d = {p[0] - c_[0], p[1] - c_[1], p[2] - c_[2]};
        const double radial = perp(d, axis_) - r_;
        if (!length_) return radial;
        return std::max(radial, std::fabs(d[axis_]) - *length_ / 2);
    }
    Bounds bounds() const override {
        Bounds b;
        for (int a = 0; a < 3; ++a) {
            if (a == axis_ && !length_) continue;
            const double h = a == axis_ ? *length_ / 2 : r_;
            b.lo[a] = c_[a] - h;
            b.hi[a] = c_[a] + h;
        }
        return b;
    }

private:
    Vec3 c_;
    double r_;
    int axis_;
    std::optional<double> length_;
};

class Cone final : public Shape {
public:
    Cone(Vec3 base, int axis, double r, double h) : base_(base), axis_(axis), r_(r), h_(h) {}
    double sd(const Vec3& p) const override {
        const Vec3 d = {p[0] - base_[0], p[1] - base_[1], p[2] - base_[2]};
        const double s = d[axis_];
        const double axial = h_ > 0 ? std::max(-s, s - h_) : std::max(s, h_ - s);
        const double bound = (r_ * (h_ - s)) / h_;
        return std::max(perp(d, axis_) - bound, axial);
    }
    Bounds bounds() const override {
        Bounds b;
        for (int a = 0; a < 3; ++a) {
            b.lo[a] = base_[a] + (a == axis_ ? std::min(h_, 0.0) : -r_);
            b.hi[a] = base_[a] + (a == axis_ ? std::max(h_, 0.0) : r_);
        }
        return b;
    }

private:
    Vec3 base_;
    int axis_;
    double r_, h_;
};

class Torus final : public Shape {
public:
    Torus(Vec3 c, int axis, double R, double r) : c_(c), axis_(axis), R_(R), r_(r) {}
    double sd(const Vec3& p) const override {
        const Vec3 d = {p[0] - c_[0], p[1] - c_[1], p[2] - c_[2]};
        const double q = perp(d, axis_) - R_;
        const double z = d[axis_];
        return std::sqrt(q * q + z * z) - r_;
    }
    Bounds bounds() const override {
        Bounds b;
        for (int a = 0; a < 3; ++a) {
            const double h = a == axis_ ? r_ : R_ + r_;
            b.lo[a] = c_[a] - h;
            b.hi[a] = c_[a] + h;
        }
        return b;
    }

private:
    Vec3 c_;
    int axis_;
    double R_, r_;
};

class HalfSpace final : public Shape {
public:
    HalfSpace(Vec3 point, Vec3 normal) : point_(point) {
        const double m = std::max({std::fabs(normal[0]), std::fabs(normal[1]), std::fabs(normal[2])});
        if (!(m > 0)) bad("half_space normal must be non-zero");
        for (int a = 0; a < 3; ++a) n_[a] = normal[a] / m;
        len_ = std::sqrt(n_[0] * n_[0] + n_[1] * n_[1] + n_[2] * n_[2]);
    }
    double sd(const Vec3& p) const override {
        const double dot = (p[0] - point_[0]) * n_[0] + (p[1] - point_[1]) * n_[1] + (p[2] - point_[2]) * n_[2];
        return dot / len_;
    }
    Bounds bounds() const override {   // bounded along the normal when the normal is an axis
        Bounds b;
        for (int a = 0; a < 3; ++a)
            if (n_[(a + 1) % 3] == 0.0 && n_[(a + 2) % 3] == 0.0) (n_[a] > 0.0 ? b.hi : b.lo)[a] = point_[a];
        return b;
    }

private:
    Vec3 point_, n_{};
    double len_ = 1;
};

std::vector<std::uint8_t> rasterise_points(const Shape& shape, const Frame& f, unsigned threads);

std::vector<std::uint8_t> raster_of(const Shape& s, const Frame& f, unsigned threads, std::vector<MeshNote>* notes) {
    std::optional<std::vector<std::uint8_t>> m = s.raster(f, threads, notes);
    return m ? std::move(*m) : rasterise_points(s, f, threads);
}

class Binary : public Shape {
public:
    Binary(ShapePtr a, ShapePtr b) : a_(std::move(a)), b_(std::move(b)) {}
    ShapePtr framed(const Frame& f) const override {
        ShapePtr fa = a_->framed(f), fb = b_->framed(f);
        if (!fa && !fb) return nullptr;
        return remake(fa ? std::move(fa) : a_, fb ? std::move(fb) : b_);
    }
    std::optional<std::vector<std::uint8_t>> raster(const Frame& f, unsigned threads, std::vector<MeshNote>* notes) const override {
        std::vector<std::uint8_t> m = raster_of(*a_, f, threads, notes);
        const std::vector<std::uint8_t> mb = raster_of(*b_, f, threads, notes);
        for (std::size_t n = 0; n < m.size(); ++n) m[n] = merge(m[n] != 0, mb[n] != 0) ? 1 : 0;
        return m;
    }

protected:
    virtual ShapePtr remake(ShapePtr a, ShapePtr b) const = 0;
    virtual bool merge(bool a, bool b) const = 0;
    ShapePtr a_, b_;
};

class Union final : public Binary {
public:
    using Binary::Binary;
    double sd(const Vec3& p) const override { return std::min(a_->sd(p), b_->sd(p)); }
    bool inside(const Vec3& p, double tol) const override { return a_->inside(p, tol) || b_->inside(p, tol); }
    Bounds bounds() const override {
        Bounds a = a_->bounds();
        const Bounds b = b_->bounds();
        for (std::size_t i = 0; i < 3; ++i) {
            a.lo[i] = std::min(a.lo[i], b.lo[i]);
            a.hi[i] = std::max(a.hi[i], b.hi[i]);
        }
        return a;
    }

private:
    ShapePtr remake(ShapePtr a, ShapePtr b) const override { return std::make_shared<Union>(std::move(a), std::move(b)); }
    bool merge(bool a, bool b) const override { return a || b; }
};

class Intersection final : public Binary {
public:
    using Binary::Binary;
    double sd(const Vec3& p) const override { return std::max(a_->sd(p), b_->sd(p)); }
    bool inside(const Vec3& p, double tol) const override { return a_->inside(p, tol) && b_->inside(p, tol); }
    Bounds bounds() const override {
        Bounds a = a_->bounds();
        const Bounds b = b_->bounds();
        for (std::size_t i = 0; i < 3; ++i) {
            a.lo[i] = std::max(a.lo[i], b.lo[i]);
            a.hi[i] = std::min(a.hi[i], b.hi[i]);
        }
        return a;
    }

private:
    ShapePtr remake(ShapePtr a, ShapePtr b) const override { return std::make_shared<Intersection>(std::move(a), std::move(b)); }
    bool merge(bool a, bool b) const override { return a && b; }
};

class Difference final : public Binary {
public:
    using Binary::Binary;
    double sd(const Vec3& p) const override { return std::max(a_->sd(p), -b_->sd(p)); }
    bool inside(const Vec3& p, double tol) const override { return a_->inside(p, tol) && !b_->inside(p, tol); }
    Bounds bounds() const override { return a_->bounds(); }

private:
    ShapePtr remake(ShapePtr a, ShapePtr b) const override { return std::make_shared<Difference>(std::move(a), std::move(b)); }
    bool merge(bool a, bool b) const override { return a && !b; }
};

void need(const ShapePtr& s) {
    if (!s) bad("a boolean operand is a null shape");
}

}

ShapePtr sphere(Vec3 c, double r) {
    check_vec(c, "sphere centre");
    check_pos(r, "sphere radius");
    return std::make_shared<Sphere>(c, r);
}
ShapePtr box(Vec3 lo, Vec3 hi) {
    check_vec(lo, "box lower bound");
    check_vec(hi, "box upper bound");
    for (int a = 0; a < 3; ++a)
        if (lo[a] > hi[a]) bad("box lower bound above upper bound");
    return std::make_shared<Box>(lo, hi);
}
ShapePtr cylinder(Vec3 c, double r, int axis, std::optional<double> length) {
    check_axis(axis);
    check_vec(c, "cylinder centre");
    check_pos(r, "cylinder radius");
    if (length) check_pos(*length, "cylinder length");
    return std::make_shared<Cylinder>(c, r, axis, length);
}
ShapePtr cone(Vec3 base, int axis, double r, double h) {
    check_axis(axis);
    check_vec(base, "cone base");
    check_pos(r, "cone base radius");
    if (!std::isfinite(h) || h == 0) bad("cone height must be finite and non-zero");
    return std::make_shared<Cone>(base, axis, r, h);
}
ShapePtr torus(Vec3 c, int axis, double R, double r) {
    check_axis(axis);
    check_vec(c, "torus centre");
    if (!(std::isfinite(R) && R >= 0)) bad("torus radius R must be finite and not negative");
    check_pos(r, "torus tube radius");
    return std::make_shared<Torus>(c, axis, R, r);
}
ShapePtr half_space(Vec3 point, Vec3 normal) {
    check_vec(point, "half_space point");
    check_vec(normal, "half_space normal");
    return std::make_shared<HalfSpace>(point, normal);
}
ShapePtr unite(ShapePtr a, ShapePtr b) {
    need(a);
    need(b);
    return std::make_shared<Union>(std::move(a), std::move(b));
}
ShapePtr intersect(ShapePtr a, ShapePtr b) {
    need(a);
    need(b);
    return std::make_shared<Intersection>(std::move(a), std::move(b));
}
ShapePtr subtract(ShapePtr a, ShapePtr b) {
    need(a);
    need(b);
    return std::make_shared<Difference>(std::move(a), std::move(b));
}

std::vector<std::uint8_t> rasterise(const Shape& shape, std::array<std::uint32_t, 3> dims, std::optional<double> si_m, unsigned threads) {
    return rasterise_mapped(shape, dims, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0}, si_m, threads);
}

std::string MeshNote::text() const {
    static const char* const kAxis[3] = {"x", "y", "z"};
    return "IO-5: mesh '" + mesh + "' is not watertight: " + std::to_string(columns) + " column(s) along " + kAxis[axis] + " have an odd number of crossings, the first at (" + kAxis[(axis + 1) % 3] + ", " +
           kAxis[(axis + 2) % 3] + ") = (" + std::to_string(first[0]) + ", " + std::to_string(first[1]) + ")" +
           (repair ? "; resolved by the majority vote of the two other axes (repair)" : "; repair=True resolves them by the majority vote of the two other axes");
}

ShapePtr for_grid(const ShapePtr& s, const Frame& f) {
    ShapePtr g = s->framed(f);
    return g ? g : s;
}

std::vector<std::uint8_t> rasterise_mapped(const Shape& shape, std::array<std::uint32_t, 3> dims,
                                           std::array<double, 3> origin, std::array<double, 3> step,
                                           std::optional<double> si_m, unsigned threads, std::vector<MeshNote>* notes,
                                           const std::array<std::vector<CellRange>, 3>& ranges, const std::optional<Frame::Whole>& whole) {
    const Frame f{dims, origin, step, si_m, whole, ranges};
    if (const ShapePtr g = shape.framed(f)) return raster_of(*g, f, threads, notes);
    return rasterise_points(shape, f, threads);
}

namespace {

std::vector<std::uint8_t> rasterise_points(const Shape& shape, const Frame& f, unsigned threads) {
    const std::array<std::uint32_t, 3>& dims = f.dims;
    const std::array<double, 3>& origin = f.origin;
    const std::array<double, 3>& step = f.step;
    const std::optional<double>& si_m = f.si_m;
    const std::size_t nx = dims[0], ny = dims[1], nz = dims[2];
    std::vector<std::uint8_t> mask(nx * ny * nz, 0);
    if (mask.empty()) return mask;
    const double m = si_m.value_or(1.0);
    const bool scaled = si_m.has_value();
    const double tol = 1e-6 * m;

    auto planes = [&](std::size_t k0, std::size_t k1, std::exception_ptr& err) {
        try {
            for (std::size_t k = k0; k < k1; ++k)
                for (std::size_t j = 0; j < ny; ++j)
                    for (std::size_t i = 0; i < nx; ++i) {
                        const double px = origin[0] + static_cast<double>(i) * step[0];
                        const double py = origin[1] + static_cast<double>(j) * step[1];
                        const double pz = origin[2] + static_cast<double>(k) * step[2];
                        const Vec3 p = scaled ? Vec3{px * m, py * m, pz * m} : Vec3{px, py, pz};
                        if (!std::isfinite(shape.sd(p)))
                            throw Error(ErrorKind::InvalidArgument,
                                        "IO-1: signed distance not finite at cell (" + std::to_string(i) + ", " + std::to_string(j) + ", " + std::to_string(k) + ")");
                        mask[i + nx * (j + ny * k)] = shape.inside(p, tol) ? 1 : 0;
                    }
        } catch (...) {
            err = std::current_exception();
        }
    };

    std::size_t nt = threads == 0 ? std::thread::hardware_concurrency() : threads;
    nt = std::clamp<std::size_t>(nt, 1, nz);
    std::vector<std::exception_ptr> errs(nt);
    if (nt == 1) {
        planes(0, nz, errs[0]);
    } else {
        std::vector<std::thread> pool;
        pool.reserve(nt);
        const std::size_t base = nz / nt, extra = nz % nt;
        std::size_t k0 = 0;
        for (std::size_t t = 0; t < nt; ++t) {
            const std::size_t k1 = k0 + base + (t < extra ? 1 : 0);
            pool.emplace_back(planes, k0, k1, std::ref(errs[t]));
            k0 = k1;
        }
        for (std::thread& t : pool) t.join();
    }
    for (const std::exception_ptr& e : errs)
        if (e) std::rethrow_exception(e);
    return mask;
}

}

}
