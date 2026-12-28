#include <cmath>
#include <functional>

#include "m6_6b_rig.hpp"

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL
namespace {

struct Row {
    std::string what;
    std::function<void(ol::Images&)> bad, control;
    std::vector<std::string> all;
};

std::array<double, 3> up_at_angle(double a) {
    const std::array<double, 3> d{8.0 - 40.0, 6.0 - -30.0, 6.0 - 25.0};
    const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    const std::array<double, 3> f{d[0] / n, d[1] / n, d[2] / n};
    std::array<double, 3> p{f[1], -f[0], 0.0};
    const double pn = std::sqrt(p[0] * p[0] + p[1] * p[1]);
    p = {p[0] / pn, p[1] / pn, 0.0};
    return {f[0] * std::cos(a) + p[0] * std::sin(a), f[1] * std::cos(a) + p[1] * std::sin(a), f[2] * std::cos(a) + p[2] * std::sin(a)};
}

std::vector<Row> rows() {
    std::vector<Row> r;
    r.push_back({"no camera", [](ol::Images& i) { i.cameras.clear(); }, [](ol::Images& i) { i.cameras = {camera("front")}; }, {"IO-30", "camera"}});
    r.push_back({"refractive_index 0.9", [](ol::Images& i) { i.refractive_index = 0.9; }, [](ol::Images& i) { i.refractive_index = 1.0; }, {"IO-30", "refractive_index"}});
    r.push_back({"refractive_index 0", [](ol::Images& i) { i.refractive_index = 0.0; }, [](ol::Images& i) { i.refractive_index = 1.333; }, {"IO-30", "refractive_index"}});
    r.push_back({"range lo equal to hi", [](ol::Images& i) { i.range = {1.0, 1.0}; }, [](ol::Images& i) { i.range = {0.0, 1.0}; }, {"IO-30", "range"}});
    r.push_back({"range lo above hi", [](ol::Images& i) { i.range = {2.0, 1.0}; }, [](ol::Images& i) { i.range = {0.0, 1.0}; }, {"IO-30", "range"}});
    r.push_back({"name empty", [](ol::Images& i) { i.name = ""; }, [](ol::Images& i) { i.name = "shots"; }, {"IO-30", "name"}});
    r.push_back({"name with a slash", [](ol::Images& i) { i.name = "a/b"; }, [](ol::Images& i) { i.name = "shots"; }, {"IO-30", "name"}});
    r.push_back({"name with a backslash", [](ol::Images& i) { i.name = "a\\b"; }, [](ol::Images& i) { i.name = "shots"; }, {"IO-30", "name"}});
    r.push_back({"name with a drive colon", [](ol::Images& i) { i.name = "a:b"; }, [](ol::Images& i) { i.name = "shots"; }, {"IO-30", "name"}});
    r.push_back({"up at 1e-7 rad to the view direction (F3)", [](ol::Images& i) { i.cameras[0].up = up_at_angle(1e-7); }, [](ol::Images& i) { i.cameras[0].up = up_at_angle(1e-2); }, {"IO-30", "front"}});
    return r;
}

}
#endif

TEST_CASE("F3 these inputs are refused at the declaration naming its requirement code and the key; the nearest accepted declaration passes there") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("decl_time");
    for (const Row& row : rows()) {
        INFO(row.what);
        const auto at_declaration = [&](const std::function<void(ol::Images&)>& m) {
            ol::Images img = images((dir / "img").string(), 1000);
            m(img);
            ol::Simulation s = drop_sim(drop());
            return catch_error([&] { declare_images(s, img); });
        };
        const Thrown t = at_declaration(row.bad);
        REQUIRE_MESSAGE(t.thrown, "accepted at the declaration: " << row.what);
        CHECK_MESSAGE(t.kind == turbolbm::ErrorKind::Configuration, row.what << ": kind: " << t.message);
        for (const std::string& f : row.all) CHECK_MESSAGE(has(t.message, f), row.what << ": the message lacks '" << f << "': " << t.message);
        const Thrown c = at_declaration(row.control);
        CHECK_MESSAGE(!c.thrown, row.what << ": the control is refused at the declaration: " << c.message);
    }
    const auto a = up_at_angle(1e-7), b = up_at_angle(1e-2);
    CHECK(std::sqrt((a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2])) > 9e-3);
#endif
}
