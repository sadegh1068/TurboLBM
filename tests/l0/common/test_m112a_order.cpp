#include <doctest/doctest.h>

#include <algorithm>
#include <filesystem>
#include <set>
#include <string>
#include <vector>

#include "model/modules/manifest.hpp"

namespace fs = std::filesystem;

TEST_CASE("only the allow-listed passes are order_independent") {
    const fs::path root = fs::path(TURBOLBM_SOURCE_DIR) / "modules";
    std::vector<fs::path> manifests;
    for (const auto& e : fs::recursive_directory_iterator(root))
        if (e.is_regular_file() && e.path().filename() == "module.toml") manifests.push_back(e.path());
    std::sort(manifests.begin(), manifests.end());
    REQUIRE_MESSAGE(manifests.size() >= 20, "found " << manifests.size() << " manifests under " << root.string());

    const std::set<std::string> allowed = {"free_surface/p2", "free_surface/p4"};
    std::set<std::string> found;
    std::size_t passes = 0;
    for (const fs::path& m : manifests) {
        const turbolbm::model::Module mod = turbolbm::model::parse_manifest(m);
        for (const turbolbm::model::PassDecl& p : mod.passes) {
            ++passes;
            const std::string id = mod.name + "/" + p.name;
            if (p.order_independent) found.insert(id);
            CHECK_MESSAGE((!p.order_independent || allowed.count(id) == 1), "module " << mod.name << " pass " << p.name << " sets order_independent without an entry in the allow-list: VAL-22 then needs a random-order test (tests/l1/free_surface_conversion/test_m56_order.cpp is the model)");
        }
    }
    CHECK_MESSAGE(found == allowed, "the order_independent passes of the shipped manifests differ from the allow-list {free_surface/p2, free_surface/p4}");
    CHECK(passes > 0);

    const turbolbm::model::Module fixture = turbolbm::model::parse_manifest(fs::path(TURBOLBM_SOURCE_DIR) / "tests" / "data" / "manifests" / "all_tables" / "module.toml");
    bool seen = false;
    for (const turbolbm::model::PassDecl& p : fixture.passes) seen = seen || p.order_independent;
    CHECK_MESSAGE(seen, "the control manifest all_tables declares order_independent = true but the reading does not see it");
}
