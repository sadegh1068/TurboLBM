#include "m6_6b_rig.hpp"

using namespace turbolbm_m66b;

#if M66B_HAVE_DECL
namespace {

std::set<std::string> keys_of(const toml::table& t) {
    std::set<std::string> s;
    for (const auto& kv : t) s.insert(std::string(kv.first.str()));
    return s;
}

toml::table front_end_of(const fs::path& root, std::uint64_t step) {
    const fs::path p = turbolbm_api::ckpt_dir(root, step) / "checkpoint.toml";
    REQUIRE_MESSAGE(fs::exists(p), "missing " << p.string());
    const toml::table t = toml::parse_file(p.string());
    const toml::table* fe = t["front_end"].as_table();
    REQUIRE_MESSAGE(fe != nullptr, "no [front_end] table");
    return *fe;
}

}
#endif

TEST_CASE("F6 a checkpoint without image outputs keeps its front-end table (version 1); with image outputs it says version 2") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("ckpt_version");
    ol::Simulation off = drop_with_images(drop(), {}, dir / "off");
    off.run(1);
    off.write_checkpoint();
    ol::Simulation on = drop_with_images(drop(), {images((dir / "img").string())}, dir / "on");
    on.run(1);
    on.write_checkpoint();
    const toml::table a = front_end_of(dir / "off", 1), b = front_end_of(dir / "on", 1);
    CHECK_MESSAGE(a["version"].value_or<std::int64_t>(-1) == 1, "version without image outputs: " << a["version"].value_or<std::int64_t>(-1));
    const std::set<std::string> before = {"checkpoint", "face", "options", "version"};
    std::set<std::string> now = keys_of(a);
    now.erase("output");
    CHECK_MESSAGE(now == before, "front-end keys of a run without image outputs changed");
    CHECK_MESSAGE(b["version"].value_or<std::int64_t>(-1) == 2, "version with image outputs: " << b["version"].value_or<std::int64_t>(-1));
    CHECK_MESSAGE(keys_of(b).size() > keys_of(a).size(), "the table of a run with image outputs holds nothing more");
    for (const std::string& k : keys_of(a)) CHECK_MESSAGE(keys_of(b).count(k) == 1, "key " << k << " vanished from the table of the run with image outputs");
#endif
}

TEST_CASE("F7 (a) an output directory that cannot be created is refused at finalisation naming its requirement code and the path") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("blocked_dir");
    write_text(dir / "blocked", "a file where a folder is needed");
    const auto go = [&](const fs::path& path) {
        return catch_error([&] {
            ol::Simulation s = drop_with_images(drop(), {images(path.string())});
            s.finalize();
        });
    };
    const Thrown bad = go(dir / "blocked" / "sub");
    REQUIRE_MESSAGE(bad.thrown, "an output directory below a file was accepted");
    CHECK_MESSAGE(has(bad.message, "IO-30"), bad.message);
    CHECK_MESSAGE(has(bad.message, "blocked"), "the message does not name the path: " << bad.message);
    CHECK_MESSAGE(!go(dir / "fine" / "sub").thrown, "control: a creatable directory is refused");
#endif
}

TEST_CASE("F7 (b) two image outputs that would write the same files are refused; other directory or other name is accepted") {
    M66B_NEED_DECL();
#if M66B_HAVE_DECL
    const fs::path dir = out("same_files");
    const auto go = [&](const std::string& d2, const std::string& name2) {
        return catch_error([&] {
            ol::Images a = images((dir / "a").string()), b = images((dir / d2).string());
            a.name = "shots";
            b.name = name2;
            ol::Simulation s = drop_with_images(drop(), {a, b});
            s.finalize();
        });
    };
    const Thrown same = go("a", "shots");
    REQUIRE_MESSAGE(same.thrown, "two outputs with the same directory and name were accepted");
    CHECK_MESSAGE(has(same.message, "shots"), "the message does not name the output: " << same.message);
    CHECK_MESSAGE(!go("a", "other").thrown, "control: same directory, other name, is refused");
    CHECK_MESSAGE(!go("b", "shots").thrown, "control: other directory, same name, is refused");
#endif
}
