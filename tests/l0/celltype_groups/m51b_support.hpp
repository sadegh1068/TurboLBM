#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <fstream>
#include <iterator>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "../assembler/m17b_support.hpp"
#include "base/error.hpp"
#include "model/assembler/access.hpp"
#include "model/program/program.hpp"

#ifndef TURBOLBM_SOURCE_DIR
#error "TURBOLBM_SOURCE_DIR must be defined by the build"
#endif

namespace turbolbm_m51b {

using namespace turbolbm_m17b;

inline std::string mock_dir() { return std::string(TURBOLBM_SOURCE_DIR) + "/tests/l1/celltype_groups/modules/m51b_mark"; }

inline std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    REQUIRE_MESSAGE(in.good(), "cannot open " << path);
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

inline std::string mark_text() { return read_text_file(mock_dir() + "/mark.clh"); }

struct Mock {
    std::string name = "m51b.mark";
    std::string stage = "outgoing";
    std::string flavours;
    std::string reads = "\"celltype:phase\", \"celltype:kind\", \"celltype:wall_adjacent\", \"nb\"";
    std::string writes = "\"celltype_out:mark\"";
    std::vector<std::string> uses = {"phase", "kind", "wall_adjacent"};
    std::string text;
};

inline std::string mock_toml(const Mock& m) {
    std::string t = "[module]\nname = \"" + m.name + "\"\n\n";
    t += "[[celltype]]\nname = \"phase\"\nwidth = 2\nvalues = [\"none\", \"F\", \"I\", \"G\"]\n\n";
    t += "[[celltype]]\nname = \"mark\"\nwidth = 2\nvalues = [\"none\", \"up\", \"down\", \"new\"]\n\n";
    t += "[[fragment]]\nstage = \"" + m.stage + "\"\nset = \"f\"\nfile = \"mark.clh\"\n";
    if (!m.flavours.empty()) t += "flavours = [" + m.flavours + "]\n";
    t += "reads = [" + m.reads + "]\n";
    if (!m.writes.empty()) t += "writes = [" + m.writes + "]\n";
    for (const std::string& u : m.uses) {
        t += "\n[[uses]]\nfield = \"celltype\"\n";
        if (u != "*") t += "part = \"" + u + "\"\n";
        t += "where = \"lattice(f)\"\n";
    }
    return t;
}

struct Outcome {
    bool accepted = false;
    std::optional<md::AssemblyError> error;
    std::string other;
    md::ProgramSource ps;
};

inline Outcome run_mock(const Mock& m, const std::string& text, md::WallMode wall = md::WallMode::one_step,
                        const std::vector<md::Flavour>& flavours = kThree, const char* streaming = "streaming.inplace") {
    const ParsedModule pm(mock_toml(m), {{"mark.clh", text}});
    const md::ModuleRegistry reg = registry_with({&pm.module});
    Outcome o;
    try {
        o.ps = md::assemble(reg, config(kD3Q19, streaming, wall, {m.name}, flavours));
        o.accepted = true;
    } catch (const md::AssemblyError& e) {
        o.error = e;
    } catch (const turbolbm::Error& e) {
        o.other = e.what();
    }
    return o;
}

inline Outcome run_mock(const Mock& m, md::WallMode wall = md::WallMode::one_step, const std::vector<md::Flavour>& flavours = kThree) {
    return run_mock(m, m.text.empty() ? mark_text() : m.text, wall, flavours);
}

inline void check_refused(const Outcome& o, md::ErrorCode code, const std::string& requirement, const std::string& module) {
    REQUIRE_FALSE(o.accepted);
    REQUIRE_MESSAGE(o.error.has_value(), "not an AssemblyError: " << o.other);
    CHECK((o.error->code() == code));
    CHECK(o.error->requirement() == requirement);
    CHECK(o.error->module() == module);
    CHECK(has(o.error->what(), "[" + requirement + "] " + module + " ("));
}

inline std::string what_of(const Outcome& o) { return o.error ? std::string(o.error->what()) : o.other; }

}
