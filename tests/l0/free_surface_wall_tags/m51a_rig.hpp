#pragma once

#include <ostream>

#include <doctest/doctest.h>

#include <string>
#include <utility>
#include <vector>

#include "../sim_scheduler/fixture_m12a.hpp"
#include "../assembler/m17b_support.hpp"
#include "../../common/service_kernels_cut.hpp"

namespace turbolbm_m51a {

using namespace turbolbm_test_m12a;
using Seq = std::vector<std::string>;

inline sm::FieldNode fnode(const std::string& name, md::HaloMode halo, std::vector<std::string> parts = {""}, bool derived = false) {
    return sm::FieldNode{name, halo, std::move(parts), derived};
}

inline sm::ProgramGraph plain_graph(bool one_step, bool moving) {
    sm::ProgramGraph g;
    std::vector<std::string> parts = {"kind", "wall_adjacent", "user"};
    if (moving) parts.push_back("moving_adjacent");
    g.fields = {fnode("celltype", md::HaloMode::read, parts), fnode("f", md::HaloMode::ddf), fnode("rho", md::HaloMode::read, {""}, true),
                fnode("u", md::HaloMode::read, {""}, true)};
    g.sets = {"f"};
    std::vector<sm::PartUse> reads;
    if (one_step) reads.push_back({"celltype", "kind", sm::Reach::neighbours});
    if (moving) {
        reads.push_back({"celltype", "", sm::Reach::neighbours});
        reads.push_back({"u", "", sm::Reach::neighbours});
    }
    g.instances = {fused_instance("main", {"f"}, {}, reads)};
    return g;
}

inline sm::ProgramGraph reader_only_graph() {
    sm::ProgramGraph g = plain_graph(false, true);
    g.instances = {fused_instance("main", {"f"}, {}, {{"u", "", sm::Reach::neighbours}})};
    for (sm::PassNode& n : g.instances[0]) {
        n.writes.clear();
        n.writes_text.clear();
    }
    sm::PassNode p = step_pass("P");
    writes_own(p, "u");
    g.passes = {p};
    return g;
}

inline sm::ProgramGraph free_surface_graph() {
    sm::ProgramGraph g;
    g.fields = {fnode("celltype", md::HaloMode::read, {"kind", "wall_adjacent", "user", "phase", "mark"}), fnode("f", md::HaloMode::ddf),
                fnode("rho", md::HaloMode::read, {""}, true), fnode("u", md::HaloMode::read, {""}, true), fnode("fill_level", md::HaloMode::read),
                fnode("mass", md::HaloMode::none), fnode("excess_mass", md::HaloMode::read)};
    g.sets = {"f"};

    sm::PassNode p0 = step_pass("P0", {}, {"fused"});
    reads_nb(p0, "celltype", "phase");
    reads_nb(p0, "celltype", "kind");
    reads_nb(p0, "fill_level");
    reads_nb(p0, "excess_mass");
    writes_own(p0, "mass");
    slot(p0, "f", sm::SlotUse::load);
    slot(p0, "f", sm::SlotUse::write_in);

    sm::PassNode p2 = step_pass("P2");
    reads_nb(p2, "celltype", "mark");
    writes_own(p2, "celltype", "mark");

    sm::PassNode p3 = step_pass("P3", {"P2"});
    reads_nb(p3, "celltype", "phase");
    reads_nb(p3, "celltype", "mark");
    reads_nb(p3, "celltype", "kind");
    reads_nb(p3, "rho");
    reads_nb(p3, "u");
    writes_own(p3, "rho");
    writes_own(p3, "u");
    slot(p3, "f", sm::SlotUse::store);

    sm::PassNode p4 = step_pass("P4", {"P3"});
    reads_nb(p4, "celltype", "phase");
    reads_nb(p4, "celltype", "mark");
    reads_nb(p4, "celltype", "kind");
    for (const char* w : {"phase", "mark"}) writes_own(p4, "celltype", w);
    for (const char* w : {"mass", "fill_level", "excess_mass", "u"}) writes_own(p4, w);

    sm::PassNode tag;
    tag.name = "tag";
    tag.module = "mod.tag";
    reads_nb(tag, "celltype", "kind");
    reads_nb(tag, "celltype", "phase");
    writes_own(tag, "celltype", "wall_adjacent");
    sm::PassNode prepare;
    prepare.name = "prepare";
    prepare.module = "mod.prepare";
    prepare.after = {"tag"};
    writes_own(prepare, "u");
    sm::PassNode init;
    init.name = "init";
    init.module = "mod.init";
    init.after = {"prepare"};
    reads_nb(init, "celltype", "kind");
    reads_nb(init, "celltype", "phase");
    reads_nb(init, "rho");
    reads_nb(init, "u");
    slot(init, "f", sm::SlotUse::store);
    g.passes = {p0, p2, p3, p4, tag, prepare, init};

    const std::vector<sm::PartUse> reads = {{"celltype", "kind", sm::Reach::neighbours}, {"celltype", "phase", sm::Reach::neighbours}, {"fill_level", "", sm::Reach::neighbours}};
    std::vector<sm::PassNode> inst = fused_instance("main", {"f"}, {}, reads);
    inst.erase(inst.begin());
    for (sm::PassNode& n : inst)
        if (n.flavour == md::Flavour::writing) {
            n.writes.push_back({"celltype", "mark", sm::Reach::own});
            n.writes_text.push_back("celltype:mark");
        }
    g.instances = {inst};
    return g;
}

inline int exchange_points(const std::vector<sm::ScheduledPass>& v) {
    int n = 0;
    for (const sm::ScheduledPass& p : v) n += p.role == sm::PassRole::exchange ? 1 : 0;
    return n;
}

inline const char* phase_module_toml() {
    return "[module]\nname = \"test.phase_tag\"\nrequires = [\"boundary.wall\"]\n\n"
           "[[celltype]]\nname = \"phase\"\nwidth = 2\nvalues = [\"none\", \"fluid\", \"interface\", \"gas\"]\nnot_updated = [\"gas\"]\n";
}

inline std::vector<std::string> lines_with(const std::string& text, const std::string& needle) {
    std::vector<std::string> out;
    for (const std::string& l : turbolbm_m17b::split_lines(text))
        if (l.find(needle) != std::string::npos) out.push_back(turbolbm_m17b::trim(l));
    return out;
}

}
