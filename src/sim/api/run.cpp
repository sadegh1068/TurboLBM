#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <iomanip>
#include <locale>
#include <sstream>
#include <utility>

#include "base/error.hpp"
#include "sim/api/impl.hpp"
#include "sim/api/support.hpp"
#include "sim/io/checkpoint/config_toml.hpp"
#include "sim/core/run/control.hpp"
#include "sim/core/run/manifest.hpp"

namespace turbolbm {

namespace sa = turbolbm::sim::api;
namespace run_ns = turbolbm::sim::run;
namespace ck = turbolbm::sim::ckpt;
using turbolbm::Error;
using turbolbm::ErrorKind;

namespace {

constexpr std::uint64_t kChunk = 100;

std::uint64_t next_due(std::uint64_t t, std::uint64_t every) { return (t / every + 1) * every; }

}

std::vector<Simulation::Impl::Path> Simulation::Impl::manifest_dirs() const {
    std::vector<Path> dirs;
    const auto add = [&](const Path& p) {
        const Path n = p.lexically_normal();
        for (const Path& d : dirs)
            if (d == n) return;
        dirs.push_back(n);
    };
    for (const OutputDecl& o : outs) add(o.path);
    for (const ParticleOutDecl& o : pouts) add(o.path);
    if (ckpt) add(ckpt->path);
    return dirs;
}

void Simulation::Impl::check_script() {
    if (opt.script.empty()) return;
    const std::optional<std::string> sha = sa::file_sha256(opt.script);
    if (!sha) throw Error(ErrorKind::Io, "IO-25: the case script " + sa::path_to_utf8(opt.script) + " does not exist");
    script_sha = *sha;
}

void Simulation::Impl::write_manifests(const std::string& status_now, const std::optional<turbolbm::sim::HealthReport>& health, bool strict) {
    const std::vector<Path> dirs = manifest_dirs();
    if (dirs.empty()) return;
    if (status_now != "running" && ended_utc.empty()) ended_utc = sa::utc_now_iso();
    run_ns::Manifest m;
    m.started_utc = started_utc;
    m.ended_utc = status_now == "running" ? std::string() : ended_utc;
    m.status = status_now;
    m.last_step = known_time();
    m.message = message;
    m.modules_dir = sa::path_to_utf8(modules_path);
    if (!opt.script.empty()) m.case_script = std::filesystem::absolute(opt.script);
    else if (script_record_only) m.case_script_record = std::make_pair(sa::path_to_utf8(sa::path_from_utf8(script_record_only->first).filename()), script_record_only->second);
    const turbolbm::model::ModelConfig& cfg = ml_engine ? ml_engine->built_model(0).config : engine->config();
    m.model_table = ck::to_toml(cfg);
    const auto triple = [](const auto& v) { return "[" + std::to_string(v[0]) + ", " + std::to_string(v[1]) + ", " + std::to_string(v[2]) + "]"; };
    m.grid_table = "shape = " + triple(opt.shape) + "\n";
    if (amr_state) {
        const Amr& o = amr_state->opt;
        const auto number = [](double v) {
            std::ostringstream s;
            s.imbue(std::locale::classic());
            s << std::showpoint << std::setprecision(17) << v;
            return s.str();
        };
        std::string tiles;
        for (const std::uint32_t n : amr_state->plan.capacity) tiles += (tiles.empty() ? "" : ", ") + std::to_string(n);
        m.amr_table = "levels = " + std::to_string(o.levels) + "\nblock = " + std::to_string(o.block) + "\nsensor = \"" + o.sensor + "\"\nu_ref = " + number(o.u_ref) + "\nrefine = " + number(o.refine) + "\ncoarsen = " + number(*o.coarsen) +
                      "\nevery = " + std::to_string(*o.every) + "\nbuffer = " + std::to_string(o.buffer) + "\ndwell = " + std::to_string(o.dwell) + "\nmax_tiles = [" + tiles + "]\nfill = " + (o.fill ? "true" : "false") + "\n";
        if (o.region) m.amr_table += "region = [" + triple((*o.region)[0]) + ", " + triple((*o.region)[1]) + "]\n";
    }
    std::vector<ck::BlockPlace> places;
    if (ml_engine) places.push_back({0, cfg.block.owned, {0, 0, 0}, cfg.block.split, cfg.block.halo});
    else places = engine->partition();
    for (const ck::BlockPlace& p : places) {
        const auto flag = [&](std::size_t a) { return std::string(p.split[a] ? "true" : "false"); };
        m.blocks_table += "[[block]]\nindex = " + std::to_string(p.index) + "\nowned = " + triple(p.owned) + "\noffset = " + triple(p.offset) + "\nsplit = [" + flag(0) + ", " + flag(1) + ", " + flag(2) +
                          "]\nhalo = " + std::to_string(p.halo) + "\n\n";
    }
    const std::vector<sa::DeviceUse> uses = ml_engine ? std::vector<sa::DeviceUse>{{device->info(), {0}}} : engine->device_infos();
    for (const sa::DeviceUse& u : uses) {
        run_ns::DeviceRecord dev;
        dev.platform_index = u.info.platform_index;
        dev.device_index = u.info.device_index;
        dev.name = u.info.name;
        dev.driver = u.info.driver;
        dev.platform = u.info.platform;
        dev.is_cpu = u.info.is_cpu;
        dev.blocks = u.blocks;
        m.devices.push_back(std::move(dev));
    }
    const turbolbm::backend::DeviceInfo& info = uses.front().info;
    m.deterministic = cfg.deterministic;
    m.correctly_rounded_divide_sqrt = info.cr_div_sqrt;
    m.storage_selftest = ml_engine ? ml_engine->built_model(0).storage.line() : engine->storage_line();
    const turbolbm::sim::DriverOptions dopt = driver_options();
    m.health_enabled = opt.health;
    m.health_interval = dopt.health_interval;
    m.velocity_limit = dopt.health_velocity;
    m.health_stop = health;
    if (!moving.empty()) {
        m.empty_activation_count = empty_total();
        m.body_moves = body_moves;
        m.body_move_seconds = body_move_seconds;
    }
    images_fill_manifest(m);
    if (units) m.units_m_kg_s = std::array<double, 3>{units->m(), units->kg(), units->s()};
    for (const Path& d : dirs) {
        try {
            run_ns::write_manifest(d, m);
        } catch (const Error& e) {
            if (strict) throw;
            turbolbm::sim::Warning w;
            w.requirement = "IO-25";
            w.subject = "manifest " + sa::path_to_utf8(d);
            w.text = std::string("IO-25: the run manifest in ") + sa::path_to_utf8(d) + " could not be written: " + e.what();
            w.step = known_time();
            own_warnings.push_back(std::move(w));
        }
    }
}

void Simulation::Impl::flush_diagnostics() {
    for (DiagDecl& d : diags) flush_diagnostic(d);
}

void Simulation::Impl::flush_diagnostic(DiagDecl& d) {
    if (d.series == npos) return;
    const BodyInfo& info = bodies.at(d.body - 1);
    if (ml_engine) {
        const std::uint32_t level = ml_engine->geometry(d.patch).level;
        const double f_scale = std::pow(2.0, static_cast<double>(level) * (dim - 1)), t_scale = std::pow(2.0, static_cast<double>(level) * dim);
        for (const turbolbm::sim::ForceResult& r : ml_engine->driver(d.patch).take_force_series(d.series))
            d.rows.push_back({static_cast<double>(r.step >> level), r.force[0] / f_scale, r.force[1] / f_scale, r.force[2] / f_scale, r.torque[0] / t_scale, r.torque[1] / t_scale, r.torque[2] / t_scale});
        return;
    }
    for (const turbolbm::sim::ForceResult& r : engine->take_force_series(d.series)) {
        const std::array<double, 3> T = info.slot != 0 ? shifted_torque(moving[info.slot - 1], r) : r.torque;
        d.rows.push_back({static_cast<double>(r.step), r.force[0], r.force[1], r.force[2], T[0], T[1], T[2]});
    }
}

void Simulation::Impl::write_outputs(std::uint64_t t) {
    bool any = false;
    for (const OutputDecl& o : outs) any = any || (o.every != 0 && t != 0 && t % o.every == 0);
    if (!any) return;
    if (ml_engine) ml_engine->finish();
    else engine->finish();
    for (OutputDecl& o : outs) {
        if (o.every == 0 || t == 0 || t % o.every != 0) continue;
        if (o.all_levels) {
            write_levels(o, t);
            continue;
        }
        turbolbm::sim::out::Snapshot snap;
        snap.step = t;
        snap.grid = opt.shape;
        snap.origin_cell = {0, 0, 0};
        snap.stride = 1;
        if (units) snap.m_kg_s = std::array<double, 3>{units->m(), units->kg(), units->s()};
        for (const std::string& name : o.fields) {
            fs_prepare_read(name);
            const turbolbm::sim::HostArray h = ml_engine ? ml_engine->read_field(0, name, false) : engine->host(name);
            if (h.elem != turbolbm::model::Elem::f32) throw Error(ErrorKind::InvalidArgument, "IO-16: field '" + name + "' is not a 32-bit float field");
            turbolbm::sim::out::FieldSnapshot f;
            f.name = name;
            f.components = h.components;
            std::vector<float> v(h.bytes.size() / sizeof(float));
            std::memcpy(v.data(), h.bytes.data(), v.size() * sizeof(float));
            f.soa = std::move(v);
            f.si_dim = *output_dim(name);
            if (h.valid_time && !snap.valid_time) snap.valid_time = h.valid_time;
            snap.fields.push_back(std::move(f));
        }
        if (o.box || o.stride > 1) {
            const std::array<std::uint32_t, 3> lo = o.box ? (*o.box)[0] : std::array<std::uint32_t, 3>{0, 0, 0};
            const std::array<std::uint32_t, 3> hi = o.box ? (*o.box)[1] : opt.shape;
            snap = turbolbm::sim::out::restrict(snap, lo, hi, o.stride, o.fields);
        }
        o.writer->write_async(std::move(snap));
    }
}

void Simulation::Impl::drain_outputs() {
    std::exception_ptr first;
    for (OutputDecl& o : outs) {
        if (!o.writer) continue;
        try {
            o.writer->drain();
        } catch (...) {
            if (!first) first = std::current_exception();
        }
    }
    if (first) std::rethrow_exception(first);
}

void Simulation::Impl::require_healthy(std::uint64_t min_steps) {
    const std::uint64_t t = time();
    if (checked_step && t - *checked_step < min_steps) return;
    if (ml_engine) ml_engine->require_healthy();
    else engine->require_healthy();
    checked_step = t;
}

void Simulation::Impl::require_own_ckpt_root() const {
    if (ckpt && !has_ckpt) ck::refuse_used_root(ckpt->path);
}

void Simulation::Impl::write_checkpoint() {
    finalize();
    if (!ckpt) throw Error(ErrorKind::InvalidArgument, "IO-22: no checkpoint directory is declared (checkpoint(path, every))");
    require_healthy(0);
    drain_outputs();
    drain_images();
    flush_diagnostics();
    flush_particle_outputs();
    if (ml_engine) {
        write_checkpoint_refined();
        return;
    }
    const std::vector<turbolbm::sim::RawState> states = engine->raw_states();
    ck::Meta meta;
    meta.code_version = run_ns::kCodeVersion;
    meta.step = states.at(0).step;
    meta.config = engine->config();
    std::erase(meta.config.modules, std::string("observe.force_wall"));
    meta.shape = opt.shape;
    meta.partition = engine->partition();
    meta.celltype_table = ck::celltype_to_toml(engine->celltypes());
    meta.front_end_table = front_end_text();
    ck::write(ckpt->path, meta, states, engine->registry(), ckpt->keep);
    has_ckpt = true;
    last_written_ckpt = meta.step;
    write_manifests(status, std::nullopt, false);
}

void Simulation::Impl::run_until(std::uint64_t end_step) {
    finalize();
    const std::uint64_t now = time();
    if (end_step < now) throw Error(ErrorKind::InvalidArgument, "IO-32: run_until(" + std::to_string(end_step) + "): the run is at step " + std::to_string(now) + ", after the step asked for");
    if (end_step > now) run(end_step - now);
}

void Simulation::Impl::run(std::uint64_t steps) {
    finalize();
    require_own_ckpt_root();
    if (ml_engine) {
        run_refined(steps);
        return;
    }
    stopped_flag = false;
    stop_why = StopReason::none;
    status = "running";
    ended_utc.clear();
    message.clear();

    std::vector<std::unique_ptr<run_ns::StopControl>> controls;
    for (const Path& d : manifest_dirs()) controls.push_back(std::make_unique<run_ns::StopControl>(d));
    if (controls.empty()) {
        std::error_code ec;
        controls.push_back(std::make_unique<run_ns::StopControl>(std::filesystem::temp_directory_path(ec) / "turbolbm_no_stop_file_directory"));
    }
    struct Installed {
        run_ns::StopControl* c = nullptr;
        ~Installed() {
            if (c != nullptr) c->uninstall();
        }
    } installed;
    try {
        controls.front()->install();
        installed.c = controls.front().get();
    } catch (const Error&) {
    }

    const std::uint64_t target = time() + steps;
    try {
        while (time() < target) {
            const std::uint64_t t0 = time();
            std::uint64_t n = std::min<std::uint64_t>(kChunk, target - t0);
            for (const OutputDecl& o : outs)
                if (o.every > 0) n = std::min(n, next_due(t0, o.every) - t0);
            for (const ParticleOutDecl& o : pouts)
                if (o.every > 0) n = std::min(n, next_due(t0, o.every) - t0);
            for (const Images& o : images)
                if (o.every > 0) n = std::min(n, next_due(t0, o.every) - t0);
            if (window_rt && window_rt->open()) n = std::min(n, next_due(t0, window_rt->every()) - t0);
            if (ckpt && ckpt->every > 0) n = std::min(n, next_due(t0, ckpt->every) - t0);
            if (!moving.empty()) {
                n = plan_motion(t0, n);
                set_wall_tables(t0, n);
            }
            std::vector<std::size_t> consumer_ids;
            if (opt.policy == "strict") {
                for (const OutputDecl& o : outs) {
                    if (o.every == 0 || (t0 + n) % o.every != 0) continue;
                    turbolbm::sim::Consumer c;
                    c.name = "output";
                    for (const std::string& f : o.fields) {
                        const turbolbm::model::FieldSpec* spec = engine->registry().find(f);
                        if (spec != nullptr && spec->persistence == turbolbm::model::Persistence::derived) c.fields.push_back(f);
                    }
                    if (c.fields.empty()) continue;
                    c.start = t0 + n;
                    c.every = 0;
                    consumer_ids.push_back(engine->add_consumer(std::move(c)));
                }
                if (window_rt && window_rt->open() && (t0 + n) % window_rt->every() == 0 && !window_rt->derived_fields().empty()) {
                    turbolbm::sim::Consumer c;
                    c.name = "window";
                    c.fields = window_rt->derived_fields();
                    c.start = t0 + n;
                    c.every = 0;
                    consumer_ids.push_back(engine->add_consumer(std::move(c)));
                }
            }
            const auto drop_consumers = [&] {
                for (const std::size_t id : consumer_ids) engine->remove_consumer(id);
                consumer_ids.clear();
            };
            try {
                engine->run(n);
            } catch (...) {
                try {
                    drop_consumers();
                } catch (...) {
                }
                throw;
            }
            drop_consumers();
            const std::uint64_t t = time();
            write_outputs(t);
            if (window_rt && window_rt->open() && t % window_rt->every() == 0) window_rt->frame(t);
            sample_particles(t);
            if (!moving.empty()) {
                revoxelise(t);
                engine->sample_frame();
            }
            if (ckpt && ckpt->every > 0 && t % ckpt->every == 0) write_checkpoint();
            if (t < target) {
                bool stop = false;
                for (const auto& c : controls) stop = c->poll() || stop;
                if (stop) {
                    if (ckpt && !(has_ckpt && last_written_ckpt == t)) write_checkpoint();
                    flush_particle_outputs();
                    drain_outputs();
                    drain_images();
                    stopped_flag = true;
                    for (const auto& c : controls) {
                        if (c->reason() == run_ns::StopReason::signal) stop_why = StopReason::signal;
                        else if (c->reason() == run_ns::StopReason::file && stop_why == StopReason::none) stop_why = StopReason::file;
                    }
                    status = "stopped";
                    write_manifests("stopped", std::nullopt, true);
                    return;
                }
            }
        }
        engine->finish();
        require_healthy(10);
        drain_outputs();
        flush_particle_outputs();
        drain_images();
    } catch (const std::exception& e) {
        status = "failed";
        message = e.what();
        try {
            drain_outputs();
        } catch (...) {
        }
        try {
            drain_images();
        } catch (...) {
        }
        try {
            write_manifests("failed", engine->health_failure(), false);
        } catch (...) {
        }
        throw;
    }
    status = "completed";
    write_manifests("completed", std::nullopt, true);
}

}
