#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "base/error.hpp"
#include "base/util.hpp"
#include "turbolbm/turbolbm.hpp"
#include "sim/api/support.hpp"
#include "sim/case/case.hpp"
#include "sim/core/run/version.hpp"

namespace {

namespace fs = std::filesystem;

using turbolbm::utf8;

void put(std::FILE* f, const std::string& text) {
    std::fwrite(text.data(), 1, text.size(), f);
    std::fflush(f);
}

constexpr int kDone = 0, kError = 1, kUsage = 2, kStopped = 3, kNumerical = 4;

std::string usage_text() {
    return std::string("usage: turbolbm-run <case.toml> [--steps N] [--device D]\n"
                    "       turbolbm-run [<case.toml>] --restart PATH [--steps N] [--allow-changed-case]\n"
                    "  --steps N       the time to reach (a target step, not a count of steps); it replaces `steps` of the case file\n"
                    "  --device D      auto, cpu, gpu or <platform>:<device> (not with --restart: a restart uses the device stored in the checkpoint)\n"
                    "  --restart PATH  continue from the checkpoint at PATH; everything but the steps comes from the checkpoint. Without a case file --steps is required.\n"
                    "  --allow-changed-case  continue although the case file differs from the one of the checkpoint (a warning; the stored declaration continues)\n"
                    "  --version       print the version\n"
                    "exit codes: 0 completed, 1 case or configuration error, 2 usage error, 3 stopped (STOP file or interrupt; a checkpoint was written), 4 numerical failure\n");
}

int usage(const std::string& why) {
    put(stderr, "turbolbm-run: " + why + "\n" + usage_text());
    return kUsage;
}

std::optional<std::uint64_t> parse_count(const std::string& s) {
    if (s.empty() || s.size() > 18) return std::nullopt;
    std::uint64_t v = 0;
    for (const char c : s) {
        if (c < '0' || c > '9') return std::nullopt;
        v = v * 10 + static_cast<std::uint64_t>(c - '0');
    }
    if (v == 0) return std::nullopt;
    return v;
}

int run_main(const std::vector<fs::path>& args) {
    std::optional<fs::path> case_file, restart;
    std::optional<std::uint64_t> steps;
    std::string device;
    bool allow_changed = false;
    for (std::size_t i = 0; i < args.size(); ++i) {
        const std::string a = utf8(args[i]);
        const auto value = [&](const char* opt) -> const fs::path* {
            if (i + 1 >= args.size()) return nullptr;
            (void)opt;
            return &args[++i];
        };
        if (a == "--steps") {
            const fs::path* v = value("--steps");
            if (!v) return usage("--steps needs a number");
            steps = parse_count(utf8(*v));
            if (!steps) return usage("--steps needs a whole number >= 1, not '" + utf8(*v) + "'");
        } else if (a == "--device") {
            const fs::path* v = value("--device");
            if (!v) return usage("--device needs a value (auto, cpu, gpu or <platform>:<device>)");
            device = utf8(*v);
        } else if (a == "--restart") {
            const fs::path* v = value("--restart");
            if (!v) return usage("--restart needs the path of a checkpoint");
            restart = *v;
        } else if (a == "--help" || a == "-h") {
            put(stdout, usage_text());
            return kDone;
        } else if (a == "--version") {
            put(stdout, std::string("turbolbm-run ") + turbolbm::sim::run::kCodeVersion + "\n");
            return kDone;
        } else if (a == "--allow-changed-case") {
            allow_changed = true;
        } else if (a.rfind("--", 0) == 0) {
            return usage("unknown option '" + a + "'");
        } else if (!case_file) {
            case_file = args[i];
        } else {
            return usage("more than one case file ('" + utf8(*case_file) + "' and '" + a + "')");
        }
    }
    if (!case_file && !restart) return usage("no case file");
    if (!case_file && !steps) return usage("--restart without a case file needs --steps");
    if (allow_changed && !restart) return usage("--allow-changed-case belongs to --restart");
    if (restart && !device.empty()) return usage("--device cannot be combined with --restart (Simulation::restart takes no device: a restart uses the device stored in the checkpoint)");

    try {
        namespace cs = turbolbm::sim::cases;
        std::optional<turbolbm::Simulation> sim;
        std::uint64_t target = 0;
        if (restart) {
            fs::path script;
            std::uint64_t file_steps = 0;
            if (case_file) {
                file_steps = cs::read_case(*case_file).steps;
                script = fs::absolute(*case_file);
                const std::pair<std::string, std::string> stored = turbolbm::Simulation::stored_script(*restart);
                const std::optional<std::string> sha = turbolbm::sim::api::file_sha256(script);
                if (!stored.second.empty() && sha && *sha != stored.second) {
                    const std::string what = "the case file was changed since the checkpoint; a restart continues the stored declaration (stored file " + stored.first + " with SHA-256 " + stored.second + "; " + utf8(*case_file) +
                                             " has SHA-256 " + *sha + ")";
                    if (!allow_changed) {
                        put(stderr, "turbolbm-run: error: " + what + "; give --allow-changed-case to continue anyway\n");
                        return kError;
                    }
                    put(stderr, "turbolbm-run: warning: " + what + "\n");
                }
            }
            target = steps.value_or(file_steps);
            sim.emplace(turbolbm::Simulation::restart(*restart, script));
        } else {
            auto loaded = cs::load_case(*case_file, device);
            target = steps.value_or(loaded.second.steps);
            sim.emplace(std::move(loaded.first));
        }
        if (target == 0) return usage("the case file has no steps and --steps was not given");

        const std::uint64_t from = sim->time();
        if (target > from) sim->run(target - from);
        else put(stdout, "turbolbm-run: the simulation is already at step " + std::to_string(from) + " (target " + std::to_string(target) + "), nothing to run\n");

        for (const std::string& w : sim->warnings()) put(stderr, "turbolbm-run: warning: " + w + "\n");
        if (sim->stopped()) {
            put(stdout, "turbolbm-run: stopped at step " + std::to_string(sim->time()) + (sim->stop_reason() == turbolbm::StopReason::signal ? " (interrupt)" : " (STOP file)") + "\n");
            return kStopped;
        }
        put(stdout, "turbolbm-run: completed at step " + std::to_string(sim->time()) + "\n");
        return kDone;
    } catch (const turbolbm::Error& e) {
        put(stderr, std::string("turbolbm-run: error: ") + e.what() + "\n");
        return e.kind() == turbolbm::ErrorKind::Numerical ? kNumerical : kError;
    } catch (const std::exception& e) {
        put(stderr, std::string("turbolbm-run: error: ") + e.what() + "\n");
        return kError;
    }
}

}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv) {
    std::vector<fs::path> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(std::wstring(argv[i]));
    return run_main(args);
}
#else
int main(int argc, char** argv) {
    std::vector<fs::path> args;
    for (int i = 1; i < argc; ++i) args.emplace_back(std::string(argv[i]));
    return run_main(args);
}
#endif
