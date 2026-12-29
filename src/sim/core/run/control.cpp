#include "sim/core/run/control.hpp"

#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <system_error>
#include <utility>

#include "base/error.hpp"

namespace turbolbm::sim::run {

namespace {

using Handler = void (*)(int);

std::atomic<int> g_signals{0};
std::atomic<int> g_last_signal{0};
std::atomic<bool> g_armed{false};
std::atomic<Handler> g_abort_hook{nullptr};
static_assert(std::atomic<int>::is_always_lock_free, "signal handler needs lock-free atomics");
static_assert(std::atomic<bool>::is_always_lock_free, "signal handler needs lock-free atomics");
static_assert(std::atomic<Handler>::is_always_lock_free, "signal handler needs lock-free atomics");

const StopControl* g_owner = nullptr;
Handler g_prev_int = SIG_DFL;
#ifdef SIGBREAK
Handler g_prev_break = SIG_DFL;
#endif

void default_abort(int) { std::_Exit(130); }

void turbolbm_stop_handler(int sig) {
    if (g_armed.load()) std::signal(sig, turbolbm_stop_handler);
    g_last_signal.store(sig);
    const int n = g_signals.fetch_add(1) + 1;
    if (n >= 2) {
        Handler h = g_abort_hook.load();
        if (h == nullptr) h = &default_abort;
        h(sig);
    }
}

Handler take_over(int sig) {
    const Handler prev = std::signal(sig, &turbolbm_stop_handler);
    if (prev == SIG_ERR) throw turbolbm::Error(turbolbm::ErrorKind::Internal, "IO-24 stop control: std::signal failed");
    if (prev == SIG_IGN) std::signal(sig, SIG_IGN);
    return prev;
}

void give_back(int sig, Handler prev) {
    if (prev == SIG_IGN) return;
    std::signal(sig, prev);
}

}

StopControl::StopControl(std::filesystem::path output_dir) : dir_(std::filesystem::absolute(std::move(output_dir))) {}

void StopControl::install() {
    if (g_owner == this) uninstall();
    if (g_owner != nullptr) throw turbolbm::Error(turbolbm::ErrorKind::Internal, "IO-24 stop control: another StopControl is already installed in this process");
    g_signals.store(0);
    reason_ = StopReason::none;
    g_armed.store(true);
    try {
        g_prev_int = take_over(SIGINT);
#ifdef SIGBREAK
        try {
            g_prev_break = take_over(SIGBREAK);
        } catch (...) {
            give_back(SIGINT, g_prev_int);
            throw;
        }
#endif
    } catch (...) {
        g_armed.store(false);
        throw;
    }
    g_owner = this;
}

void StopControl::uninstall() {
    if (g_owner != this) return;
    g_armed.store(false);
    give_back(SIGINT, g_prev_int);
#ifdef SIGBREAK
    give_back(SIGBREAK, g_prev_break);
#endif
    g_owner = nullptr;
    const bool unseen = g_signals.exchange(0) > 0 && reason_ != StopReason::signal;
    // A signal after the last poll did not stop the run, so it goes to the handler from before.
    if (unseen) std::raise(g_last_signal.load());
}

bool StopControl::poll() {
    if (g_owner == this && g_signals.load() > 0) {
        reason_ = StopReason::signal;
        return true;
    }
    if (reason_ != StopReason::none) return true;
    std::error_code ec;
    const std::filesystem::path f = dir_ / "STOP";
    if (std::filesystem::is_regular_file(f, ec) && !ec) {
        std::filesystem::remove(f, ec);
        reason_ = StopReason::file;
        return true;
    }
    return false;
}

StopReason StopControl::reason() const { return reason_; }

void StopControl::set_abort_hook(void (*hook)(int)) { g_abort_hook.store(hook); }

std::string progress_line(std::uint64_t step, std::uint64_t total, const RunStats& stats, double elapsed_s, std::uint64_t device_bytes) {
    auto nonneg = [](double v) { return (std::isfinite(v) && v > 0.0) ? v : 0.0; };
    const double mlups = nonneg(stats.mlups());
    const double host_pct = 100.0 * nonneg(stats.host_fraction());
    double remaining = 0.0;
    if (total > step && stats.steps > 0 && stats.wall_seconds > 0.0) {
        const double rate = static_cast<double>(stats.steps) / stats.wall_seconds;
        remaining = nonneg(static_cast<double>(total - step) / rate);
    }
    char buf[320];
    std::snprintf(buf, sizeof buf, mlups > 1.0e12 ? "step %llu/%llu | %.3e MLUPS | elapsed %.1f s | remaining %.1f s | device %.1f MB | host %.1f %%"
                                                  : "step %llu/%llu | %.1f MLUPS | elapsed %.1f s | remaining %.1f s | device %.1f MB | host %.1f %%",
                  static_cast<unsigned long long>(step), static_cast<unsigned long long>(total), mlups, nonneg(elapsed_s), remaining,
                  static_cast<double>(device_bytes) / 1.0e6, host_pct);
    return std::string(buf);
}

}
