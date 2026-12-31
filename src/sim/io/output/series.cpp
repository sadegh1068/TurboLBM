#include "sim/io/output/series.hpp"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <iterator>
#include <fstream>
#include <memory>
#include <mutex>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "base/escape.hpp"
#include "sim/io/output/detail.hpp"
#include "sim/io/output/vtk_legacy.hpp"
#include "sim/io/output/vtkhdf.hpp"

namespace turbolbm::sim::out {

namespace {

struct Entry {
    std::string name;
    double time;
    std::uint64_t step;
};

std::uint64_t step_of(const std::string& name) {
    const auto us = name.rfind('_');
    const auto dot = name.rfind('.');
    if (us == std::string::npos || dot == std::string::npos || dot <= us + 1) return 0;
    std::uint64_t v = 0;
    for (std::size_t i = us + 1; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return 0;
        v = v * 10 + std::uint64_t(name[i] - '0');
    }
    return v;
}

std::vector<Entry> read_entries(const std::filesystem::path& p) {
    std::vector<Entry> r;
    std::ifstream is(p, std::ios::binary);
    if (!is) return r;
    const std::string text((std::istreambuf_iterator<char>(is)), std::istreambuf_iterator<char>());
    std::size_t pos = 0;
    while ((pos = text.find("\"name\"", pos)) != std::string::npos) {
        pos = text.find('"', text.find(':', pos));
        if (pos == std::string::npos) break;
        std::string name;
        for (++pos; pos < text.size() && text[pos] != '"'; ++pos) {
            if (text[pos] == '\\' && pos + 1 < text.size()) ++pos;
            name.push_back(text[pos]);
        }
        const auto tk = text.find("\"time\"", pos);
        if (tk == std::string::npos) break;
        const auto colon = text.find(':', tk);
        if (colon == std::string::npos) break;
        const double time = std::strtod(text.c_str() + colon + 1, nullptr);
        r.push_back({name, time, step_of(name)});
        pos = colon;
    }
    return r;
}

std::string series_text(const std::vector<Entry>& entries) {
    std::string t = "{\n  \"file-series-version\": \"1.0\",\n  \"files\": [\n";
    for (std::size_t i = 0; i < entries.size(); ++i) {
        char num[40];
        std::snprintf(num, sizeof num, "%.17g", entries[i].time);
        t += "    {\"name\": \"" + escape_string(entries[i].name) + "\", \"time\": " + num + "}";
        t += (i + 1 < entries.size()) ? ",\n" : "\n";
    }
    t += "  ]\n}\n";
    return t;
}

}

struct FieldOutput::State {
    static constexpr std::size_t kMaxPending = 2;

    std::filesystem::path dir;
    std::string name;
    bool vtkhdf = false;
    bool legacy = false;
    std::vector<Entry> entries;

    std::mutex mu;
    std::condition_variable cv_not_empty;
    std::condition_variable cv_not_full;
    std::condition_variable cv_idle;
    std::deque<Snapshot> queue;
    bool busy = false;
    bool stop = false;
    std::exception_ptr worker_err;
    std::thread worker;

    ~State() {
        if (worker.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv_not_empty.notify_one();
            worker.join();
        }
    }
};

FieldOutput::FieldOutput(std::filesystem::path dir, std::string name, bool vtkhdf, bool legacy) : state_(std::make_unique<State>()) {
    state_->dir = std::move(dir);
    state_->name = std::move(name);
    state_->vtkhdf = vtkhdf;
    state_->legacy = legacy;
    std::error_code ec;
    std::filesystem::create_directories(state_->dir, ec);
    if (!ec) state_->entries = read_entries(state_->dir / (state_->name + ".vtkhdf.series"));
    if (ec) throw Error(ErrorKind::Io, "IO-15: cannot create directory " + detail::utf8(state_->dir) + ": " + ec.message());
}

FieldOutput::~FieldOutput() = default;
FieldOutput::FieldOutput(FieldOutput&&) noexcept = default;
FieldOutput& FieldOutput::operator=(FieldOutput&&) noexcept = default;

namespace {

void write_series(const std::filesystem::path& final_path, const std::vector<Entry>& entries) {
    const auto tmp = detail::tmp_path(final_path);
    {
        std::ofstream os(tmp, std::ios::binary | std::ios::trunc);
        if (!os) throw Error(ErrorKind::Io, "IO-15: cannot create " + detail::utf8(tmp));
        const std::string text = series_text(entries);
        os.write(text.data(), std::streamsize(text.size()));
        os.close();
        if (!os) {
            std::error_code ec;
            std::filesystem::remove(tmp, ec);
            throw Error(ErrorKind::Io, "IO-15: cannot write " + detail::utf8(tmp));
        }
    }
    detail::commit(tmp, final_path);
}

void add_to_series(const std::filesystem::path& dir, const std::string& name, std::vector<Entry>& entries_ref, const std::string& stem, double time, std::uint64_t step) {
    std::vector<Entry> entries = entries_ref;
    bool replaced = false;
    for (auto& e : entries)
        if (e.name == stem + ".vtkhdf") {
            e.time = time;
            replaced = true;
        }
    if (!replaced) {
        auto at = entries.end();
        while (at != entries.begin() && (at - 1)->step > step) --at;
        entries.insert(at, Entry{stem + ".vtkhdf", time, step});
    }
    write_series(dir / (name + ".vtkhdf.series"), entries);
    entries_ref = std::move(entries);
}

std::string stem_of(const std::string& name, std::uint64_t step) {
    char suffix[32];
    std::snprintf(suffix, sizeof suffix, "_%010llu", static_cast<unsigned long long>(step));
    return name + suffix;
}

void write_snapshot_files(const std::filesystem::path& dir, const std::string& name, bool vtkhdf, bool legacy,
                          std::vector<Entry>& entries_ref, const Snapshot& s) {
    const std::string stem = stem_of(name, s.step);

    if (vtkhdf) {
        write_vtkhdf(dir / (stem + ".vtkhdf"), s);
        const double time = s.m_kg_s ? double(s.step) * (*s.m_kg_s)[2] : double(s.step);
        add_to_series(dir, name, entries_ref, stem, time, s.step);
    }
    if (legacy) write_vtk_legacy(dir / (stem + ".vtk"), s);
}

}

void FieldOutput::drain() {
    if (!state_) return;
    State& st = *state_;
    std::exception_ptr err;
    {
        std::unique_lock<std::mutex> lk(st.mu);
        st.cv_idle.wait(lk, [&] { return st.queue.empty() && !st.busy; });
        err = std::exchange(st.worker_err, nullptr);
    }
    if (err) std::rethrow_exception(err);
}

void FieldOutput::drop_after(std::uint64_t step) {
    drain();
    State& st = *state_;
    std::vector<Entry> kept;
    for (const auto& e : st.entries)
        if (e.step <= step) kept.push_back(e);
    if (kept.size() == st.entries.size()) return;
    if (st.vtkhdf) write_series(st.dir / (st.name + ".vtkhdf.series"), kept);
    st.entries = std::move(kept);
}

void FieldOutput::write(const Snapshot& s) {
    drain();
    State& st = *state_;
    detail::validate(s, "IO-15");
    if (st.vtkhdf) detail::check_vtkhdf_shape(s);
    write_snapshot_files(st.dir, st.name, st.vtkhdf, st.legacy, st.entries, s);
}

void FieldOutput::write_amr(AmrOutput& a) {
    drain();
    State& st = *state_;
    const std::string stem = stem_of(st.name, a.step);
    write_vtkhdf_amr(st.dir / (stem + ".vtkhdf"), a);
    const double time = a.m_kg_s ? double(a.step) * (*a.m_kg_s)[2] : double(a.step);
    add_to_series(st.dir, st.name, st.entries, stem, time, a.step);
}

void FieldOutput::write_async(Snapshot s) {
    State& st = *state_;
    detail::validate(s, "IO-15");
    if (st.vtkhdf) detail::check_vtkhdf_shape(s);
    std::unique_lock<std::mutex> lk(st.mu);
    if (st.worker_err) {
        std::exception_ptr err = std::exchange(st.worker_err, nullptr);
        lk.unlock();
        std::rethrow_exception(err);
    }
    if (!st.worker.joinable()) {
        st.worker = std::thread([&st]() {
            for (;;) {
                Snapshot job;
                {
                    std::unique_lock<std::mutex> wlk(st.mu);
                    st.cv_not_empty.wait(wlk, [&] { return st.stop || !st.queue.empty(); });
                    if (st.stop && st.queue.empty()) break;
                    job = std::move(st.queue.front());
                    st.queue.pop_front();
                    st.busy = true;
                }
                std::exception_ptr job_err;
                try {
                    write_snapshot_files(st.dir, st.name, st.vtkhdf, st.legacy, st.entries, job);
                } catch (...) {
                    job_err = std::current_exception();
                }
                {
                    std::lock_guard<std::mutex> wlk(st.mu);
                    if (job_err && !st.worker_err) st.worker_err = job_err;
                    st.busy = false;
                }
                st.cv_not_full.notify_one();
                st.cv_idle.notify_all();
            }
        });
    }
    st.cv_not_full.wait(lk, [&] { return st.queue.size() < State::kMaxPending || st.worker_err != nullptr; });
    if (st.worker_err) {
        std::exception_ptr err = std::exchange(st.worker_err, nullptr);
        lk.unlock();
        std::rethrow_exception(err);
    }
    st.queue.push_back(std::move(s));
    lk.unlock();
    st.cv_not_empty.notify_one();
}

}
