#pragma once

/* The thread that writes the frames of an image output to files. */

#include "sim/api/images.hpp"

#if TURBOLBM_GRAPHICS

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "base/error.hpp"
#include "render/image/image.hpp"
#include "render/raster/raster.hpp"
#include "sim/api/support.hpp"

namespace turbolbm::sim::api {

class FrameWriter {
public:
    struct Job {
        std::vector<render::Frame> frames;
        std::size_t scene = 0;
        std::uint64_t step = 0;
    };
    struct Stats {
        std::uint64_t frames = 0;
        double seconds = 0.0;
    };
    /* before_write: called by the thread before it writes the frame of a step; for tests. */
    explicit FrameWriter(const ProbeFrameOptions::FileOutput& f, std::function<void(std::uint64_t)> before_write = {}) : f_(f), before_write_(std::move(before_write)), thread_([this] { work(); }) {}
    ~FrameWriter() {
        {
            std::unique_lock<std::mutex> lk(m_);
            space_.wait(lk, [&] { return in_flight_ == 0; });
            stop_ = true;
        }
        work_.notify_one();
        thread_.join();
    }
    FrameWriter(const FrameWriter&) = delete;
    FrameWriter& operator=(const FrameWriter&) = delete;

    void push(Job&& job) {
        std::unique_lock<std::mutex> lk(m_);
        space_.wait(lk, [&] { return in_flight_ < kMaxInFlight || failed_; });
        if (failed_) throw Error(error_kind_, error_);   /* also a failure that arrived during the wait */
        queue_.push_back(std::move(job));
        ++in_flight_;
        lk.unlock();
        work_.notify_one();
    }
    void drain() {
        std::unique_lock<std::mutex> lk(m_);
        space_.wait(lk, [&] { return in_flight_ == 0; });
        if (failed_) throw Error(error_kind_, error_);
    }
    void rethrow_if_failed() {
        std::lock_guard<std::mutex> lk(m_);
        if (failed_) throw Error(error_kind_, error_);
    }
    Stats stats() {
        std::lock_guard<std::mutex> lk(m_);
        return stats_;
    }

private:
    static constexpr std::size_t kMaxInFlight = 2;

    void work() noexcept {
        try {
            run_jobs();
        } catch (...) {
            try {
                std::lock_guard<std::mutex> lk(m_);
                failed_ = true;
                error_kind_ = ErrorKind::Io;
                error_ = "IO-30: the image writer failed unexpectedly";
                queue_.clear();
                in_flight_ = 0;
            } catch (...) {
            }
            space_.notify_all();
        }
    }
    void run_jobs() {
        for (;;) {
            Job job;
            bool skip = false;
            {
                std::unique_lock<std::mutex> lk(m_);
                work_.wait(lk, [&] { return stop_ || !queue_.empty(); });
                if (queue_.empty()) return;
                job = std::move(queue_.front());
                queue_.pop_front();
                skip = failed_;
            }
            double seconds = 0.0;
            bool done = false;
            if (!skip) {
                std::filesystem::path file;
                try {
                    file = f_.dir / path_from_utf8(render::image_file_name(f_.name, f_.scenes[job.scene].camera.name, job.step, f_.format));
                    const auto t0 = std::chrono::steady_clock::now();
                    write(job, file);
                    seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    done = true;
                } catch (...) {
                    fail_current(file);
                }
            }
            {
                std::lock_guard<std::mutex> lk(m_);
                if (done) {
                    stats_.frames += 1;
                    stats_.seconds += seconds;
                }
                --in_flight_;
            }
            space_.notify_all();
        }
    }
    void write(const Job& job, const std::filesystem::path& file) {
        if (before_write_) before_write_(job.step);
        const render::RasterScene& s = f_.scenes[job.scene];
        const render::Composite c = render::composite_blocks(job.frames, s.camera, s.sky);
        const std::vector<std::uint8_t> rgba = render::composite_rgba(c);
        std::filesystem::path tmp = file;
        tmp += ".tmp";
        if (f_.format == render::ImageFormat::qoi) render::write_qoi(tmp, c.w, c.h, rgba.data());
        else render::write_png(tmp, c.w, c.h, rgba.data(), f_.png);
        std::error_code ec;
        std::filesystem::rename(tmp, file, ec);
        if (ec) {
            std::error_code ignore;
            std::filesystem::remove(tmp, ignore);
            throw Error(ErrorKind::Io, "cannot rename the temporary file to the final name: " + ec.message());
        }
    }
    void fail_current(const std::filesystem::path& file) noexcept {
        ErrorKind kind = ErrorKind::Io;
        std::string msg;
        try {
            msg = "IO-30: image file " + path_to_utf8(file) + ": ";
            try {
                throw;
            } catch (const Error& e) {
                kind = e.kind();
                msg += e.what();
            } catch (const std::exception& e) {
                msg += e.what();
            } catch (...) {
                msg += "unknown error";
            }
        } catch (...) {
            msg = "IO-30: image file: the write failed and the message could not be formed";
        }
        try {
            std::lock_guard<std::mutex> lk(m_);
            if (failed_) return;
            failed_ = true;
            error_kind_ = kind;
            error_ = std::move(msg);
        } catch (...) {
            failed_ = true;
        }
    }

    const ProbeFrameOptions::FileOutput& f_;
    std::function<void(std::uint64_t)> before_write_;
    std::mutex m_;
    std::condition_variable work_, space_;
    std::deque<Job> queue_;
    std::size_t in_flight_ = 0;
    bool stop_ = false, failed_ = false;
    ErrorKind error_kind_ = ErrorKind::Io;
    std::string error_;
    Stats stats_;
    std::thread thread_;
};

}

#endif
