#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "sim/core/driver.hpp"
#include "sim/core/run/version.hpp"

namespace turbolbm::sim::run {

struct DeviceRecord {
    std::uint32_t platform_index = 0, device_index = 0;
    std::string name, vendor, driver, platform;
    bool is_cpu = false;
    std::vector<std::uint32_t> blocks;
};

struct FrameTimeRecord {
    std::string mode, lattice;
    std::uint32_t width = 0, height = 0;
    std::array<std::uint32_t, 3> blocks{1, 1, 1};
    std::uint64_t frames = 0;
    double ms_per_frame = 0.0;
    double ms_loop_per_frame = 0.0;
    double ms_worker_per_frame = 0.0;
    std::optional<std::uint32_t> depth;
};

struct Manifest {
    std::string code_version = kCodeVersion, started_utc, ended_utc;
    std::string status = "running";
    std::uint64_t last_step = 0;
    std::string message;
    std::string modules_dir;
    std::string model_table, grid_table, blocks_table, amr_table;   // amr_table: the settings of the adaptive refinement, empty without it
    std::vector<DeviceRecord> devices;
    bool deterministic = true, correctly_rounded_divide_sqrt = true;
    std::string build_options, storage_selftest;
    bool health_enabled = true;
    std::uint32_t health_interval = 1000;
    double velocity_limit = 0.5773502691896258;
    std::optional<HealthReport> health_stop;
    std::optional<std::array<double, 3>> units_m_kg_s;
    std::optional<std::uint64_t> body_moves;
    std::optional<double> body_move_seconds;
    std::optional<std::uint64_t> empty_activation_count;
    std::optional<std::string> images_writer;
    std::optional<std::string> images_secondary_rays;
    std::optional<std::string> images_png;
    std::optional<std::string> restore_repartition;
    std::vector<FrameTimeRecord> frame_times;
    std::optional<std::filesystem::path> case_script;
    std::optional<std::pair<std::string, std::string>> case_script_record;
};

void write_manifest(const std::filesystem::path& dir, const Manifest&);
std::string sha256_hex(std::span<const std::byte>);

}
