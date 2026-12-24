#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "backend/backend.hpp"
#include "base/util.hpp"
#include "model/modules/registry.hpp"

namespace turbolbm::sim::api {

const model::ModuleRegistry& module_registry(const std::filesystem::path& given = {}, std::filesystem::path* resolved = nullptr);

std::shared_ptr<backend::Device> open_device(const std::string& spec);

std::vector<std::shared_ptr<backend::Device>> open_devices(const std::string& spec);

std::string utc_now_iso();

std::optional<std::string> file_sha256(const std::filesystem::path&);

using turbolbm::path_from_utf8;
inline std::string path_to_utf8(const std::filesystem::path& p) { return utf8(p); }

std::string double_bits(double);
double double_from_bits(std::string_view);

}
