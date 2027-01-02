#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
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

/* fallback: a text for the user if no device was named and no graphics card could be used, else left as it is. */
std::shared_ptr<backend::Device> open_device(const std::string& spec, std::string* fallback = nullptr);

std::vector<std::shared_ptr<backend::Device>> open_devices(const std::string& spec, std::string* fallback = nullptr);

/* The first graphics card of `all` that `open` accepts, else the first processor. */
std::shared_ptr<backend::Device> open_automatic(const std::vector<backend::DeviceInfo>& all, const std::function<std::shared_ptr<backend::Device>(const backend::DeviceInfo&)>& open, std::string* fallback);

std::string utc_now_iso();

std::optional<std::string> file_sha256(const std::filesystem::path&);

using turbolbm::path_from_utf8;
inline std::string path_to_utf8(const std::filesystem::path& p) { return utf8(p); }

std::string double_bits(double);
double double_from_bits(std::string_view);

}
