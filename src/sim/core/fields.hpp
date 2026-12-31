#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "model/model.hpp"
#include "model/modules/registry.hpp"
#include "sim/core/driver.hpp"

namespace turbolbm::sim {

struct HostArray {
    std::string field;
    model::Elem elem = model::Elem::f32;
    std::array<std::uint32_t, 3> shape{};
    std::uint32_t components = 1;
    std::vector<std::byte> bytes;
    std::optional<std::uint64_t> valid_time;
    std::uint64_t step = 0;
};
std::uint64_t owned_to_padded(const model::BlockGeometry&, std::uint32_t i, std::uint32_t j, std::uint32_t k);
struct FrameworkWrite { std::string pass, generator, list; };
std::vector<FrameworkWrite> framework_writes(const model::ActiveSet&, std::string_view field);
std::string framework_edit_message(const FrameworkWrite&, std::string_view field, const std::string& cell);
std::vector<std::uint64_t> rule_list_cells(const model::ActiveSet&, const model::CelltypeLayout&, std::string_view list, const std::vector<std::byte>& ct);
enum class EditKind : std::uint8_t { refused, whole, input_cells };
class FieldAccess {
public:
    FieldAccess(Driver&, const BuiltModel&);
    std::vector<std::string> names() const;
    HostArray host(std::string_view field);
    HostArray stored(std::string_view field);
    EditKind edit_kind(std::string_view field, bool finalised) const;
    void upload(std::string_view field, const HostArray& base, const HostArray& edited, bool finalised);

private:
    const model::FieldSpec& spec(std::string_view field) const;
    void check_order() const;
    Driver* drv_;
    const BuiltModel* built_;
};

}
