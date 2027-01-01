#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backend/backend.hpp"
#include "model/model.hpp"

namespace turbolbm::model {

struct ParticleStepOptions {
    int kernel = 0;
    bool adams_bashforth = false;
};

inline constexpr std::uint32_t kParticleHealthWords = 8;
inline constexpr std::uint32_t kParticleAccWords = 32;

std::string particle_step_harness_source(const ParticleStepOptions&);
std::vector<backend::KernelSignature> particle_step_harness_signatures();

std::string particle_weights_source(int kernel);
const char* particle_class_defs();

std::string particle_finish_source();
std::string particle_lost_production_source();

std::string particle_step_production_source(const ParticleStepOptions&, const BlockGeometry&, int u_components = 3);

std::uint32_t particle_capacity_bound(int kernel);
void particle_check_capacity(int kernel, std::uint64_t capacity);

ParticleStepOptions particle_step_options(const ModelConfig&);

}
