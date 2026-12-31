#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "model/assembler/assembler.hpp"
#include "model/assembler/emitter.hpp"
#include "model/lattice/lattice.hpp"
#include "model/modules/manifest.hpp"
#include "model/registry/celltype.hpp"

namespace turbolbm::model {

struct KernelPlan;
struct ProgramPlan;

class IndexEmitter {
public:
    virtual ~IndexEmitter() = default;
    virtual void emit_cell(Emitter&) const = 0;
    virtual void emit_every_cell(Emitter& e) const { emit_cell(e); }
    virtual std::string neighbour(int dx, int dy, int dz) const = 0;
    virtual std::string value_neighbour(int dx, int dy, int dz) const { return neighbour(dx, dy, dz); }
    virtual std::string literal(std::uint64_t) const = 0;
    virtual LaunchShape shape() const { return LaunchShape::linear; }
};

struct SetContext {
    const SetDecl& set;
    const Lattice& lat;
    Elem storage;
    WallMode wall;
    const IndexEmitter& index;
    const CelltypeLayout& ct;
    const BlockGeometry& block;
    std::string scalar_field = {};
};

class StreamingGenerator {
public:
    virtual ~StreamingGenerator() = default;
    virtual std::string_view name() const = 0;
    virtual std::vector<KernelArg> buffer_args(const SetContext&) const = 0;
    virtual void emit_functions(Emitter&, const SetContext&) const = 0;
    virtual void emit_load(Emitter&, const SetContext&) const = 0;
    virtual void emit_store(Emitter&, const SetContext&) const = 0;
    virtual std::vector<PassDecl> passes(const SetContext&) const = 0;
};

class FragmentGenerator {
public:
    virtual ~FragmentGenerator() = default;
    virtual std::string_view name() const = 0;
    virtual std::string body(const FragmentDecl&, const KernelPlan&, const ProgramPlan&) const = 0;
    virtual void narrow(FragmentDecl&, const ModelConfig&) const {}
};

class PassGenerator {
public:
    virtual ~PassGenerator() = default;
    virtual std::string_view name() const = 0;
    virtual bool driver_launched() const { return false; }
    virtual std::string set_for(const PassDecl&, const std::string& fallback) const { return fallback; }
    virtual KernelInfo emit(Emitter&, const ProgramPlan&, const std::string& set) const = 0;
    virtual void emit_more(Emitter&, const ProgramPlan& plan,  const std::string& set, std::vector<KernelInfo>& infos) const { (void)plan; (void)set; (void)infos; }
    virtual KernelInfo emit_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass) const { (void)pass; return emit(e, plan, set); }
    virtual void emit_more_pass(Emitter& e, const ProgramPlan& plan, const std::string& set, const PassDecl& pass, std::vector<KernelInfo>& infos) const { (void)pass; emit_more(e, plan, set, infos); }
    virtual bool narrow_use(UseDecl& use, const PassDecl& pass, const ModelConfig& cfg) const { (void)use; (void)pass; (void)cfg; return false; }
};

struct FlavourRule {
    std::string suffix;
    Stage last = Stage::store;
    bool populations_const = false;
};

class KernelFrontEnd {
public:
    virtual ~KernelFrontEnd() = default;
    virtual FlavourRule flavour(Flavour, const ProgramPlan&) const = 0;
    virtual const IndexEmitter& index() const = 0;
    virtual void check(const ProgramPlan&) const = 0;
    virtual KernelInfo signature(const KernelPlan&, const ProgramPlan&) const = 0;
    virtual void emit_accessors(Emitter&, const ProgramPlan&) const = 0;
    virtual void emit_param_struct(Emitter&, const KernelPlan&, const KernelInfo&) const = 0;
    virtual void emit_kernel_head(Emitter&, const KernelPlan&, const KernelInfo&) const = 0;
};

}
