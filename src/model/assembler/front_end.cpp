#include "model/assembler/front_end.hpp"

#include <algorithm>

#include "model/assembler/flavour.hpp"
#include "model/assembler/launch.hpp"
#include "model/assembler/params.hpp"
#include "model/assembler/plan.hpp"
#include "model/assembler/signature.hpp"

namespace turbolbm::model {

namespace {

const char* member_text(ParamType t) {
    switch (t) {
        case ParamType::f32: return "float";
        case ParamType::i32: return "int";
        case ParamType::vec3: return "float";
        case ParamType::f32_array: return "const GLOBAL float*";
    }
    return "";
}

std::string scalar_type(ArgType t) {
    switch (t) {
        case ArgType::f32: return "const float";
        case ArgType::i32: return "const int";
        case ArgType::u32: return "const uint";
        case ArgType::u64: return "const ulong";
        default: break;
    }
    return "";
}

std::string arg_text(const KernelArg& a) {
    if (a.type != ArgType::buffer && a.type != ArgType::buffer_const) return scalar_type(a.type) + " " + a.name;
    const std::string cv = a.type == ArgType::buffer_const ? "const " : "";
    switch (a.src.kind) {
        case ArgSource::Kind::population: return cv + "GLOBAL pop_" + a.src.name + "_t* restrict " + a.name;
        case ArgSource::Kind::field: return cv + "GLOBAL fld_" + a.src.name + "_t* restrict " + a.name;
        case ArgSource::Kind::sparse_key:
        case ArgSource::Kind::sparse_list: return "const GLOBAL index_t* restrict " + a.name;
        case ArgSource::Kind::sparse_value: return "const GLOBAL uint* restrict " + a.name;
        default: return "const GLOBAL float* restrict " + a.name;
    }
}

class FrontEnd final : public KernelFrontEnd {
public:
    explicit FrontEnd(const ModelConfig& c) : index_(make_index_emitter(c.block, c.shape)) {}

    FlavourRule flavour(Flavour f, const ProgramPlan& plan) const override { return flavour_rule(f, plan); }
    const IndexEmitter& index() const override { return *index_; }

    void check(const ProgramPlan& plan) const override {
        params_ = resolve_params(plan);
        check_fields(plan);
    }

    KernelInfo signature(const KernelPlan& kp, const ProgramPlan& plan) const override {
        for (const std::string& n : kp.params)
            if (params_.find(n) == params_.end()) {
                params_ = resolve_params(plan);
                break;
            }
        return make_signature(kp, plan, *index_, params_);
    }

    void emit_accessors(Emitter& e, const ProgramPlan& plan) const override { emit_accessor_section(e, plan); }

    void emit_param_struct(Emitter& e, const KernelPlan& kp, const KernelInfo&) const override {
        if (kp.params.empty()) return;
        std::string s = "struct params_" + kp.name + " {";
        for (const std::string& n : kp.params) {
            const ParamState& st = params_.at(n);
            const bool local_array = st.folded && st.decl.type == ParamType::f32_array;
            s += std::string(" ") + (local_array ? "const float*" : member_text(st.decl.type)) + " " + n + (st.decl.type == ParamType::vec3 ? "[3]" : "") + ";";
        }
        e.line(s + " };");
    }

    void emit_kernel_head(Emitter& e, const KernelPlan& kp, const KernelInfo& info) const override {
        e.line("KERNEL void " + kp.name + "(");
        e.indent(1);
        for (std::size_t i = 0; i < info.args.size(); ++i) e.line(arg_text(info.args[i]) + (i + 1 < info.args.size() ? "," : ")"));
        e.indent(-1);
        e.line("{");
        e.indent(1);
        if (!kp.params.empty()) {
            for (const std::string& n : kp.params) {
                const ParamState& st = params_.at(n);
                if (!st.folded || st.decl.type != ParamType::f32_array) continue;
                const std::size_t size = st.value.size();
                std::size_t row = 1;
                while ((row + 1) * (row + 1) <= size) ++row;
                if (row * row != size) row = 8;
                e.line("const float p_" + n + "[" + std::to_string(size) + "] = {");
                e.indent(1);
                for (std::size_t i = 0; i < size; i += row) {
                    std::string l;
                    for (std::size_t j = i; j < std::min(size, i + row); ++j) l += float_literal(static_cast<float>(st.value[j])) + (j + 1 < size ? "," : "") + (j + 1 < std::min(size, i + row) ? " " : "");
                    e.line(l);
                }
                e.indent(-1);
                e.line("};");
            }
            std::string init;
            for (const std::string& n : kp.params) {
                const ParamState& st = params_.at(n);
                std::string v;
                if (st.decl.type == ParamType::f32_array) {
                    v = "p_" + n;
                } else if (st.decl.type == ParamType::vec3) {
                    for (std::size_t c = 0; c < 3; ++c)
                        v += (c ? ", " : "{ ") + (st.folded ? folded_literal(st, c) : "p_" + n + "_" + std::to_string(c));
                    v += " }";
                } else {
                    v = st.folded ? folded_literal(st, 0) : "p_" + n;
                }
                init += (init.empty() ? "" : ", ") + v;
            }
            e.line("const struct params_" + kp.name + " P = { " + init + " };");
        }
        index_->emit_cell(e);
        e.indent(-1);
    }

private:
    std::unique_ptr<IndexEmitter> index_;
    mutable ParamCache params_;
};

}

std::unique_ptr<KernelFrontEnd> make_front_end(const ModelConfig& cfg) { return std::make_unique<FrontEnd>(cfg); }

std::string kernel_arg_text(const KernelArg& a) { return arg_text(a); }

}
