import datetime
import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import freeze
import cases
import osc_cases as osc

RULE = 0.07 * osc.U_MAX ** 2

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    dry = "--dry" in sys.argv
    device = args[0] if args else "gpu"
    lb = importlib.import_module("turbolbm")
    ref, prod = {}, {}
    for D in osc.RESOLUTIONS:
        ref[D] = osc.run_oscillating(lb, device, D, streaming="streaming.two_array")
        prod[D] = osc.run_oscillating(lb, device, D)
        for tag, r in (("reference", ref[D]), ("production", prod[D])):
            print(f"D = {D} {tag}: C_d {r['cd']:.6f} C_m {r['cm']:.6f} drift per period {r['drift']} moved {r['moved']} wall {sum(r['wall_s']):.1f} s "
                  f"(per period {['%.1f' % w for w in r['wall_s']]}) empty activations {r['empty_activation_count']} warnings {len(r['warnings'])}")
    osc.write_oscillating(prod)
    findings = []
    for D in osc.RESOLUTIONS:
        for tag, r in (("reference", ref[D]), ("production", prod[D])):
            if r["warnings"]:
                findings.append(f"D = {D} {tag}: warnings {r['warnings']}")
            if r["moved"] <= 100:
                findings.append(f"D = {D} {tag}: the body did not move ({r['moved']} cells changed after a quarter period)")
        ok, dabs, drel = freeze.compare([ref[D]["cd"], ref[D]["cm"]], [prod[D]["cd"], prod[D]["cm"]])
        print(f"D = {D}: reference against production on C_d, C_m: largest absolute difference {dabs:.3e}, relative {drel:.3e}")
        if not ok:
            findings.append(f"D = {D}: reference and production differ beyond 1e-6 relative on C_d, C_m (relative {drel:.3e}): not frozen")
    er = osc.agreement(ref[20], ref[40])
    ep = osc.agreement(prod[20], prod[40])
    print(f"agreement of the resolutions: reference C_d {er[0]:.5f} C_m {er[1]:.5f}; production C_d {ep[0]:.5f} C_m {ep[1]:.5f}")
    for name, e in (("C_d", er[0]), ("C_m", er[1])):
        if e > osc.ACCEPT:
            findings.append(f"{name}: the resolutions differ by {e:.5f} in the reference variant, above the 2 % of the spec: not frozen")
    ident = prod[40]["device"]
    if any(r["device"] != ident for r in list(ref.values()) + list(prod.values())):
        sys.exit("the runs report different devices in their manifests: refusing to write")
    prov = {"device": ident["name"], "vendor": ident["vendor"], "driver": ident["driver"], "platform": ident["platform"], "is_cpu": bool(ident["is_cpu"]),
            "platform_index": int(ident["platform_index"]), "device_index": int(ident["device_index"]),
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": freeze.head_commit(),
            "preset": "dev", "variant": "two_array (streaming.two_array)", "device_string": device,
            "identity_source": "[[device]] of the run_manifest.toml of the run itself (IO-25); the manifest leaves vendor empty",
            "nvidia_smi_informational": cases.nvidia_smi_info()}
    blocks = []
    if not findings:
        blocks.append(freeze.toml_block("oscillating.provenance", prov))
        for key, i in (("cd", 0), ("cm", 1)):
            blocks.append("\n" + freeze.toml_block(f"oscillating.{key}", {
                "kind": "discretisation", "source": "device", "factor": freeze.FACTOR, "reference_measured": er[i], "measured": er[i], "published": osc.ACCEPT,
                "threshold": freeze.ceil2(freeze.FACTOR * er[i]), "baseline": ep[i], "steps_reference": ref[40]["steps"], "steps_production": prod[40]["steps"]}))
        for D in osc.RESOLUTIONS:
            blocks.append("\n" + freeze.toml_block(f"oscillating.drift_d{D}", {
                "kind": "baseline only (reported)", "source": "device", "reference_measured": abs(ref[D]["drift_baseline"]), "baseline": abs(prod[D]["drift_baseline"]),
                "rule_0p07_umax2": RULE, "steps_production": prod[D]["steps"]}))
    if not dry or os.environ.get("TURBOLBM_L3_FROZEN"):
        if blocks:
            freeze.rewrite_frozen(["oscillating"], ["\n"] + blocks)
    for s in findings:
        print("FINDING:", s)
    print("DRY RUN: nothing written" if dry and not os.environ.get("TURBOLBM_L3_FROZEN") else ("frozen.toml rewritten: %s" % cases.FROZEN if blocks else "nothing frozen"))
    sys.exit(1 if findings else 0)

if __name__ == "__main__":
    main()
