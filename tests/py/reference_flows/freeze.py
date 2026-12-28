import datetime
import math
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import importlib

import numpy as np

for _p in os.environ.get("PYTHONPATH", "").split(os.pathsep):
    if _p and (Path(_p) / "turbolbm").is_dir() and hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(Path(_p) / "turbolbm"))
        _pp = Path(_p) / "turbolbm" / "_paths.py"
        if _pp.is_file():
            _ns = {}
            exec(compile(_pp.read_text(), str(_pp), "exec"), _ns)
            for _d in _ns.get("dll_dirs", []):
                if Path(_d).is_dir():
                    os.add_dll_directory(str(_d))

import cases
import references as ref

FACTOR = 1.5
EQUAL_DIGITS_REL = 1e-3

def ceil2(x):
    e = math.floor(math.log10(x))
    q = 10.0 ** (e - 1)
    return float("%.2g" % (math.ceil(x / q - 1e-9) * q))

def head_commit():
    try:
        g = cases.ROOT / ".git"
        gitdir = g
        if g.is_file():
            gitdir = Path(g.read_text().split("gitdir:")[1].strip())
        head = (gitdir / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            r = head.split()[1]
            common = gitdir
            if (gitdir / "commondir").exists():
                common = (gitdir / (gitdir / "commondir").read_text().strip()).resolve()
            for base in (gitdir, common):
                if (base / r).exists():
                    return (base / r).read_text().strip()
            for line in (common / "packed-refs").read_text().splitlines():
                if line.endswith(" " + r):
                    return line.split()[0]
        return head
    except Exception as e:   # noqa: BLE001
        return "unknown (%s)" % e

def toml_block(name, d):
    out = [f"[{name}]"]
    for k, v in d.items():
        if isinstance(v, str):
            out.append(f"{k} = '{v}'")
        elif isinstance(v, bool):
            out.append(f"{k} = {'true' if v else 'false'}")
        elif isinstance(v, int):
            out.append(f"{k} = {v}")
        else:
            out.append(f"{k} = {v!r}")
    return "\n".join(out) + "\n"

def rewrite_frozen(prefixes, blocks):
    text = cases.FROZEN.read_text()
    keep, skip = [], False
    for line in text.splitlines():
        m = re.match(r"\s*\[([^\]]+)\]\s*$", line)
        if m:
            skip = any(m.group(1) == p or m.group(1).startswith(p + ".") for p in prefixes)
        if not skip:
            keep.append(line)
    new = "\n".join(keep).rstrip("\n") + "\n\n" + "\n".join(blocks)
    cases.FROZEN.write_text(new)

def same3(a, b):
    return abs(a - b) <= EQUAL_DIGITS_REL * max(abs(a), abs(b))

REL_TOL, ABS_TOL = 1e-6, 1e-9

def compare(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    d = np.abs(a - b)
    m = np.maximum(np.abs(a), np.abs(b))
    big = m > 1e-3
    return bool(np.all(d <= REL_TOL * m + ABS_TOL)), float(d.max()), float((d[big] / m[big]).max()) if big.any() else 0.0

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    extended = "--extended" in sys.argv
    extend_to = cases.MAX_STEPS if extended else None
    dry = "--dry" in sys.argv
    device = args[0] if args else "gpu"
    ref_stream = None if dry else "streaming.two_array"
    if not ref.VERIFIED:
        sys.exit("references.VERIFIED is False: the reference values are not checked against the papers; refusing to freeze")
    lb = importlib.import_module("turbolbm")
    log = []
    findings = []
    cav_blocks, cyl_blocks = [], []

    cav_rows = []
    for Re, N in ((100, 128), (1000, 256)):
        rr = cases.run_cavity(lb, device, Re, N, streaming=ref_stream, extend_to=extend_to)
        rp = cases.run_cavity(lb, device, Re, N, extend_to=extend_to)
        cases.write_cavity(rp)
        print(f"cavity Re={Re} N={N}: reference {rr['error']:.6f} ({rr['steps']} steps, converged {rr['converged']}, {rr['wall_s']:.1f} s); "
              f"production {rp['error']:.6f} ({rp['steps']} steps, converged {rp['converged']}, {rp['wall_s']:.1f} s)")
        if rp["error_extended"] is not None:
            print(f"   production error at the first check below 1e-6 (step {rp['steps']}): {rp['error']:.6f}; after {rp['steps_extended']} steps: {rp['error_extended']:.6f}; "
                  f"agree to 3 digits: {same3(rp['error'], rp['error_extended'])}")
        log.append(("cavity", Re, rr, rp))
        if not (rr["converged"] and rp["converged"]):
            findings.append(f"cavity Re={Re}: steady-state criterion (1e-6 in 1000 steps) not met in {rp['steps']} steps (last change "
                            f"{rp['history'][-1][1]:.2e}); error at the end {rp['error']:.5f}: not frozen")
            cav_blocks.append(toml_block(f"cavity.re{Re}_report", {
                "kind": "not frozen: steady-state criterion unmet", "error_reference_variant_at_end": rr["error"], "error_production_variant_at_end": rp["error"],
                "steps": rp["steps"], "last_change_production": rp["history"][-1][1], "limit": 1e-6}))
            continue
        if rr["error"] > ref.CAVITY_ACCEPT:
            findings.append(f"cavity Re={Re}: error {rr['error']:.5f} above the acceptance limit {ref.CAVITY_ACCEPT}: not frozen")
            continue
        ok_c, dabs, drel = compare(list(rr["u_s"]) + list(rr["v_s"]) + [rr["error"]], list(rp["u_s"]) + list(rp["v_s"]) + [rp["error"]])
        print(f"   reference against production on the 30 sampled values and the error: largest absolute difference {dabs:.3e}, relative {drel:.3e}")
        if not ok_c:
            findings.append(f"cavity Re={Re}: reference and production differ beyond 1e-6 relative (largest absolute {dabs:.3e}, relative {drel:.3e}): not frozen")
            continue
        cav_rows.append(toml_block(f"cavity.re{Re}", {
            "kind": "discretisation", "source": "device", "factor": FACTOR, "reference_measured": rr["error"], "measured": rr["error"],
            "threshold": ceil2(FACTOR * rr["error"]), "baseline": rp["error"], "steps_reference": rr["steps"], "steps_production": rp["steps"], **({"error_extended_400000": rp["error_extended"]} if rp["error_extended"] is not None else {}),
            "N": N, "Re": Re, "published": "none (Ghia states no error level)"}))
    if cav_rows or cav_blocks:
        cav_blocks = [""] + cav_rows + cav_blocks

    cr = cases.run_cylinder(lb, device, streaming=ref_stream)
    cp = cases.run_cylinder(lb, device)
    cases.write_cylinder(cp)
    print(f"cylinder: reference cD {cr['cd']:.6f} err {cr['err_cd']:.6f}, dP* {cr['dpstar']:.6f} err {cr['err_dp']:.6f} ({cr['steps']} steps, converged {cr['converged']}); "
          f"production cD {cp['cd']:.6f} err {cp['err_cd']:.6f}, dP* {cp['dpstar']:.6f} err {cp['err_dp']:.6f} ({cp['steps']} steps, converged {cp['converged']}); "
          f"links {cp['links_api']}/{cp['links_host']}")
    log.append(("cylinder", 0, cr, cp))
    ok = True
    if not (cr["converged"] and cp["converged"]):
        findings.append("cylinder: steady-state criterion (1e-6 relative in 1000 steps) not met: not frozen")
        ok = False
    if not (cr["links_api"] == cr["links_host"] == cp["links_api"] == cp["links_host"] > 0 and cr["mask_ok"] and cp["mask_ok"]):
        findings.append("cylinder: force links differ from the host count or the body mask differs: not frozen")
        ok = False
    for key, e_r in (("cd", cr["err_cd"]), ("dp", cr["err_dp"])):
        if e_r > ref.CYLINDER_ACCEPT:
            findings.append(f"cylinder {key}: error {e_r:.5f} above the acceptance limit {ref.CYLINDER_ACCEPT}: not frozen")
            ok = False
    ok_c, dabs, drel = compare([cr["cd"], cr["dpstar"], cr["cl"]], [cp["cd"], cp["dpstar"], cp["cl"]])
    print(f"   cylinder reference against production on c_D, dP*, c_L: largest absolute difference {dabs:.3e}, relative {drel:.3e}")
    if not ok_c:
        findings.append(f"cylinder: reference and production differ beyond 1e-6 relative (largest absolute {dabs:.3e}, relative {drel:.3e}): not frozen")
        ok = False
    if ok:
        rows = []
        for key, e_r, e_p, pub in (("cd", cr["err_cd"], cp["err_cd"], ref.CD_PUBLISHED), ("dp", cr["err_dp"], cp["err_dp"], ref.DPSTAR_PUBLISHED)):
            R = max(pub, e_r)
            rows.append(toml_block(f"cylinder.{key}", {
                "kind": "discretisation", "source": "device", "factor": FACTOR, "reference_measured": e_r, "measured": e_r, "published": pub,
                "reference_spec": pub, "threshold": ceil2(FACTOR * R), "baseline": e_p, "steps_reference": cr["steps"], "steps_production": cp["steps"]}))
        cyl_blocks = [""] + rows

    ident = cp["device"]
    if any(r["device"] != ident for _, _, a, b in log for r in (a, b)):
        sys.exit("the runs report different devices in their manifests: refusing to write")
    prov = {"device": ident["name"], "vendor": ident["vendor"], "driver": ident["driver"], "platform": ident["platform"], "is_cpu": bool(ident["is_cpu"]),
            "platform_index": int(ident["platform_index"]), "device_index": int(ident["device_index"]),
            "date": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "commit": head_commit(),
            "preset": "dev", "variant": "two_array (streaming.two_array)", "device_string": device,
            "identity_source": "[[device]] of the run_manifest.toml of the run itself (IO-25); the manifest leaves vendor empty",
            "nvidia_smi_informational": cases.nvidia_smi_info()}
    print("device (from the run manifest):", prov["device"], "| driver", prov["driver"], "|", prov["platform"])
    if cav_blocks:
        cav_blocks[0] = toml_block("cavity.provenance", prov)
    if cyl_blocks:
        cyl_blocks[0] = toml_block("cylinder.provenance", prov)
    if not dry or os.environ.get("TURBOLBM_L3_FROZEN"):
        rewrite_frozen(["cavity", "cylinder"], cav_blocks + cyl_blocks)
    d = cases.output_dir("freeze_m3_10")
    with open(d / "freeze_summary.csv", "w") as f:
        f.write("case,Re,variant,steps,converged,error_or_cd_err,dpstar_err,wall_s\n")
        for case, Re, a, b in log:
            for v, r in (("two_array", a), ("production", b)):
                if case == "cavity":
                    f.write(f"cavity,{Re},{v},{r['steps']},{r['converged']},{r['error']:.9g},,{r['wall_s']:.1f}\n")
                else:
                    f.write(f"cylinder,,{v},{r['steps']},{r['converged']},{r['err_cd']:.9g},{r['err_dp']:.9g},{r['wall_s']:.1f}\n")
    for s in findings:
        print("FINDING:", s)
    print("DRY RUN: nothing written" if dry else "frozen.toml rewritten: %s" % cases.FROZEN)
    sys.exit(1 if findings else 0)

if __name__ == "__main__":
    main()
