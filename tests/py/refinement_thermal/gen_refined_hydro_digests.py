import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import turbolbm as lb  # noqa: E402
from refined_hydro_cases import run_all  # noqa: E402

out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[2] / "data" / "scalar_ref" / "refined_hydro_digests.json"
res = {"_build": str(Path(lb.__file__).resolve().parent)}
for dev in ("cpu", "gpu"):
    try:
        r = run_all(lb, dev)
    except lb.ConfigurationError as e:
        print(f"device {dev}: skipped ({e})")
        continue
    for case, d in r.items():
        res[f"{dev}_{case}"] = d
        print(dev, case, d)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(res, indent=1))
print("wrote", out)
