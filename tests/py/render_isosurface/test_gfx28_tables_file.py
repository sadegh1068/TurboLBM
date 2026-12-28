import ast
import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(os.environ.get("TURBOLBM_M63_ROOT", Path(__file__).resolve().parents[3]))
GEN = ROOT / "tools" / "mc_tables.py"
INC = ROOT / "src" / "render" / "mc" / "mc_tables.inc"

def _generate(out: Path, cwd: Path) -> bytes:
    res = subprocess.run([sys.executable, str(GEN), "--out", str(out)], cwd=str(cwd), capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    return out.read_bytes()

def test_generator_regenerates_the_table_file_byte_for_byte(tmp_path):
    assert GEN.is_file(), "tools/mc_tables.py does not exist yet"
    assert INC.is_file(), "src/render/mc/mc_tables.inc does not exist yet (the generator writes it)"
    committed = INC.read_bytes()
    first = _generate(tmp_path / "a.inc", tmp_path)
    assert first == committed, "regenerated file differs from src/render/mc/mc_tables.inc"
    assert _generate(tmp_path / "b.inc", ROOT) == first, "two runs differ"
    flipped = bytearray(committed)
    flipped[len(flipped) // 2] ^= 1
    assert bytes(flipped) != first

def test_first_line_names_the_generator_and_the_sha256_of_the_rest():
    assert INC.is_file(), "src/render/mc/mc_tables.inc does not exist yet"
    data = INC.read_bytes()
    assert b"\r" not in data, "LF line ends only (byte-for-byte regeneration on every platform)"
    assert all(b < 0x80 for b in data), "ASCII only"
    nl = data.index(b"\n")
    line1, rest = data[:nl].decode("ascii"), data[nl + 1:]
    assert "mc_tables.py" in line1
    m = re.findall(r"\b[0-9a-f]{64}\b", line1)
    assert len(m) == 1, f"line 1 must carry exactly one SHA-256 (64 lower-case hex digits): {line1!r}"
    assert m[0] == hashlib.sha256(rest).hexdigest()
    bad = bytearray(rest)
    bad[len(bad) // 2] ^= 1
    assert hashlib.sha256(bytes(bad)).hexdigest() != m[0]

def test_generator_uses_the_standard_library_only():
    assert GEN.is_file(), "tools/mc_tables.py does not exist yet"
    tree = ast.parse(GEN.read_text(encoding="ascii"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            mods.add(node.module.split(".")[0])
    assert mods <= set(sys.stdlib_module_names), sorted(mods - set(sys.stdlib_module_names))
