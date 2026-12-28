import shutil

import numpy as np
import pytest

from m59_helpers import same_state, state, world

def full(sim):
    s = state(sim)
    s["u"], s["rho"] = sim.fields["u"].host(), sim.fields["rho"].host()
    m = sim.mass_total()
    return s, m, sim.time

def check_equal(a, b, what):
    (sa, ma, ta), (sb, mb, tb) = a, b
    assert ta == tb, what
    for k in sa:
        assert np.array_equal(sa[k], sb[k]), f"{what}: {k}"
    for k in ("mass", "fluid_mass", "n_f", "n_i", "n_g"):
        assert ma[k] == mb[k], f"{what}: {k}"

@pytest.mark.parametrize("from_blocks,to_blocks", [((1, 1, 1), None), ((2, 1, 1), None), ((1, 1, 1), (2, 1, 1)), ((2, 1, 1), (1, 1, 1)), ((2, 1, 1), (1, 2, 1))])
def test_h5_restart_continues_bit_identically(lb, device, tmp_path, from_blocks, to_blocks):
    u = world(lb, device)
    u.run(24)
    ref = full(u)
    a = world(lb, device, blocks=from_blocks)
    a.checkpoint(str(tmp_path / "ck"), 1_000_000)
    a.run(12)
    a.write_checkpoint()
    assert np.max(np.abs(state(a)["excess_mass"])) > 0.0, "excess mass is parked at the checkpoint"
    r = lb.Simulation.restart(str(tmp_path / "ck"), blocks=to_blocks) if to_blocks else lb.Simulation.restart(str(tmp_path / "ck"))
    assert r.time == 12
    r.run(12)
    check_equal(full(r), ref, f"{from_blocks} -> {to_blocks}")

def test_h5_restart_takes_the_stored_state_unchanged(lb, device, tmp_path):
    a = world(lb, device)
    a.checkpoint(str(tmp_path / "ck"), 1_000_000)
    a.run(12)
    a.write_checkpoint()
    before = full(a)
    r = lb.Simulation.restart(str(tmp_path / "ck"))
    check_equal(full(r), before, "state right after restart")
    assert np.max(np.abs(state(r)["excess_mass"])) > 0.0
    d = r.describe()
    assert "free_surface" in d and "force.uniform" in d
