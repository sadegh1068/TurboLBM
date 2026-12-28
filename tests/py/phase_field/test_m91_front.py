import numpy as np
import pytest

DROP = "0.5*(1 - tanh((sqrt((x - 64)*(x - 64) + (y - 64)*(y - 64)) - 24)/2))"

def pf(lb, **kw):
    args = dict(rho_light=0.1, rho_heavy=1.0, nu_light=0.1, nu_heavy=0.1, sigma=1e-3, xi=4.0, mobility=0.02)
    args.update(kw)
    return lb.PhaseField(**args)

def drop(lb, device, blocks=(1, 1, 1), ckpt=None, **kw):
    sim = lb.Simulation(shape=(128, 128, 1), lattice="D2Q9", devices=device, blocks=blocks, modules=[pf(lb, **kw)])
    sim.init("phi", DROP)
    if ckpt is not None:
        sim.checkpoint(str(ckpt), 1000000)
    return sim

def state(sim):
    return {n: sim.fields[n].host() for n in ("phi", "p", "u")}

def same_bits(a, b):
    for n in a:
        assert a[n].dtype == b[n].dtype and a[n].shape == b[n].shape, n
        assert np.array_equal(a[n].view(np.uint32), b[n].view(np.uint32)), f"field {n} differs"

def test_accepted_runs_and_has_phi_and_p(lb, device):
    sim = drop(lb, device)
    sim.run(2)
    phi, p = sim.fields["phi"].host(), sim.fields["p"].host()
    assert phi.shape == p.shape and np.isfinite(phi).all() and np.isfinite(p).all()
    assert phi.max() > 0.99 and phi.min() < 0.01
    d = sim.describe()
    assert "phasefield.d2q9" in d and "pf_phi" in d

def test_t4_one_block_equals_two_blocks(lb, device):
    a = drop(lb, device)
    a.run(500)
    b = drop(lb, device, blocks=(1, 2, 1))
    b.run(500)
    same_bits(state(a), state(b))

def test_t4_restart_at_an_odd_step_and_split_runs(lb, device, tmp_path):
    ref = drop(lb, device)
    ref.run(500)
    want = state(ref)
    halves = drop(lb, device)
    halves.run(250)
    halves.run(250)
    same_bits(want, state(halves))
    ck = tmp_path / "ck"
    b = drop(lb, device, ckpt=ck)
    b.run(251)
    b.write_checkpoint()
    del b
    from pyhelpers import ckpt_steps
    assert ckpt_steps(ck) == [251]
    c = lb.Simulation.restart(str(ck))
    assert c.time == 251
    c.run(249)
    same_bits(want, state(c))

def test_health_passes_a_healthy_drop_and_stops_at_rho_not_above_zero(lb, device):
    ok = drop(lb, device)
    ok.run(1001)
    bad = lb.Simulation(shape=(32, 32, 1), lattice="D2Q9", devices=device, modules=[pf(lb)])
    bad.init("phi", "-1")
    with pytest.raises(Exception, match="PF-14"):
        bad.run(1001)
