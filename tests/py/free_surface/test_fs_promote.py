import pytest

from m59_helpers import refused, same_state, state, world

PROMOTE = [
    ("film h = 1", "(z==3)", 64.0, 64.0, 128.0, 128.0, 0),
    ("film h = 2", "(z>=3)*(z<=4)", 128.0, 64.0, 192.0, 192.0, 0),
    ("film h = 3", "(z>=3)*(z<=5)", 192.0, 64.0, 256.0, 256.0, 0),
    ("interface cell phi = 0.5", "0.5*(x==3)*(y==3)*(z==3)", 0.5, 0.0, 0.5, 0.0, 1),
    ("fluid cell", "(x==3)*(y==3)*(z==3)", 1.0, 9.0, 10.0, 10.0, 0),
]

@pytest.mark.parametrize("name,expr,volume,added,sum0,sum2,count", PROMOTE, ids=[t[0] for t in PROMOTE])
def test_section_11_8_promote(lb, device, name, expr, volume, added, sum0, sum2, count):
    sim = world(lb, device, shape=(8, 8, 8), all_periodic=True, gravity=False, sigma=0.0, fill=False, modules=[lb.FreeSurface(sigma=0.0, init_repair="promote")])
    sim.init("fill_level", expr)
    m0 = sim.mass_total()
    w = "\n".join(sim.warnings())
    assert (f"{count} interface cell" in w) if count else ("no fluid neighbour" not in w), w
    assert (f"init_repair = promote: {int(2 * added)} gas cell(s)" in w and "added mass" in w) if added else ("init_repair = promote" not in w), w
    assert abs(m0["fluid_mass"] - sum0) <= 1e-4
    assert abs((m0["fluid_mass"] - volume) - added) <= 1e-4
    sim.run(2)
    m2 = sim.mass_total()
    assert abs(m2["fluid_mass"] - sum2) <= 1e-4
    assert abs(m2["mass"] - m0["mass"]) <= 1e-4

def test_default_is_demote(lb, device):
    assert lb.FreeSurface().init_repair == "demote"
    assert "init_repair='promote'" in repr(lb.FreeSurface(init_repair="promote"))
    sims = []
    for fs in (lb.FreeSurface(sigma=0.0), lb.FreeSurface(sigma=0.0, init_repair="demote")):
        sim = world(lb, device, shape=(8, 8, 8), all_periodic=True, gravity=False, sigma=0.0, fill=False, modules=[fs])
        sim.init("fill_level", "(z>=3)*(z<=4)")
        sims.append(state(sim))
    assert same_state(sims[0], sims[1])

def test_unknown_value_refused(lb, device):
    sim = world(lb, device, shape=(8, 8, 8), all_periodic=True, gravity=False, sigma=0.0, fill=False, modules=[lb.FreeSurface(init_repair="promotx")])
    sim.init("fill_level", "(z==3)")
    m = refused(lambda: sim.mass_total())
    assert m is not None and "init_repair" in m and "FS-4" in m, m
