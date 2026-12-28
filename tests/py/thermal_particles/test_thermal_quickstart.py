import numpy as np

from m4_helpers import thermal_sim

def test_conduction_profile_through_the_front_end(lb, device):
    sim = lb.Simulation(shape=(4, 34, 1), lattice="D2Q9", collision=lb.SRT(viscosity=0.1), storage="f32", devices=device, health=False, modules=[lb.Thermal(tau=1.0)])
    sim.boundary("y-", lb.Wall(temperature=1.5))
    sim.boundary("y+", lb.Wall(temperature=0.5))
    sim.init("T", "1.0")
    sim.run(3000)
    T = sim.fields["T"].host()[..., 0].astype(np.float64)
    y = np.arange(1, 33)
    exact = 1.5 - (y - 0.5) / 32.0
    prof = T[:, 1:33].mean(axis=0)
    err = np.linalg.norm(prof - exact) / np.linalg.norm(exact)
    assert err <= 5.0e-3, f"relative L2 error of the conduction profile: {err}"
    assert T[0, 0] == np.float32(1.5) and T[0, 33] == np.float32(0.5)
    assert np.ptp(T[:, 1:33], axis=0).max() < 1e-6

def test_hot_wall_heats_the_fluid_and_beta_drives_a_flow(lb, device):
    base = thermal_sim(lb, device, T_hot=1.5)
    base.run(60)
    T = base.fields["T"].host()[..., 0]
    assert 1.0 < T[3, 1] < 1.5 and T[3, 0] == np.float32(1.5)
    assert abs(base.fields["u"].host()).max() < 1e-6
    bu = thermal_sim(lb, device, T_hot=1.5, beta=0.2, gravity=(0.0, -0.01, 0.0))
    bu.run(60)
    assert abs(bu.fields["u"].host()).max() > 1e-6

def test_group_equals_single_block(lb, device):
    a = thermal_sim(lb, device, beta=0.2, gravity=(0.0, -0.01, 0.0))
    b = thermal_sim(lb, device, beta=0.2, gravity=(0.0, -0.01, 0.0), blocks=(2, 1, 1))
    for s in (a, b):
        s.init("T", "1+0.2*sin(2*pi*x/Nx)")
        s.run(40)
    assert np.array_equal(a.fields["T"].host(), b.fields["T"].host())
    assert np.array_equal(a.fields["u"].host(), b.fields["u"].host())
