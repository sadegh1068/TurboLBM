import numpy as np
import pytest

COLLISIONS = {"hrr": lambda lb, nu: lb.Regularised(nu), "rr": lambda lb, nu: lb.Regularised(nu, sigma=1.0), "srt": lambda lb, nu: lb.SRT(nu)}

@pytest.mark.parametrize("wall", ["resting", "moving"])
@pytest.mark.parametrize("collision", sorted(COLLISIONS))
def test_stress_across_the_edge_of_a_patch(lb, device, collision, wall):
    """Couette flow, one refined patch at the resting or at the moving wall: the exact solution is a straight line on both grids."""
    U, H = 0.05, 8
    ny = 2 * H + 4
    sim = lb.Simulation(shape=(8, ny, 8), lattice="D3Q19", collision=COLLISIONS[collision](lb, 0.03), storage="f32", devices=device)
    sim.geometry.add(lb.Box((-9, -9, -9), (99, 1.5, 99)))
    sim.geometry.add(lb.Box((-9, 1.5 + 2 * H, -9), (99, ny + 9, 99)), kind="moving_wall", velocity=(U, 0, 0))
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.init("u", f"{U}*max(0, min(1, (y - 1.5)/{2 * H})), 0, 0")
    sim.add_refinement((0, 0, 0) if wall == "resting" else (0, ny - 8, 0), (8, 8, 8) if wall == "resting" else (8, ny, 8))
    sim.run(6000)
    coarse = np.asarray(sim.field("u", 0), dtype=np.float64)[..., 0].mean((0, 2))
    fine = np.asarray(sim.field("u", 1), dtype=np.float64)[..., 0].mean((0, 2))
    s = U / (2 * H)
    outside, inside = (slice(9, 2 * H + 1), slice(4, None)) if wall == "resting" else (slice(3, ny - 9), slice(None, -5))
    np.testing.assert_allclose(np.diff(coarse[outside]) / s, 1.0, atol=2e-3)
    np.testing.assert_allclose(np.diff(fine[inside]) / (s / 2), 1.0, atol=2e-3)

@pytest.mark.parametrize("lattice", ["D3Q19", "D2Q9"])
@pytest.mark.parametrize("shift", [-0.35, 0.0, 0.35])
def test_hrr_next_to_a_shifted_wall(lb, device, shift, lattice):
    """Laminar channel, walls not half a cell from the cells; before the fix the error was 4 % at a shift of 0.35, and small viscosities blew up."""
    H, U, nu = 10.0, 0.05, 0.02
    lo = 1.5 + shift
    n = (8, 24, 8) if lattice == "D3Q19" else (8, 24)
    sim = lb.Simulation(shape=n, lattice=lattice, collision=lb.Regularised(nu), storage="f32", devices=device)
    for a, b in ((-9, lo), (lo + 2 * H, n[1] + 9)):
        sim.geometry.add(lb.Box((-9, a, -9), (17, b, 17)), interpolated=True)
    sim.add(lb.BodyForce((2 * nu * U / H**2, 0, 0)))
    sim.init("u", f"{U}*max(0, 1 - (y - {lo + H})*(y - {lo + H})/{H * H}), 0" + (", 0" if len(n) == 3 else ""))
    sim.run(15000)
    y = np.arange(n[1])
    f = (y > lo) & (y < lo + 2 * H)
    u = np.asarray(sim.field("u"), dtype=np.float64)
    u = u.reshape(8, n[1], -1, u.shape[-1])[4, :, 0, 0]
    assert abs(u - U * (1 - ((y - lo - H) / H)**2))[f].max() < 0.02 * U

@pytest.mark.parametrize("collision", ["hrr", "srt"])
def test_shifted_walls_inside_patches(lb, device, collision):
    """Laminar channel with interpolated walls off the half-way position, both of them inside refined patches: the exact parabola on all three grids."""
    H, U, nu, lo = 10.0, 0.05, 0.02, 1.62
    n = (8, 24, 8)
    sim = lb.Simulation(shape=n, lattice="D3Q19", collision=COLLISIONS[collision](lb, nu), storage="f32", devices=device)
    for a, b in ((-9, lo), (lo + 2 * H, n[1] + 9)):
        sim.geometry.add(lb.Box((-9, a, -9), (n[0] + 9, b, n[2] + 9)), interpolated=True)
    sim.boundary("y-", lb.Wall())
    sim.boundary("y+", lb.Wall())
    sim.add(lb.BodyForce((2 * nu * U / H**2, 0, 0)))
    sim.init("u", f"{U}*max(0, 1 - (y - {lo + H})*(y - {lo + H})/{H * H}), 0, 0")
    sim.add_refinement((0, 0, 0), (8, 8, 8))
    sim.add_refinement((0, 16, 0), (8, 24, 8))
    sim.run(15000)
    for i, q in enumerate(sim.patches):
        u = np.asarray(sim.field("u", i), dtype=np.float64)[..., 0].mean((0, 2))
        y = q["origin"][1] + q["dx"] * np.arange(len(u)) if i else np.arange(len(u), dtype=float)
        f = (y > lo) & (y < lo + 2 * H)
        assert abs(u - U * (1 - ((y - lo - H) / H)**2))[f].max() < 0.02 * U

@pytest.mark.parametrize("wale", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_vortices_drift_through_patches(lb, device, nested, wale):
    """Taylor-Green vortices carried once through the box, across the edges and corners of the patches, against the exact solution. Before the fix the error was 2.3 to 3.7 % with patches and 0.5 % without."""
    N, nu, U, V = 64, 0.005, 0.03, (0.03, 0.012)
    k = 2 * np.pi / N
    sim = lb.Simulation(shape=(N, N), lattice="D2Q9", collision=lb.Regularised(nu), storage="f32", devices=device)
    if wale:
        sim.add(lb.Subgrid("wale", 0.325))
    sim.init("u", f"{V[0]} + {U}*sin({k}*x)*cos({k}*y), {V[1]} - {U}*cos({k}*x)*sin({k}*y)")
    sim.init("rho", f"1 + {0.75 * U * U}*(cos({2 * k}*x) + cos({2 * k}*y))")
    sim.add_refinement((18, 14), (46, 42))
    if nested:
        sim.add_refinement((12, 12), (44, 44), parent=1)
    sim.run(int(N / V[0]))
    t, d = sim.time, U * np.exp(-2 * nu * k * k * sim.time)
    for i, q in enumerate(sim.patches):
        u = np.asarray(sim.field("u", i), dtype=np.float64)
        u = u.reshape(u.shape[0], u.shape[1], -1)[..., :2]
        o, h = (q["origin"], q["dx"]) if i else ((0, 0), 1.0)
        x, y = np.meshgrid(k * (o[0] + h * np.arange(u.shape[0]) - V[0] * t), k * (o[1] + h * np.arange(u.shape[1]) - V[1] * t), indexing="ij")
        e = np.stack([u[..., 0] - V[0] - d * np.sin(x) * np.cos(y), u[..., 1] - V[1] + d * np.cos(x) * np.sin(y)])
        assert np.sqrt((e**2).sum(0).mean()) < 0.008 * d

@pytest.mark.parametrize("place", ["inside", "at the wrap"])
def test_hrr_damping_leaves_no_force_at_a_patch_edge(lb, device, place):
    """Decaying shear wave, one edge of the patch where the stress is largest, the other where it is zero. The total momentum stays zero; the damping of HRR, which grows with the cell size, gave a false force of 17 % of the viscous stress."""
    L, nu, U = 32, 5e-4, 0.02
    k = 2 * np.pi / L
    y0 = 8 if place == "inside" else 0
    sim = lb.Simulation(shape=(8, L, 8), lattice="D3Q19", collision=lb.Regularised(nu), storage="f32", devices=device)
    sim.init("u", f"{U}*sin({k}*(y - {y0 - 0.5})), 0, 0")
    sim.add_refinement((0, y0, 0), (8, y0 + 8, 8))

    def momentum():
        a = np.asarray(sim.field("u", 0), dtype=np.float64)[..., 0].copy()
        a[:, y0:y0 + 8] = 0
        return a.sum() + 0.125 * np.asarray(sim.field("u", 1), dtype=np.float64)[..., 0].sum()

    sim.run(400)
    p = momentum()
    sim.run(2000)
    assert abs(momentum() - p) / 2000 < 0.04 * 64 * nu * k * U
