import numpy as np
import pytest

from pyhelpers import cavity

def test_layout(lb, device):
    sim = lb.Simulation(shape=(5, 4, 3), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    sim.init("u", "1e-3*(x + 10*y + 100*z), 0, 0")
    a = sim.fields["u"].host()
    assert isinstance(a, np.ndarray)
    assert a.shape == (5, 4, 3, 3)
    assert a.dtype == np.float32
    assert a.flags.f_contiguous and not a.flags.c_contiguous
    i, j, k = np.meshgrid(np.arange(5), np.arange(4), np.arange(3), indexing="ij")
    expected = 1e-3 * (i + 10 * j + 100 * k)
    tol = 1e-6 * expected.max()
    assert np.allclose(a[..., 0], expected, rtol=0, atol=tol)
    assert np.max(np.abs(a[..., 1:])) <= tol
    assert sim.fields["u"].valid_time == sim.time == 0

def test_layout_scalar_and_celltype(lb, device):
    sim = lb.Simulation(shape=(5, 4, 3), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    rho = sim.fields["rho"].host()
    assert rho.shape == (5, 4, 3) and rho.dtype == np.float32 and rho.flags.f_contiguous
    assert np.array_equal(rho, np.ones((5, 4, 3), np.float32))
    ct = sim.fields["celltype"].host()
    assert ct.shape == (5, 4, 3) and ct.flags.f_contiguous
    assert ct.dtype in (np.dtype(np.uint8), np.dtype(np.uint16), np.dtype(np.uint32))
    assert len(np.unique(ct)) == 1

def test_layout_2d(lb, device):
    sim = lb.Simulation(shape=(6, 5, 1), lattice="D2Q9", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    sim.init("u", "1e-2*x, 1e-2*y")
    u = sim.fields["u"].host()
    assert u.shape == (6, 5, 1, 2) and u.flags.f_contiguous and u.dtype == np.float32
    i, j = np.meshgrid(np.arange(6), np.arange(5), indexing="ij")
    tol = 1e-6 * 0.05
    assert np.allclose(u[:, :, 0, 0], 1e-2 * i, rtol=0, atol=tol)
    assert np.allclose(u[:, :, 0, 1], 1e-2 * j, rtol=0, atol=tol)
    assert sim.fields["rho"].host().shape == (6, 5, 1)

def test_host_is_a_copy(lb, device):
    sim = lb.Simulation(shape=(5, 4, 3), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), storage="f32", devices=device)
    sim.init("u", "0.01*x, 0, 0")
    a = sim.fields["u"].host()
    ref = a.copy()
    a[...] = 123.0
    b = sim.fields["u"].host()
    assert b is not a and not np.shares_memory(a, b)
    assert np.array_equal(b, ref)
    sim.run(3)
    assert np.array_equal(a, np.full_like(a, 123.0))

def _inlet_edit(a):
    return a[0, 1:5, 1:3, 0]

def test_edit(lb, device):
    sim = cavity(lb, device)
    sim.run(5)
    base = sim.fields["u"].host()
    assert sim.fields["u"].valid_time == 5

    with pytest.raises(ValueError) as e:
        with sim.fields["u"].edit() as a:
            a[3, 2, 1, 0] += np.float32(0.001)
    assert "ARCH-25" in str(e.value)
    assert "(3, 2, 1)" in str(e.value)
    after = sim.fields["u"].host()
    assert np.array_equal(after, base)
    assert sim.fields["u"].valid_time == 5

    new = np.float32(0.03)
    with sim.fields["u"].edit() as a:
        assert isinstance(a, np.ndarray) and a.shape == base.shape and a.dtype == np.float32 and a.flags.writeable
        assert np.array_equal(a, base)
        _inlet_edit(a)[...] = new
    assert sim.fields["u"].valid_time is None
    got = sim.fields["u"].host()
    assert sim.fields["u"].valid_time == sim.time == 5
    assert np.array_equal(got[0, 1:5, 1:3, 0], np.full((4, 2), new, np.float32))
    other = base[0].copy()
    other[1:5, 1:3, 0] = new
    assert np.array_equal(got[0], other)
    assert np.array_equal(got[2:], base[2:])
    d1 = np.abs(got[1, 1:5, 1:3, 0].astype(np.float64) - base[1, 1:5, 1:3, 0])
    assert d1.max() > 0 and d1.max() < 0.01

def test_edit_reaches_the_device(lb, device):
    def final_u(edit):
        sim = cavity(lb, device)
        sim.run(5)
        if edit:
            with sim.fields["u"].edit() as a:
                _inlet_edit(a)[...] = np.float32(0.05)
        sim.run(10)
        return sim.fields["u"].host()
    edited, plain = final_u(True), final_u(False)
    assert not np.array_equal(edited, plain)
    assert edited[1:3, 1:5, 1:3, 0].mean() > plain[1:3, 1:5, 1:3, 0].mean()

def test_edit_exception_uploads_nothing(lb, device):
    sim = cavity(lb, device)
    sim.run(5)
    base = sim.fields["u"].host()
    with pytest.raises(KeyError):
        with sim.fields["u"].edit() as a:
            _inlet_edit(a)[...] = np.float32(0.04)
            raise KeyError("inside the block")
    assert np.array_equal(sim.fields["u"].host(), base)
    assert sim.fields["u"].valid_time == 5

def test_refusals(lb, device):
    sim = cavity(lb, device, shape=(8, 8, 8))
    sim.finalize()
    with pytest.raises(ValueError, match="ARCH-25"):
        sim.fields["f"].host()
    with pytest.raises(KeyError):
        sim.fields["no_such_field"].host()
    ct = sim.fields["celltype"].host()
    with pytest.raises(ValueError, match="IO-6"):
        with sim.fields["celltype"].edit() as c:
            c[3, 3, 3] = 1
    assert np.array_equal(sim.fields["celltype"].host(), ct)

def test_read_policy(lb, device):
    sim = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device)
    sim.run(7)
    sim.fields["rho"].host()
    assert sim.fields["rho"].valid_time == 7
    sim.fields["u"].host()
    assert sim.fields["u"].valid_time == 7

    strict = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, policy="strict")
    strict.run(7)
    with pytest.raises(ValueError):
        strict.fields["rho"].host()
    strict.fields["celltype"].host()

    with pytest.raises(ValueError):
        bad = lb.Simulation(shape=(6, 6, 6), lattice="D3Q19", collision=lb.TRT(viscosity=0.1), devices=device, policy="banana")
        bad.finalize()
