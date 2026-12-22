"""Interface measurements shared by the phase-field cases (phi = 1 heavy fluid, 0 light fluid, interface at 1/2)."""
import contourpy
import numpy as np

def tension_factor(xi):
    """Surface tension of the interface profile sampled with central differences, relative to the input value: (3 xi / 2) sum (d phi)^2."""
    n = np.arange(-40, 41)
    p = 0.5 * (1 + np.tanh(2 * n / xi))
    return float(1.5 * xi * (((p[2:] - p[:-2]) / 2) ** 2).sum())

def balanced_start(sim, g, height, parts=64):
    """Raise gravity smoothly from 0 to g over about four periods of the standing sound wave of the closed column, so that no sound wave remains.

    The model starts with zero pressure; full gravity at once would set the column oscillating between the walls (period about 2 height / c_s). The gravity increments follow a sine-squared window. Returns the effective starting time in steps, the mean of the switch times.
    """
    d = int(round(8 * height * np.sqrt(3.0) / parts))
    w = np.sin(np.pi * (np.arange(parts) + 0.5) / parts) ** 2
    for level in np.cumsum(w) / w.sum():
        sim.set_parameter("gravity", (0.0, -g * float(level), 0.0))
        sim.run(d)
    return 0.5 * d * (parts - 1)

def contour_length(phi, level=0.5):
    lines = contourpy.contour_generator(z=phi.T).lines(level)
    return float(sum(np.hypot(*np.diff(c, axis=0).T).sum() for c in lines))

def crossing(phi, last=False):
    """Position (cell index) where a 1D profile crosses 1/2, first or last crossing."""
    k = np.where((phi[:-1] - 0.5) * (phi[1:] - 0.5) <= 0)[0]
    i = k[-1] if last else k[0]
    d = phi[i + 1] - phi[i]
    return float(i + (0.5 - phi[i]) / d) if d else float(i)
