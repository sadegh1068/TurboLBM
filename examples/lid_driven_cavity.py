"""Lid-driven cavity at Re = 100. Print the centre velocity and save both profiles.

Compare with U. Ghia, K. N. Ghia and C. T. Shin, J. Comput. Phys. 48 (1982),
Tables I and II. The PNG and CSV are written in the working directory.
"""
import matplotlib.pyplot as plt
import numpy as np
import turbolbm as lb

n = 128                       # fluid cells per side (even)
u_lid = 0.1                   # lid speed in lattice units
viscosity = u_lid * n / 100   # kinematic viscosity in lattice units

# One extra cell on each side holds the wall.
sim = lb.Simulation(shape=(n + 2, n + 2, 1), lattice="D2Q9",
                    collision=lb.TRT(viscosity=viscosity), devices="auto")
for face in ("x-", "x+", "y-"):
    sim.boundary(face, lb.Wall())
sim.boundary("y+", lb.MovingWall((u_lid, 0.0, 0.0)))
sim.run(20000)

# Average the two fluid lines straddling each centre line.
velocity = sim.fields["u"].host()[1:-1, 1:-1, 0, :] / u_lid
s = (np.arange(n) + 0.5) / n
mid = n // 2
u = velocity[mid - 1 : mid + 1, :, 0].mean(axis=0)
v = velocity[:, mid - 1 : mid + 1, 1].mean(axis=1)
np.savetxt("lid_driven_cavity.csv", np.column_stack((s, u, s, v)), delimiter=",",
           header="y/L,u/U,x/L,v/U", comments="")

# Re = 100 points from tests/py/reference_flows/references.py, in units of box length and lid speed.
ghia_y = (0.9766, 0.9688, 0.9609, 0.9531, 0.8516, 0.7344, 0.6172, 0.5,
          0.4531, 0.2813, 0.1719, 0.1016, 0.0703, 0.0625, 0.0547)
ghia_u = (0.84123, 0.78871, 0.73722, 0.68717, 0.23151, 0.00332, -0.13641, -0.20581,
          -0.2109, -0.15662, -0.1015, -0.06434, -0.04775, -0.04192, -0.03717)
ghia_x = (0.9688, 0.9609, 0.9531, 0.9453, 0.9063, 0.8594, 0.8047, 0.5,
          0.2344, 0.2266, 0.1563, 0.0938, 0.0781, 0.0703, 0.0625)
ghia_v = (-0.05906, -0.07391, -0.08864, -0.10313, -0.16914, -0.22445, -0.24533, 0.05454,
          0.17527, 0.17507, 0.16077, 0.12317, 0.1089, 0.10091, 0.09233)
print(f"Centre u/U = {np.interp(0.5, s, u):.5f} (Ghia et al. {ghia_u[ghia_y.index(0.5)]:.5f})")

fig, axes = plt.subplots(1, 2, figsize=(6, 3), layout="constrained")
for ax, profile, position, ref, x, y in (
    (axes[0], u, ghia_y, ghia_u, "y/L", "u/U"),
    (axes[1], v, ghia_x, ghia_v, "x/L", "v/U"),
):
    ax.plot(s, profile, label="TurboLBM")
    ax.plot(position, ref, "o", ms=4, mfc="none", label="Ghia et al.")
    ax.set(xlabel=x, ylabel=y, xlim=(0, 1))
axes[0].legend(fontsize=8)
fig.savefig("lid_driven_cavity.png", dpi=200)
