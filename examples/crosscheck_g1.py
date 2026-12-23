#!/usr/bin/env python3
"""Solve the hidden plasma of smoke.py a second time with the solver of the competition entry and compare the two flux maps.

Uses the grid, free-boundary solve, Green functions and boundary analysis of src/stage11_run/ch2_G1/g1_core.py (FreeGS 0.8.2,
4th-order differences), unmodified, with the same coils, current and profile. Needs the packages of env/requirements-gs.in; not part
of `make smoke`.
"""
import sys

import numpy as np

import smoke

sys.path.insert(0, str(smoke.ROOT / "src" / "stage11_run" / "ch2_G1"))
import g1_core as g1  # noqa: E402

s = smoke.load_solver()
geo = np.load(smoke.ROOT / "ch2" / "geometry" / "mast_limiter_mask.npz")
psi, b = s.equilibrium(smoke.COILS, smoke.IP, smoke.PEAKING, extra_bz=smoke.HIDDEN_BZ)

grid = g1.Grid(geo["grid_R"], geo["grid_Z"])
wall = g1.Wall(grid, geo["limiter_R"], geo["limiter_Z"])
vac = sum(amp * g1.Greens(R, Z, grid.R, grid.Z) for R, Z, amp in smoke.COILS) + 0.5 * smoke.HIDDEN_BZ * grid.R ** 2
J = np.exp(-((grid.R - 0.85) ** 2 + (grid.Z / 1.5) ** 2) / 0.08) * wall.inside
J *= smoke.IP / (g1.romb(g1.romb(J)) * grid.dR * grid.dZ)
plasma = grid.solve_plasma(J, np.zeros_like(J))
for it in range(200):
    c = g1.analyse(grid, wall, plasma + vac)
    u = np.clip((c["psi_axis"] - plasma - vac) / (c["psi_axis"] - c["psi_b"]), 0, 1)
    J = (0.5 * grid.R / 0.85 + 0.5 * 0.85 / grid.R) * (1 - u) ** smoke.PEAKING * c["mask"]
    J = 0.5 * (J + J[:, ::-1])
    J *= smoke.IP / (g1.romb(g1.romb(J)) * grid.dR * grid.dZ)
    new = grid.solve_plasma(J, plasma)
    change = np.max(abs(new - plasma)) / np.ptp(new)
    plasma = plasma + 0.5 * (new - plasma)
    if change < 1e-5:
        break
ref = plasma + vac
c = g1.analyse(grid, wall, ref)
m = s.inside
span = c["psi_axis"] - c["psi_b"]
print(f"g1_core: {it + 1} iterations, last change {change:.1e}, boundary {c['kind']}; gs_numpy: boundary {b['kind']}")
print(f"flux map R2 inside the wall      {smoke.r2(psi[m], ref[m]):.6f}")
print(f"largest difference inside wall   {100 * np.max(abs(psi - ref)[m]) / span:.2f} % of the axis-to-boundary flux")
print(f"magnetic axis R                  {b['axis'][0]:.4f} m and {c['axis'][0]:.4f} m")
print(f"axis-to-boundary flux            {b['psi_axis'] - b['psi_b']:.5f} and {span:.5f} Wb/rad")
