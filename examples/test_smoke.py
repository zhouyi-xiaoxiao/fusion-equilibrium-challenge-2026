#!/usr/bin/env python3
"""Checks of the example: solver against known answers, and the numbers in examples/out/result.json (run smoke.py first)."""
import json
from pathlib import Path

import numpy as np

import smoke
from gs_numpy import MU0, Solver, ellipke, greens

S = smoke.load_solver()


def test_elliptic_integrals():
    K, E = ellipke(np.array([0.0, 0.5]))                                  # K(1/2), E(1/2): Abramowitz & Stegun, table 17.1
    assert np.allclose(K, [np.pi / 2, 1.854074677301372], rtol=1e-14)
    assert np.allclose(E, [np.pi / 2, 1.350643881047675], rtol=1e-14)


def test_field_on_the_axis_of_a_loop():
    a, z, r = 0.8, 0.3, 1e-3                                              # near the axis psi = B_Z r^2 / 2
    bz = MU0 * a ** 2 / (2 * (a ** 2 + z ** 2) ** 1.5)
    assert abs(greens(a, 0.0, r, z) / (bz * r ** 2 / 2) - 1) < 1e-4


def test_solver_with_plasma_current():
    exact = S.R ** 4 / 8 + 0.3 * S.R ** 2 * S.Z ** 2 + 0.1 * S.Z ** 2      # Solov'ev: Delta* psi = 1.6 R^2 + 0.2
    assert np.max(abs(S.solve_fixed(1.6 * S.R ** 2 + 0.2, exact) - exact)) < 1e-11


def test_solver_in_vacuum():
    half = np.zeros((33, 33), bool)
    half[16, 16] = True                                                   # the mask plays no role in this test
    coarse = smoke.solver_error(Solver(S.gR[::2], S.gZ[::2], half, S.wall_R, S.wall_Z))
    fine = smoke.solver_error(S)
    assert fine < 3e-4 and 3.5 < coarse / fine < 4.5                      # second order: half the spacing, a quarter of the error


def test_equilibrium_satisfies_the_equation_and_carries_the_current():
    psi, b = S.equilibrium(smoke.COILS, smoke.IP, smoke.PEAKING, extra_bz=smoke.HIDDEN_BZ)
    assert b["converged"] and b["kind"] == "X-point"
    p = psi - S.coil_flux(smoke.COILS) - 0.5 * smoke.HIDDEN_BZ * S.R ** 2  # flux of the plasma alone
    R, dR, dZ = S.R[1:-1, 1:-1], S.dR, S.dZ
    lap = (R * ((p[2:, 1:-1] - p[1:-1, 1:-1]) / (R + dR / 2) - (p[1:-1, 1:-1] - p[:-2, 1:-1]) / (R - dR / 2)) / dR ** 2
           + (p[1:-1, 2:] - 2 * p[1:-1, 1:-1] + p[1:-1, :-2]) / dZ ** 2)
    J = -lap / (MU0 * R)
    assert abs(J.sum() * dR * dZ / smoke.IP - 1) < 1e-6                   # total current
    u = (b["psi_axis"] - psi) / (b["psi_axis"] - b["psi_b"])
    shape = (0.5 * R / 0.85 + 0.5 * 0.85 / R) * np.clip(1 - u[1:-1, 1:-1], 0, 1) ** smoke.PEAKING * b["mask"][1:-1, 1:-1]
    L = (J * shape).sum() / (shape ** 2).sum()
    assert np.max(abs(J - L * shape)) < 1e-4 * J.max()                    # the prescribed profile, on the plasma's own flux


def test_result():
    r = json.loads((Path(smoke.ROOT) / "examples" / "out" / "result.json").read_text())
    assert r["all_converged"]
    assert abs(r["fitted_field_T"] - r["hidden_field_T"]) < 0.001
    assert abs(r["flux_map_R2_coils_and_laser"] - 0.9998) < 0.0002
    assert r["flux_map_R2_coils_only"] < 0.6
    assert r["axis_error_cm_coils_and_laser"] < 0.5 < r["axis_error_cm_coils_only"]


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok  ", name)
    print(len(tests), "passed")
