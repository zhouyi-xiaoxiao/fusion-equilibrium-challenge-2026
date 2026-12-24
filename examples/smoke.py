#!/usr/bin/env python3
"""Five-minute example: find the shape of a plasma from coil currents and laser readings, without magnetic probes.

    python examples/smoke.py [--out examples/out]

Everything here is synthetic. The first wall and the 65 x 65 grid are the public MAST ones in ch2/geometry/; the coils, currents,
plasma and laser readings are invented. No weights, no challenge data, no GPU. Steps:

  1  solver check    the Grad-Shafranov solver against a case with a known answer
  2  hidden plasma   solve a plasma that also feels a small vertical field nobody measured
  3  measurements    40 noisy laser readings of electron temperature along the midplane of that plasma
  4  reconstruction  fit the unmeasured field to the laser readings, given the coil currents and the plasma current
  5  score           compare the fitted flux map with the hidden one; write flux_map.png and result.json
  6  export          save the fitted plasma as reconstructed.geqdsk, the file format other fusion codes read

This is a one-unknown toy version of the idea behind the MAST pipeline (electron temperature is constant on a flux surface). It does
not reproduce any competition score.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import geqdsk  # noqa: E402
from gs_numpy import Solver, greens  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
# invented coils: (R [m], Z [m], ampere-turns), three pairs above and below the midplane
COILS = [(R, z, amp) for R, Z, amp in ((0.50, 1.9, 550e3), (1.65, 0.5, -220e3), (1.50, 1.1, -20e3)) for z in (-Z, Z)]
IP, PEAKING = 700e3, 1.0                  # plasma current [A], exponent of the current profile
HIDDEN_BZ = 0.012                         # the vertical field [T] that the reconstruction is not told about
T_AXIS, NOISE = 1000.0, 0.03              # electron temperature on axis [eV]; noise as a fraction of it
LASER_R = np.linspace(0.25, 1.45, 40)     # radii of the laser readings [m], at height Z = 0


def load_solver():
    g = np.load(ROOT / "ch2" / "geometry" / "mast_limiter_mask.npz")
    return Solver(g["grid_R"], g["grid_Z"], g["mask"].T, g["limiter_dense"][:, 0], g["limiter_dense"][:, 1])


def solver_error(s):
    """Largest error relative to the range of psi in a case with a known answer: the vacuum field of a current loop outside the grid.
    The solver gets only the values on the edge of the grid; the answer is the elliptic-integral formula."""
    exact = greens(2.4, 0.7, s.R, s.Z)
    return float(np.max(abs(s.solve_fixed(0 * exact, exact) - exact)) / np.ptp(exact))


def psi_norm(s, psi, b, R, Z):
    """0 on the magnetic axis, 1 on the plasma boundary, larger outside."""
    return (b["psi_axis"] - s.at(psi, R, Z)) / (b["psi_axis"] - b["psi_b"])


def misfit(s, psi, b, Te):
    """Readings minus the best smooth function of the flux surface: sum of c_k (1 - psiN)^k, k = 1..3, zero outside the plasma."""
    x = np.clip(1.0 - psi_norm(s, psi, b, LASER_R, 0 * LASER_R), 0.0, 1.0)
    A = np.stack([x, x ** 2, x ** 3], axis=1)
    return Te - A @ np.linalg.lstsq(A, Te, rcond=None)[0]


def reconstruct(s, Te):
    """One unknown (a uniform vertical field), fitted by scanning and then refining around the best value."""
    def cost(bz):
        try:
            psi, b = s.equilibrium(COILS, IP, PEAKING, extra_bz=bz, tol=1e-7)
        except ValueError:                                                # no equilibrium inside the wall for this field
            return np.inf
        return float(np.sum(misfit(s, psi, b, Te) ** 2))
    grid = np.linspace(-0.02, 0.02, 9)
    for _ in range(5):                                                    # the last scan has a step of about 2e-5 T
        c = [cost(x) for x in grid]
        bz = float(grid[np.argmin(c)])
        k = int(np.clip(np.argmin(c), 1, len(grid) - 2))
        grid = np.linspace(grid[k - 1], grid[k + 1], 9)
    psi, b = s.equilibrium(COILS, IP, PEAKING, extra_bz=bz)
    return bz, psi, b


def r2(a, ref):
    return float(1.0 - np.sum((a - ref) ** 2) / np.sum((ref - ref.mean()) ** 2))


def draw(path, s, truth, guess, fit, Te):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, blue, orange, grey = "#222222", "#2a6fbb", "#d9730d", "#9a9a9a"
    fig, ax = plt.subplots(1, 3, figsize=(11, 5.2), width_ratios=[1.2, 1, 1], layout="constrained")
    ax[0].plot(LASER_R, Te, "o", ms=4, color=ink)
    ax[0].set(xlabel="R [m]", ylabel="electron temperature [eV]", title="Laser readings along the dotted line")
    ax[0].spines[["top", "right"]].set_visible(False)
    wall = np.load(ROOT / "ch2" / "geometry" / "mast_limiter_mask.npz")
    for a, (psi, b), title, col in ((ax[1], guess, "Computed from the coil currents alone", orange), (ax[2], fit, "Computed with the laser readings", blue)):
        a.plot(wall["limiter_R"], wall["limiter_Z"], color=grey, lw=1)
        for Rc, Zc, amp in COILS:
            a.plot(Rc, Zc, "s", ms=6, color=ink if amp > 0 else "white", mec=ink)
        a.plot([], [], "s", ms=6, color=ink, label="coil, current along the plasma current")
        a.plot([], [], "s", ms=6, color="white", mec=ink, label="coil, opposite current")
        a.plot([], [], color=grey, label="first wall")
        for (p, q), c, ls in (((psi, b), col, "-"), (truth, ink, "--")):
            u = (q["psi_axis"] - p) / (q["psi_axis"] - q["psi_b"])
            u = np.where(s.inside, u, np.nan)
            u[(abs(s.Z) > 1.35)] = np.nan
            a.contour(s.gR, s.gZ, u.T, levels=[0.25, 0.5, 0.75, 0.995], colors=c, linestyles=ls, linewidths=[0.8, 0.8, 0.8, 1.8])
        a.plot([], [], color=col, label="computed")
        a.plot([], [], color=ink, ls="--", label="hidden plasma")
        a.plot(LASER_R[[0, -1]], [0, 0], color=grey, lw=0.8, ls=":")
        a.set(aspect="equal", xlim=(0, 2), ylim=(-2, 2), xlabel="R [m]", ylabel="Z [m]")
        a.set_title(title, fontsize=10.5)
        a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), fontsize=8, frameon=False)
    ax[0].title.set_fontsize(10.5)
    fig.savefig(path, dpi=130)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=ROOT / "examples" / "out")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    s = load_solver()
    err = solver_error(s)
    truth = s.equilibrium(COILS, IP, PEAKING, extra_bz=HIDDEN_BZ)
    rng = random.Random(2026)
    noise = np.array([rng.gauss(0.0, 1.0) for _ in LASER_R])
    clean = T_AXIS * np.clip(1.0 - psi_norm(s, *truth, LASER_R, 0 * LASER_R), 0.0, 1.0) ** 1.3
    Te = clean + NOISE * T_AXIS * noise * (clean > 0)
    guess = s.equilibrium(COILS, IP, PEAKING)
    bz, *fit = reconstruct(s, Te)
    m = s.inside
    dist = lambda b: float(100 * np.hypot(*np.subtract(b["axis"], truth[1]["axis"])))  # noqa: E731
    res = {
        "solver_error_known_case": err,
        "all_converged": all(b["converged"] for _, b in (truth, guess, fit)),
        "hidden_field_T": HIDDEN_BZ, "fitted_field_T": bz,
        "flux_map_R2_coils_only": r2(guess[0][m], truth[0][m]),
        "flux_map_R2_coils_and_laser": r2(fit[0][m], truth[0][m]),
        "axis_error_cm_coils_only": dist(guess[1]), "axis_error_cm_coils_and_laser": dist(fit[1]),
    }
    draw(out / "flux_map.png", s, truth, guess, fit, Te)
    (out / "result.json").write_text(json.dumps(res, indent=1) + "\n")
    wall = np.load(ROOT / "ch2" / "geometry" / "mast_limiter_mask.npz")
    geqdsk.write(out / "reconstructed.geqdsk", geqdsk.from_solver(s, *fit, wall["limiter_R"], wall["limiter_Z"]),
                 title="SYNTHETIC example, not MAST data; psi in Wb/rad")
    print(json.dumps(res, indent=1))
    print("figure:", out / "flux_map.png", " equilibrium:", out / "reconstructed.geqdsk", " time: %.0f s" % (time.time() - t0))
    return res


if __name__ == "__main__":
    main()
