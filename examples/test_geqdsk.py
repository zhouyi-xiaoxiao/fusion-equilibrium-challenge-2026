#!/usr/bin/env python3
"""Checks of geqdsk.py: exact solutions with a known safety factor, signs, and the file that smoke.py wrote (run smoke.py first)."""
import tempfile
from pathlib import Path

import numpy as np

import geqdsk as gq
from gs_numpy import MU0, ellipke

FILE = Path(__file__).resolve().parent / "out" / "reconstructed.geqdsk"
R0, KAPPA, C = 0.9, 1.6, 0.25                                             # exact solutions: axis radius, elongation, size of the flux
ARRAYS = ("psi", "fpol", "pres", "ffprime", "pprime", "qpsi", "rbdry", "zbdry", "rlim", "zlim")


def delta_star(psi, gR, gZ):
    """Second-order differences of R d/dR(1/R dpsi/dR) + d2psi/dZ2 at the inner nodes."""
    dR, dZ, R = gR[1] - gR[0], gZ[1] - gZ[0], gR[1:-1, None]
    return (R * ((psi[2:, 1:-1] - psi[1:-1, 1:-1]) / (R + dR / 2) - (psi[1:-1, 1:-1] - psi[:-2, 1:-1]) / (R - dR / 2)) / dR ** 2
            + (psi[1:-1, 2:] - 2 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / dZ ** 2)


def solovev(sign=1, flip=1, a=0.0, e=0.0, Z0=0.0, n=65, r_edge=0.35, B=0.5):
    """An exact solution (Solov'ev: p' and FF' constant), as a dictionary for a file.

        psi = -sign C [ (R^2 - R0^2)^2 / 4 + R^2 Zs^2 / kappa^2 + a Zs^2 + e Zs ],   Zs = flip Z - Z0
        Delta* psi = -sign 2 C [ (1 + 1/kappa^2) R^2 + a ]     so     mu0 p' = sign 2 C (1 + 1/kappa^2),   FF' = sign 2 C a

    sign is the direction of the plasma current. e and Z0 break the up-down symmetry; flip = -1 turns the plasma upside down."""
    gR, gZ = np.linspace(0.35, 1.45, n), np.linspace(-1.2, 1.2, n)
    R, Z = np.meshgrid(gR, gZ, indexing="ij")

    def flux(R, Z):
        z = flip * Z - Z0
        return -sign * C * ((R ** 2 - R0 ** 2) ** 2 / 4 + R ** 2 * z ** 2 / KAPPA ** 2 + a * z ** 2 + e * z)

    pp, ff = sign * 2 * C * (1 + 1 / KAPPA ** 2) / MU0, sign * 2 * C * a
    psi_b = -sign * C * (r_edge * R0) ** 2

    def profiles(x, dpsi):
        return pp * dpsi * (1 - x), pp + 0 * x, np.sqrt((R0 * B) ** 2 + 2 * ff * dpsi * (1 - x)), ff + 0 * x

    g = gq.assemble(gR, gZ, flux(R, Z), (R0, flip * Z0), psi_b, profiles, 0.0, R0, B, [0.4, 1.4, 1.4, 0.4], [-1.1, -1.1, 1.1, 1.1])
    r, z = g["rbdry"], g["zbdry"]                                         # current: J integrated over the area, as a contour integral
    r, z = refine(r), refine(z)
    prim = pp * r ** 2 / 2 + ff / MU0 * np.log(r)                          # d(prim)/dR = J
    g["cpasma"] = float(np.sum((prim[1:] + prim[:-1]) / 2 * np.diff(z)))
    return g, flux


def refine(v, k=16):
    """Smooth closed contour, equally spaced in angle: k times more points by trigonometric interpolation."""
    n = len(v) - 1
    w = np.fft.irfft(np.fft.rfft(v[:-1]), n * k) * k
    return np.append(w, w[0])


def through_file(g):
    with tempfile.TemporaryDirectory() as d:
        gq.write(Path(d) / "a", g, "test")
        h = gq.read(Path(d) / "a")
        gq.write(Path(d) / "b", h, h["title"])
        assert (Path(d) / "a").read_bytes() == (Path(d) / "b").read_bytes()
    for k in gq.SCALARS + ARRAYS:                                         # ten digits: half a unit of the last one is 5e-10
        assert np.all(abs(np.asarray(h[k]) - g[k]) <= 5.001e-10 * abs(np.asarray(g[k]))), k
    return h


def q_closed_form(psiN, r_edge=0.35, B=0.5):
    """q of the exact solution with a = 0. On psi = const, R^2 = R0^2 + 2 r R0 cos t and R Z / kappa = r R0 sin t, which gives
    q = F kappa / (4 pi C) * integral of (R0^2 + 2 r R0 cos t)^(-3/2) dt, a complete elliptic integral of the second kind."""
    r = r_edge * np.sqrt(psiN)
    p, m = R0 ** 2 + 2 * r * R0, R0 ** 2 - 2 * r * R0
    return R0 * B * KAPPA / (4 * np.pi * C) * 4 * ellipke(4 * r * R0 / p)[1] / (m * np.sqrt(p))


def test_format():
    lines = FILE.read_text(encoding="ascii").splitlines()
    g = gq.read(FILE)
    assert (g["nx"], g["ny"]) == (65, 65) and lines[0] == "%-48s   0  65  65" % g["title"] and "SYNTHETIC" in g["title"]
    count = 4 + 13 * 4 + 845 + 13 + 1 + sum(-(-2 * len(g[k]) // 5) for k in ("rbdry", "rlim"))
    assert len(lines) == 1 + count and lines[1 + 4 + 52 + 845 + 13] == "%5d%5d" % (len(g["rbdry"]), len(g["rlim"]))
    number = "%16.9E"
    for line in lines[1:5]:
        assert len(line) == 80 and all(number % float(line[k:k + 16]) == line[k:k + 16] for k in range(0, 80, 16))


def test_written_and_read_back():
    through_file(gq.read(FILE))
    for sign in (1, -1):
        through_file(solovev(sign, a=0.2, e=0.03, Z0=0.1)[0])
    g = solovev()[0]
    g["psi"][3, 4] = np.nan
    try:
        through_file(g)
    except ValueError:
        return
    raise AssertionError("NaN was written")


def test_safety_factor_against_the_closed_form():
    x = np.linspace(0, 1, 65)
    g = through_file(solovev()[0])
    shifted = through_file(solovev(Z0=0.123)[0])                          # not symmetric about the middle of the grid
    assert abs(q_closed_form(0.0) / (0.5 * KAPPA / (2 * C * R0 ** 2)) - 1) < 1e-14   # on the axis: F kappa / (2 C R0^3), F = 0.5 R0
    for q in (g["qpsi"], shifted["qpsi"]):
        assert abs(q[0] / q_closed_form(0.0) - 1) < 5e-6 and np.max(abs(q / q_closed_form(x) - 1)[1:]) < 1e-6
    assert abs(shifted["zmagx"] - 0.123) < 1e-7


def test_safety_factor_with_a_poloidal_current():
    """FF' not zero and no up-down symmetry: q = |F| / 2 pi * integral of dl / (R |grad psi|) with the exact gradient."""
    g, flux = solovev(a=0.2, e=0.03, Z0=0.1)
    t = 2 * np.pi * np.arange(4000) / 4000
    r = np.full_like(t, 0.01)
    axis = g["rmagx"], g["zmagx"]
    assert max(abs(axis[0] - R0), abs(axis[1] - 0.1)) > 1e-3              # the term e moves the axis
    ray = lambda r: flux(axis[0] + r * np.cos(t), axis[1] + r * np.sin(t))  # noqa: E731
    for k in (1, 16, 32, 48, 64):
        level = g["simagx"] + k / 64 * (g["sibdry"] - g["simagx"])
        for _ in range(60):
            slope = (ray(r + 1e-6) - ray(r - 1e-6)) / 2e-6
            r = r + np.clip((level - ray(r)) / slope, -0.02, 0.02)
        q = g["fpol"][k] * np.mean(r / ((axis[0] + r * np.cos(t)) * abs(slope)))
        assert abs(g["qpsi"][k] / q - 1) < 1e-6, k


def test_open_surface_is_refused():
    g, _ = solovev()
    f, axis = gq.Spline(*gq.grid(g), g["psi"]), (g["rmagx"], g["zmagx"])
    try:                                                                  # ten times the flux: this surface leaves the grid
        gq.safety_factor(f, axis, g["simagx"], g["simagx"] + 10 * (g["sibdry"] - g["simagx"]), [0.99], [0.45])
    except ValueError:
        return
    raise AssertionError("q of an open surface was returned")


def test_upside_down():
    up, down = (through_file(solovev(flip=f, a=0.2, e=0.03, Z0=0.1)[0]) for f in (1, -1))
    assert up["zmagx"] > 0.01 and abs(up["zmagx"] + down["zmagx"]) < 1e-8 and abs(up["rmagx"] - down["rmagx"]) < 1e-8
    assert np.max(abs(up["psi"] - down["psi"][:, ::-1])) < 1e-9 and np.max(abs(up["psi"] - down["psi"])) > 1e-3
    assert abs(up["zbdry"].max() + down["zbdry"].min()) < 1e-8 and abs(up["zbdry"].max() + up["zbdry"].min()) > 0.01
    assert np.max(abs(up["qpsi"] / down["qpsi"] - 1)) < 1e-8
    assert up["cpasma"] > 0 and abs(up["cpasma"] / down["cpasma"] - 1) < 1e-8


def test_plasma_that_touches_the_wall():
    import smoke
    s = smoke.load_solver()
    psi, b = s.equilibrium(smoke.COILS, smoke.IP, smoke.PEAKING, extra_bz=-0.02)
    g = through_file(gq.from_solver(s, psi, b, s.wall_R, s.wall_Z))
    gap = np.hypot(g["rbdry"][:, None] - s.wall_R, g["zbdry"][:, None] - s.wall_Z).min()
    assert b["kind"] == "wall" and gap < 0.02 and g["sibdry"] == float("%.9E" % b["psi_b"])
    f, axis = gq.Spline(*gq.grid(g), g["psi"]), (g["rmagx"], g["zmagx"])
    q = gq.safety_factor(f, axis, g["simagx"], g["sibdry"], [1.0], g["fpol"][-1:])[0]
    assert abs(q / g["qpsi"][-1] - 1) < 1e-6                              # no X-point: the last value is q at psiN = 1
    err, ratio = grad_shafranov(g, s.coil_flux(smoke.COILS))
    assert err < 1e-3 and abs(ratio - 1) < 0.001, (err, ratio)


def same_plasma_with_the_current_reversed(p, m):
    assert p["cpasma"] > 0 and p["simagx"] > p["sibdry"] and p["pprime"][0] > 0       # axis = maximum for a positive current
    for k in ("cpasma", "simagx", "sibdry", "psi", "pprime", "ffprime"):
        assert np.all(abs(np.asarray(p[k]) + m[k]) <= 1e-8 * np.max(abs(np.asarray(p[k])))), k
    for k in ("rmagx", "zmagx", "pres", "fpol", "qpsi", "rbdry", "zbdry", "bcentr"):
        assert np.all(abs(np.asarray(p[k]) - m[k]) <= 1e-8 * np.max(abs(np.asarray(p[k])))), k
    assert m["pres"][0] > 0 and m["qpsi"].min() > 0


def test_current_reversed():
    same_plasma_with_the_current_reversed(*(through_file(solovev(sign=s, a=0.2, e=0.03, Z0=0.1)[0]) for s in (1, -1)))
    import smoke                                                          # the example's own plasma, psi and J with the other sign
    s = smoke.load_solver()
    psi, b = s.equilibrium(smoke.COILS, smoke.IP, smoke.PEAKING, extra_bz=smoke.HIDDEN_BZ)
    c = {**b, "psi_axis": -b["psi_axis"], "psi_b": -b["psi_b"], "J": -b["J"], "profile": {**b["profile"], "L": -b["profile"]["L"]},
         "xpoints": [(x[0], x[1], -x[2], x[3]) for x in b["xpoints"]]}
    same_plasma_with_the_current_reversed(*(through_file(gq.from_solver(s, p, d, s.wall_R, s.wall_Z)) for p, d in ((psi, b), (-psi, c))))


def grad_shafranov(g, vacuum=0.0):
    """Largest |Delta* psi + mu0 R J| inside the boundary, relative to the largest mu0 R J, with J from p' and FF' of the file; and the
    integral of that J relative to the current of the file. The flux "vacuum" is left out of Delta*, which is 0 for it."""
    gR, gZ = gq.grid(g)
    R, Z = np.meshgrid(gR, gZ, indexing="ij")
    rhs = -MU0 * R * gq.current_density(g, R, Z, g["psi"])
    away = rhs[1:-1, 1:-1] != 0
    err = np.max(abs(delta_star(g["psi"] - vacuum, gR, gZ) - rhs[1:-1, 1:-1])[away]) / np.max(abs(rhs))
    fR, fZ = (np.linspace(v[0], v[-1], 8 * (len(v) - 1) + 1) for v in (gR, gZ))   # 8 times finer, flux from the spline
    R, Z = np.meshgrid(fR, fZ, indexing="ij")
    J = gq.current_density(g, R, Z, gq.Spline(gR, gZ, g["psi"])(R, Z))
    return err, J.sum() * (fR[1] - fR[0]) * (fZ[1] - fZ[0]) / g["cpasma"]


def test_grad_shafranov():
    import smoke
    g = gq.read(FILE)
    err, ratio = grad_shafranov(g)                                        # differences of the coils' flux are not exactly 0 near a coil
    assert err < 4e-3 and abs(ratio - 1) < 0.001, (err, ratio)
    R, Z = np.meshgrid(*gq.grid(g), indexing="ij")
    err, _ = grad_shafranov(g, sum(amp * smoke.greens(Rc, Zc, R, Z) for Rc, Zc, amp in smoke.COILS))
    assert err < 2e-4, err
    for sign, flip in ((1, 1), (-1, 1), (1, -1)):
        err, ratio = grad_shafranov(through_file(solovev(sign, flip, a=0.2, e=0.03, Z0=0.1)[0]))
        assert err < 1e-6 and abs(ratio - 1) < 0.001, (err, ratio)


def test_flux_is_per_radian():
    """Ampere's law on the boundary: the integral of B_pol = |grad psi| / R along it is mu0 Ip. In webers it would be 2 pi mu0 Ip."""
    g = gq.read(FILE)
    f = gq.Spline(*gq.grid(g), g["psi"])
    t = 2 * np.pi * (np.arange(2880) + 0.5) / 2880
    rho, _ = gq.trace(f, (g["rmagx"], g["zmagx"]), g["simagx"], g["sibdry"], [0.9995], t)
    r, z = g["rmagx"] + rho[0] * np.cos(t), g["zmagx"] + rho[0] * np.sin(t)
    dr, dz = np.roll(r, -1) - r, np.roll(z, -1) - z
    r, z = r + dr / 2, z + dz / 2
    loop = np.sum(-f(r, z, 0, 1) / r * dr + f(r, z, 1, 0) / r * dz)        # B_R dR + B_Z dZ, counter-clockwise in the (R, Z) plane
    assert abs(loop / (-MU0 * g["cpasma"]) - 1) < 0.003, loop / (MU0 * g["cpasma"])


def test_file_of_the_example():
    g = gq.read(FILE)
    x, dpsi = np.linspace(0, 1, 65), g["simagx"] - g["sibdry"]
    assert abs(g["cpasma"] / 700e3 - 1) < 1e-9 and g["pres"][-1] == 0 and abs(g["fpol"][-1] - g["rcentr"] * g["bcentr"]) < 1e-9
    slope = lambda v: -(v[2:] - v[:-2]) / (x[2:] - x[:-2]) / dpsi           # noqa: E731   d/dpsi; psi falls as psiN rises
    assert np.max(abs(slope(g["pres"]) - g["pprime"][1:-1])) < 1e-6 * g["pprime"][0]
    assert np.max(abs(slope(g["fpol"] ** 2 / 2) - g["ffprime"][1:-1])) < 1e-6 * g["ffprime"][0]
    f = gq.Spline(*gq.grid(g), g["psi"])
    a = f.stationary(g["rmagx"], g["zmagx"])
    assert np.hypot(a[0] - g["rmagx"], a[1] - g["zmagx"]) < 1e-7 and abs(f(*a) - g["simagx"]) < 1e-9
    assert np.max(abs(f(g["rbdry"], g["zbdry"]) - g["sibdry"])) < 1e-4 * dpsi
    assert (g["rbdry"][0], g["zbdry"][0]) == (g["rbdry"][-1], g["zbdry"][-1])
    q = g["qpsi"]
    rr, zz, rz = f(*a, 2, 0), f(*a, 0, 2), f(*a, 1, 1)                    # on the axis q = F / (R sqrt(det of the second derivatives))
    assert np.all(np.diff(q) > 0) and abs(g["fpol"][0] / (a[0] * np.sqrt(rr * zz - rz ** 2)) / q[0] - 1) < 5e-3
    near = gq.safety_factor(f, a, g["simagx"], g["sibdry"], [0.95, 0.999], np.interp([0.95, 0.999], x, g["fpol"]))
    assert abs(near[1] / q[-1] - 1) < 1e-3 and abs(near[0] / np.interp(0.95, x, q) - 1) < 5e-3


if __name__ == "__main__":
    tests = [(n, f) for n, f in list(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok  ", name)
    print(len(tests), "passed")
