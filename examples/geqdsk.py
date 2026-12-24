"""Write an equilibrium as a G-EQDSK file, and read one back, with NumPy only.

G-EQDSK is the text format in which EFIT, FreeGS, OMFIT and many transport codes exchange tokamak equilibria. smoke.py uses this module
to save the plasma it reconstructs.

Conventions in the file:

  flux       poloidal flux per radian [Wb/rad], so B_R = -(1/R) dpsi/dZ and B_Z = (1/R) dpsi/dR, with (R, phi, Z) right-handed.
             For a positive plasma current the magnetic axis is the MAXIMUM of psi; for a negative one, the minimum.
  profiles   p' = dp/dpsi and FF' = F dF/dpsi, F = R B_phi, with respect to that same psi. The toroidal current density is then
                 J_phi = R p' + FF' / (mu0 R),        Delta* psi = -mu0 R J_phi
  q          written positive whatever the directions of the current and the field.

This is the sign of the formula for J_phi above and the convention of FreeGS. In the numbering of Sauter and Medvedev (Comput. Phys.
Commun. 184 (2013) 293) it is COCOS 7 when the current and the field point the same way and COCOS 3 when they do not. Files with the
opposite sign of psi also exist (axis = minimum for a positive current, for example COCOS 1). To go from one to the other, change the
sign of psi, SIMAG, SIBRY, p' and FF'.

Profiles are tabulated at NW equally spaced values of psiN, 0 on the axis and 1 on the boundary. The dictionaries used here have the
key names of the freeqdsk package; psi is indexed [iR, iZ].
"""
import re

import numpy as np

MU0 = 4e-7 * np.pi
SCALARS = ("rdim", "zdim", "rcentr", "rleft", "zmid", "rmagx", "zmagx", "simagx", "sibdry", "bcentr", "cpasma")
PROFILES = ("fpol", "pres", "ffprime", "pprime")


# ------------------------------------------------------------------------------------------------ file
def _records(values):
    """Fortran 5e16.9: five numbers per line, 16 characters each."""
    v = np.asarray(values, float).ravel()
    if not np.all(np.isfinite(v)):
        raise ValueError("G-EQDSK cannot hold NaN or infinity")
    v = np.where(abs(v) < 1e-99, 0.0, v)                                  # a three-digit exponent does not fit; no "-0"
    return "".join("".join("%16.9E" % x for x in v[k:k + 5]) + "\n" for k in range(0, len(v), 5))


def write(path, g, title="gs_numpy"):
    """Write the dictionary g (keys as returned by read) to path."""
    nx, ny = np.shape(g["psi"])
    if any(np.shape(g[k]) != (nx,) for k in PROFILES + ("qpsi",)):
        raise ValueError("every profile needs one value per radial grid point")
    if max(nx, ny) > 9999 or len(title) > 48 or not re.fullmatch(r"[ -~]*", title):
        raise ValueError("the first line holds 48 plain characters and two 4-digit numbers")
    x = 0.0                                                               # fields that the format leaves unused
    out = "%-48s%4d%4d%4d\n" % (title, 0, nx, ny)
    out += _records([g[k] for k in ("rdim", "zdim", "rcentr", "rleft", "zmid")])
    out += _records([g[k] for k in ("rmagx", "zmagx", "simagx", "sibdry", "bcentr")])
    out += _records([g["cpasma"], g["simagx"], x, g["rmagx"], x])
    out += _records([g["zmagx"], x, g["sibdry"], x, x])
    out += "".join(_records(g[k]) for k in PROFILES)
    out += _records(np.asarray(g["psi"]).T)                               # R runs fastest
    out += _records(g["qpsi"])
    out += "%5d%5d\n" % (len(g["rbdry"]), len(g["rlim"]))
    for r, z in (("rbdry", "zbdry"), ("rlim", "zlim")):
        out += _records(np.stack([g[r], g[z]], axis=1))
    with open(path, "w", encoding="ascii", newline="\n") as f:
        f.write(out)


def read(path):
    """Read a G-EQDSK file with the standard column widths; nothing is rescaled and no sign is changed."""
    with open(path, encoding="ascii") as f:
        lines = iter(f.read().splitlines())

    def block(n):
        rows = [next(lines).rstrip() for _ in range(-(-n // 5))]
        v = [float(r[k:k + 16]) for r in rows for k in range(0, len(r), 16)]
        if len(v) != n:
            raise ValueError(f"{path}: expected {n} numbers, found {len(v)}")
        return np.array(v)

    head = next(lines)
    nx, ny = int(head[52:56]), int(head[56:60])
    v = block(20)
    g = {"title": head[:48].rstrip(), "nx": nx, "ny": ny, **{k: float(a) for k, a in zip(SCALARS, v)}}
    g.update({k: block(nx) for k in PROFILES})
    g["psi"] = block(nx * ny).reshape(ny, nx).T
    g["qpsi"] = block(nx)
    head = next(lines)
    for (r, z), n in zip((("rbdry", "zbdry"), ("rlim", "zlim")), (int(head[:5]), int(head[5:10]))):
        g[r], g[z] = block(2 * n).reshape(n, 2).T
    return g


def grid(g):
    """R and Z of the grid nodes."""
    return g["rleft"] + g["rdim"] * np.linspace(0, 1, g["nx"]), g["zmid"] + g["zdim"] * (np.linspace(0, 1, g["ny"]) - 0.5)


# ------------------------------------------------------------------------------------ flux surfaces and q
def _slopes(n, h):
    """Matrix that turns n equally spaced values into the slopes of their cubic spline (not-a-knot ends)."""
    A, B = np.zeros((n, n)), np.zeros((n, n))
    i = np.arange(1, n - 1)
    A[i, i - 1], A[i, i], A[i, i + 1] = 1, 4, 1
    B[i, i - 1], B[i, i + 1] = -3 / h, 3 / h
    A[0, :2], B[0, :3] = (1, 2), np.array([-5, 4, 1]) / (2 * h)
    A[-1, -2:], B[-1, -3:] = (2, 1), np.array([-1, -4, 5]) / (2 * h)
    return np.linalg.solve(A, B)


class Spline:
    """Bicubic spline of psi[iR, iZ] on an equally spaced grid; called with dR, dZ it returns derivatives (up to the second)."""

    def __init__(self, gR, gZ, psi):
        self.x0, self.h = (gR[0], gZ[0]), ((gR[-1] - gR[0]) / (len(gR) - 1), (gZ[-1] - gZ[0]) / (len(gZ) - 1))
        self.n = len(gR), len(gZ)
        DR, DZ = _slopes(self.n[0], self.h[0]), _slopes(self.n[1], self.h[1])
        self.c = np.array([[psi, psi @ DZ.T], [DR @ psi, DR @ psi @ DZ.T]])   # [slope in R?][slope in Z?]

    def _basis(self, axis, x, d):
        h = self.h[axis]
        t = (np.asarray(x, float) - self.x0[axis]) / h
        i = np.clip(np.floor(t).astype(int), 0, self.n[axis] - 2)
        t = t - i
        if d == 0:
            w = [[(1 + 2 * t) * (1 - t) ** 2, t ** 2 * (3 - 2 * t)], [h * t * (1 - t) ** 2, h * t ** 2 * (t - 1)]]
        elif d == 1:
            w = [[6 * t * (t - 1) / h, 6 * t * (1 - t) / h], [(1 - t) * (1 - 3 * t), t * (3 * t - 2)]]
        else:
            w = [[(12 * t - 6) / h ** 2, (6 - 12 * t) / h ** 2], [(6 * t - 4) / h, (6 * t - 2) / h]]
        return i, w

    def __call__(self, R, Z, dR=0, dZ=0):
        i, a = self._basis(0, R, dR)
        j, b = self._basis(1, Z, dZ)
        return sum(a[p][k] * b[q][m] * self.c[p, q][i + k, j + m] for p in (0, 1) for q in (0, 1) for k in (0, 1) for m in (0, 1))

    def stationary(self, R, Z):
        """Point with zero gradient near (R, Z), by Newton's method."""
        for _ in range(20):
            a, b, rr, zz, rz = (self(R, Z, *d) for d in ((1, 0), (0, 1), (2, 0), (0, 2), (1, 1)))
            det = rr * zz - rz ** 2
            step = np.array([-(zz * a - rz * b), -(rr * b - rz * a)]) / det
            step *= min(1.0, min(self.h) / max(np.hypot(*step), 1e-300))
            R, Z = R + step[0], Z + step[1]
        if np.hypot(*step) > 1e-9:
            raise ValueError("no stationary point of the flux near the starting point")
        return round(float(R), 12) + 0.0, round(float(Z), 12) + 0.0       # 0 and not -1e-16 for a plasma centred on Z = 0


def trace(f, axis, psi_axis, psi_b, levels, theta):
    """Distance from the axis to the surfaces psiN = levels along the rays theta, and |dpsi/drho| there: two arrays [level, ray].
    A ray that meets the boundary at an X-point touches psiN = 1 without crossing it; the point of contact is returned. A surface that
    is open, or that a ray from the axis would cross twice, is an error."""
    c, s = np.cos(theta), np.sin(theta)
    far = [np.where(abs(v) > 1e-12, np.where(v > 0, x0 + h * (n - 1) - a, x0 - a) / np.where(abs(v) > 1e-12, v, 1), np.inf)
           for v, x0, h, n, a in zip((c, s), f.x0, f.h, f.n, axis)]
    m = 4 * max(f.n)
    rho = np.minimum(*far) * np.linspace(0, 1, m)[:, None]                 # [step, ray], out to the edge of the grid

    def u(r, d=0):
        R, Z = axis[0] + r * c, axis[1] + r * s
        return ((psi_axis if d == 0 else 0.0) - (f(R, Z) if d == 0 else c * f(R, Z, 1, 0) + s * f(R, Z, 0, 1))) / (psi_axis - psi_b)

    U = u(rho)
    falls = np.vstack([U[1:] < U[:-1], np.ones((1, len(theta)), bool)])
    falls[:2] = False                                                     # rounding next to the axis
    top = np.argmax(falls, axis=0)                                        # psiN rises from the axis up to this step
    k = np.arange(len(theta))
    out = np.empty((len(levels), len(theta)))
    for n, level in enumerate(levels):
        beyond = (U >= level) & (np.arange(m)[:, None] <= top)
        hit = beyond.any(axis=0)
        i = np.where(hit, np.argmax(beyond, axis=0), 1)
        lo, hi = rho[i - 1, k], rho[i, k]
        r = lo + (hi - lo) * np.clip((level - U[i - 1, k]) / np.where(hit, U[i, k] - U[i - 1, k], 1.0), 0, 1)
        for _ in range(60):                                               # Newton, replaced by bisection when it leaves the bracket
            e = u(r) - level
            lo, hi = np.where(e < 0, r, lo), np.where(e < 0, hi, r)
            with np.errstate(divide="ignore", invalid="ignore"):
                new = r - e / u(r, 1)
            new = np.where((new >= lo) & (new <= hi), new, 0.5 * (lo + hi))
            done, r = np.max(abs(new - r)[hit], initial=0.0) < 1e-12, new
            if done:
                break
        if not hit.all():                                                 # contact at an X-point: the maximum of psiN along the ray
            lo, hi = rho[np.maximum(top - 1, 0), k], rho[np.minimum(top + 1, m - 1), k]
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                up = u(mid, 1) > 0
                lo, hi = np.where(up, mid, lo), np.where(up, hi, mid)
            if level < 1 or np.any(abs(u(lo) - level)[~hit] > 2e-3):
                raise ValueError(f"the surface psiN = {level:.4f} is not closed, or not star-shaped around the axis")
            r = np.where(hit, r, lo)
        out[n] = r
    return out, abs(np.array([u(r, 1) for r in out]) * (psi_axis - psi_b))


def safety_factor(f, axis, psi_axis, psi_b, psiN, fpol, rays=720):
    """q = |F| / (2 pi) * integral of dl / (R |grad psi|) around the surfaces psiN > 0. With polar coordinates (rho, theta) around the
    axis, dl / |grad psi| = rho dtheta / |dpsi/drho|."""
    theta = 2 * np.pi * (np.arange(rays) + 0.5) / rays
    rho, slope = trace(f, axis, psi_axis, psi_b, psiN, theta)
    return abs(np.asarray(fpol)) * np.mean(rho / ((axis[0] + rho * np.cos(theta)) * slope), axis=1)


# ------------------------------------------------------------------------------------ building the dictionary
def assemble(gR, gZ, psi, axis, psi_b, profiles, current, R_vac, B_vac, wall_R, wall_Z, xpoints=(), q_edge=1.0):
    """Everything a G-EQDSK file holds, from a flux map and its profiles.

    axis       starting point (R, Z) for the search of the magnetic axis
    profiles   function (psiN, psi_axis - psi_b) -> pres, pprime, fpol, ffprime
    R_vac      radius at which the vacuum toroidal field is B_vac
    xpoints    (R, Z) of X-points on the boundary, which become points of the boundary contour
    q_edge     psiN at which the last value of q is taken; must be below 1 if there is an X-point on the boundary, where q is infinite"""
    nx, ny = psi.shape
    f = Spline(gR, gZ, psi)
    axis = f.stationary(*axis)
    psi_axis = float(f(*axis))
    x = np.linspace(0, 1, nx)
    pres, pprime, fpol, ffprime = (np.broadcast_to(a, nx).astype(float) for a in profiles(x, psi_axis - psi_b))
    xq = np.append(x[1:-1], q_edge)
    q = safety_factor(f, axis, psi_axis, psi_b, xq, np.interp(xq, x, fpol))
    q = np.append(4 * q[0] - 6 * q[1] + 4 * q[2] - q[3], q)               # on the axis: cubic extrapolation from the next four surfaces
    theta = np.sort(np.append(2 * np.pi * np.arange(180) / 180, [np.arctan2(Z - axis[1], R - axis[0]) % (2 * np.pi) for R, Z in xpoints]))
    rho = trace(f, axis, psi_axis, psi_b, [1.0], theta)[0][0]
    rb, zb = (np.round(a + rho * w, 12) + 0.0 for a, w in ((axis[0], np.cos(theta)), (axis[1], np.sin(theta))))
    return {"nx": nx, "ny": ny, "rdim": gR[-1] - gR[0], "zdim": gZ[-1] - gZ[0], "rcentr": R_vac, "rleft": gR[0], "zmid": (gZ[0] + gZ[-1]) / 2,
            "rmagx": axis[0], "zmagx": axis[1], "simagx": psi_axis, "sibdry": psi_b, "bcentr": B_vac, "cpasma": current,
            "fpol": fpol, "pres": pres, "ffprime": ffprime, "pprime": pprime, "psi": np.asarray(psi, float), "qpsi": q,
            "rbdry": np.append(rb, rb[0]), "zbdry": np.append(zb, zb[0]), "rlim": np.asarray(wall_R, float), "zlim": np.asarray(wall_Z, float)}


def from_solver(s, psi, b, wall_R, wall_Z, R_vac=0.85, B_vac=0.8):
    """The dictionary for a result psi, b of gs_numpy.Solver.equilibrium.

    The solver prescribes J_phi = L [beta0 R/R0 + (1 - beta0) R0/R] (1 - psiN)^peaking. Term by term against J_phi = R p' + FF'/(mu0 R):
        p' = L beta0 / R0 (1 - psiN)^peaking,      FF' = mu0 L (1 - beta0) R0 (1 - psiN)^peaking,
    and integrating inwards from the boundary, where p = 0 and F = R_vac B_vac, gives p and F.

    The solver never needs a toroidal field, so R_vac and B_vac have to be supplied. The default, 0.8 T at 0.85 m, is INVENTED (it puts q
    on the axis of the example just above 1). F and q depend on it; psi, p, p', FF' and the current do not."""
    pr = b["profile"]
    L, beta0, R0, n = pr["L"], pr["beta0"], pr["R0"], pr["peaking"]

    def profiles(x, dpsi):
        shape, area = (1 - x) ** n, dpsi * (1 - x) ** (n + 1) / (n + 1)    # area = integral of shape over psi, from the boundary
        pp, ff = L * beta0 / R0, MU0 * L * (1 - beta0) * R0
        F2 = (R_vac * B_vac) ** 2 + 2 * ff * area
        if np.min(F2) <= 0:
            raise ValueError("the vacuum toroidal field is too small for this FF'")
        return pp * area, pp * shape, np.sign(B_vac) * np.sqrt(F2), ff * shape

    diverted = b["kind"] == "X-point"
    psi_b, xp = b["psi_b"], []
    if diverted:                                                          # the same X-points, located on the spline
        near = [x for x in b["xpoints"] if abs(x[2] - psi_b) < 1e-3 * abs(b["psi_axis"] - psi_b)]
        f = Spline(s.gR, s.gZ, psi)
        xp = [f.stationary(*x[:2]) for x in near]
        psi_b = max((float(f(*x)) for x in xp), key=lambda v: v * np.sign(b["psi_axis"] - psi_b))
    return assemble(s.gR, s.gZ, psi, b["axis"], psi_b, profiles, float(b["J"].sum() * s.dR * s.dZ), R_vac, B_vac, wall_R, wall_Z,
                    xpoints=xp, q_edge=0.999 if diverted else 1.0)


def current_density(g, R, Z, psi):
    """J_phi = R p' + FF' / (mu0 R) at points (R, Z) with flux psi, from the profiles of the file; zero outside the boundary contour."""
    R, Z = np.asarray(R, float), np.asarray(Z, float)
    u = (g["simagx"] - psi) / (g["simagx"] - g["sibdry"])
    x = np.linspace(0, 1, g["nx"])
    J = R * np.interp(u, x, g["pprime"]) + np.interp(u, x, g["ffprime"]) / (MU0 * R)
    r, z = g["rbdry"], g["zbdry"]
    inside = np.zeros(R.shape, bool)
    for r0, z0, r1, z1 in zip(r[:-1], z[:-1], r[1:], z[1:]):               # even-odd rule
        if z0 != z1:
            inside ^= ((z0 > Z) != (z1 > Z)) & (R < r0 + (Z - z0) * (r1 - r0) / (z1 - z0))
    return np.where(inside, J, 0.0)
