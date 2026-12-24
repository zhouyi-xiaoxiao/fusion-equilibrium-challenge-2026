"""A small free-boundary Grad-Shafranov solver in plain NumPy, for the five-minute example in this folder.

This is not the solver of the competition entry. That one is src/stage11_run/ch2_G1/g1_core.py (FreeGS based); crosscheck_g1.py
solves the same case with it. This file is a short independent version that needs no compiled fusion package.

Conventions (as in g1_core.py): psi is the poloidal flux per radian [Wb/rad]; the plasma current is positive and the magnetic axis
is a maximum of psi; B_R = -(1/R) dpsi/dZ, B_Z = (1/R) dpsi/dR. Arrays are indexed [iR, iZ].

    Delta* psi = R d/dR( (1/R) dpsi/dR ) + d2psi/dZ2 = -mu0 R J_phi

Limits: up-down symmetric cases only (the current density is mirrored in every step, which also suppresses the vertical
instability), filament coils, no vessel currents.
"""
import numpy as np

MU0 = 4e-7 * np.pi


def ellipke(m):
    """Complete elliptic integrals K(m), E(m), parameter m = k^2, by the arithmetic-geometric mean."""
    m = np.asarray(m, float)
    a, b, c = np.ones_like(m), np.sqrt(1.0 - m), np.sqrt(m)
    s, p = 0.5 * c ** 2, 0.5
    for _ in range(9):
        a, b, c = 0.5 * (a + b), np.sqrt(a * b), 0.5 * (a - b)
        p *= 2.0
        s = s + p * c ** 2
    K = np.pi / (2.0 * a)
    return K, K * (1.0 - s)


def greens(Rc, Zc, R, Z):
    """Flux per radian at (R, Z) of a circular filament at (Rc, Zc) carrying 1 A."""
    k2 = np.clip(4.0 * R * Rc / ((R + Rc) ** 2 + (Z - Zc) ** 2), 1e-12, 1.0 - 1e-12)
    K, E = ellipke(k2)
    return MU0 / (2.0 * np.pi) * np.sqrt(R * Rc / k2) * ((2.0 - k2) * K - 2.0 * E)


def lagrange4(x0, h, n, x):
    """Index and weights of the 4-point (cubic) Lagrange interpolation on a uniform grid."""
    t = (np.asarray(x, float) - x0) / h
    i = np.clip(np.floor(t).astype(int) - 1, 0, n - 4)
    s = t - i
    w = np.stack([-(s - 1) * (s - 2) * (s - 3) / 6, s * (s - 2) * (s - 3) / 2, -s * (s - 1) * (s - 3) / 2, s * (s - 1) * (s - 2) / 6])
    return i, w


class Solver:
    def __init__(self, gR, gZ, inside, wall_R, wall_Z):
        self.gR = np.linspace(gR[0], gR[-1], len(gR))
        self.gZ = np.linspace(gZ[0], gZ[-1], len(gZ))
        self.nR, self.nZ = len(gR), len(gZ)
        self.dR, self.dZ = self.gR[1] - self.gR[0], self.gZ[1] - self.gZ[0]
        self.R, self.Z = np.meshgrid(self.gR, self.gZ, indexing="ij")
        self.inside = np.asarray(inside, bool)
        self.wall_R, self.wall_Z = np.asarray(wall_R, float), np.asarray(wall_Z, float)
        self._prepare_poisson()
        edge = np.ones_like(self.inside)
        edge[1:-1, 1:-1] = False
        self.edge = edge
        # flux on the edge of the grid from a unit current at every node inside the wall (free-boundary condition)
        self.G_edge = greens(self.R[self.inside][None], self.Z[self.inside][None], self.R[edge][:, None], self.Z[edge][:, None])

    def _prepare_poisson(self):
        """Direct solver: sine transform in Z, one dense matrix per mode in R (second-order differences)."""
        n, m = self.nR - 2, self.nZ - 2
        Ri = self.gR[1:-1]
        self.lo = Ri / (Ri - self.dR / 2) / self.dR ** 2                 # coefficient of psi[i-1]
        self.up = Ri / (Ri + self.dR / 2) / self.dR ** 2                 # coefficient of psi[i+1]
        A = np.diag(-(self.lo + self.up)) + np.diag(self.lo[1:], -1) + np.diag(self.up[:-1], 1)
        j = np.arange(1, m + 1)
        self.S = np.sqrt(2.0 / (m + 1)) * np.sin(np.pi * np.outer(j, j) / (m + 1))
        lam = -(2.0 - 2.0 * np.cos(np.pi * j / (m + 1))) / self.dZ ** 2
        self.Ainv = np.linalg.inv(A[None] + lam[:, None, None] * np.eye(n)[None])

    def solve_fixed(self, rhs, edge_values):
        """Solve Delta* psi = rhs with psi given on the edge of the grid (values elsewhere in edge_values are ignored)."""
        psi = np.array(edge_values, float)
        b = rhs[1:-1, 1:-1].copy()
        b[0, :] -= self.lo[0] * psi[0, 1:-1]
        b[-1, :] -= self.up[-1] * psi[-1, 1:-1]
        b[:, 0] -= psi[1:-1, 0] / self.dZ ** 2
        b[:, -1] -= psi[1:-1, -1] / self.dZ ** 2
        psi[1:-1, 1:-1] = np.einsum("mij,jm->im", self.Ainv, b @ self.S) @ self.S
        return psi

    def plasma_flux(self, J):
        """Flux of the toroidal current density J (zero outside the wall) in free space."""
        psi = np.zeros_like(J)
        psi[self.edge] = self.G_edge @ (J[self.inside] * self.dR * self.dZ)
        return self.solve_fixed(-MU0 * self.R * J, psi)

    def coil_flux(self, coils):
        """Flux of filament coils [(R, Z, ampere-turns), ...]."""
        return sum(I * greens(Rc, Zc, self.R, self.Z) for Rc, Zc, I in coils)

    def at(self, psi, R, Z):
        """psi at arbitrary points (local cubic interpolation)."""
        i, wr = lagrange4(self.gR[0], self.dR, self.nR, R)
        j, wz = lagrange4(self.gZ[0], self.dZ, self.nZ, Z)
        return sum(wr[a] * wz[b] * psi[i + a, j + b] for a in range(4) for b in range(4))

    def _refine(self, psi, i, j):
        """Stationary point of the local quadratic through the 3 x 3 nodes around (i, j): R, Z, psi, det(Hessian)."""
        p = psi[i - 1:i + 2, j - 1:j + 2]
        a, b = (p[2, 1] - p[0, 1]) / 2, (p[1, 2] - p[1, 0]) / 2
        rr, zz = p[2, 1] - 2 * p[1, 1] + p[0, 1], p[1, 2] - 2 * p[1, 1] + p[1, 0]
        rz = (p[2, 2] - p[2, 0] - p[0, 2] + p[0, 0]) / 4
        det = rr * zz - rz ** 2
        x, y = np.clip([-(zz * a - rz * b) / det, -(rr * b - rz * a) / det], -1, 1)
        return self.gR[i] + x * self.dR, self.gZ[j] + y * self.dZ, p[1, 1] + (a * x + b * y) / 2, det

    def boundary(self, psi):
        """Magnetic axis, boundary flux (X-point or wall contact, whichever is met first) and the mask of the plasma."""
        i, j = np.unravel_index(np.argmax(np.where(self.inside & (abs(self.Z) < 1.0), psi, -np.inf)), psi.shape)
        Ra, Za, pa, _ = self._refine(psi, i, j)
        gr, gz = np.gradient(psi, self.dR, self.dZ)
        b2 = (gr ** 2 + gz ** 2)
        c = b2[1:-1, 1:-1]
        low = np.ones_like(c, bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    low &= c <= b2[1 + di:self.nR - 1 + di, 1 + dj:self.nZ - 1 + dj]
        xp = [self._refine(psi, i + 1, j + 1) for i, j in zip(*np.nonzero(low)) if self.inside[i + 1, j + 1]]
        xp = [x for x in xp if x[3] < 0 and x[2] < pa]
        zx = min([abs(x[1]) for x in xp], default=np.inf)
        near = abs(self.wall_Z) < zx                                      # wall beyond the X-points sees the private flux region
        pw = float(np.max(self.at(psi, self.wall_R[near], self.wall_Z[near])))
        px = max([x[2] for x in xp if abs(x[1]) < zx + self.dZ], default=-np.inf)
        pb = max(pw, px)
        mask = self.inside & (psi > pb) & (abs(self.Z) < zx)
        return {"axis": (Ra, Za), "psi_axis": pa, "psi_b": pb, "kind": "X-point" if px >= pw else "wall", "xpoints": xp, "mask": mask}

    def equilibrium(self, coils, Ip, peaking, extra_bz=0.0, beta0=0.5, R0=0.85, tol=1e-9, maxit=400, relax=0.5):
        """Free-boundary equilibrium for given coil currents, plasma current Ip [A] and profile
             J_phi = L [beta0 R/R0 + (1 - beta0) R0/R] (1 - psiN)^peaking       inside the plasma, L set by Ip.
        extra_bz [T] adds a uniform vertical field. Returns psi and a dict with the boundary data."""
        vac = self.coil_flux(coils) + 0.5 * extra_bz * self.R ** 2
        J = np.exp(-((self.R - R0) ** 2 + (self.Z / 1.5) ** 2) / 0.08) * self.inside
        J *= Ip / (J.sum() * self.dR * self.dZ)
        plasma = self.plasma_flux(J)
        for it in range(maxit):
            psi = plasma + vac
            b = self.boundary(psi)
            if b["mask"].sum() < 20:
                raise ValueError("no plasma inside the wall for these currents")
            u = np.clip((b["psi_axis"] - psi) / (b["psi_axis"] - b["psi_b"]), 0.0, 1.0)
            J = (beta0 * self.R / R0 + (1 - beta0) * R0 / self.R) * (1 - u) ** peaking * b["mask"]
            J = 0.5 * (J + J[:, ::-1])
            L = Ip / (J.sum() * self.dR * self.dZ)
            J *= L
            new = self.plasma_flux(J)
            change = np.max(abs(new - plasma)) / np.ptp(new)
            plasma = plasma + relax * (new - plasma)
            if change < tol:
                break
        psi = plasma + vac
        b = self.boundary(psi)
        b.update(J=J, n_it=it + 1, change=float(change), converged=bool(change < tol),
                 profile={"L": float(L), "beta0": beta0, "R0": R0, "peaking": peaking})
        return psi, b
