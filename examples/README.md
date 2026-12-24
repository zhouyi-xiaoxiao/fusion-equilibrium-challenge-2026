# Five-minute example

```bash
make smoke        # from the top of the repository: creates .venv-smoke, installs NumPy and Matplotlib, runs the example and its tests
```

or, with NumPy and Matplotlib already installed,
`python examples/smoke.py && python examples/test_smoke.py && python examples/test_geqdsk.py`.

CPU only, no weights, no challenge data, no compiled fusion package. `requirements.txt` pins every package, for Python 3.11 to 3.14.
The downloads add up to 42–43 MB on Linux x86-64 and 30–34 MB on an Apple-silicon Mac or on 64-bit Windows.

## What it does

1. Takes the public MAST first wall and the 65 × 65 grid from `ch2/geometry/`, and three invented coil pairs.
2. Solves a hidden plasma (700 kA) that also feels a uniform vertical field of 0.012 T. The reconstruction is not told about this field;
   it stands for the currents nobody measures.
3. Takes 40 laser readings of electron temperature along the midplane, with noise of 3 % of the axis temperature.
4. Fits the unknown field. Electron temperature is constant on a flux surface, so the right field is the one for which the readings on
   the two sides of the axis fall on one curve.
5. Compares the fitted flux map with the hidden one and writes `examples/out/flux_map.png` and `examples/out/result.json`.
6. Saves the fitted plasma as `examples/out/reconstructed.geqdsk` ([below](#the-equilibrium-as-a-g-eqdsk-file)).

Expected result:

| | coil currents only | coil currents + laser |
|---|---|---|
| R² of the flux map inside the wall | 0.5372 | 0.99998 |
| error of the magnetic axis | 13.3 cm | 0.1 cm |
| vertical field | assumed 0 | 0.01207 T (true value 0.01200 T) |

## The equilibrium as a G-EQDSK file

`examples/out/reconstructed.geqdsk` holds the flux map, the profiles p, F, p′, FF′ and q, the plasma boundary and the first wall.
`geqdsk.py` writes and reads the format with NumPy only. FreeGS 0.8.2 installs a reader for it, `freeqdsk`:

```python
from freeqdsk import geqdsk

with open("examples/out/reconstructed.geqdsk") as f:
    eq = geqdsk.read(f)
print(eq["cpasma"], eq["rmagx"], eq["simagx"] - eq["sibdry"], eq["qpsi"][0])
```

`freegs.geqdsk.read` does more: it needs the positions of the coils, finds the coil currents that fit the flux map, and solves the
equilibrium again. Continuing from above, with a far pair of coils in place of the uniform field:

```python
import numpy as np
from freegs import geqdsk as freegs_geqdsk
from freegs.machine import Circuit, Coil, Machine, Wall


def pair(R, Z):
    return Circuit([("upper", Coil(R, Z), 1.0), ("lower", Coil(R, -Z), 1.0)])


coils = [("A", pair(0.50, 1.9)), ("B", pair(1.65, 0.5)), ("C", pair(1.50, 1.1)), ("far", pair(20.0, 10.0))]
with open("examples/out/reconstructed.geqdsk") as f:
    solved = freegs_geqdsk.read(f, Machine(coils, wall=Wall(eq["rlim"], eq["zlim"])))
print(solved.plasmaCurrent(), solved.q(np.array([0.25, 0.5, 0.75])))
```

FreeGS finds coil currents of 548, −221 and −22 kA (the example used 550, −220 and −20 kA), a plasma current of 700.6 kA, and a q that
differs from that of the file by at most 0.21 % at seven flux surfaces from ψ_N = 0.06 to 0.94. This was run with Python 3.11,
NumPy 1.26.4, SciPy 1.13.1, FreeGS 0.8.2 and freeqdsk 0.4.0. With freeqdsk 0.5, `freegs.geqdsk.read` of FreeGS 0.8.2 stops at every file
([issue 123](https://github.com/freegs-plasma/freegs/issues/123)), and SciPy 1.14 removed a function it calls. The first snippet works
with freeqdsk 0.4.0 and 0.5.2.

**What is invented.** The file is not a measurement and not MAST data; its first line says so. Real are only the first wall and the grid.
The coils, the 700 kA, and the shape of the current profile, which fixes how the current divides between p′ and FF′, are those of the
example. The toroidal field, 0.8 T at R = 0.85 m, was made up for the file alone, because the example never needs one: F and q depend on
it, the flux map, p, p′ and FF′ do not. `geqdsk.from_solver(..., R_vac=..., B_vac=...)` takes another value. The wall is FAIR-MAST data
under CC BY-SA 4.0 ([notice](../ch2/geometry/NOTICE)); keep that note when you pass the file on.

**Conventions.** The flux is in Wb/rad. It is largest on the magnetic axis when the plasma current is positive, as in FreeGS, so that
J = R p′ + FF′/(μ₀R) and Δ\*ψ = −μ₀RJ. Files from other codes can have the opposite sign of ψ, as the DIII-D maps of the challenge do;
to compare, change the sign of ψ, SIMAG, SIBRY, p′ and FF′ in one of the two. q is written positive. The boundary has X-points, where q
is infinite; the last value of q is the one at ψ_N = 0.999.

**Accuracy.** The equilibrium was solved on 65 × 65 points. On a grid three times as fine the same plasma has q higher by 0.5 % in the
core and by 0.3 % at ψ_N = 0.95. The coils are filaments inside the area of the grid, outside the wall: the flux map is not smooth there.

**The maps of the competition entry** cannot be exported this way as they are. A submission file holds, for every time slice, the
65 × 65 flux map (`psirz`, float32, indexed [Z, R]) and two numbers, q95 and β_N. The grid, the time, the plasma current and the current of
the toroidal-field coils are in the challenge inputs, and the axis and the boundary can be found from the map and the wall. What is missing
is p′ and FF′, and with them p, F and q as functions of ψ. Two numbers do not determine them, and no pair of profiles belongs to the final
maps: those of DIII-D come from neural networks, those of MAST are averages of a physics solution and a network's map, adjusted afterwards.
This repository does not fill the gap with made-up profiles.

## What it does not show

- It reproduces no competition score and uses none of the trained models.
- The reconstruction is given the right shape of the current profile and has one unknown. That is why R² is so close to 1. If the hidden
  plasma has a profile exponent of 1.2 or 1.4 while the reconstruction assumes 1.0, R² falls to 0.990 or 0.975. With twelve other noise
  seeds it stays between 0.9996 and 1.0000.
- The MAST method of the entry fits several parameters per time slice to real data that contain effects its model does not have. Its
  flux-map R² on MAST was 0.981 on the Development board (`METHODS.md` section 3).

## How it was checked

`gs_numpy.py` is a short solver written for this example, not the solver of the entry. `test_smoke.py` checks it against known elliptic
integrals, the field of a current loop, a Solov'ev solution, and the Grad–Shafranov equation itself (current and profile recovered from
the finished flux map). `crosscheck_g1.py` solves the hidden plasma again with the entry's own solver,
`src/stage11_run/ch2_G1/g1_core.py` (FreeGS 0.8.2):

| | value |
|---|---|
| R² between the two flux maps, inside the wall | 0.99999 |
| largest difference inside the wall | 0.4 % of the flux between axis and boundary |
| radius of the magnetic axis | 0.9415 m and 0.9421 m |

The entry's solver uses 4th-order differences and its own boundary search, the example second-order differences.

`test_geqdsk.py` checks the G-EQDSK file:

| | value |
|---|---|
| q of an exact (Solov'ev) equilibrium written by `geqdsk.py`, against the closed form | within 3 × 10⁻⁷, on the axis 2 × 10⁻⁶ |
| J from the p′ and FF′ of the example's file, integrated over the plasma | 1.00002 × the plasma current |
| largest difference of Δ\*ψ and −μ₀RJ in the plasma, relative to the largest value | 6 × 10⁻⁵ without the coils' flux, 2 × 10⁻³ with it |

It also turns an asymmetric exact equilibrium upside down, reverses the current, and exports a plasma that touches the wall. The
second-order differences used for Δ\* are not exactly zero for the flux of a coil next to the plasma, hence the two numbers in the last
row. Outside this repository, the file was read with freeqdsk 0.5.2 and q computed again with SciPy and contourpy: within 6 × 10⁻⁵ up to
ψ_N = 0.984, and 3 × 10⁻⁴ at 0.999.

## Repository checks

`make check` needs only Python and bash: every script parses, the weight manifests are well formed, relative links in the Markdown files
work, and the submission code (`ch1/ ch2/ src/ env/ weights/ splits/ tools/ env.sh`, 286 files) is byte-identical to the list in
`submission_code.sha256`. That list was made from commit `1f43b57`, the first public commit of the package.
