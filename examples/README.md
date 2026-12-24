# Five-minute example

```bash
make smoke        # from the top of the repository: creates .venv-smoke, installs NumPy and Matplotlib, runs the example and its tests
```

or, with NumPy and Matplotlib already installed, `python examples/smoke.py && python examples/test_smoke.py`.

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

Expected result:

| | coil currents only | coil currents + laser |
|---|---|---|
| R² of the flux map inside the wall | 0.5372 | 0.99998 |
| error of the magnetic axis | 13.3 cm | 0.1 cm |
| vertical field | assumed 0 | 0.01207 T (true value 0.01200 T) |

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

## Repository checks

`make check` needs only Python and bash: every script parses, the weight manifests are well formed, relative links in the Markdown files
work, and the submission code (`ch1/ ch2/ src/ env/ weights/ splits/ tools/ env.sh`, 286 files) is byte-identical to the list in
`submission_code.sha256`. That list was made from commit `1f43b57`, the first public commit of the package.
