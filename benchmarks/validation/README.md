# Validation suite

Sixteen flows with published reference data and a test of grid refinement. The results and figures are in [docs/VALIDATION.md](../../docs/VALIDATION.md).

```powershell
py -3.13 cavity2d.py                                    # one case; CSV files go to results/
py -3.13 cavity2d.py --quick --device cpu               # smoke test, seconds
py -3.13 compare.py                                     # all results against reference/, writes results/summary.csv
py -3.13 cavity2d.py --frames frames                    # also save field snapshots
py -3.13 figures.py --frames frames                     # figures of the validation page
py -3.13 video.py --frames frames --out clips           # one clip per case
```

- Every case script starts with its reference and set-up; `--help` lists its parameters.
- `reference/` holds the literature values and where each came from.
- `results/` holds the output of the runs shown on the validation page.
- `figures.py`, `video.py` and `render3d.py` need matplotlib, cmocean, SciPy and Pillow; `render3d.py` also needs PyVista, and `video.py` needs ffmpeg on the path.
- The surfaces of the sphere wake and the Taylor-Green vortex are drawn with Blender: `render3d.py CASE --mesh` writes them, `blend.py` renders them.
