# Validation suite

Seventeen cases with published reference data, and a test of adaptive refinement against uniform grids. The results and figures are in [docs/VALIDATION.md](../../docs/VALIDATION.md).

To check that the solver still gives the same physics, run one case with `validate.py`:

```powershell
py -3.13 validate.py                                    # list of the cases with their run times
py -3.13 validate.py cavity2d                           # small run, table, plot, PASS or FAIL
py -3.13 validate.py all                                # all small runs, one after the other
py -3.13 validate.py dam_break --full                   # parameters of the validation page, no verdict
py -3.13 validate.py cavity2d --update                  # store new expected differences after an intended change
```

It writes to `build/validation/` and leaves `results/` alone. `short_runs.csv` holds the expected differences of the small runs. It uses the `turbolbm` that Python can import, such as the installed package. Only if there is none does it take a build folder: the first that it finds, or the one given with `--build-dir`. To test your own build, [set `PYTHONPATH`](../../docs/BUILD.md#use-your-build) first.

The tolerance is 0.1 or 0.2 percentage points in 15 of the 17 cases. In the dam break (1.5, and 10 for the largest difference in height) and the short turbulent channel (8) the flow amplifies rounding errors, so these two find only large errors. The stored values come from an RTX 5050; a Quadro RTX 4000 gave the same numbers in all 17 cases. Cards of other vendors have not been tested, so please report a FAIL on an unchanged solver as an issue.

The single scripts:

```powershell
py -3.13 cavity2d.py                                    # one case; CSV files go to results/
py -3.13 cavity2d.py --quick --device cpu               # smoke test, seconds
py -3.13 shear_layer_adaptive.py                        # adaptive refinement: runs, table and figure (not part of validate.py)
py -3.13 compare.py                                     # all results against reference/, writes results/summary.csv
py -3.13 cavity2d.py --frames frames                    # also save field snapshots
py -3.13 figures.py --frames frames                     # figures of the validation page
py -3.13 video.py --frames frames --out clips           # one clip per case
py -3.13 animations.py --clips clips                    # WebP animations of the validation page, from the clips
py -3.13 compare.py --page ../../README.md ../../docs/VALIDATION.md    # also fill the tables of these pages
```

- Every case script starts with its reference and set-up; `--help` lists its parameters.
- `reference/` holds the literature values and where each came from.
- `results/` holds the output of the runs shown on the validation page.
- `figures.py`, `video.py` and `render3d.py` need Matplotlib, cmocean, SciPy and Pillow; `render3d.py` also needs PyVista, and `video.py` needs ffmpeg on the path.
- The surfaces of the sphere wake and the Taylor-Green vortex are drawn with Blender: `render3d.py CASE --mesh` writes them, `blend.py` renders them.
