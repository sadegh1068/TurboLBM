# Benchmarks

Speed of TurboLBM on seven GPUs and accuracy. The scripts are in [benchmarks](../benchmarks), the data in [benchmarks/results](../benchmarks/results). The comparison with published data is on its own page, [VALIDATION.md](VALIDATION.md).

Everything here was measured on an NVIDIA Quadro RTX 4000 (8 GB, driver 621.14) unless the text names another GPU.

## Speed

TRT collision in a periodic box, median of 5 timed runs, in MLUPS (million lattice cell updates per second). Seven NVIDIA GPUs with 256^3 cells:

![Speed of seven GPUs with 256^3 cells](images/speed_gpus.png)

The speed depends mostly on the memory bandwidth of the card, which is 320 GB/s for the RTX 5050, 416 GB/s for the Quadro RTX 4000 and 1597 GB/s for the RTX PRO 6000. The values of the other four cards are in [their table](#four-data-centre-gpus). A low power limit can also reduce the speed, as on the T4.

More grids on the Quadro RTX 4000:

| Lattice, grid | `f32` | `f16s` | `f16c` |
|---|---|---|---|
| D2Q9, 4096^2 | 5102 | 9547 | 6404 |
| D3Q19, 256^3 | 2394 | 4562 | 1913 |
| D3Q27, 256^3 | 1620 | 3387 | 1294 |

`f32`, `f16s` and `f16c` are storage formats of the populations:

- `f32`: 32-bit numbers. These three runs move 84 to 88 % of the peak memory bandwidth of the card.
- `f16s`: 16-bit numbers that the GPU converts itself. Over all grids it is 1.4 to 2.1 times as fast as `f32`.
- `f16c`: a 16-bit format that the kernel converts in software. On this GPU it is slower than `f32` in 3D, and at best 1.3 times as fast in 2D.

The GPU ran at reduced clocks (thermal limit) during the measurement.

![Speed of the Quadro RTX 4000 on different grids](images/speed.png)

The same benchmark on an NVIDIA GeForce RTX 5050 (desktop, 8 GB, driver 617.14), 256^3 cells:

| Lattice | Storage | MLUPS | Memory traffic | Share of peak bandwidth |
|---|---|---|---|---|
| D3Q19 | f32 | 1881 | 286 GB/s | 89 % |
| D3Q19 | f16s | 3667 | 279 GB/s | 87 % |
| D3Q27 | f32 | 1325 | 286 GB/s | 89 % |
| D3Q27 | f16s | 2604 | 281 GB/s | 88 % |

On an NVIDIA RTX PRO 6000 Blackwell Server Edition (96 GB, driver 580.196.07, Ubuntu 24.04, rented from Google Cloud):

| Lattice, grid | `f32` | `f16s` | `f16c` |
|---|---|---|---|
| D2Q9, 4096^2 | 20096 | 39216 | 30128 |
| D3Q19, 256^3 | 9535 | 18767 | 18980 |
| D3Q19, 512^3 | 9359 | 18813 | 18980 |
| D3Q27, 256^3 | 6701 | 13265 | 13388 |
| D3Q27, 512^3 | 6570 | 13259 | 13493 |

The `f32` runs move 89 to 91 % of the peak of 1597 GB/s (512-bit bus, 25 Gbit/s per pin). The largest D3Q19 grids that we ran on this card are 960^3 cells with `f32` (9520 MLUPS, 80 GB) and 1152^3 cells with `f16s` (18987 MLUPS, 82 GB). Both were split into three parts with `blocks=(1, 1, 3)`.

Memory traffic counts one read and one write of every population per cell and step. In the RTX 5050 table, the share is relative to the peak of that card, 320 GB/s (128-bit bus, 20 Gbit/s per pin). Other collision models, boundaries and free-surface flow change these numbers.

### Four data-centre GPUs

Rented from Google Cloud, with TurboLBM 0.1.1, driver 580.196.07, Ubuntu 24.04 and the error correction (ECC) of the memory switched on:

| GPU | Peak bandwidth | Lattice, grid | `f32` | `f16s` | `f16c` | Share of peak, `f32` |
|---|---|---|---|---|---|---|
| Tesla P4 | 192 GB/s | D3Q19, 256^3 | 919 | 1843 | 1254 | 73 % |
| Tesla P4 | 192 GB/s | D3Q27, 256^3 | 636 | 1280 | 852 | 72 % |
| Tesla P4 | 192 GB/s | D2Q9, 4096^2 | 1948 | 3819 | 3474 | 73 % |
| Tesla T4 | 320 GB/s | D3Q19, 256^3 | 1466 | 1945 | 1405 | 70 % |
| Tesla T4 | 320 GB/s | D3Q27, 256^3 | 939 | 1273 | 942 | 63 % |
| Tesla T4 | 320 GB/s | D2Q9, 4096^2 | 3149 | 4476 | 3383 | 71 % |
| L4 | 300 GB/s | D3Q19, 256^3 | 1458 | 2927 | 2531 | 74 % |
| L4 | 300 GB/s | D3Q27, 256^3 | 1029 | 2017 | 1773 | 74 % |
| L4 | 300 GB/s | D2Q9, 4096^2 | 3091 | 6329 | 6213 | 74 % |
| Tesla V100 (SXM2, 16 GB) | 898 GB/s | D3Q19, 256^3 | 5169 | 9519 | 5197 | 87 % |
| Tesla V100 (SXM2, 16 GB) | 898 GB/s | D3Q27, 256^3 | 3621 | 6778 | 3470 | 87 % |
| Tesla V100 (SXM2, 16 GB) | 898 GB/s | D2Q9, 4096^2 | 10964 | 19655 | 15487 | 88 % |

- The T4 and the L4 ran at their power limits of 70 W and 72 W, with lower clocks. This slows the T4 most with `f16s`: on D3Q19 it reached 3070 MLUPS in a shorter test a few minutes earlier, against 1945 in the table.
- The V100 ran at its full clock.
- The P4 and the V100 need NVIDIA's closed kernel driver. The open one does not support these older cards.

## Accuracy

- 2D lid-driven cavity against Ghia et al. (1982): the largest deviation is 0.0085 of the lid velocity at Re = 100 (256^2 cells) and 0.0168 at Re = 1000 (512^2 cells).
- Second-order convergence against exact solutions: 2D Taylor-Green vortex (observed order 2.04), 3D ABC (Beltrami) flow (2.04) and a square duct driven by a body force (2.13).

![Lid-driven cavity against Ghia et al.](images/cavity_ghia.png)

![Spatial convergence](images/convergence.png)

![Lid-driven cavity: speed with streamlines and vorticity](images/cavity_fields.png)

The cavity fields at Re = 100 and 1000 show the primary vortex and the two corner eddies. The vorticity is clipped at 16 lid velocities per cavity width.

## Flow past a sphere

Re = 300, diameter 32 cells, TRT collision, box of 12 x 7.5 x 7.5 diameters. The surface shows the Q-criterion, coloured by the velocity magnitude, at one instant of the periodic wake.

![Flow past a sphere](images/sphere_q.png)

The wake sheds with a Strouhal number of 0.136. The mean drag coefficient is 0.709, 8 % above the 0.656 of Johnson and Patel (1999); [VALIDATION.md](VALIDATION.md#7-sphere) compares more Reynolds numbers. Its run at Re = 300 has a larger box and 16-bit storage, so its values differ a little: a drag of 0.703 and a Strouhal number of 0.129. The lateral force has a steady one-sided part and an oscillation of 0.04 peak to peak ([figure](images/sphere_force.png)).

Other field figures: [Taylor-Green vorticity](images/tgv_vorticity.png), [duct cross-section](images/duct_contour.png), [ABC isosurface](images/abc_isosurface.png).

## Run them yourself

Use Python 3.13 (`py -3.13` on Windows). The plots need Matplotlib, and the field figures also need PyVista.

```bash
python benchmarks/speed.py --device gpu
python benchmarks/accuracy_2d.py --device gpu --dump-fields benchmarks/fields
python benchmarks/accuracy_3d.py --device gpu --dump-fields benchmarks/fields
python benchmarks/sphere.py --device gpu --box 12,7.5,7.5
python benchmarks/plot.py
python benchmarks/plot_fields.py
```

`plot.py` reads every `speed*.csv` in `benchmarks/results`, so a file with the results of another GPU adds that GPU to the first chart.

The RTX 5050 table comes from:

```bash
python benchmarks/speed.py --device gpu --lattices D3Q19,D3Q27 --sizes3d 256 --storages f32,f16s --no-extra --out benchmarks/results/speed_rtx5050.csv
```

The RTX PRO 6000 table comes from:

```bash
python benchmarks/speed.py --device gpu --sizes2d 4096 --sizes3d 256,512 --storages f32,f16s,f16c --no-extra --out benchmarks/results/speed_rtxpro6000.csv
```

The table of the four data-centre GPUs comes from this command, with one output file per GPU:

```bash
python benchmarks/speed.py --device gpu --sizes2d 4096 --sizes3d 256 --storages f32,f16s,f16c --no-extra --out benchmarks/results/speed_tesla_t4.csv
```
