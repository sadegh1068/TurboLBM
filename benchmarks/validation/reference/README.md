# Reference data

Numbers from the literature that `compare.py` uses. Each CSV starts with comment lines that give the citation, the table or figure, the units and any conversion. "Digitised" values were read from a plot; the error is the reading error.

| Files | Source | Origin of the numbers |
|---|---|---|
| `ghia1982_*` | U. Ghia, K. N. Ghia, C. T. Shin, J. Comput. Phys. 48 (1982) 387-411, [doi](https://doi.org/10.1016/0021-9991(82)90058-4) | Tables I, II, V. Four values look like misprints and are left out of the norms |
| `erturk2005_*` | E. Erturk, T. C. Corke, C. Gokcol, Int. J. Numer. Meth. Fluids 48 (2005) 747-774, [doi](https://doi.org/10.1002/fld.953) | Tables V to VII |
| `botella1998_*` | O. Botella, R. Peyret, Comput. Fluids 27 (1998) 421-433, [doi](https://doi.org/10.1016/S0045-7930(98)00002-4) | Tables 6, 9 to 11; mirrored so that the lid moves in +x |
| `albensoeder2005_*` | S. Albensoeder, H. C. Kuhlmann, J. Comput. Phys. 206 (2005) 536-558, [doi](https://doi.org/10.1016/j.jcp.2004.12.024) | Tables 2, 5, 6; the lid is at x = -1/2 and moves in +y |
| `erturk2008_bfs` | E. Erturk, Comput. Fluids 37 (2008) 633-655, [doi](https://doi.org/10.1016/j.compfluid.2007.09.003) | Tables 1 and 5 |
| `armaly1983_x1` | B. F. Armaly, F. Durst, J. C. F. Pereira, B. Schönung, J. Fluid Mech. 127 (1983) 473-496, [doi](https://doi.org/10.1017/S0022112083002839) | Fig. 14, digitised, 0.1 step heights |
| `schaefer1996_2d` | M. Schäfer, S. Turek, Notes on Numerical Fluid Mechanics 52 (1996) 547-566, [doi](https://doi.org/10.1007/978-3-322-89849-4_39) | Tables 3 and 4 (intervals). The digits beyond them are those of G. Nabh (1998), as quoted by V. John and G. Matthies, Int. J. Numer. Meth. Fluids 37 (2001) 885-903, [doi](https://doi.org/10.1002/fld.195), and the FeatFlow benchmark page |
| `cylinder_free` | C. H. K. Williamson, J. Fluid Mech. 206 (1989) 579-627, [doi](https://doi.org/10.1017/S0022112089002429); J. Park, K. Kwon, H. Choi, KSME Int. J. 12 (1998) 1200-1205, [doi](https://doi.org/10.1007/BF02942594); R. D. Henderson, Phys. Fluids 7 (1995) 2102-2104, [doi](https://doi.org/10.1063/1.868459) | Tables; Henderson from his fits. Park gives amplitudes, the rms of the lift is amplitude / sqrt(2) |
| `dutsch1998_*` | H. Dütsch, F. Durst, S. Becker, H. Lienhart, J. Fluid Mech. 360 (1998) 249-271, [doi](https://doi.org/10.1017/S002211209800860X) | Table 1; Figs. 8 and 10 digitised, 0.01 of the peak velocity, up to 0.1 next to the cylinder |
| `johnson1999_sphere` | T. A. Johnson, V. C. Patel, J. Fluid Mech. 378 (1999) 19-70, [doi](https://doi.org/10.1017/S0022112098003206) | Text (Re = 300); Figs. 4 and 5 digitised, 0.02 in the drag coefficient |
| `schiller_naumann_cd` | Schiller and Naumann drag law | The formula evaluated, not data |
| `clercx2006_*` | H. J. H. Clercx, C.-H. Bruneau, Comput. Fluids 35 (2006) 245-279, [doi](https://doi.org/10.1016/j.compfluid.2004.11.009) | Tables 2, 3, 5. The vortex amplitude that gives the stated energy is 299.528, not the rounded 320 of the text |
| `natconv` | G. de Vahl Davis, Int. J. Numer. Meth. Fluids 3 (1983) 249-264, [doi](https://doi.org/10.1002/fld.1650030305); P. Le Quéré, Comput. Fluids 20 (1991) 29-41, [doi](https://doi.org/10.1016/0045-7930(91)90025-D) | Table V; Table 4, converted to the velocity unit kappa / L |
| `clever1974_nu` | R. M. Clever, F. H. Busse, J. Fluid Mech. 65 (1974) 625-645, [doi](https://doi.org/10.1017/S0022112074001571) | Table 1, stated to be within 1 % |
| `johnston2009` | H. Johnston, C. R. Doering, Phys. Rev. Lett. 102 (2009) 064501, [doi](https://doi.org/10.1103/PhysRevLett.102.064501) | Fig. 4, digitised from the vector drawing |
| `tgv1600_dissipation` | 512^3 pseudo-spectral data distributed for case C3.5 of the International Workshop on High-Order CFD Methods; the case follows W. M. van Rees et al., J. Comput. Phys. 230 (2011) 2794-2805, [doi](https://doi.org/10.1016/j.jcp.2010.11.031), and M. E. Brachet et al., J. Fluid Mech. 130 (1983) 411-452, [doi](https://doi.org/10.1017/S0022112083001159) | File `spectral_Re1600_512.gdiag`, taken from public copies; the authorship of the file was not confirmed |
| `channel180_dns` | R. D. Moser, J. Kim, N. N. Mansour, Phys. Fluids 11 (1999) 943-945, [doi](https://doi.org/10.1063/1.869966) | Files of the authors' database at the University of Texas; the friction Reynolds number is 178.12 |
| `hysing2009_*` | S. Hysing et al., Int. J. Numer. Meth. Fluids 60 (2009) 1259-1288, [doi](https://doi.org/10.1002/fld.1934) | Tables I, XII, XVI; time series of the authors' FeatFlow benchmark page (group 1 thinned) |
| `rt_fronts` | X. He, S. Chen, R. Zhang, J. Comput. Phys. 152 (1999) 642-663, [doi](https://doi.org/10.1006/jcph.1999.6257); J.-L. Guermond, L. Quartapelle, J. Comput. Phys. 165 (2000) 167-188, [doi](https://doi.org/10.1006/jcph.2000.6609); H. Ding, P. D. M. Spelt, C. Shu, J. Comput. Phys. 226 (2007) 2078-2095, [doi](https://doi.org/10.1016/j.jcp.2007.06.028) | Figures, digitised, 0.01 of the width |
| `martin1952_*` | J. C. Martin, W. J. Moyce, Phil. Trans. R. Soc. Lond. A 244 (1952) 312-324, [doi](https://doi.org/10.1098/rsta.1952.0006) | Tables 1, 2, 6 |

The capillary wave is compared with the exact solution of A. Prosperetti, Phys. Fluids 24 (1981) 1217-1223, [doi](https://doi.org/10.1063/1.863522), evaluated in `capillary_wave.py`.
