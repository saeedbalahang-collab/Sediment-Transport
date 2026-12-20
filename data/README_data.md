# Data description

`DataMM.csv` is the compiled data set used in the paper (119 bed-load samples).
`SHA256SUMS.txt` lists its checksum.

## Sources
| Period | River / gauge | n | Source |
|---|---|---|---|
| 1972-1979 | Snake River near Anatone, WA (USGS 13334300) | 45 | Williams, G.P., Rosgen, D.L. (1989). Measured total sediment loads (suspended loads and bedloads) for 93 United States streams. USGS Open-File Report 89-67 (Table 1; particle sizes Table 3) |
| 1972-1979 | Clearwater River at Spalding, ID (USGS 13342500) | 47 | same |
| 2008-2011 | Snake River near Anatone, WA | 16 | Clark, G.M., Fosness, R.L., Wood, M.S. (2013). Sediment transport in the lower Snake and Clearwater River Basins, Idaho and Washington, 2008-11. USGS Scientific Investigations Report 2013-5083 (Table 8; particle sizes Table 10). https://doi.org/10.3133/sir20135083 |
| 2008-2011 | Clearwater River at Spalding, ID | 11 | same |

## Columns (as in the file header)
| Column | Meaning | Unit |
|---|---|---|
| Date | Sampling date (M/D/YYYY) | |
| Channel width W | Channel width | m |
| Discharge Q | Water discharge (thousands separator in the file) | m3 s-1 |
| Measured Bed-load transport rates Qb | Bed-load discharge | kg s-1 |
| Flow depth D, Flow velocity V | Mean depth, mean velocity | m, m s-1 |
| Manning's roughness coefficient n | Manning coefficient | s m-1/3 |
| Water-surface slope S | Water-surface slope | m m-1 |
| hydraulic radius R | Hydraulic radius W D / (W + 2 D) | m |
| d50 (mm), d50 (m) | Median grain size **of the bed-load sample** (not of the bed material) | mm, m |
| Measured log(Phi) | log10 of the dimensionless transport rate Phi = qb / (rho_s (g d50^3)^0.5) | |
| Froude number Fr, Grain Froude number Frd | V / (g D)^0.5; V / (g d50)^0.5 | |
| Width-to-depth ratio W/D | | |
| Shields parameter (theta) | R S / ((s-1) d50), s = 2.65 | |
| Normalized Shields stress | theta / 0.047 | |
| Dimensionless grain size d* | d50 ((s-1) g / nu^2)^(1/3), nu = 1e-6 m2 s-1 | |
| Relative flow depth D/d50 | | |
| River name | Snake River / Clearwater River | |

## Provenance notes (important for reuse)
* **Historical hydraulics** (D, V, W) were estimated by W&R with the rating-curve hydraulic-geometry method (footnote to their Table 1); they are not independent field measurements.
* **Historical Manning n** is computed from the tabulated values as n = R^(2/3) S^(1/2) / V.
* **Modern hydraulics** (D, V, R, S) were reconstructed from discharge and width with a depth-discharge power law fitted to the historical samples of each river and Manning's equation with the mean historical n of that river. Modern n is therefore constant within a river.
* **d50** is the median of the bed-load sample particle-size distribution, interpolated linearly between the size classes of W&R Table 3 (historical samples) and Clark et al. Table 10 (modern samples).
* For the Snake River sample of 25 May 1976, W&R list the particle-size distribution (Table 3) under 26 May 1976; the two records are combined in the file.

## Units of the modern bed load
Clark et al. (2013) report bed load in **short tons per day** (1 short ton = 907.18474 kg); the file gives it in kg s-1. The analysis code checks every modern sample against Table 8 of Clark et al. (2013) and writes the comparison to `tables/audit_unit_check_vs_Clark2013.csv`.
