# What is in the data files

This page covers the data folders of all three chapters: `Ch2/data/`, `Ch3/data/` and `Ch4/data/`. Row counts leave out the header line. Where a column is not explained here, see the thesis.

The files are final outputs and inputs for figures. They are not enough to redraw every figure: the trained model, the SHAP values, the Level 6 statistics and the shapefiles are not in the repository.

## Chapter 2: the database of observations

| File | Rows | What it is |
|---|---|---|
| `Ch2/data/retained_primary_studies_251.csv` | 251 | The studies kept after quality control. Columns: `study_id`, `first_author`, `year`, `title`, `author_full`, `journal`, `volume`, `pages`, `doi`, `apa_citation`. |
| `Ch2/data/master_reference_table.csv` | 283 | The reference list exported from EndNote, before quality control. Columns: `ID`, `Author`, `Year`, `Title`, `Journal`, `Volume`, `Pages`, `DOI`, `Keywords`, `Abstract`, `Note`. |
| `Ch2/data/extracted_records_combined.csv` | 3,081 | The table the models are trained on, not the raw extraction. One row per record: `Unique_ID`, `Std_Value_m3` (abundance, items m⁻³), `Gear_Category`, the 38 HydroATLAS predictors under readable names, and `HYBAS_ID`. |
| `Ch2/data/validation_workbook.xlsx` | 427 and 44 | The manual check of extracted values. Sheet `VD C` has one row per checked record (`Unique_ID`, `Study_ID`, `Title`, `Std_Value_m3`, then unnamed columns with check marks and notes). Sheet `VD M` counts the checked records per study (`Study_ID`, `Title`, `Record_Count`). |

The 4,736 raw records and the 3,148 records left after quality control, both mentioned in the thesis, are not in the repository. The 3,081 rows here are what remains of the 3,148 after dropping records with an abundance of zero.

## Chapter 3: training data and global predictions

| File | Rows | What it is |
|---|---|---|
| `Ch3/data/training_observations.csv` | 3,081 | The same records as `extracted_records_combined.csv`, with more detail. Study and site: `Unique_ID`, `Study_ID`, `Title`, `Year`, `First_Author`, `Latitude`, `Longitude`. Sampling: `Season_Calculated`, `Gear_Category`, `Separation_Category`, `Samp_Year_Start`, `Samp_Year_End`, `Mesh_Size_um`. Result: `Std_Value_m3`. Composition: `Shape_*` and `Poly_*`. Then `Note`, the 38 predictors under their HydroATLAS codes (`dis_m3_pyr` to `hdi_ix_sav`), and `HYBAS_ID`. 49 records have no matching sub-basin, so their predictors are empty. |
| `Ch3/data/global_predictions_lev12.csv` | 1,034,083 | The predicted abundance for every HydroBASINS Level 12 sub-basin. `Log_Abundance_Plus1` is log₁₀(abundance + 1), `Linear_Abundance` is the same value in items m⁻³. `Mask` is `True` for the 139,728 sub-basins without a prediction. `Centroid_Lat` and `Centroid_Lon` give the location. Discharge and annual load are not in this file. |
| `Ch3/data/validation_comparison.csv` | 3,032 | Observed against predicted abundance, one row per training record that has a sub-basin. Columns: `Basin_ID` (the Level 12 `HYBAS_ID`), `Unique_ID`, `Study_ID`, `Observed_Abundance`, `Observed_Log_Abundance_Plus1`, `Predicted_Abundance`, `Predicted_Log_Abundance_Plus1`. |
| `Ch3/data/six_config_global_stats.csv` | 6 | One row per model configuration, over the Level 6 predictions, in log₁₀(abundance + 1). `Mean` is averaged on the linear scale and then converted to log. `Std`, `Median`, `Q1`, `Q3` and `IQR` are computed on the log values. |
| `Ch3/data/cov_distribution_stats.csv` | 5 | How many of the 14,947 Level 6 sub-basins fall in each range of the coefficient of variation across the six configurations (`Range`, `Count`, `Percentage`). The last row is the total. |
| `Ch3/data/top10_abundance.csv` | 10 | The ten Level 6 sub-basins with the highest predicted abundance: `Rank`, `Abundance_items_m3`, `Basin_ID`, `Country`, `Region`, `Specific_Location`, `Lat`, `Lon`. |
| `Ch3/data/top10_abundance_detailed.csv` | 10 | The same ten sub-basins with place names at a different level. The abundance values are exactly 1 higher than in `top10_abundance.csv`. The `HydroBASIN ID` column appears twice. |
| `Ch3/data/top10_annual_load.csv` | 10 | The ten Level 6 sub-basins with the highest predicted annual load (`Annual_Load_items_y`), with the same location columns. |

## Chapter 4: retention per sub-basin

There are 10,226 MARINA sub-basins. 8,846 of them have a retention rate and 1,380 do not. The terms used below:

- `gen_flux` is MP_inside, the microplastic load produced inside a sub-basin, and `out_flux` is MP_out, the load at its outlet. Both are in items per year.
- `ret_final` is R_new, the retention rate of this study: 1 − `out_flux` / `gen_flux`, or an imputed value.
- `ratio_final` is 1 − R_new, the share that leaves the sub-basin.
- `method` says where the value comes from: `Calculated` (2,941), `Fixed (Size <= 4 Grids)` (imputed as 0.75), `Size Mean (Size n)` (imputed from sub-basins of the same size), `Masked (Endorheic)` or `Masked (No Data)` (no value).

| File | Rows | What it is |
|---|---|---|
| `Ch4/data/R_new_per_subbasin.csv` | 10,226 | R_new per sub-basin. Columns: `subbasn`, `ar_sqkm`, `grd_cells`, `gen_flux`, `out_flux`, `ret_final`, `method`. |
| `Ch4/data/deltaR_per_subbasin.csv` | 10,226 | Despite its name, this file does not contain ΔR. It has the same columns as the file above, with `ratio_final` (1 − R_new) in place of `ret_final`. For ΔR = R_new − R_MARINA, use the column `delta_R` in the sheet `per_basin` of `chapter_4_summary.xlsx`. |
| `Ch4/data/per_subbasin_master.csv` | 10,226 | All 45 columns of the retention step. From this study: `data_cov` (share of the area with data), `mask_v1` (1 if that share is below 95%), `grid_cells`, `gen_flux`, `out_flux`, `ratio` and `retention` (before masking and imputation), `mask_v2` (1 if a load is zero or the outlet load is not smaller than the inside load), `mask_final` (1 if either mask is 1), `ret_valid`, `ret_final`, `ratio_final`, `method`. The other columns, `name` to `mask_pnv`, come from the input sub-basin shapefile; `to_sea` is 0 for sub-basins that do not drain to the sea. R_MARINA and ΔR are not in this file. |
| `Ch4/data/discharge_and_area_analysis.csv` | 8,846 | The sub-basins with a retention rate: `subbasn`, `ret_final`, `ar_sqkm`, `mean_discharge_m3y`. Discharge is missing for 847 of them. |
| `Ch4/data/analysis_size_class.csv` | 5 | Retention (R_new) by sub-basin area in km². |
| `Ch4/data/analysis_discharge_class.csv` | 6 | Retention (R_new) by mean discharge in m³ per year. |
| `Ch4/data/analysis_latitudinal.csv` | 9 | Retention (R_new) by 15° latitude band. The counts add up to 2,795. |
| `Ch4/data/chapter_4_summary.xlsx` | 7 sheets | See below. |

The three `analysis_*` files have the columns `Mean_Retention`, `Median_Retention`, `Std_Dev` and `Basin_Count`. The size and discharge tables cover the 2,941 calculated sub-basins only. None of the three contains ΔR.

Sheets of `chapter_4_summary.xlsx`:

| Sheet | Rows | What it is |
|---|---|---|
| `per_basin` | 10,226 | The comparison with MARINA-Multi per sub-basin. `R_new`, `R_MARINA` (1 − `FEriv_MIP_dst_o_10_s1`) and `delta_R` (`R_new` − `R_MARINA`) are the main columns. `L_new` equals `R_new`, `L_MARINA` is the MARINA-Multi factor L_MIP (0.75 in 8,321 sub-basins, 0.90 in the other 1,905), and `delta_L` is their difference. `R_MARINA_rivermouth` is kept for reference only. `is_masked` marks sub-basins missing on either side. |
| `by_size` | 5 | `delta_R`, `delta_L`, `R_new` and `R_MARINA` averaged by size class, in number of 0.5° grid cells. |
| `global` | 2 | Mean, mean absolute value, RMSE and standard deviation of `delta_R` and `delta_L`. |
| `descriptive_stats` | 3 | Descriptive statistics of R_new, R_MARINA and ΔR. |
| `coverage` | 5 | How many sub-basins are included and excluded. |
| `deltaR_vs_load` | 10 | ΔR by decile of `gen_flux`. |
| `top10_load` | 10 | The ten sub-basins with the highest `gen_flux`. `retention_difference` is ΔR. |

## Where they come from

The scripts in `Ch2/code/`, `Ch3/code/` and `Ch4/code/` produced these files from records collected in October and November 2025. Running them again needs inputs that are not in this repository, such as HydroATLAS and MARINA-Multi.
