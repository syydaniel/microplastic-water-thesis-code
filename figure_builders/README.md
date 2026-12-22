# Figure style

`thesis_style.py` holds the matplotlib settings shared by the figure scripts: Times New Roman at 12 pt, bold axis labels, 300 dpi, and one fixed colour for each gear, chemical, mesh size and sub-basin status, so they look the same in every figure.

The scripts themselves sit next to their chapters. None of them trains a model.

| Script | Figures | Runs with the data in this repository? |
| --- | --- | --- |
| [`Ch4/figures/build_ch4_figures.py`](../Ch4/figures/build_ch4_figures.py) | 4.10 to 4.13 | yes, in a few seconds |
| [`Ch3/figures/build_ch3_figures.py`](../Ch3/figures/build_ch3_figures.py) | 3.6 (abundance only), 3.9 to 3.12 | no, it needs the trained model and SHAP values |
| [`Ch4/figures/build_maps.py`](../Ch4/figures/build_maps.py) | 3.4, 3.5, 3.7, 3.8, 3.13, 4.4, 4.6, 4.8, 4.9, 4.14 | no, it needs the BasinATLAS and MARINA shapefiles |

```bash
python3 Ch4/figures/build_ch4_figures.py
```

You can run them from any folder. If something is missing, the script lists the files it wants and stops. Figures are saved in `out/` next to the script.

The figure numbers come from an earlier draft. In the final thesis, 4.10 to 4.13 are Figures 4.5 to 4.8, and 3.6 is Figure 3.5.

The scripts for the Chapter 2 figures and the flowcharts are not included.
