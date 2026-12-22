# Microplastics in the world's rivers

<!-- series:head 由 syydaniel/skills 生成，请到那边改 -->
<picture><source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/syydaniel/syydaniel/main/assets/banner/microplastic-water-thesis-code-dark.svg"><img src="https://raw.githubusercontent.com/syydaniel/syydaniel/main/assets/banner/microplastic-water-thesis-code-light.svg" width="100%" alt="河流里的微塑料：我硕士论文的代码和作图数据"></picture>
<!-- /series:head -->

This is the code and data for my MSc thesis at Wageningen. It estimates how much of the microplastic that enters the world's rivers stays there and never reaches the sea.

> Shen, Y. (2026). *Developing a hybrid framework for estimating microplastic retention rates in global river systems* [MSc thesis, Wageningen University & Research].

![River sub-basins of the world used in chapter 4](.github/preview.jpg)

## How it works

**Chapter 2** collects measurements from published papers. I screened the search results in three rounds: keyword rules, then ASReview, which learns from the papers you accept and shows you the likely ones first, then a language model that reads the full text. That left 329 papers. After checking the extracted numbers again, I kept 3,148 records from 251 studies.

**Chapter 3** fills in the rivers nobody has sampled. A machine learning model (LightGBM) is trained on the database plus 38 variables about each river basin, such as land use and population, taken from HydroATLAS. It then predicts how much microplastic there is in each of the 1,034,083 small sub-basins on the planet. SHAP shows which variables matter most.

**Chapter 4** works out retention. MARINA-Multi (Micella et al., 2024) is an existing model of what rivers carry to the sea, with 10,226 larger sub-basins. I add up my predictions to match those, calculate how much each one holds back, and compare it with what MARINA-Multi assumes.

Chapters 1 and 5 are text only.

## Finding things

| Folder | What's inside |
| --- | --- |
| `Ch2/code/` | the screening and extraction steps, numbered in order |
| `Ch2/data/` | extracted records, the 251 studies, a validation workbook |
| `Ch3/code/`, `Ch3/data/` | training scripts, training observations, global predictions |
| `Ch4/code/`, `Ch4/data/` | the retention calculation and its results per sub-basin |
| `Ch*/figures/` | scripts for the figures in the thesis |
| `Ch*/references/` | reference lists that were too long for the appendix |

For what each data file and column means, see [`Ch2/data/_legacy_data_README.md`](Ch2/data/_legacy_data_README.md). The name is old but the content still applies.

## Before you run anything

```bash
pip install -r requirements.txt
```

Most scripts in `Ch3/code` and `Ch4/code` have a line with `<PROJECT_DIR>` near the top. Change it to your own folder first.

One thing works right after cloning. This draws the Chapter 4 retention plots from the data in the repository and saves them in `Ch4/figures/out/`:

```bash
python3 Ch4/figures/build_ch4_figures.py
```

The other two figure scripts need files I couldn't include. They tell you which ones are missing. That includes the raw HydroATLAS and MARINA-Multi data, which you can get from their authors.

If you use the data, please cite the thesis. The code is [MIT](LICENSE). For questions, open an issue.

<sub>中文：我在瓦赫宁根大学的硕士论文，估算全球河流能留住多少微塑料。这里是论文用到的代码和数据。</sub>
