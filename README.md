<a id="top"></a>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1120,50:1E293B,100:B91C1C&height=260&section=header&text=Bike%20Rental%20Demand%20Prediction&fontSize=46&fontColor=ffffff&animation=fadeIn&fontAlignY=38&desc=Interpretable%20Multiple%20Linear%20Regression%20for%20Hourly%20Forecasting&descSize=18&descAlignY=60" width="100%" alt="Bike Rental Demand Prediction" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Inter&weight=600&size=20&duration=2800&pause=900&color=EF4444&center=true&vCenter=true&width=700&height=40&lines=Weather+%C2%B7+Season+%C2%B7+Calendar+Effects;Leakage-Safe+%C2%B7+Chronologically+Validated;OLS+vs.+Ridge%2C+LASSO+and+Random+Forest" alt="Project highlights" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-0B1120?style=for-the-badge&logo=python&logoColor=white" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/scikit--learn-0B1120?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/statsmodels-0B1120?style=for-the-badge" alt="statsmodels" />
  <img src="https://img.shields.io/badge/pandas-0B1120?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20%23275-B91C1C?style=for-the-badge" alt="UCI Dataset 275" />
</p>

<p align="center">
  A data science research project that predicts <b>hourly bicycle rental demand</b> from weather, season and calendar data,<br/>
  benchmarked against regularized, nonlinear and tree-based models with <b>chronological validation</b> and <b>residual diagnostics</b>.
</p>

<p align="center">
  <a href="#overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#dataset"><b>Dataset</b></a> &nbsp;·&nbsp;
  <a href="#methodology"><b>Methodology</b></a> &nbsp;·&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#visual-gallery"><b>Gallery</b></a> &nbsp;·&nbsp;
  <a href="#quick-start"><b>Quick Start</b></a> &nbsp;·&nbsp;
  <a href="#team"><b>Team</b></a>
</p>

<br/>

<table align="center">
  <tr>
    <td align="center" width="220"><h2>17,379</h2><sub>HOURLY RECORDS</sub></td>
    <td align="center" width="220"><h2>11</h2><sub>MODELS COMPARED</sub></td>
    <td align="center" width="220"><h2>0.64</h2><sub>BEST TEST R²</sub></td>
    <td align="center" width="220"><h2>2011 → 2012</h2><sub>TRAIN → TEST</sub></td>
  </tr>
</table>

---

## Overview

Bike-sharing operators need reliable demand forecasts to **balance bike availability, schedule maintenance and plan operations**. Ensemble models often forecast well, but **Multiple Linear Regression** offers something operators can act on: clear coefficients showing how each factor moves demand.

| | |
|:---|:---|
| **Goal** | Predict hourly rental demand (`cnt`) from weather and calendar variables |
| **Core model** | OLS Multiple Linear Regression with Ridge, LASSO, polynomial and interaction extensions |
| **Benchmarks** | Mean predictor, temperature-only regression, Decision Tree, Random Forest |
| **Analysis** | F-test, confidence intervals, residual diagnostics, time-series cross-validation |

### Problem & Novelty

The project investigates the **combined effects of temperature, humidity, weather conditions and working days** on rental demand, with emphasis on interpretable coefficients and seasonal patterns. The target is continuous and predicted from both numerical and categorical features.

---

## Dataset

| Item | Details |
|:---|:---|
| **Source** | [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) (ID `275`) |
| **System** | Capital Bikeshare, Washington, D.C. |
| **Period** | 2011 to 2012, hourly (`hour.csv`) |
| **Features** | Season, year, month, hour, holiday, weekday, working day, weather, temperature, feeling temperature, humidity, wind speed |
| **Target** | `cnt`: total bikes rented per hour |

> [!IMPORTANT]
> **Leakage prevention:** `casual` and `registered` are removed because they sum exactly to `cnt`. The record ID `instant` is also removed. Normalized temperature, humidity and wind speed are converted back to real units for readable coefficients.

---

## Methodology

```mermaid
flowchart LR
    A([UCI hour.csv]) --> B[Cleaning &<br/>Feature Engineering]
    B --> C[Chronological Split<br/>2011 / 2012]
    C --> D[Feature Selection<br/>Corr · VIF · LASSO]
    D --> E[OLS &<br/>Extensions]
    D --> F[Benchmark<br/>Models]
    E --> G[CV &<br/>Test Evaluation]
    F --> G
    G --> H([Inference &<br/>Diagnostics])

    classDef base fill:#1E293B,stroke:#475569,color:#F8FAFC
    classDef accent fill:#B91C1C,stroke:#FCA5A5,color:#FFFFFF
    class A,B,C,D,F,G base
    class E,H accent
```

<details open>
<summary><b>Preprocessing & Feature Selection</b></summary>
<br/>

- One-hot encoding of season, weekday and weather situation
- Outlier examination of rental counts using the IQR rule
- Engineered features: morning peak (7–9), evening peak (17–19) and weekend flags

| Method | Purpose |
|:---|:---|
| **Correlation analysis** | Inspect weather–demand relationships and flag pairs above `0.8` |
| **Variance Inflation Factor** | Iteratively drop predictors with VIF above `10` (`hr`, `temp`, `workingday` protected) |
| **LASSO** | Identify predictors shrunk to zero |

</details>

<details>
<summary><b>Models & Extensions</b></summary>
<br/>

| Category | Models |
|:---|:---|
| **Baseline** | Ordinary Least Squares (OLS) |
| **Extensions** | Ridge, LASSO, polynomial temperature terms, working day × hour interactions, log-transformed target |
| **Comparisons** | Mean predictor, temperature-only regression, Decision Tree, Random Forest |

</details>

<details>
<summary><b>Evaluation Protocol</b></summary>
<br/>

- **Split:** train on 2011, test on 2012
- **Metrics:** RMSE, MAE and R²
- **Cross-validation:** `TimeSeriesSplit` (5 folds) on the training year
- **Inference:** F-test and coefficient confidence intervals (statsmodels)
- **Diagnostics:** residuals vs. fitted, histogram and Q-Q plot

</details>

---

## Results

> [!IMPORTANT]
> **Best forecaster:** Random Forest, with test **RMSE 125.70**, **MAE 88.89** and **R² 0.64**.<br/>
> **Best linear model:** OLS + polynomial temperature + interactions, with **RMSE 159.86**, **MAE 115.35** and **R² 0.41**.

### Held-out Test Set (2012)

| Model | RMSE | MAE | R² |
|:---|:---:|:---:|:---:|
| 🥇 **Random Forest** | **125.70** | **88.89** | **0.64** |
| 🥈 Decision Tree | 130.37 | 91.09 | 0.61 |
| 🥉 OLS + poly + interactions | 159.86 | 115.35 | 0.41 |
| OLS + interactions | 159.88 | 114.79 | 0.41 |
| OLS | 170.35 | 119.59 | 0.34 |
| Ridge | 170.35 | 119.59 | 0.34 |
| OLS + polynomial temp | 170.37 | 120.02 | 0.33 |
| LASSO | 170.40 | 119.58 | 0.33 |
| OLS log(cnt) | 184.42 | 127.00 | 0.22 |
| Simple LR (temp only) | 211.61 | 153.13 | -0.03 |
| Mean baseline | 227.81 | 168.25 | -0.19 |

<details>
<summary><b>Time-Series Cross-Validation (2011)</b></summary>
<br/>

| Model | RMSE | MAE | R² |
|:---|:---:|:---:|:---:|
| **Random Forest** | **61.48 ± 6.96** | **38.59 ± 5.22** | **0.77 ± 0.10** |
| Decision Tree | 75.24 ± 11.31 | 46.79 ± 8.33 | 0.65 ± 0.17 |
| OLS + interactions | 91.87 ± 9.82 | 70.40 ± 10.46 | 0.53 ± 0.05 |
| OLS + poly + interactions | 91.88 ± 11.18 | 71.18 ± 12.16 | 0.53 ± 0.04 |
| OLS | 100.36 ± 10.54 | 75.63 ± 11.33 | 0.43 ± 0.05 |
| OLS + polynomial temp | 100.41 ± 11.68 | 76.63 ± 13.14 | 0.44 ± 0.04 |
| Ridge | 100.45 ± 10.49 | 75.71 ± 11.31 | 0.43 ± 0.05 |
| LASSO | 100.88 ± 10.24 | 75.99 ± 11.06 | 0.43 ± 0.05 |
| OLS log(cnt) | 116.73 ± 20.36 | 81.54 ± 15.38 | 0.24 ± 0.12 |
| Simple LR (temp only) | 128.73 ± 17.59 | 101.47 ± 18.49 | 0.08 ± 0.05 |
| Mean baseline | 146.27 ± 25.26 | 112.25 ± 19.71 | -0.19 ± 0.16 |

</details>

### Key Insights (OLS, fitted on 2011)

Each effect holds the other predictors constant.

| Factor | Effect on hourly rentals |
|:---|:---:|
| Evening peak indicator | **+140.7** |
| Morning peak indicator | **+118.2** |
| Temperature, per 1 °C | **+6.7** |
| Humidity, per 1 percentage point | **-1.5** |
| Light rain or snow (vs. clear) | **-23.0** |
| Working day (read with weekday dummies) | +19.8 |

- **Interactions matter:** working day × hour terms lower test RMSE from 170.35 to about 159.86.
- **Feature selection:** VIF screening removed `atemp`, `holiday` and `weekend` as redundant.
- **Year-to-year shift:** errors are much larger on 2012 than in 2011 cross-validation, and OLS mostly under-predicts 2012 demand.

Full outputs are in the `results/` folder.

---

## Visual Gallery

<table>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Target Distribution</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/target_distribution.png" alt="Target distribution" /><br/>
      <sub>Counts are right-skewed; a log transform shifts the skew to the left.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Hourly Demand Profile</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/hourly_profile.png" alt="Hourly demand profile" /><br/>
      <sub>Commute peaks on working days, afternoon peaks otherwise.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Weather & Seasonal Effects</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/weather_effects.png" alt="Weather effects" /><br/>
      <sub>Average demand by temperature, season and weather.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Correlation Matrix</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/correlation_heatmap.png" alt="Correlation heatmap" /><br/>
      <sub>Links between weather, calendar variables and demand.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>Model Comparison</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/model_comparison.png" alt="Model comparison" /><br/>
      <sub>Test RMSE of all models on 2012 data.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Predicted vs. Actual</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/predicted_vs_actual.png" alt="Predicted vs actual" /><br/>
      <sub>OLS and Random Forest, first two weeks of 2012.</sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center">
      <b>OLS Coefficients</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/coefficients.png" alt="OLS coefficients" /><br/>
      <sub>Standardized effects with 95% confidence intervals.</sub>
    </td>
    <td width="50%" valign="top" align="center">
      <b>Residual Analysis</b><br/><br/>
      <img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/residual_analysis.png" alt="Residual analysis" /><br/>
      <sub>Fitted values, distribution and Q-Q plot on the test set.</sub>
    </td>
  </tr>
</table>

---

## Quick Start

**1. Install dependencies**

```bash
pip install pandas numpy scikit-learn statsmodels seaborn matplotlib scipy ucimlrepo
```

**2. Run the pipeline**

```bash
python "Shakib Bike Rental Demand Prediction/bike_rental_prediction.py"
```

> [!TIP]
> Place `hour.csv` or `Bike-Sharing-Dataset.zip` next to the script. If neither is found, the script tries to download the data from UCI automatically.

---

## Repository Structure

```text
.
├── Shakib Bike Rental Demand Prediction/
│   ├── bike_rental_prediction.py
│   └── results/              # tables (.csv, .md) and figures (.png)
├── shakib.png
└── README.md
```

---

## Limitations & Ethics

> [!WARNING]
> Exceptional events (storms, holidays, special events) and nonlinear patterns are not fully captured. Linear models also assume independent errors, while hourly demand is autocorrelated. Residuals show non-constant variance and non-normality, so p-values and confidence intervals should be read with caution. OLS can also predict negative demand.

> [!NOTE]
> The dataset contains only aggregated rental statistics and no personal identification. Source code, preprocessing steps, model configurations and results are shared here for reproducibility.

---

## Research Outline

`Abstract` → `Introduction` → `Related Work` → `Dataset` → `Preprocessing` → `Methodology` → `Experiments` → `Results` → `Discussion` → `Conclusion`

**Target venues:** IEEE ITSC · IEEE International Conference on Big Data

**Keywords:** `Bike-sharing demand` `Multiple linear regression` `Demand forecasting` `Weather effects`

---

## Citation

Dataset by Fanaee-T and Gama, hosted by the UCI Machine Learning Repository.

```bibtex
@article{fanaeet2014event,
  author  = {Fanaee-T, Hadi and Gama, Joao},
  title   = {Event labeling combining ensemble detectors and background knowledge},
  journal = {Progress in Artificial Intelligence},
  volume  = {2},
  pages   = {113--127},
  year    = {2014}
}
```

---

## Team

<p align="center">
  <img src="shakib.png" width="140" alt="Md. Shakib Hossan" /><br/><br/>
  <b>Md. Shakib Hossan</b><br/>

  <img src="https://img.shields.io/badge/CSE303-East%20West%20University-B91C1C?style=flat-square" alt="CSE303, East West University" />
</p>

<p align="center">
  <sub>If you find this project useful, consider giving it a ⭐</sub><br/>
  <a href="#top"><b>↑ Back to top</b></a>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=0:0B1120,50:1E293B,100:B91C1C&height=120&section=footer" width="100%" alt="" />
</p>
