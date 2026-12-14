<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=280&section=header&text=Bike%20Rental%20Demand%20Prediction&fontSize=54&fontColor=ffffff&animation=fadeIn&fontAlignY=36&desc=Using%20Interpretable%20Multiple%20Linear%20Regression&descSize=22&descAlignY=58" alt="Bike Rental Demand Prediction" />
</p>

<p align="center">
  <img src="https://readme-typing-svg.demolab.com?font=Cascadia+Code&weight=700&size=22&duration=2500&pause=700&color=FF1E27&center=true&vCenter=true&repeat=true&width=800&height=45&lines=Weather+%2B+Season+%2B+Calendar+Effects;Hourly+Demand+Forecasting;OLS+vs.+Ridge+%7C+LASSO+%7C+Random+Forest" alt="typing" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/scikit--learn-ML-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn" />
  <img src="https://img.shields.io/badge/statsmodels-Inference-4B8BBE?style=for-the-badge" alt="statsmodels" />
  <img src="https://img.shields.io/badge/pandas-Data-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas" />
  <img src="https://img.shields.io/badge/Model-Multiple%20Linear%20Regression-FF1E27?style=for-the-badge" alt="MLR" />
  <img src="https://img.shields.io/badge/Dataset-UCI%20%23275-2EA44F?style=for-the-badge" alt="UCI" />
</p>

<p align="center">
  <b>A group data science research and implementation project</b> that predicts hourly bicycle rental demand from weather, seasonal, and calendar variables using <b>Multiple Linear Regression</b>, benchmarked against regularized, nonlinear, and tree-based models with chronological validation and residual diagnostics.
</p>

<p align="center">
  <a href="#overview"><b>Overview</b></a> &nbsp;•&nbsp;
  <a href="#problem--novelty"><b>Novelty</b></a> &nbsp;•&nbsp;
  <a href="#dataset"><b>Dataset</b></a> &nbsp;•&nbsp;
  <a href="#methodology"><b>Methodology</b></a> &nbsp;•&nbsp;
  <a href="#results"><b>Results</b></a> &nbsp;•&nbsp;
  <a href="#visual-gallery"><b>Gallery</b></a> &nbsp;•&nbsp;
  <a href="#limitations--ethics"><b>Ethics</b></a> &nbsp;•&nbsp;
  <a href="#how-to-run"><b>Run</b></a> &nbsp;•&nbsp;
  <a href="#project-contributors"><b>Team</b></a>
</p>

<br/>

<table align="center">
  <tr>
    <td align="center" width="200"><h1>17,379</h1><sub><b>HOURLY RECORDS</b></sub></td>
    <td align="center" width="200"><h1>2011-2012</h1><sub><b>WASHINGTON, D.C.</b></sub></td>
    <td align="center" width="200"><h1>11</h1><sub><b>MODELS COMPARED</b></sub></td>
    <td align="center" width="200"><h1>2011 / 2012</h1><sub><b>TRAIN / TEST YEAR</b></sub></td>
  </tr>
</table>

<br/>

## Quick Start
```bash
git clone https://github.com/shakibdev2-source/bike-rental-demand-prediction.git
cd bike-rental-demand-prediction
pip install pandas numpy scikit-learn statsmodels seaborn matplotlib scipy ucimlrepo
python "Shakib Bike Rental Demand Prediction/bike_rental_prediction.py"
```

## Overview
Bike-sharing systems depend on accurate demand forecasts to balance bicycle availability, plan maintenance, and manage operations. Ensemble models often forecast well, but **Multiple Linear Regression** provides interpretable coefficients that quantify how temperature, humidity, weather conditions, working days, and time of day shape rental demand.

<table>
  <tr>
    <td align="center"><b>Goal</b><br/><sub>Predict hourly rental demand from weather and calendar variables</sub></td>
    <td align="center"><b>Model</b><br/><sub>OLS multiple linear regression with Ridge, LASSO, polynomial, and interaction extensions</sub></td>
    <td align="center"><b>Benchmark</b><br/><sub>Mean predictor, temperature-only regression, Decision Tree, Random Forest</sub></td>
    <td align="center"><b>Analysis</b><br/><sub>F-test, confidence intervals, residual diagnostics, time-series cross-validation</sub></td>
  </tr>
</table>

### Research at a Glance
<table>
  <tr>
    <td width="33%" valign="top"><b>Research Question</b><br/><sub>How do temperature, humidity, weather conditions, working days, and time of day jointly drive hourly bike rental demand, and how much accuracy is traded for interpretability?</sub></td>
    <td width="33%" valign="top"><b>Approach</b><br/><sub>OLS baseline with Ridge, LASSO, polynomial, interaction, and log extensions, validated chronologically (train 2011, test 2012) against Decision Tree and Random Forest.</sub></td>
    <td width="33%" valign="top"><b>Main Finding</b><br/><sub>Temperature, evening and morning peaks, hour, and humidity dominate demand. Working-day by hour interactions give the largest linear-model gain; Random Forest is the most accurate.</sub></td>
  </tr>
</table>

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Problem & Novelty
The task is to predict the hourly demand for rental bicycles using weather conditions, seasonal information, and calendar-related variables. The novelty lies in investigating the **combined effects of temperature, humidity, weather conditions, and working days** on rental demand, with an emphasis on interpretable coefficients and seasonal patterns.

> **Regression type:** Multiple Linear Regression. The target (total bike rentals, `cnt`) is continuous and is predicted from multiple numerical and categorical predictors.

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Dataset
| Item | Details |
|:---|:---|
| **Source** | UCI Machine Learning Repository, [*Bike Sharing Dataset*](https://archive.ics.uci.edu/dataset/275/bike-sharing-dataset) (ID `275`) |
| **System** | Capital Bikeshare, Washington, D.C. |
| **Records** | 17,379 hourly observations (`hour.csv`), 2011-2012 |
| **Features** | Season, year, month, hour, holiday, weekday, working day, weather situation, temperature, feeling temperature, humidity, wind speed |
| **Target** | `cnt`, the total number of rented bicycles per hour |

> [!IMPORTANT]
> **Leakage prevention:** `casual` and `registered` are removed because they sum exactly to `cnt`. The record identifier `instant` is also removed. Temperature, humidity, and wind speed are converted from normalized values back to Celsius, percent, and speed units for interpretable coefficients.

> [!NOTE]
> **Citation and acknowledgment:** The dataset contains aggregated rental statistics and requires no personal identification. Please acknowledge the original contributors (Fanaee-T and Gama) and the UCI repository when using this data.

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Methodology

```mermaid
flowchart LR
    A[UCI Dataset<br/>hour.csv] --> B[Cleaning and<br/>Feature Engineering]
    B --> C[Chronological Split<br/>Train 2011 / Test 2012]
    C --> D[Feature Selection<br/>Corr + VIF + LASSO]
    D --> E[OLS Baseline<br/>+ Extensions]
    D --> F[Baselines<br/>Mean, Temp-only, DT, RF]
    E --> G[Time-Series CV<br/>and Test Evaluation]
    F --> G
    G --> H[F-test and CIs<br/>Residual Diagnostics]
    style A fill:#0A66C2,color:#fff,stroke:none
    style E fill:#FF1E27,color:#fff,stroke:none
    style H fill:#2EA44F,color:#fff,stroke:none
```

<details open>
<summary><b>Preprocessing & Feature Selection</b></summary>
<br/>

- One-hot encoding of season, weekday, and weather situation
- Removal of record identifiers and leakage columns; outlier examination of rental counts (IQR rule)
- Engineered features: peak-hour indicators (morning 7-9, evening 17-19) and a weekend flag
- Three feature selection tools:

| Method | Purpose |
|:---|:---|
| **Correlation analysis** | Inspect relationships between weather variables and demand, detect pairs above `0.8` |
| **Variance Inflation Factor** | Iteratively remove predictors with VIF above `10` (protected: `hr`, `temp`, `workingday`) |
| **LASSO regression** | Identify predictors shrunk to zero |
</details>

<details open>
<summary><b>Models & Extensions</b></summary>
<br/>

| Category | Models |
|:---|:---|
| **Baseline model** | Ordinary Least Squares (OLS) multiple linear regression |
| **Extensions** | Ridge and LASSO (multicollinearity), polynomial temperature terms (nonlinear effects), working day × hour interactions, logarithmic target transformation |
| **Comparison baselines** | Mean-demand predictor, simple linear regression on temperature alone, Decision Tree, Random Forest |
</details>

<details open>
<summary><b>Evaluation</b></summary>
<br/>

- Chronological split: training on 2011 data, testing on 2012 data
- Metrics: RMSE, MAE, and R²
- Time-series cross-validation (`TimeSeriesSplit`, 5 folds) on the training year
- F-test for overall model significance and coefficient confidence intervals (statsmodels)
- Residual distribution analysis (residuals vs. fitted, histogram, Q-Q plot)
</details>

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Results

### Held-out Test Set (train 2011, test 2012, n = 8,734)
| Model | RMSE | MAE | R² |
|:---|:---:|:---:|:---:|
| Mean baseline | 227.81 | 168.25 | -0.1892 |
| Simple LR (temperature only) | 211.61 | 153.13 | -0.0262 |
| **OLS (baseline)** | 170.35 | 119.59 | 0.3350 |
| Ridge | 170.35 | 119.59 | 0.3350 |
| LASSO | 170.40 | 119.58 | 0.3346 |
| OLS + polynomial temperature | 170.37 | 120.02 | 0.3349 |
| OLS + working day × hour interactions | 159.88 | 114.79 | 0.4143 |
| OLS + polynomial + interactions | 159.86 | 115.35 | 0.4144 |
| OLS on log(1 + cnt) | 184.42 | 127.00 | 0.2206 |
| Decision Tree | 130.37 | 91.09 | 0.6105 |
| **Random Forest** | **125.70** | **88.89** | **0.6379** |

### Time-Series Cross-Validation (5 folds, 2011 only)
| Model | RMSE | MAE | R² |
|:---|:---:|:---:|:---:|
| Mean baseline | 146.27 ± 25.26 | 112.25 ± 19.71 | -0.1853 ± 0.1614 |
| Simple LR (temperature only) | 128.73 ± 17.59 | 101.47 ± 18.49 | 0.0795 ± 0.0469 |
| OLS | 100.36 ± 10.54 | 75.63 ± 11.33 | 0.4345 ± 0.0467 |
| Ridge | 100.45 ± 10.49 | 75.71 ± 11.31 | 0.4333 ± 0.0481 |
| LASSO | 100.88 ± 10.24 | 75.99 ± 11.06 | 0.4277 ± 0.0521 |
| OLS + polynomial temperature | 100.41 ± 11.68 | 76.63 ± 13.14 | 0.4358 ± 0.0405 |
| OLS + interactions | 91.87 ± 9.82 | 70.40 ± 10.46 | 0.5254 ± 0.0476 |
| OLS + polynomial + interactions | 91.88 ± 11.18 | 71.18 ± 12.16 | 0.5275 ± 0.0404 |
| OLS on log(1 + cnt) | 116.73 ± 20.36 | 81.54 ± 15.38 | 0.2443 ± 0.1199 |
| Decision Tree | 75.24 ± 11.31 | 46.79 ± 8.33 | 0.6450 ± 0.1667 |
| **Random Forest** | **61.48 ± 6.96** | **38.59 ± 5.22** | **0.7676 ± 0.1041** |

### Statistical Inference (OLS, training year)
| Statistic | Value |
|:---|:---:|
| F-statistic | 573.57 (p < 0.001) |
| R² / Adjusted R² | 0.5708 / 0.5699 |
| Strongest predictors | `temp`, `peak_evening`, `peak_morning`, `hr`, `hum` (negative) |

### Key Findings
<table>
  <tr>
    <td width="33%" valign="top"><b>Weather and time dominate</b><br/><sub>Temperature has the largest standardized effect, followed by evening and morning commuting peaks and hour of day. Humidity lowers demand.</sub></td>
    <td width="33%" valign="top"><b>Interactions help, polynomials do not</b><br/><sub>Working day × hour terms cut test RMSE from 170.3 to 159.9. Polynomial temperature terms add nothing (170.37 vs. 170.35).</sub></td>
    <td width="33%" valign="top"><b>Regularization is unnecessary</b><br/><sub>The VIF filter already removed <code>atemp</code>, <code>weekend</code>, and <code>holiday</code>, so Ridge and LASSO match OLS and LASSO zeroes no coefficient.</sub></td>
  </tr>
  <tr>
    <td valign="top"><b>Demand grew in 2012</b><br/><sub>Mean hourly rentals rose from 143.8 (2011) to 234.7 (2012). Models trained on 2011 under-predict 2012, which lowers test R² for all models.</sub></td>
    <td valign="top"><b>Log transform hurts</b><br/><sub>Back-transforming predictions from the log scale raises RMSE to 184.4 compared with 170.3 for OLS.</sub></td>
    <td valign="top"><b>Accuracy vs. interpretability</b><br/><sub>Random Forest is the most accurate (R² 0.64) but offers no coefficients; OLS reaches R² 0.33 to 0.41 with directly interpretable effects.</sub></td>
  </tr>
</table>

> [!NOTE]
> Detailed tables are also saved in `results/` (`test_results.csv`, `cv_results.csv`, `coefficients.csv`, `results_tables.md`). Values may differ slightly across library versions.

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Visual Gallery
<table>
  <tr>
    <td width="50%" valign="top" align="center"><b>Target Distribution</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/target_distribution.png" alt="Target Distribution" /><br/><sub>Rental counts are right-skewed; the log transform reduces skewness.</sub></td>
    <td width="50%" valign="top" align="center"><b>Hourly Demand Profile</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/hourly_profile.png" alt="Hourly Profile" /><br/><sub>Working days show commuting peaks; non-working days peak in the afternoon.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>Weather and Seasonal Effects</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/weather_effects.png" alt="Weather Effects" /><br/><sub>Average demand by temperature, season, and weather situation.</sub></td>
    <td width="50%" valign="top" align="center"><b>Correlation Matrix</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/correlation_heatmap.png" alt="Correlation Heatmap" /><br/><sub>Relationships between weather, calendar variables, and demand.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>Model Comparison</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/model_comparison.png" alt="Model Comparison" /><br/><sub>Test RMSE of all models on 2012 data.</sub></td>
    <td width="50%" valign="top" align="center"><b>Predicted vs. Actual</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/predicted_vs_actual.png" alt="Predicted vs Actual" /><br/><sub>OLS and Random Forest forecasts for the first two weeks of 2012.</sub></td>
  </tr>
  <tr>
    <td width="50%" valign="top" align="center"><b>OLS Coefficients</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/coefficients.png" alt="Coefficients" /><br/><sub>Standardized effects with 95% confidence intervals.</sub></td>
    <td width="50%" valign="top" align="center"><b>Residual Analysis</b><br/><br/><img src="Shakib%20Bike%20Rental%20Demand%20Prediction/results/residual_analysis.png" alt="Residual Analysis" /><br/><sub>Residuals vs. fitted values, distribution, and Q-Q plot on the test set.</sub></td>
  </tr>
</table>

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Limitations & Ethics
> [!WARNING]
> **Limitations:** Nonlinear demand patterns and exceptional events (storms, holidays, special events) are not fully represented by the available predictors. Linear models also assume independent errors, while hourly demand is autocorrelated.

> [!TIP]
> **Ethics & Privacy:** The dataset contains aggregated bicycle rental statistics and does not require personal identification. The original dataset contributors are acknowledged.

**Reproducibility:** The original UCI dataset is cited, and the Python source code, preprocessing procedures, model configurations, and experimental results are shared in this repository.

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Repository Structure
```text
.
├── Shakib Bike Rental Demand Prediction/
│   ├── bike_rental_prediction.py
│   └── results/
│       ├── coefficients.csv
│       ├── coefficients.png
│       ├── correlation_heatmap.png
│       ├── cv_results.csv
│       ├── feature_selection.csv
│       ├── hourly_profile.png
│       ├── model_comparison.png
│       ├── predicted_vs_actual.png
│       ├── residual_analysis.png
│       ├── results_tables.md
│       ├── target_distribution.png
│       ├── test_results.csv
│       ├── vif_final.csv
│       └── weather_effects.png
├── shakib.png
└── README.md
```

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## How to Run

**Step 1. Install dependencies**
```bash
pip install pandas numpy scikit-learn statsmodels seaborn matplotlib scipy ucimlrepo
```

**Step 2. Add the dataset**

Place `hour.csv` (or the original `Bike-Sharing-Dataset.zip`) next to the script. If neither is found, the script downloads the dataset from UCI automatically.

**Step 3. Run the analysis**
```bash
python "Shakib Bike Rental Demand Prediction/bike_rental_prediction.py"
```

**Step 4. Collect the outputs**

All tables (`.csv`, `.md`) and figures (`.png`) are written to the `results/` folder.

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Paper Outline
`Abstract` → `Introduction` → `Related Work` → `Dataset Description` → `Preprocessing & Feature Engineering` → `Regression Model and Methodology` → `Experiments and Evaluation` → `Results and Baseline Comparisons` → `Discussion` → `Conclusion` → `References`

| | |
|:---|:---|
| **Target venues** | IEEE Intelligent Transportation Systems Conference (ITSC) · IEEE International Conference on Big Data |
| **Keywords** | `Bike-sharing demand` · `Multiple linear regression` · `Demand forecasting` · `Weather effects` |

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Citation
If you use this work or dataset, please cite the original dataset paper:

```bibtex
@article{fanaeet2014event,
  title   = {Event labeling combining ensemble detectors and background knowledge},
  author  = {Fanaee-T, Hadi and Gama, Joao},
  journal = {Progress in Artificial Intelligence},
  volume  = {2},
  pages   = {113--127},
  year    = {2014},
  publisher = {Springer}
}
```

<img width="100%" height="4" src="https://capsule-render.vercel.app/api?type=rect&color=gradient&customColorList=12,20,24&height=4&section=header" alt="divider" />

## Project Contributors

<p align="center">
  <img src="shakib.png" width="150" alt="Md. Shakib Hossan" /><br/>
  <b>Md. Shakib Hossan</b><br/>
  <img src="https://img.shields.io/badge/CSE303 EAST WEST UNIVERSITY-FF1E27?style=flat-square" alt="ID" /><br/>
  <sub>Team Member</sub>
</p>

<br/>

<p align="center">
  <i>If you find this project useful, consider giving it a star.</i>
</p>

<p align="center">
  <img src="https://capsule-render.vercel.app/api?type=waving&color=gradient&customColorList=12,20,24&height=120&section=footer" alt="footer" />
</p>
