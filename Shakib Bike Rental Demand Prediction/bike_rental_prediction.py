import glob
import os
import warnings
import zipfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

SEED = 42
VIF_THRESHOLD = 10.0
PROTECTED = ["workingday", "hr", "temp"]
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "results")
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)


def load_data():
    csv_path = os.path.join(BASE_DIR, "hour.csv")
    if os.path.exists(csv_path):
        return pd.read_csv(csv_path)
    for path in glob.glob(os.path.join(BASE_DIR, "*.zip")):
        with zipfile.ZipFile(path) as archive:
            names = [n for n in archive.namelist() if n.endswith("hour.csv")]
            if names:
                with archive.open(names[0]) as handle:
                    return pd.read_csv(handle)
    from ucimlrepo import fetch_ucirepo
    data = fetch_ucirepo(id=275)
    return pd.concat([data.data.features, data.data.targets], axis=1)


def prepare(df):
    df = df.copy()
    df["dteday"] = pd.to_datetime(df["dteday"])
    df = df.sort_values(["dteday", "hr"]).reset_index(drop=True)
    df["year"] = df["dteday"].dt.year
    df["temp"] = df["temp"] * 41
    df["atemp"] = df["atemp"] * 50
    df["hum"] = df["hum"] * 100
    df["windspeed"] = df["windspeed"] * 67
    df["weekend"] = df["weekday"].isin([0, 6]).astype(int)
    df["peak_morning"] = df["hr"].between(7, 9).astype(int)
    df["peak_evening"] = df["hr"].between(17, 19).astype(int)
    drop = [c for c in ["instant", "casual", "registered"] if c in df.columns]
    return df.drop(columns=drop)


def build_matrix(df):
    columns = ["mnth", "hr", "holiday", "workingday", "temp", "atemp", "hum", "windspeed",
               "weekend", "peak_morning", "peak_evening", "season", "weekday", "weathersit"]
    x = pd.get_dummies(df[columns], columns=["season", "weekday", "weathersit"],
                       drop_first=True, dtype=float)
    return x.astype(float)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, name), dpi=150)
    plt.close()


def explore(df):
    print("Shape:", df.shape)
    print("Period:", df["dteday"].min().date(), "to", df["dteday"].max().date())
    print("Missing values:", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print(df["cnt"].describe().round(2))
    q1, q3 = df["cnt"].quantile([0.25, 0.75])
    upper = q3 + 1.5 * (q3 - q1)
    outliers = int((df["cnt"] > upper).sum())
    print(f"IQR outliers in cnt: {outliers} ({outliers / len(df):.2%}), upper fence = {upper:.1f}")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    df["cnt"].plot.hist(bins=50, ax=axes[0], color="tab:blue")
    axes[0].set_title("Hourly rentals (cnt)")
    axes[0].set_xlabel("Rentals per hour")
    np.log1p(df["cnt"]).plot.hist(bins=50, ax=axes[1], color="tab:orange")
    axes[1].set_title("log(1 + cnt)")
    axes[1].set_xlabel("log(1 + rentals)")
    save_fig("target_distribution.png")

    profile = df.groupby(["hr", "workingday"])["cnt"].mean().unstack()
    profile.columns = ["Non-working day", "Working day"]
    profile.plot(marker="o", figsize=(8, 5), title="Average hourly demand by day type")
    plt.xlabel("Hour of day")
    plt.ylabel("Average rentals")
    plt.xticks(range(0, 24, 2))
    save_fig("hourly_profile.png")

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    temp_bins = pd.cut(df["temp"], 8)
    df.groupby(temp_bins, observed=False)["cnt"].mean().plot.bar(ax=axes[0], color="tab:red")
    axes[0].set_xticklabels([f"{i.mid:.0f}" for i in df.groupby(temp_bins, observed=False)["cnt"].mean().index],
                            rotation=0)
    axes[0].set_title("Demand by temperature")
    axes[0].set_xlabel("Temperature (C, bin midpoint)")
    axes[0].set_ylabel("Average rentals")
    df.groupby("season")["cnt"].mean().rename({1: "Spring", 2: "Summer", 3: "Fall", 4: "Winter"}).plot.bar(
        ax=axes[1], color="tab:green")
    axes[1].set_title("Demand by season")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=0)
    df.groupby("weathersit")["cnt"].mean().rename(
        {1: "Clear", 2: "Mist", 3: "Light rain/snow", 4: "Heavy rain/snow"}).plot.bar(
        ax=axes[2], color="tab:purple")
    axes[2].set_title("Demand by weather situation")
    axes[2].set_xlabel("")
    axes[2].tick_params(axis="x", rotation=15)
    save_fig("weather_effects.png")


def vif_table(x):
    xc = sm.add_constant(x, has_constant="add")
    with np.errstate(all="ignore"):
        values = [variance_inflation_factor(xc.values, i) for i in range(1, xc.shape[1])]
    return pd.Series(values, index=x.columns).fillna(np.inf)


def reduce_vif(x):
    columns = list(x.columns)
    removed = []
    while True:
        vif = vif_table(x[columns])
        candidates = vif.drop(labels=[c for c in PROTECTED if c in vif.index])
        if candidates.empty or candidates.max() <= VIF_THRESHOLD:
            break
        worst = candidates.idxmax()
        columns.remove(worst)
        removed.append(worst)
    return columns, removed


def select_features(x_train, y_train):
    numeric = ["hr", "mnth", "temp", "atemp", "hum", "windspeed", "holiday", "workingday",
               "weekend", "peak_morning", "peak_evening"]
    data = x_train[numeric].assign(cnt=y_train.values)
    corr = data.corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation matrix (training data, 2011)")
    save_fig("correlation_heatmap.png")
    pairs = [(a, b, round(float(corr.loc[a, b]), 3)) for i, a in enumerate(numeric) for b in numeric[i + 1:]
             if abs(corr.loc[a, b]) > 0.8]
    print("Highly correlated predictor pairs (|r| > 0.8):", pairs)

    initial_vif = vif_table(x_train)
    columns, removed = reduce_vif(x_train)
    print("Removed by VIF filter:", removed)
    print(f"Features kept: {len(columns)} of {x_train.shape[1]}")

    scaler = StandardScaler().fit(x_train[columns])
    lasso = LassoCV(cv=TimeSeriesSplit(5), max_iter=50000, random_state=SEED)
    lasso.fit(scaler.transform(x_train[columns]), y_train)
    lasso_coef = pd.Series(lasso.coef_, index=columns)
    print("LASSO alpha:", round(float(lasso.alpha_), 4))
    print("Zeroed by LASSO:", list(lasso_coef[lasso_coef == 0].index))

    table = pd.DataFrame({
        "corr_with_cnt": x_train.apply(lambda c: np.corrcoef(c, y_train)[0, 1] if c.std() > 0 else 0.0),
        "initial_vif": initial_vif,
        "kept_after_vif": [c in columns for c in x_train.columns],
        "lasso_coef": lasso_coef.reindex(x_train.columns),
    })
    table.sort_values("corr_with_cnt", key=abs, ascending=False).to_csv(
        os.path.join(OUT_DIR, "feature_selection.csv"))
    vif_table(x_train[columns]).rename("final_vif").to_csv(os.path.join(OUT_DIR, "vif_final.csv"))
    return columns


def add_poly(x):
    x = x.copy()
    x["temp_sq"] = x["temp"] ** 2
    x["temp_cu"] = x["temp"] ** 3
    return x


def add_interactions(x):
    x = x.copy()
    for column in ["hr", "peak_morning", "peak_evening"]:
        if column in x.columns:
            x[f"workingday*{column}"] = x["workingday"] * x[column]
    return x


def metrics(y_true, pred):
    return {"RMSE": float(np.sqrt(mean_squared_error(y_true, pred))),
            "MAE": float(mean_absolute_error(y_true, pred)),
            "R2": float(r2_score(y_true, pred))}


def cv_summary(model, x, y):
    scoring = {"rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2"}
    scores = cross_validate(model, x, y, cv=TimeSeriesSplit(5), scoring=scoring, n_jobs=1)
    return {"RMSE": f"{-scores['test_rmse'].mean():.2f} +/- {scores['test_rmse'].std():.2f}",
            "MAE": f"{-scores['test_mae'].mean():.2f} +/- {scores['test_mae'].std():.2f}",
            "R2": f"{scores['test_r2'].mean():.4f} +/- {scores['test_r2'].std():.4f}"}


def markdown_table(df):
    header = "| Model | " + " | ".join(df.columns) + " |"
    divider = "|:---|" + ":---:|" * len(df.columns)
    rows = ["| " + str(i) + " | " + " | ".join(str(v) for v in r) + " |" for i, r in df.iterrows()]
    return "\n".join([header, divider] + rows)


def main():
    df = prepare(load_data())
    explore(df)

    x_all = build_matrix(df)
    train_mask = (df["year"] == 2011).values
    test_mask = (df["year"] == 2012).values
    x_train, x_test = x_all[train_mask], x_all[test_mask]
    y_train, y_test = df.loc[train_mask, "cnt"], df.loc[test_mask, "cnt"]
    print(f"\nChronological split: train 2011 = {len(x_train)} rows, test 2012 = {len(x_test)} rows")

    features = select_features(x_train, y_train)

    def base(x):
        return x[features]

    def temp_only(x):
        return x[["temp"]]

    def poly(x):
        return add_poly(x[features])

    def inter(x):
        return add_interactions(x[features])

    def full(x):
        return add_interactions(add_poly(x[features]))

    alphas = np.logspace(-3, 3, 25)
    specs = [
        ("Mean baseline", DummyRegressor(strategy="mean"), base),
        ("Simple LR (temp only)", LinearRegression(), temp_only),
        ("OLS", LinearRegression(), base),
        ("Ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=alphas, cv=TimeSeriesSplit(5))), base),
        ("LASSO", make_pipeline(StandardScaler(), LassoCV(cv=TimeSeriesSplit(5), max_iter=50000,
                                                          random_state=SEED)), base),
        ("OLS + polynomial temp", LinearRegression(), poly),
        ("OLS + interactions", LinearRegression(), inter),
        ("OLS + poly + interactions", LinearRegression(), full),
        ("OLS log(cnt)", TransformedTargetRegressor(regressor=LinearRegression(), func=np.log1p,
                                                    inverse_func=np.expm1), base),
        ("Decision Tree", DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=SEED), base),
        ("Random Forest", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=SEED,
                                                n_jobs=-1), base),
    ]

    test_rows, cv_rows, predictions, fitted = {}, {}, {}, {}
    for name, model, transform in specs:
        xtr, xte = transform(x_train), transform(x_test)
        model.fit(xtr, y_train)
        pred = model.predict(xte)
        test_rows[name] = metrics(y_test, pred)
        cv_rows[name] = cv_summary(model, xtr, y_train)
        predictions[name], fitted[name] = pred, model
        print(f"done: {name}")

    test_table = pd.DataFrame(test_rows).T.round(4)
    cv_table = pd.DataFrame(cv_rows).T
    test_table.to_csv(os.path.join(OUT_DIR, "test_results.csv"))
    cv_table.to_csv(os.path.join(OUT_DIR, "cv_results.csv"))
    with open(os.path.join(OUT_DIR, "results_tables.md"), "w") as handle:
        handle.write("### Held-out test set (2012)\n\n" + markdown_table(test_table.round(2).astype(str)) + "\n\n")
        handle.write("### Time-series cross-validation (2011)\n\n" + markdown_table(cv_table) + "\n")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)
    print("\nTest set results (train 2011, test 2012)")
    print(test_table)
    print("\nTime-series 5-fold cross-validation (2011 only)")
    print(cv_table)

    plt.figure(figsize=(8, 5))
    test_table["RMSE"].sort_values(ascending=False).plot.barh(color="tab:blue")
    plt.xlabel("Test RMSE (rentals per hour)")
    plt.title("Model comparison on 2012 data")
    save_fig("model_comparison.png")

    window = 336
    plt.figure(figsize=(12, 5))
    plt.plot(y_test.values[:window], label="Actual", color="black", linewidth=1.5)
    plt.plot(predictions["OLS"][:window], label="OLS", color="tab:blue", alpha=0.8)
    plt.plot(predictions["Random Forest"][:window], label="Random Forest", color="tab:red", alpha=0.8)
    plt.xlabel("Hours since 2012-01-01")
    plt.ylabel("Rentals per hour")
    plt.title("Predicted vs. actual demand (first two weeks of 2012)")
    plt.legend()
    save_fig("predicted_vs_actual.png")

    xc_train = sm.add_constant(x_train[features], has_constant="add")
    ols = sm.OLS(y_train, xc_train).fit()
    print("\nOLS overall significance (training set)")
    print(f"F-statistic = {ols.fvalue:.2f}, p-value = {ols.f_pvalue:.4g}")
    print(f"R-squared = {ols.rsquared:.4f}, adjusted R-squared = {ols.rsquared_adj:.4f}")

    z_train = (x_train[features] - x_train[features].mean()) / x_train[features].std().replace(0, 1)
    ols_z = sm.OLS(y_train, sm.add_constant(z_train, has_constant="add")).fit()
    ci = ols.conf_int()
    coefficients = pd.DataFrame({
        "coefficient": ols.params, "std_error": ols.bse, "p_value": ols.pvalues,
        "ci_lower": ci[0], "ci_upper": ci[1], "std_coefficient": ols_z.params,
    })
    coefficients.to_csv(os.path.join(OUT_DIR, "coefficients.csv"))
    print("\nSignificant predictors (p < 0.05), sorted by standardized effect")
    significant = coefficients.drop(index="const")
    significant = significant[significant["p_value"] < 0.05]
    print(significant.reindex(significant["std_coefficient"].abs().sort_values(ascending=False).index)
          .head(12).round(4))

    zci = ols_z.conf_int().drop(index="const")
    zcoef = ols_z.params.drop(index="const")
    top = zcoef.abs().sort_values(ascending=False).head(15).index
    order = zcoef[top].sort_values().index
    plt.figure(figsize=(8, 7))
    plt.barh(order, zcoef[order], xerr=[zcoef[order] - zci.loc[order, 0], zci.loc[order, 1] - zcoef[order]],
             color=["tab:green" if v < 0 else "tab:red" for v in zcoef[order]], capsize=3)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.xlabel("Standardized coefficient (rentals per 1 SD, 95% CI)")
    plt.title("Top OLS coefficients (red: increases demand, green: decreases demand)")
    save_fig("coefficients.png")

    residuals = y_test.values - predictions["OLS"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].scatter(predictions["OLS"], residuals, s=4, alpha=0.3)
    axes[0].axhline(0, color="red")
    axes[0].set_xlabel("Fitted values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs. fitted (test set)")
    axes[1].hist(residuals, bins=60, color="tab:blue")
    axes[1].set_xlabel("Residual")
    axes[1].set_title("Residual distribution")
    stats.probplot(residuals, dist="norm", plot=axes[2])
    axes[2].set_title("Normal Q-Q plot")
    save_fig("residual_analysis.png")
    print(f"\nOLS test residuals: mean = {residuals.mean():.2f}, std = {residuals.std():.2f}, "
          f"skewness = {stats.skew(residuals):.2f}")

    lasso_model = fitted["LASSO"][-1]
    ridge_model = fitted["Ridge"][-1]
    print(f"Selected Ridge alpha = {ridge_model.alpha_:.4g}, LASSO alpha = {lasso_model.alpha_:.4g}")
    print(f"\nAll tables and figures saved in: {OUT_DIR}")


if __name__ == "__main__":
    main()
