"""Week 3: Weekly order-demand forecasting."""

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 1. Load the CSV from the same folder as this script.
ROOT = Path(__file__).resolve().parent
raw = pd.read_csv(ROOT / "olist_orders_dataset(1).csv")

# 2. Clean order IDs and purchase dates.
raw["purchase"] = pd.to_datetime(
    raw["order_purchase_timestamp"], errors="coerce"
)
clean = raw.dropna(subset=["order_id", "purchase"])
clean = clean.drop_duplicates("order_id")

# 3. Count unique orders in complete Monday-Sunday weeks.
# Demand includes all orders placed, regardless of final status.
start = pd.Timestamp("2017-01-02")
end = pd.Timestamp("2018-08-20")

orders = clean[
    (clean["purchase"] >= start) & (clean["purchase"] < end)
].copy()

weekly = (
    orders.set_index("purchase")
    .resample("W-MON", label="left", closed="left")
    .size()
    .astype(float)
)

weeks = pd.date_range(
    start, end - pd.Timedelta(days=7), freq="W-MON"
)
weekly = weekly.reindex(weeks, fill_value=0)

# 4. Build features using only weeks before the forecast week.
def features(date, history):
    return [
        history[-1],
        history[-2],
        history[-4],
        np.mean(history[-4:]),
        np.sin(2 * np.pi * date.day_of_year / 365.25),
        np.cos(2 * np.pi * date.day_of_year / 365.25),
    ]


X, y = [], []

for i in range(4, len(weekly)):
    history = weekly.iloc[:i].tolist()
    X.append(features(weekly.index[i], history))
    y.append(weekly.iloc[i])

X, y = np.array(X), np.array(y)

# 5. Train on older weeks. Reserve the last 8 weeks for testing.
horizon = 8
model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
model.fit(X[:-horizon], y[:-horizon])

# 6. Forecast all 8 weeks without using actual test-week orders.
# Each new prediction becomes part of the next week's history.
history = weekly.iloc[:-horizon].tolist()
base_history = history.copy()
pred, baseline = [], []

for date in weekly.index[-horizon:]:
    p = max(0.0, float(model.predict([features(date, history)])[0]))
    b = float(np.mean(base_history[-4:]))

    pred.append(p)
    baseline.append(b)
    history.append(p)
    base_history.append(b)

# 7. Compare predictions with actual order counts.
actual = weekly.iloc[-horizon:].to_numpy()

results = pd.DataFrame({
    "week": weekly.index[-horizon:],
    "actual": actual,
    "ridge": pred,
    "baseline": baseline,
})

results["ridge_error"] = results["ridge"] - results["actual"]
results["baseline_error"] = results["baseline"] - results["actual"]
results.to_csv(ROOT / "week3_predictions.csv", index=False)


def metrics(predictions):
    mae = mean_absolute_error(actual, predictions)
    rmse = np.sqrt(mean_squared_error(actual, predictions))
    return mae, rmse


ridge_mae, ridge_rmse = metrics(pred)
base_mae, base_rmse = metrics(baseline)

print("Rows: raw / clean / selected:", len(raw), len(clean), len(orders))
print("Total weeks:", len(weekly))
print("Training examples:", len(y) - horizon)
print("Test weeks:", horizon)
print(f"Ridge    MAE: {ridge_mae:.2f}  RMSE: {ridge_rmse:.2f}")
print(f"Baseline MAE: {base_mae:.2f}  RMSE: {base_rmse:.2f}")
print(results.to_string(index=False))

# 8. Save the historical demand chart.
plt.figure(figsize=(9, 4))
plt.plot(weekly.index, weekly.values, label="Weekly orders")
plt.axvline(weekly.index[-horizon], linestyle="--", label="Test starts")
plt.ylabel("Orders")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / "week3_history.png", dpi=160)
plt.close()

# 9. Save the actual-versus-predicted chart.
plt.figure(figsize=(9, 4))
plt.plot(results["week"], actual, "o-", label="Actual")
plt.plot(results["week"], pred, "o-", label="Ridge")
plt.plot(results["week"], baseline, "o--", label="4-week average")
plt.ylabel("Orders")
plt.legend()
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(ROOT / "week3_forecast.png", dpi=160)
plt.close()