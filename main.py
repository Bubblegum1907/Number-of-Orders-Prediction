import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from xgboost import XGBRegressor
import joblib

transactions = pd.read_csv("transaction_data.csv")
products = pd.read_csv("product.csv")
demographics = pd.read_csv("hh_demographic.csv")

SAMPLE_N = 300_000
if len(transactions) > SAMPLE_N:
    transactions = transactions.sample(n=SAMPLE_N, random_state=42).reset_index(drop=True)
else:
    transactions = transactions.sample(frac=1, random_state=42).reset_index(drop=True)

df = pd.merge(transactions, demographics, on="household_key", how="left")
df["DAY"] = pd.to_numeric(df["DAY"], errors="coerce")
df = df.sort_values(["household_key", "DAY"]).reset_index(drop=True)

grp = df.groupby("household_key")["QUANTITY"]
df["lag_1"] = grp.shift(1)
df["moving_avg_7"] = grp.shift(1).transform(lambda s: s.rolling(window=7, min_periods=1).mean())
df = df.dropna(subset=["lag_1"]).reset_index(drop=True)

df["day_of_week"] = (df["DAY"] % 7).astype(int)
df["day_of_year"] = (df["DAY"] % 365).astype(int)

categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()
categorical_cols = [c for c in categorical_cols if c not in ("household_key", "DAY")]
for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col].astype(str))

df.fillna(0, inplace=True)

X = df.drop(columns=["QUANTITY", "DAY", "household_key"])
y = df["QUANTITY"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

scaler = StandardScaler()
X_train_np = scaler.fit_transform(X_train.to_numpy())
X_test_np = scaler.transform(X_test.to_numpy())

models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(n_estimators=50, n_jobs=-1, random_state=42),  # fewer trees
    "XGBoost": XGBRegressor(n_estimators=50, learning_rate=0.05, n_jobs=-1, random_state=42, objective="reg:squarederror"),  # fewer trees
    "HistGB": HistGradientBoostingRegressor(max_iter=100, random_state=42),  # fewer boosting rounds
}

results = {}
for name, model in models.items():
    if name == "XGBoost":
        model.fit(X_train_np, y_train, eval_set=[(X_test_np, y_test)], verbose=False)
    else:
        model.fit(X_train_np, y_train)
    
    preds = model.predict(X_test_np)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    results[name] = {"RMSE": rmse, "MAE": mae, "R2": r2}
    print(f"{name} → RMSE: {rmse:.2f}, MAE: {mae:.2f}, R²: {r2:.2f}")

best_model_name = min(results, key=lambda x: results[x]["RMSE"])
best_model = models[best_model_name]
print(f"\nBest Model: {best_model_name}")

plt.figure(figsize=(12, 6))

step = 5
plt.plot(y_test.values[::step], label="Actual Orders", marker="o")
plt.plot(best_model.predict(X_test_np)[::step], label=f"Predicted ({best_model_name})", marker="x")
plt.legend()
plt.title("Actual vs Predicted Orders")
plt.show()

joblib.dump({"model": best_model, "scaler": scaler}, "order_predictor.pkl")
print("Model and scaler saved as order_predictor.pkl")
