# ==========================================================
# Q1: MULTIPLE LINEAR REGRESSION
# Dataset: California Housing
# ==========================================================
# Problem: predict MedHouseVal (median house value, $100,000) of one census block group from 8 numerical predictors.
# Dataset: California Housing (1990 U.S. census, via scikit-learn fetch_california_housing): 20,640 block groups, 9 numerical variables.

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Always work inside this script's folder, wherever it is run from
os.chdir(os.path.dirname(os.path.abspath(__file__)))

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def heading(title):
    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)


# 1. LOAD DATASET (from Excel)

os.makedirs("data", exist_ok=True)
RAW_FILE = "data/california_housing.csv"
CLEAN_FILE = "data/california_housing_clean.csv"

# Save the dataset to CSV once, then always read it from the CSV file
if not os.path.exists(RAW_FILE):
    fetch_california_housing(as_frame=True).frame.to_csv(RAW_FILE, index=False)

df = pd.read_csv(RAW_FILE)

target = "MedHouseVal"
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

heading("DATASET INFORMATION")
print("Source file:", RAW_FILE)
print("Shape:", df.shape)
print(df.head())


# 2. INITIAL EXAMINATION

heading("DATA TYPES")
print(df.dtypes)

heading("MISSING VALUES")
print(df.isnull().sum())
print("Total missing values:", df.isnull().sum().sum())

heading("DUPLICATE RECORDS")
print("Number of duplicate records:", df.duplicated().sum())

heading("DESCRIPTIVE STATISTICS")
print(df.describe())


# 2b. DATA CLEANING

rows_before = len(df)

# Keep only the expected columns and force them to numeric
# (any text or bad entries in the CSV file become NaN)
df = df[features + [target]].apply(pd.to_numeric, errors="coerce")

# Remove exact duplicate rows
df = df.drop_duplicates()

# Rows with a missing target cannot be used for training
df = df.dropna(subset=[target])

# Remove impossible values (counts and averages must be positive)
positive_cols = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                 "Population", "AveOccup", target]
df = df[~(df[positive_cols] <= 0).any(axis=1)]

# Remove rows outside California's geographic range
df = df[df["Latitude"].between(32, 42) & df["Longitude"].between(-125, -114)]

# Remove capped target values (MedHouseVal is censored at 5.00001 = $500,001)
capped = (df[target] >= 5.0).sum()
df = df[df[target] < 5.0]

df = df.reset_index(drop=True)
df.to_csv(CLEAN_FILE, index=False)

heading("DATA CLEANING SUMMARY")
print("Rows before cleaning:", rows_before)
print("Capped target rows removed:", capped)
print("Rows after cleaning:", len(df))
print("Rows removed in total:", rows_before - len(df))
print("Remaining missing values (filled after the split):", df.isnull().sum().sum())
print("Cleaned data saved to:", CLEAN_FILE)

X = df[features]
y = df[target]


# 3. OUTLIER DETECTION USING IQR

def iqr_bounds(data):
    """Lower and upper limits: Q1 - 1.5 IQR and Q3 + 1.5 IQR."""
    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)
    IQR = Q3 - Q1
    return Q1 - 1.5 * IQR, Q3 + 1.5 * IQR


lower, upper = iqr_bounds(X)
outlier_count = ((X < lower) | (X > upper)).sum()

outlier_results = pd.DataFrame({
    "Variable": features,
    "Lower Bound": lower.values,
    "Upper Bound": upper.values,
    "Outliers": outlier_count.values,
    "Percentage": outlier_count.values / len(X) * 100,
})

heading("POTENTIAL OUTLIERS")
print(outlier_results[["Variable", "Outliers", "Percentage"]].to_string(index=False))


# 4. TRAIN/TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

heading("TRAIN/TEST SPLIT")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))


# 5. PREPROCESSING

# Missing values: fill with the training median
training_medians = X_train.median()
X_train = X_train.fillna(training_medians)
X_test = X_test.fillna(training_medians)

# Outliers: clip to the training IQR limits
lower, upper = iqr_bounds(X_train)
X_train = X_train.clip(lower, upper, axis=1)
X_test = X_test.clip(lower, upper, axis=1)

# Scaling: standardize with the training mean and standard deviation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


def add_intercept(X):
    """Add a column of ones in front of X."""
    return np.column_stack((np.ones(len(X)), X))


Xtr = add_intercept(X_train_scaled)
Xte = add_intercept(X_test_scaled)
ytr = y_train.to_numpy()
yte = y_test.to_numpy()


# 6. MULTICOLLINEARITY

# Correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(X.corr(), annot=True, cmap="coolwarm", center=0, fmt=".2f")
plt.title("Correlation Matrix of Predictors")
plt.tight_layout()
plt.savefig("figures/correlation_matrix.png", dpi=300)
plt.close()

# Variance inflation factor
vif_results = pd.DataFrame({
    "Variable": features,
    "VIF": [variance_inflation_factor(X_train_scaled, i)
            for i in range(len(features))],
})

heading("VARIANCE INFLATION FACTOR")
print(vif_results.to_string(index=False))

# Condition number and singular values
print("\nCondition Number:", np.linalg.cond(Xtr))

heading("SINGULAR VALUES")
print(np.linalg.svd(Xtr, compute_uv=False))


# 7. THREE WAYS TO SOLVE THE REGRESSION

def normal_equation(X, y):
    """Solve (X'X) beta = X'y."""
    return np.linalg.solve(X.T @ X, X.T @ y)


def qr_regression(X, y):
    """X = QR, then solve R beta = Q'y."""
    Q, R = np.linalg.qr(X)
    return np.linalg.solve(R, Q.T @ y)


def svd_regression(X, y):
    """X = U S V', then beta = V (1/S) U'y."""
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    tolerance = np.finfo(float).eps * max(X.shape) * s[0]
    s_inverse = np.where(s > tolerance, 1 / s, 0)    # ignore tiny singular values
    return Vt.T @ (s_inverse * (U.T @ y))


methods = {
    "Normal Equation": normal_equation,
    "QR Decomposition": qr_regression,
    "SVD": svd_regression,
}

# Coefficients from each method (scaled predictors)
betas = {name: solve(Xtr, ytr) for name, solve in methods.items()}

coefficient_table = pd.DataFrame(betas, index=["Intercept"] + features)

heading("REGRESSION COEFFICIENTS")
print(coefficient_table.round(8))


# 8. MODEL EVALUATION

p = len(features)    # number of predictors


def evaluate_model(y_true, predictions):
    n = len(y_true)
    r2 = r2_score(y_true, predictions)
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2,
        "Adjusted R2": 1 - (1 - r2) * (n - 1) / (n - p - 1),
    }


results = []

for name, beta in betas.items():
    train = evaluate_model(ytr, Xtr @ beta)
    test = evaluate_model(yte, Xte @ beta)
    row = {"Method": name}
    row.update({"Train " + metric: value for metric, value in train.items()})
    row.update({"Test " + metric: value for metric, value in test.items()})
    results.append(row)

results_df = pd.DataFrame(results)

heading("MODEL PERFORMANCE")
print(results_df.round(6).to_string(index=False))


# 9. VISUALIZATIONS (SVD predictions on the test set)

predicted = Xte @ betas["SVD"]
residuals = yte - predicted

# Actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(yte, predicted, alpha=0.4)
limits = [min(yte.min(), predicted.min()), max(yte.max(), predicted.max())]
plt.plot(limits, limits, color="red", linestyle="--")
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title("Actual vs Predicted Values")
plt.tight_layout()
plt.savefig("figures/actual_vs_predicted.png", dpi=300)
plt.close()

# Residuals vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(predicted, residuals, alpha=0.4)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title("Residuals vs Predicted Values")
plt.tight_layout()
plt.savefig("figures/residuals_vs_predicted.png", dpi=300)
plt.close()

# Residual distribution
plt.figure(figsize=(8, 6))
sns.histplot(residuals, bins=40, kde=True)
plt.axvline(0, color="red", linestyle="--")
plt.xlabel("Residual")
plt.ylabel("Frequency")
plt.title("Residual Distribution")
plt.tight_layout()
plt.savefig("figures/residual_distribution.png", dpi=300)
plt.close()


# 10. COMPARISON OF THE METHODS

heading("MAXIMUM COEFFICIENT DIFFERENCES")

for a, b in [("Normal Equation", "QR Decomposition"),
             ("Normal Equation", "SVD"),
             ("QR Decomposition", "SVD")]:
    print(a, "vs", b + ":", np.max(np.abs(betas[a] - betas[b])))

# Sensitivity to scaling: fit the same methods on the UNSCALED predictors
# (after imputation and clipping, before standardization)
Xtr_raw = add_intercept(X_train)
Xte_raw = add_intercept(X_test)

scaling = []

for name, solve in methods.items():
    scaled_predictions = Xte @ betas[name]
    raw_predictions = Xte_raw @ solve(Xtr_raw, ytr)
    scaling.append({
        "Method": name,
        "Test RMSE (scaled)": evaluate_model(yte, scaled_predictions)["RMSE"],
        "Test RMSE (unscaled)": evaluate_model(yte, raw_predictions)["RMSE"],
        "Max Prediction Difference": np.max(np.abs(raw_predictions - scaled_predictions)),
    })

scaling_results = pd.DataFrame(scaling)

heading("SENSITIVITY TO SCALING")
print(scaling_results.to_string(index=False))
print("\nCondition number of X (scaled):", np.linalg.cond(Xtr))
print("Condition number of X (unscaled):", np.linalg.cond(Xtr_raw))
print("Condition number of X'X (scaled):", np.linalg.cond(Xtr.T @ Xtr))
print("Condition number of X'X (unscaled):", np.linalg.cond(Xtr_raw.T @ Xtr_raw))


# 11. SAVE RESULTS

# results_df.to_csv("results/model_results.csv", index=False)
# coefficient_table.to_csv("results/coefficients.csv", index_label="Variable")
# vif_results.to_csv("results/vif_results.csv", index=False)
# outlier_results.to_csv("results/outlier_results.csv", index=False)
# scaling_results.to_csv("results/scaling_results.csv", index=False)

heading("ANALYSIS COMPLETED")
print("Tables saved in results/ and figures saved in figures/")
