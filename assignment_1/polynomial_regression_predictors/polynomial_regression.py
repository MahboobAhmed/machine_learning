# ==========================================================
# Q2: POLYNOMIAL REGRESSION WITH MULTIPLE PREDICTORS
# Dataset: California Housing
# ==========================================================
# Same dataset, train/test split and preprocessing as Q1.

import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Always work inside this script's folder, wherever it is run from
os.chdir(os.path.dirname(os.path.abspath(__file__)))

os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)


def heading(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def show(table):
    print(table.round(6).to_string(index=False))


# 1. LOAD DATASET (the cleaned CSV file produced by Q1)

CLEAN_FILE = "data/california_housing_clean.csv"

df = pd.read_csv(CLEAN_FILE)

heading("DATASET INFORMATION")
print("Source file:", CLEAN_FILE)
print("Shape:", df.shape)

target = "MedHouseVal"
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
            "Population", "AveOccup", "Latitude", "Longitude"]

X = df[features]
y = df[target]


# 2. TRAIN/TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)

heading("TRAIN/TEST SPLIT")
print("Training observations:", len(X_train))
print("Testing observations:", len(X_test))


# 3. PREPROCESSING (everything is fitted on the training data only)

# Missing values: fill with the training median
training_medians = X_train.median()
X_train = X_train.fillna(training_medians)
X_test = X_test.fillna(training_medians)

# Outliers: clip to the training IQR limits
Q1 = X_train.quantile(0.25)
Q3 = X_train.quantile(0.75)
IQR = Q3 - Q1
lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
X_train = X_train.clip(lower, upper, axis=1)
X_test = X_test.clip(lower, upper, axis=1)

# Scaling: standardize with the training mean and standard deviation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# 4. MODEL EVALUATION

def evaluate_model(y_true, predictions, p):
    """p is the number of predictors in the model."""
    n = len(y_true)
    r2 = r2_score(y_true, predictions)
    return {
        "MAE": mean_absolute_error(y_true, predictions),
        "RMSE": np.sqrt(mean_squared_error(y_true, predictions)),
        "R2": r2,
        "Adjusted R2": 1 - (1 - r2) * (n - 1) / (n - p - 1),
    }


# 5. POLYNOMIAL FEATURES, 5-FOLD CROSS-VALIDATION AND A MODEL FOR EACH DEGREE

# Degree 5 is included because the validation error is still
# falling at degree 4; it confirms that the minimum is at degree 4
degrees = [2, 3, 4, 5]

kf = KFold(n_splits=5, shuffle=True, random_state=42)
scoring = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}

polys = {}     # fitted PolynomialFeatures for each degree
models = {}    # fitted LinearRegression for each degree

count_rows = []
cv_rows = []
model_rows = []

for degree in degrees:
    # Polynomial features
    poly = PolynomialFeatures(degree=degree, include_bias=False)
    X_poly = poly.fit_transform(X_train_scaled)
    terms = poly.get_feature_names_out(features)
    # Interaction terms contain a space, e.g. "MedInc HouseAge"
    interactions = sum(" " in term for term in terms)

    count_rows.append({
        "Degree": degree,
        "Original Predictors": len(features),
        "Polynomial Features": len(terms),
        "Individual-Power Terms": len(terms) - interactions,
        "Interaction Terms": interactions,
    })

    # 5-fold cross-validation on the training data (the test data is not used)
    scores = cross_validate(
        make_pipeline(PolynomialFeatures(degree=degree, include_bias=False),
                      LinearRegression()),
        X_train_scaled, y_train, cv=kf, scoring=scoring,
    )
    folds = {
        "MAE": -scores["test_MAE"],
        "RMSE": -scores["test_RMSE"],
        "R2": scores["test_R2"],
    }
    cv_row = {"Degree": degree}
    for metric, values in folds.items():
        cv_row["Mean CV " + metric] = values.mean()
        cv_row["Std CV " + metric] = values.std()
    cv_rows.append(cv_row)

    # Model fitted on the whole training set
    model = LinearRegression().fit(X_poly, y_train)
    train = evaluate_model(y_train, model.predict(X_poly), len(terms))
    model_row = {"Degree": degree, "Predictors": len(terms)}
    model_row.update({"Train " + metric: value for metric, value in train.items()})
    model_row["Mean CV RMSE"] = cv_row["Mean CV RMSE"]
    model_rows.append(model_row)

    polys[degree] = poly
    models[degree] = model

polynomial_counts = pd.DataFrame(count_rows)
cv_results_df = pd.DataFrame(cv_rows)
degree_models_df = pd.DataFrame(model_rows)

heading("POLYNOMIAL FEATURE COUNTS")
show(polynomial_counts)

heading("5-FOLD CROSS-VALIDATION")
show(cv_results_df)

heading("POLYNOMIAL MODEL FOR EACH DEGREE")
show(degree_models_df)


# 6. SELECT THE DEGREE WITH THE LOWEST CROSS-VALIDATION RMSE

best_degree = int(cv_results_df.loc[cv_results_df["Mean CV RMSE"].idxmin(), "Degree"])

heading(f"SELECTED POLYNOMIAL DEGREE: {best_degree}")


# 7. FINAL MODEL

final_poly = polys[best_degree]
final_model = models[best_degree]
final_terms = final_poly.get_feature_names_out(features)

train_predictions = final_model.predict(final_poly.transform(X_train_scaled))
test_predictions = final_model.predict(final_poly.transform(X_test_scaled))

train_metrics = evaluate_model(y_train, train_predictions, len(final_terms))
test_metrics = evaluate_model(y_test, test_predictions, len(final_terms))

heading("FINAL POLYNOMIAL MODEL PERFORMANCE")
print("Polynomial degree:", best_degree)
print("Number of polynomial predictors:", len(final_terms))
print(pd.DataFrame({"Train": train_metrics, "Test": test_metrics}).round(6))

coefficient_table = pd.DataFrame({
    "Term": final_terms,
    "Coefficient": final_model.coef_,
})

heading("POLYNOMIAL COEFFICIENTS")
print("Intercept:", final_model.intercept_)
print(coefficient_table.round(8).to_string(index=False))

individual_terms = [term for term in final_terms if " " not in term]
interaction_terms = [term for term in final_terms if " " in term]

heading("INDIVIDUAL-POWER TERMS")
print(individual_terms)

heading("INTERACTION TERMS (first 30)")
print(interaction_terms[:30])
print("Total interaction terms:", len(interaction_terms))


# 8. VISUALIZATIONS

residuals = y_test - test_predictions

# Actual vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(y_test, test_predictions, alpha=0.35)
limits = [min(y_test.min(), test_predictions.min()),
          max(y_test.max(), test_predictions.max())]
plt.plot(limits, limits, color="red", linestyle="--")
plt.xlabel("Actual House Value")
plt.ylabel("Predicted House Value")
plt.title(f"Actual vs Predicted — Polynomial Degree {best_degree}")
plt.tight_layout()
plt.savefig("figures/polynomial_actual_vs_predicted.png", dpi=300)
plt.close()

# Residuals vs predicted
plt.figure(figsize=(8, 6))
plt.scatter(test_predictions, residuals, alpha=0.35)
plt.axhline(0, color="red", linestyle="--")
plt.xlabel("Predicted Values")
plt.ylabel("Residuals")
plt.title(f"Residuals vs Predicted — Polynomial Degree {best_degree}")
plt.tight_layout()
plt.savefig("figures/polynomial_residuals_vs_predicted.png", dpi=300)
plt.close()

# Training and validation error vs degree
plt.figure(figsize=(8, 6))
plt.plot(degrees, degree_models_df["Train RMSE"], marker="o", label="Training RMSE")
plt.plot(degrees, degree_models_df["Mean CV RMSE"], marker="o", label="5-Fold Validation RMSE")
plt.xlabel("Polynomial Degree")
plt.ylabel("RMSE")
plt.title("Training and Validation Error vs Polynomial Degree")
plt.xticks(degrees)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("figures/error_vs_degree.png", dpi=300)
plt.close()


# 9. COMPARE WITH MULTIPLE LINEAR REGRESSION

linear_model = LinearRegression().fit(X_train_scaled, y_train)
linear_metrics = evaluate_model(y_test, linear_model.predict(X_test_scaled), len(features))

comparison = pd.DataFrame([
    {"Model": "Multiple Linear Regression",
     **{"Test " + metric: value for metric, value in linear_metrics.items()}},
    {"Model": f"Polynomial Regression Degree {best_degree}",
     **{"Test " + metric: value for metric, value in test_metrics.items()}},
])

heading("LINEAR VS POLYNOMIAL REGRESSION")
show(comparison)


# 10. SAVE RESULTS

# polynomial_counts.to_csv("results/polynomial_feature_counts.csv", index=False)
# cv_results_df.to_csv("results/polynomial_cv_results.csv", index=False)
# degree_models_df.to_csv("results/polynomial_degree_models.csv", index=False)
# coefficient_table.to_csv("results/polynomial_coefficients.csv", index=False)
# comparison.to_csv("results/linear_vs_polynomial.csv", index=False)

heading("Q2 ANALYSIS COMPLETED")
