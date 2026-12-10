# Red Wine Quality Prediction Using Machine Learning
# Dataset: UCI Machine Learning Repository - Red Wine Quality Dataset
# Target: quality (sensory quality score)
#
# Install required libraries if needed:
# pip install numpy pandas matplotlib seaborn scikit-learn

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.svm import SVR
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ------------------------------------------------------------
# 1. Set up libraries and random state
# ------------------------------------------------------------
sns.set_theme(style="whitegrid")
RANDOM_STATE = 42


# ------------------------------------------------------------
# 2. Load the red wine dataset
# ------------------------------------------------------------
DATA_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "wine-quality/winequality-red.csv"
)
df = pd.read_csv(DATA_URL, sep=";")

print("Dataset shape:", df.shape)
print("\nFirst five rows:")
print(df.head().to_string())


# ------------------------------------------------------------
# 3. Understand and inspect the dataset
# ------------------------------------------------------------
print("\nData types and non-null counts:")
df.info()

print("\nStatistical summary:")
print(df.describe().round(3).to_string())

print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\nDuplicate rows:", df.duplicated().sum())

print("\nQuality score counts:")
print(df["quality"].value_counts().sort_index().to_string())


# ------------------------------------------------------------
# 4. Exploratory Data Analysis (EDA)
# ------------------------------------------------------------
plt.figure(figsize=(7, 4))
sns.countplot(data=df, x="quality", color="firebrick")
plt.title("Distribution of Red Wine Quality Scores")
plt.tight_layout()
plt.show()

# Histograms of the dataset features
df.hist(figsize=(14, 10), bins=20, edgecolor="black")
plt.suptitle("Feature Distributions", y=1.02)
plt.tight_layout()
plt.show()

# Correlation heatmap
plt.figure(figsize=(12, 8))
sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0,
)
plt.title("Correlation Heatmap")
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 5. Separate features and target, then split the data
# ------------------------------------------------------------
X = df.drop(columns=["quality"])
y = df["quality"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Input features:", X.shape[1])


# ------------------------------------------------------------
# 6. Define the machine learning models
# ------------------------------------------------------------
models = {
    "Linear Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LinearRegression()),
    ]),
    "Ridge Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=1.0)),
    ]),
    "Decision Tree": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DecisionTreeRegressor(
            max_depth=5,
            random_state=RANDOM_STATE,
        )),
    ]),
    "Random Forest": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )),
    ]),
    "Support Vector Regression": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", SVR(C=10, epsilon=0.2)),
    ]),
    "Neural Network (MLP)": Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(64, 32),
            max_iter=1500,
            early_stopping=True,
            random_state=RANDOM_STATE,
        )),
    ]),
}

print("\nModels prepared:", list(models.keys()))


# ------------------------------------------------------------
# 7. Train and evaluate the models
# ------------------------------------------------------------
trained_models = {}
predictions = {}
rows = []

for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    trained_models[name] = model
    predictions[name] = pred

    rows.append({
        "Model": name,
        "MAE": mean_absolute_error(y_test, pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
        "R2": r2_score(y_test, pred),
    })

results_df = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
print("\nModel comparison (sorted by RMSE):")
print(results_df.round(4).to_string(index=False))


# ------------------------------------------------------------
# 8. Compare model performance with graphs
# ------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

sns.barplot(data=results_df, x="RMSE", y="Model", ax=axes[0], color="firebrick")
axes[0].set_title("RMSE (lower is better)")

sns.barplot(data=results_df, x="MAE", y="Model", ax=axes[1], color="steelblue")
axes[1].set_title("MAE (lower is better)")

sns.barplot(data=results_df, x="R2", y="Model", ax=axes[2], color="seagreen")
axes[2].set_title("R² (higher is better)")

plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 9. Five-fold cross-validation
# ------------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_rows = []

for name, model in models.items():
    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="r2",
        n_jobs=-1,
    )
    cv_rows.append({
        "Model": name,
        "Mean CV R2": scores.mean(),
        "Std CV R2": scores.std(),
    })

cv_results = pd.DataFrame(cv_rows).sort_values(
    "Mean CV R2", ascending=False
)
print("\nFive-fold cross-validation results:")
print(cv_results.round(4).to_string(index=False))


# ------------------------------------------------------------
# 10. Actual vs. predicted values for the best model
# ------------------------------------------------------------
best_name = results_df.iloc[0]["Model"]
best_model = trained_models[best_name]
best_pred = predictions[best_name]

print("\nBest model by test RMSE:", best_name)

plt.figure(figsize=(6, 6))
sns.scatterplot(x=y_test, y=best_pred, alpha=0.65, color="firebrick")
lo = min(y_test.min(), best_pred.min())
hi = max(y_test.max(), best_pred.max())
plt.plot([lo, hi], [lo, hi], "--", color="black", label="Ideal prediction")
plt.xlabel("Actual quality")
plt.ylabel("Predicted quality")
plt.title(f"Actual vs Predicted: {best_name}")
plt.legend()
plt.tight_layout()
plt.show()


# ------------------------------------------------------------
# 11. Feature importance and regression coefficients
# ------------------------------------------------------------
rf = trained_models["Random Forest"].named_steps["model"]
importance = pd.Series(
    rf.feature_importances_,
    index=X.columns,
).sort_values()

importance.plot(kind="barh", figsize=(8, 5), color="darkred")
plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.tight_layout()
plt.show()

lr = trained_models["Linear Regression"].named_steps["model"]
coefficients = pd.Series(
    lr.coef_,
    index=X.columns,
).sort_values()
print("\nLinear Regression coefficients (standardised inputs):")
print(coefficients.to_string())


# ------------------------------------------------------------
# 12. Predict the quality of a sample wine
# ------------------------------------------------------------
# These example measurements can be changed to test other inputs.
sample = X.median().to_frame().T
sample.loc[0, "fixed acidity"] = 7.4
sample.loc[0, "volatile acidity"] = 0.70
sample.loc[0, "citric acid"] = 0.00
sample.loc[0, "residual sugar"] = 1.9
sample.loc[0, "chlorides"] = 0.076
sample.loc[0, "free sulfur dioxide"] = 11
sample.loc[0, "total sulfur dioxide"] = 34
sample.loc[0, "density"] = 0.9978
sample.loc[0, "pH"] = 3.51
sample.loc[0, "sulphates"] = 0.56
sample.loc[0, "alcohol"] = 9.4

predicted_quality = best_model.predict(sample)[0]

print("\nInput measurements:")
print(sample.to_string(index=False))
print(f"Estimated quality score: {predicted_quality:.2f}")


# Dataset source: UCI Machine Learning Repository - Wine Quality Dataset
# https://archive.ics.uci.edu/dataset/186/wine+quality
# Original research: Cortez et al. (2009), Decision Support Systems, 47(4), 547-553.
# https://doi.org/10.1016/j.dss.2009.05.016
