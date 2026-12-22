"""
train_model.py
==============
AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM  -  Machine Learning part

What this file does (step by step, in simple words):
    1. Creates a synthetic (computer-made) dataset of 600 students.
    2. Saves the dataset as  student_performance.csv
    3. Cleans / preprocesses the data.
    4. Splits the data into a TRAINING set (80%) and a TESTING set (20%).
    5. Trains two models: Linear Regression and Random Forest Regressor.
    6. Evaluates both models with MAE, MSE, RMSE and R2.
    7. Compares the models and picks the best one.
    8. Saves the best model with Joblib as  model.pkl
    9. Saves metrics (metrics.json) and graphs (reports/*.png) used by the app and the PDF report.

Run it with:   python train_model.py
"""

import json
import os

import joblib
import matplotlib

matplotlib.use("Agg")  # no pop-up windows, just save the images
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_performance.csv")
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "metrics.json")
REPORT_DIR = os.path.join(BASE_DIR, "reports")

N_STUDENTS = 600          # at least 500 records are required
RANDOM_STATE = 42         # makes the results repeatable

FEATURES = ["study_hours", "attendance", "previous_marks", "assignment_marks"]
TARGET = "final_marks"


# ----------------------------------------------------------------------------
# Step 1: Generate the synthetic dataset
# ----------------------------------------------------------------------------
def generate_dataset(n=N_STUDENTS, seed=RANDOM_STATE):
    """Create a realistic fake dataset.

    The final marks are calculated from the four inputs using a formula plus
    some random noise. This imitates real life: study hours, attendance,
    previous marks and assignments all affect the final result, but not
    perfectly (so there is some randomness).
    """
    rng = np.random.default_rng(seed)

    study_hours = np.round(rng.uniform(0.5, 10, n), 1)
    attendance = np.round(np.clip(rng.normal(78, 14, n), 35, 100), 1)
    previous_marks = np.round(np.clip(rng.normal(60 + study_hours * 1.5, 14, n), 15, 100), 1)
    assignment_marks = np.round(
        np.clip(rng.normal(45 + attendance * 0.2 + study_hours * 1.8, 10, n), 10, 100), 1
    )

    noise = rng.normal(0, 4, n)
    # Slight non-linear bonus: students who study a lot AND attend regularly gain extra.
    bonus = 0.01 * study_hours * (attendance - 50)
    final_marks = (
        5
        + 2.0 * study_hours
        + 0.15 * attendance
        + 0.40 * previous_marks
        + 0.30 * assignment_marks
        + bonus
        + noise
    )
    final_marks = np.round(np.clip(final_marks, 0, 100), 1)

    df = pd.DataFrame(
        {
            "student_id": [f"STU{1000 + i}" for i in range(n)],
            "study_hours": study_hours,
            "attendance": attendance,
            "previous_marks": previous_marks,
            "assignment_marks": assignment_marks,
            "final_marks": final_marks,
        }
    )

    # Add a few missing values on purpose so that preprocessing is meaningful.
    for col in ["study_hours", "attendance", "previous_marks", "assignment_marks"]:
        idx = rng.choice(n, size=5, replace=False)
        df.loc[idx, col] = np.nan
    return df


# ----------------------------------------------------------------------------
# Step 2: Preprocessing
# ----------------------------------------------------------------------------
def preprocess(df):
    """Clean the data: remove duplicates, fill missing values, fix ranges."""
    df = df.drop_duplicates(subset="student_id").copy()
    for col in FEATURES:
        df[col] = df[col].fillna(df[col].median())  # median is safe against outliers
    df["study_hours"] = df["study_hours"].clip(0, 24)
    for col in ["attendance", "previous_marks", "assignment_marks", "final_marks"]:
        df[col] = df[col].clip(0, 100)
    return df.reset_index(drop=True)


# ----------------------------------------------------------------------------
# Step 3: Evaluation helper
# ----------------------------------------------------------------------------
def evaluate(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# ----------------------------------------------------------------------------
# Step 4: Graphs for the report / app
# ----------------------------------------------------------------------------
def save_graphs(df, results, y_test, preds, rf_pipeline):
    os.makedirs(REPORT_DIR, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Correlation heatmap
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(df[FEATURES + [TARGET]].corr(), annot=True, cmap="Blues", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "correlation_heatmap.png"), dpi=150)
    plt.close()

    # 2. Final marks distribution
    plt.figure(figsize=(7, 4.5))
    sns.histplot(df[TARGET], bins=25, kde=True, color="#4f46e5")
    plt.title("Distribution of Final Marks")
    plt.xlabel("Final Marks")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "marks_distribution.png"), dpi=150)
    plt.close()

    # 3. Study hours vs final marks
    plt.figure(figsize=(7, 4.5))
    sns.scatterplot(data=df, x="study_hours", y=TARGET, hue="attendance", palette="viridis")
    plt.title("Study Hours vs Final Marks")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "study_vs_marks.png"), dpi=150)
    plt.close()

    # 4. Model comparison bar chart
    names = list(results.keys())
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].bar(names, [results[n]["RMSE"] for n in names], color=["#38bdf8", "#4f46e5"])
    axes[0].set_title("RMSE (lower is better)")
    axes[1].bar(names, [results[n]["R2"] for n in names], color=["#38bdf8", "#4f46e5"])
    axes[1].set_title("R² Score (higher is better)")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "model_comparison.png"), dpi=150)
    plt.close()

    # 5. Actual vs Predicted
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, name, color in zip(axes, names, ["#38bdf8", "#4f46e5"]):
        ax.scatter(y_test, preds[name], alpha=0.6, color=color, edgecolor="white")
        lo, hi = float(y_test.min()), float(y_test.max())
        ax.plot([lo, hi], [lo, hi], "r--", label="Perfect prediction")
        ax.set_title(f"{name}: Actual vs Predicted")
        ax.set_xlabel("Actual Final Marks")
        ax.set_ylabel("Predicted Final Marks")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "actual_vs_predicted.png"), dpi=150)
    plt.close()

    # 6. Feature importance (Random Forest)
    rf = rf_pipeline.named_steps["model"]
    imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
    plt.figure(figsize=(7, 4))
    imp.plot(kind="barh", color="#4f46e5")
    plt.title("Feature Importance (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(REPORT_DIR, "feature_importance.png"), dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Main training pipeline
# ----------------------------------------------------------------------------
def main():
    print("=" * 60)
    print(" AI-BASED STUDENT PERFORMANCE PREDICTION SYSTEM - TRAINING")
    print("=" * 60)

    # 1. Dataset
    raw = generate_dataset()
    raw.to_csv(DATA_PATH, index=False)
    print(f"[1] Dataset created: {len(raw)} records -> {DATA_PATH}")
    print(f"    Missing values before cleaning: {int(raw.isna().sum().sum())}")

    # 2. Preprocessing
    df = preprocess(pd.read_csv(DATA_PATH))
    print(f"[2] Preprocessing done. Missing values now: {int(df.isna().sum().sum())}")

    # 3. Train / test split
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )
    print(f"[3] Split: {len(X_train)} training rows, {len(X_test)} testing rows")

    # 4. Models (StandardScaler + model inside one Pipeline)
    models = {
        "Linear Regression": Pipeline(
            [("scaler", StandardScaler()), ("model", LinearRegression())]
        ),
        "Random Forest": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("model", RandomForestRegressor(n_estimators=300, max_depth=12,
                                                random_state=RANDOM_STATE, n_jobs=-1)),
            ]
        ),
    }

    results, preds = {}, {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        preds[name] = pipe.predict(X_test)
        results[name] = evaluate(y_test, preds[name])
        print(f"[4] {name:18s} MAE={results[name]['MAE']:.3f}  MSE={results[name]['MSE']:.3f}  "
              f"RMSE={results[name]['RMSE']:.3f}  R2={results[name]['R2']:.4f}")

    # 5. Choose the best model (highest R2)
    best_name = max(results, key=lambda n: results[n]["R2"])
    print(f"[5] Best model: {best_name}")

    # 6. Save model + metrics
    joblib.dump(
        {"model": models[best_name], "model_name": best_name, "features": FEATURES},
        MODEL_PATH,
    )
    with open(METRICS_PATH, "w") as f:
        json.dump(
            {
                "best_model": best_name,
                "results": results,
                "train_rows": int(len(X_train)),
                "test_rows": int(len(X_test)),
                "total_rows": int(len(df)),
                "features": FEATURES,
            },
            f,
            indent=2,
        )
    print(f"[6] Model saved -> {MODEL_PATH}")

    # 7. Graphs
    save_graphs(df, results, y_test, preds, models["Random Forest"])
    print(f"[7] Graphs saved in -> {REPORT_DIR}")
    print("Training finished successfully.")


if __name__ == "__main__":
    main()
