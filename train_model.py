# ==========================================
#       SCAMSHIELD AI MODEL TRAINING
#   (website model - URL based features)
# ==========================================

import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

print("\n==========================================")
print("       SCAMSHIELD AI MODEL TRAINING")
print("==========================================")

# Only features that can be worked out from the URL text itself.
# The other 20 dataset features (domain age, traffic, page rank ...)
# need live website data, so the model does not use them.
URL_FEATURES = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "having_Sub_Domain",
    "SSLfinal_State",
    "HTTPS_token",
    "port"
]

# Step 1: locate dataset

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = "cleaned_phishing_dataset.csv"

matches = list(BASE_DIR.rglob(DATA_FILE))

if not matches:
    raise FileNotFoundError(
        "Dataset not found! Please check cleaned_phishing_dataset.csv"
    )

DATA_PATH = matches[0]

print("\nDataset Found:", DATA_PATH)

# Step 2: load dataset

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

# Step 3: features and target

X = df[URL_FEATURES].apply(pd.to_numeric, errors="coerce")
y = pd.to_numeric(df["Result"], errors="coerce")

valid_rows = X.notna().all(axis=1) & y.notna()

X = X.loc[valid_rows]
y = y.loc[valid_rows]

print("Features used:", len(URL_FEATURES))

# Step 4: train / test split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples:", len(X_train))
print("Testing Samples:", len(X_test))

# Step 5: compare several models, keep the best

candidates = {
    "Random Forest": RandomForestClassifier(
        n_estimators=200, max_depth=15,
        random_state=42, class_weight="balanced"
    ),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=8, random_state=42, class_weight="balanced"
    ),
    "Logistic Regression": LogisticRegression(
        max_iter=2000, class_weight="balanced"
    ),
}

comparison = []
fitted = {}

print("\nComparing models (5-fold cross-validation on training data)...")

for name, candidate in candidates.items():

    cv_acc = cross_val_score(
        candidate, X_train, y_train, cv=5, scoring="accuracy"
    ).mean()

    candidate.fit(X_train, y_train)
    pred = candidate.predict(X_test)

    comparison.append({
        "name": name,
        "cv_score": round(float(cv_acc), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, pos_label=-1, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, pred, pos_label=-1, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test, pred, pos_label=-1, zero_division=0)), 4),
    })

    fitted[name] = candidate

    print(f"  {name:<22} CV accuracy {cv_acc:.3f} | test accuracy {comparison[-1]['accuracy']:.3f}")

# Best = highest cross-validated accuracy (never chosen on the test set)
best = max(comparison, key=lambda row: row["cv_score"])
model = fitted[best["name"]]

print("\nSelected model:", best["name"])

# Step 6: evaluation

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label=-1, zero_division=0)
recall = recall_score(y_test, y_pred, pos_label=-1, zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label=-1, zero_division=0)

cv_accuracy = best["cv_score"]

matrix = confusion_matrix(y_test, y_pred, labels=[-1, 1])

print("\n==========================================")
print("          MODEL EVALUATION")
print("==========================================")

print(f"\nAccuracy        : {accuracy * 100:.2f}%")
print(f"Precision       : {precision * 100:.2f}%")
print(f"Recall          : {recall * 100:.2f}%")
print(f"F1 Score        : {f1 * 100:.2f}%")
print(f"5-fold CV Acc.  : {cv_accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix (rows = actual, cols = predicted; -1, 1):")
print(matrix)

# Step 7: save model + feature names

MODEL_DIR = BASE_DIR / "models"
MODEL_DIR.mkdir(exist_ok=True)

joblib.dump(model, MODEL_DIR / "scamshield_model.pkl")
joblib.dump(list(X.columns), MODEL_DIR / "feature_names.pkl")

# Step 8: save metrics for the "Model Report" page in the app

if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_
else:
    raw = abs(model.coef_[0])
    importance = raw / raw.sum()

metrics = {
    "model": best["name"],
    "cv_metric": "5-fold cross-validated accuracy",
    "comparison": comparison,
    "task": "Phishing website detection",
    "classes": ["Phishing", "Legitimate"],
    "accuracy": round(float(accuracy), 4),
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1": round(float(f1), 4),
    "cv_accuracy": round(float(cv_accuracy), 4),
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "confusion_matrix": matrix.tolist(),
    "features": list(X.columns),
    "feature_importance": {
        name: round(float(value), 4)
        for name, value in sorted(
            zip(X.columns, importance),
            key=lambda item: item[1],
            reverse=True
        )
    }
}

with open(MODEL_DIR / "metrics_website.json", "w", encoding="utf-8") as file:
    json.dump(metrics, file, indent=2)

print("\n==========================================")
print("       MODEL SAVED SUCCESSFULLY!")
print("==========================================")

print("\nSaved Location:", MODEL_DIR)
print("\nSCAMSHIELD AI TRAINING COMPLETED!")
