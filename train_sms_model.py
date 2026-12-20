# ==========================================
#   SCAMSHIELD AI - SMS MODEL TRAINING
#   Compares several models and keeps the best one
# ==========================================

import json
import os
import pickle
import warnings

import pandas as pd

from sklearn.model_selection import (
    train_test_split, cross_val_predict, StratifiedKFold
)
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

warnings.filterwarnings("ignore")

# ---------- Load SMS dataset ----------

original_path = "data/sms_dataset.csv/SMSSpamCollection"
clean_path = "data/clean.csv"

if os.path.exists(original_path):
    df = pd.read_csv(
        original_path,
        sep="\t",
        header=None,
        names=["label", "message"],
        encoding="latin-1"
    )
    print("Loaded:", original_path)
elif os.path.exists(clean_path):
    df = pd.read_csv(clean_path)[["label", "message"]]
    print("Loaded:", clean_path)
else:
    raise FileNotFoundError(
        "SMS dataset not found. Expected " + original_path
        + " or " + clean_path
    )

df = df.dropna().drop_duplicates()

X = df["message"]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training samples:", len(X_train), "| Test samples:", len(X_test))


# ---------- Candidate models ----------

def text_features():
    """Word (1-2 grams) + character (2-5 grams) TF-IDF features."""
    return FeatureUnion([
        ("word", TfidfVectorizer(
            lowercase=True, ngram_range=(1, 2), sublinear_tf=True
        )),
        ("char", TfidfVectorizer(
            analyzer="char_wb", ngram_range=(2, 5),
            sublinear_tf=True, min_df=2
        )),
    ])


candidates = {
    "Naive Bayes (baseline)": Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, stop_words="english")),
        ("classifier", MultinomialNB())
    ]),
    "Naive Bayes (word + char)": Pipeline([
        ("features", text_features()),
        ("classifier", MultinomialNB(alpha=0.1))
    ]),
    "Logistic Regression": Pipeline([
        ("features", text_features()),
        ("classifier", LogisticRegression(
            C=10, class_weight="balanced", max_iter=2000
        ))
    ]),
    "Linear SVM (calibrated)": Pipeline([
        ("features", text_features()),
        ("classifier", CalibratedClassifierCV(
            LinearSVC(C=1, class_weight="balanced"), cv=3
        ))
    ]),
}

folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

comparison = []
fitted = {}

print("\nComparing models (5-fold cross-validation on training data)...")

for name, pipeline in candidates.items():

    cv_pred = cross_val_predict(pipeline, X_train, y_train, cv=folds)
    cv_f1 = f1_score(y_train, cv_pred, pos_label="spam")

    pipeline.fit(X_train, y_train)
    pred = pipeline.predict(X_test)

    comparison.append({
        "name": name,
        "cv_score": round(float(cv_f1), 4),
        "accuracy": round(float(accuracy_score(y_test, pred)), 4),
        "precision": round(float(precision_score(y_test, pred, pos_label="spam")), 4),
        "recall": round(float(recall_score(y_test, pred, pos_label="spam")), 4),
        "f1": round(float(f1_score(y_test, pred, pos_label="spam")), 4),
    })

    fitted[name] = pipeline

    print(f"  {name:<28} CV F1 {cv_f1:.3f} | test accuracy {comparison[-1]['accuracy']:.3f}")

# Best = highest cross-validated spam F1 (never chosen on the test set)
best = max(comparison, key=lambda row: row["cv_score"])
model = fitted[best["name"]]

print("\nSelected model:", best["name"])

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, pos_label="spam", zero_division=0)
recall = recall_score(y_test, y_pred, pos_label="spam", zero_division=0)
f1 = f1_score(y_test, y_pred, pos_label="spam", zero_division=0)
matrix = confusion_matrix(y_test, y_pred, labels=["ham", "spam"])

print("SMS Model Accuracy:", round(accuracy * 100, 2), "%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix (ham, spam):")
print(matrix)

# ---------- Save ----------

os.makedirs("models", exist_ok=True)

with open("models/sms_model.pkl", "wb") as f:
    pickle.dump(model, f)

metrics = {
    "model": best["name"],
    "task": "SMS spam detection",
    "classes": ["Normal (ham)", "Spam"],
    "accuracy": round(float(accuracy), 4),
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1": round(float(f1), 4),
    "cv_metric": "5-fold cross-validated spam F1",
    "train_size": int(len(X_train)),
    "test_size": int(len(X_test)),
    "confusion_matrix": matrix.tolist(),
    "comparison": comparison
}

with open("models/metrics_sms.json", "w", encoding="utf-8") as f:
    json.dump(metrics, f, indent=2)

print("\nSMS model saved successfully!")
