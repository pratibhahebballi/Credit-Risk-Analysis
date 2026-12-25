from pathlib import Path
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "credit_risk_sample.csv"
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "credit_risk_pipeline.pkl"

FEATURES = [
    "age", "monthly_income", "loan_amount", "loan_term_months",
    "credit_history", "employment_years", "existing_debt", "savings", "dependents"
]
NUMERIC = ["age", "monthly_income", "loan_amount", "loan_term_months",
           "employment_years", "existing_debt", "savings", "dependents"]
CATEGORICAL = ["credit_history"]

def train_and_save():
    df = pd.read_csv(DATA_PATH)
    X = df[FEATURES]
    y = df["defaulted"]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipe, NUMERIC),
        ("categorical", categorical_pipe, CATEGORICAL)
    ])
    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=250, max_depth=8, min_samples_leaf=4,
            class_weight="balanced", random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    report = [
        "Random Forest evaluation on the synthetic hold-out test split",
        f"Accuracy: {accuracy_score(y_test, predictions):.3f}",
        f"ROC-AUC: {roc_auc_score(y_test, probabilities):.3f}",
        "",
        classification_report(y_test, predictions, zero_division=0)
    ]
    (MODEL_DIR / "model_metrics.txt").write_text("\n".join(report), encoding="utf-8")
    print("\n".join(report))
    return pipeline

if __name__ == "__main__":
    train_and_save()
