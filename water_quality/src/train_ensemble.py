# src/train_ensemble.py
import argparse
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

def main(args):
    print(f"Loading data from {args.data}...")
    df = pd.read_csv(args.data)
    df = df.dropna(how="all")

    feature_cols = [
        "ph", "Hardness", "Solids", "Chloramines",
        "Sulfate", "Conductivity", "Organic_carbon",
        "Trihalomethanes", "Turbidity"
    ]

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV missing required columns: {missing}")

    X = df[feature_cols].fillna(df[feature_cols].mean())
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("scaler", StandardScaler()),
        ("clf", VotingClassifier(
            estimators=[
                ("rf", RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)),
                ("xgb", XGBClassifier(
                    use_label_encoder=False,
                    eval_metric="logloss",
                    objective="binary:logistic",
                    random_state=42,
                    n_jobs=-1,
                    n_estimators=200
                )),
                ("lr", LogisticRegression(max_iter=1000, random_state=42))
            ],
            voting="soft",
            n_jobs=-1
        ))
    ])

    print("Training ensemble model...")
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    print(f"✅ Ensemble Model Accuracy: {acc:.4f}")
    print(report)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(pipeline, args.out)
    print(f"Ensemble model saved to {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--out", type=str, required=True, help="Path to save ensemble_model.pkl")
    args = parser.parse_args()
    main(args)
