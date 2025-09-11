# src/train_catboost.py
import argparse
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from imblearn.combine import SMOTETomek
from catboost import CatBoostClassifier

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

    # Apply SMOTE + Tomek Links for balanced & clean data
    smote_tomek = SMOTETomek(random_state=42)
    X_train_res, y_train_res = smote_tomek.fit_resample(X_train, y_train)

    # Initialize CatBoostClassifier
    model = CatBoostClassifier(
        iterations=1000,
        learning_rate=0.05,
        depth=6,
        loss_function='Logloss',
        eval_metric='Accuracy',
        random_seed=42,
        verbose=100,
        class_weights=[1, 2]  # Penalize minority class more
    )

    print("Training CatBoost model...")
    model.fit(
        X_train_res, y_train_res,
        eval_set=(X_test, y_test),
        early_stopping_rounds=50
    )

    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    print(f"✅ CatBoost Model Accuracy: {acc:.4f}")
    print(report)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(model, args.out)
    print(f"CatBoost model saved to {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--out", type=str, required=True, help="Path to save catboost_model.pkl")
    args = parser.parse_args()
    main(args)
