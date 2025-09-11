# src/train_rf.py
import argparse
import os
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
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

    # Prepare features and target
    X = df[feature_cols].fillna(df[feature_cols].mean())
    y = df["Potability"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # SMOTE + scaling + RandomForest pipeline
    pipeline = ImbPipeline([
        ("smote", SMOTE(random_state=42)),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=42, n_jobs=-1))
    ])

    param_grid = {
        'clf__n_estimators': [100, 200, 300],
        'clf__max_depth': [None, 10, 20, 30],
        'clf__min_samples_split': [2, 5, 10],
        'clf__min_samples_leaf': [1, 2, 4],
        'clf__bootstrap': [True, False]
    }

    print("Starting hyperparameter tuning with Random Forest...")
    random_search = RandomizedSearchCV(
        pipeline,
        param_distributions=param_grid,
        n_iter=20,
        cv=5,
        scoring='accuracy',
        verbose=2,
        random_state=42,
        n_jobs=-1
    )

    random_search.fit(X_train, y_train)

    print(f"Best hyperparameters: {random_search.best_params_}")

    # Evaluate on test set
    best_model = random_search.best_estimator_
    preds = best_model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    report = classification_report(y_test, preds)

    print(f"✅ Accuracy: {acc:.4f}")
    print(report)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    joblib.dump(best_model, args.out)
    print(f"Random Forest model saved to {args.out}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, required=True, help="Path to CSV dataset")
    parser.add_argument("--out", type=str, required=True, help="Path to save Random Forest model.pkl")
    args = parser.parse_args()
    main(args)
