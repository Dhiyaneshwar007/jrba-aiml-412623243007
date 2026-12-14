import json
from pathlib import Path

import pandas as pd

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

from prep import load_raw, clean_customers


# Feature selection

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# Train-test split

def split_data(df, features=FEATURES):
    return train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )


# Preprocessing pipeline
def build_pipeline(
    model,
    numeric=NUMERIC,
    categorical=CATEGORICAL
):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric),
        (
            "cat",
            OneHotEncoder(handle_unknown="ignore"),
            categorical
        )
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# Model evaluation

def evaluate(pipe, X_test, y_test):
    pred = pipe.predict(X_test)

    return {
        "accuracy": round(
            accuracy_score(y_test, pred), 3
        ),

        "precision": round(
            precision_score(
                y_test, pred, zero_division=0
            ), 3
        ),

        "recall": round(
            recall_score(
                y_test, pred, zero_division=0
            ), 3
        ),

        "f1": round(
            f1_score(
                y_test, pred, zero_division=0
            ), 3
        ),

        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }


# AI-assisted (ChatGPT); verification pending.
def group_report(y_true, y_pred, groups):

    report_data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, data in report_data.groupby(
        "group", sort=True
    ):

        rows.append({
            "group": group,

            "customers": len(data),

            "actual_churn_pct": round(
                data["actual"].mean() * 100, 1
            ),

            "predicted_churn_pct": round(
                data["predicted"].mean() * 100, 1
            ),

            "recall": round(
                recall_score(
                    data["actual"],
                    data["predicted"],
                    zero_division=0
                ), 3
            )
        })

    return (
        pd.DataFrame(rows)
        .set_index("group")
        .sort_index()
    )
# 5. Main function

def main():

    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print("Test churners:", int(y_test.sum()))

    models = {
        "baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "logistic": LogisticRegression(
            max_iter=1000
        ),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    trained_models = {}

    # Train all four models

    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        metrics = evaluate(
            pipe, X_test, y_test
        )

        results[name] = metrics
        trained_models[name] = pipe

        print(name, metrics)

    # Five-fold cross-validation

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    balanced_pipe = trained_models[
        "logistic_balanced"
    ]

    cv_scores = cross_val_score(
        balanced_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"5-fold CV F1: "
        f"{cv_scores.mean():.3f} "
        f"± {cv_scores.std():.3f}"
    )

    # Intentional data leakage experiment

    leakage_categorical = CATEGORICAL + [
        "final_bill_raised"
    ]

    leakage_features = NUMERIC + leakage_categorical

    (
        X_train_leak,
        X_test_leak,
        y_train_leak,
        y_test_leak
    ) = split_data(
        df,
        features=leakage_features
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical
    )

    leakage_pipe.fit(
        X_train_leak,
        y_train_leak
    )

    leakage_metrics = evaluate(
        leakage_pipe,
        X_test_leak,
        y_test_leak
    )

    results["leakage"] = leakage_metrics

    print("leakage", leakage_metrics)
        # AI-assisted (ChatGPT); verification pending.
    # Fairness analysis

    balanced_predictions = balanced_pipe.predict(
        X_test
    )

    groups = df.loc[
        X_test.index, "area_type"
    ]

    fairness = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("\nFairness report:")
    print(fairness)
        # AI-assisted (ChatGPT); verification pending.
    # Save evaluation results

    output_dir = Path("out")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    return 0
#Program entry point
if __name__ == "__main__":
    main()