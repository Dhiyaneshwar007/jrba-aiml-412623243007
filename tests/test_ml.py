import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(
        prep.load_raw("data/customers.csv")
    )


def test_clean_customers_row_count(customers):
    assert len(customers) == 600

# ---- my own tests below ----

# AI-assisted (ChatGPT); checked by me.
def test_churned_customer_count(customers):
    assert customers["churned"].sum() == 158


def test_no_duplicate_customers(customers):
    assert customers["customer_id"].is_unique


def test_missing_speed_preserved(customers):
    assert customers["avg_speed_mbps"].isna().sum() == 31


def test_original_data_unchanged():
    raw = prep.load_raw("data/customers.csv")
    original = raw.copy()

    prep.clean_customers(raw)

    pd.testing.assert_frame_equal(raw, original)


def test_churn_rate_by_payment_mode(customers):
    result = prep.churn_rate_by(
        customers, "payment_mode"
    )

    assert result.to_dict() == {
        "AutoPay": 15.9,
        "Cash": 37.9,
        "UPI": 23.8
    }


#Customer Churn Prediction

# AI-assisted (ChatGPT); checked by me.
def test_churn_features():
    assert len(train.FEATURES) == 8

    excluded = {
        "customer_id",
        "area",
        "area_type",
        "final_bill_raised",
        "churned"
    }

    assert excluded.isdisjoint(train.FEATURES)


# AI-assisted (ChatGPT); checked by me.
def test_churn_split(customers):
    X_train, X_test, y_train, y_test = (
        train.split_data(customers)
    )

    assert X_train.shape == (450, 8)
    assert X_test.shape == (150, 8)

    assert y_train.sum() == 118
    assert y_test.sum() == 40

    assert set(X_train.index).isdisjoint(
        X_test.index
    )


# AI-assisted (ChatGPT); checked by me.
def test_baseline_accuracy(customers):
    X_train, X_test, y_train, y_test = (
        train.split_data(customers)
    )

    pipe = train.build_pipeline(
        train.DummyClassifier(
            strategy="most_frequent"
        )
    )

    pipe.fit(X_train, y_train)

    metrics = train.evaluate(
        pipe, X_test, y_test
    )

    assert metrics["accuracy"] == 0.733
    assert metrics["precision"] == 0.0
    assert metrics["recall"] == 0.0
    assert metrics["f1"] == 0.0

    assert metrics["confusion"] == [
        [110, 0],
        [40, 0]
    ]


# AI-assisted (ChatGPT); checked by me.
def test_balanced_logistic(customers):
    X_train, X_test, y_train, y_test = (
        train.split_data(customers)
    )

    pipe = train.build_pipeline(
        train.LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    pipe.fit(X_train, y_train)

    metrics = train.evaluate(
        pipe, X_test, y_test
    )

    assert metrics["accuracy"] == pytest.approx(
        0.680, abs=0.01
    )

    assert metrics["recall"] == pytest.approx(
        0.600, abs=0.01
    )

    assert metrics["f1"] == pytest.approx(
        0.500, abs=0.01
    )


# AI-assisted (ChatGPT); checked by me.
def test_imputer_training_only(customers):
    X_train, X_test, y_train, y_test = (
        train.split_data(customers)
    )

    pipe = train.build_pipeline(
        train.LogisticRegression(max_iter=1000)
    )

    pipe.fit(X_train, y_train)

    imputer = (
        pipe.named_steps["preprocessor"]
        .named_transformers_["num"]
        .named_steps["imputer"]
    )

    expected_medians = (
        X_train[train.NUMERIC]
        .median()
        .tolist()
    )

    assert imputer.statistics_.tolist() == (
        pytest.approx(expected_medians)
    )


# AI-assisted (ChatGPT); checked by me.
def test_group_report():
    result = train.group_report(
        [1, 0, 0, 1, 1],
        [1, 1, 0, 0, 1],
        ["B", "A", "A", "B", "B"]
    )

    assert list(result.index) == ["A", "B"]

    assert result.loc["A", "customers"] == 2
    assert result.loc["A", "actual_churn_pct"] == 0.0
    assert result.loc["A", "predicted_churn_pct"] == 50.0
    assert result.loc["A", "recall"] == 0.0

    assert result.loc["B", "customers"] == 3
    assert result.loc["B", "actual_churn_pct"] == 100.0
    assert result.loc["B", "predicted_churn_pct"] == 66.7
    assert result.loc["B", "recall"] == 0.667
