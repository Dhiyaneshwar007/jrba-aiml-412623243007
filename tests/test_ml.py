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


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text(
        "Net NOT working!!"
    ) == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = (
        train.split_data(customers)
    )

    model = train.DummyClassifier(
        strategy="most_frequent"
    )

    pipe = train.build_pipeline(model).fit(
        X_train, y_train
    )

    assert train.evaluate(
        pipe, X_test, y_test
    )["accuracy"] == 0.733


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


# ==========================================
# NLP Ticket Classification
# ==========================================


# AI-assisted (ChatGPT); checked by me.
@pytest.fixture(scope="module")
def ticket_results():
    df = pd.read_csv("data/tickets.csv")
    return tickets.train_and_evaluate(df)


# AI-assisted (ChatGPT); checked by me.
@pytest.fixture(scope="module")
def full_ticket_model():
    df = pd.read_csv("data/tickets.csv")

    model = tickets.build_text_model()

    model.fit(
        df["text"],
        df["category"]
    )

    return model


# AI-assisted (ChatGPT); checked by me.
def test_clean_text_extended():
    assert tickets.clean_text(
        " NET not working!!! Since 9AM... "
    ) == "net not working since 9am"

    assert tickets.clean_text(
        "Bill: Rs.1,250??"
    ) == "bill rs 1 250"


# AI-assisted (ChatGPT); checked by me.
def test_text_pipeline():
    model = tickets.build_text_model()

    assert list(model.named_steps) == [
        "tfidf", "nb"
    ]

    assert (
        model.named_steps["tfidf"].ngram_range
        == (1, 2)
    )

    assert model.named_steps["nb"].alpha == 0.1

    assert (
        model.named_steps["tfidf"].stop_words
        is None
    )


# AI-assisted (ChatGPT); checked by me.
def test_ticket_metrics(ticket_results):

    model, metrics, X_test, y_test = ticket_results

    assert len(X_test) == 60

    assert len(y_test) == 60

    assert metrics["accuracy"] == pytest.approx(
        0.967, abs=0.001
    )

    assert metrics["macro_f1"] == pytest.approx(
        0.963, abs=0.001
    )


# AI-assisted (ChatGPT); checked by me.
def test_top_words(ticket_results):

    model, _, _, _ = ticket_results

    assert tickets.top_words(
        model, "no_connection", 3
    ) == [
        "internet",
        "no",
        "no internet"
    ]

    assert tickets.top_words(
        model, "billing"
    ) == [
        "bill",
        "for",
        "but",
        "payment",
        "month"
    ]


# AI-assisted (ChatGPT); checked by me.
def test_ticket_prediction(full_ticket_model):

    category, probability = tickets.predict_ticket(
        full_ticket_model,
        "Net not working since morning"
    )

    assert category == "no_connection"

    assert probability == 1.0

    assert isinstance(category, str)


# AI-assisted (ChatGPT); checked by me.
def test_needs_human(full_ticket_model):

    category, probability = tickets.predict_ticket(
        full_ticket_model,
        "hello"
    )

    assert category == "needs_human"

    assert probability == 0.36

    category, probability = tickets.predict_ticket(
        full_ticket_model,
        "இணையம் வேலை செய்யவில்லை"
    )

    assert category == "needs_human"

    assert probability == 0.28


# AI-assisted (ChatGPT); checked by me.
def test_tickets_no_arguments(capsys):

    exit_code = tickets.main([])

    captured = capsys.readouterr()

    assert exit_code == 1

    assert captured.out == ""

    assert captured.err.strip() == (
        'Usage: python tickets.py "<ticket text>"'
    )
# AI-assisted (ChatGPT); checked by me.
def test_encode_labels_normalization():
    values = ["Yes", " no ", "YES", "No"]

    result = ml_utils.encode_labels(values)

    assert result == [1, 0, 1, 0]
def test_encode_labels_invalid():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])

# AI-assisted (ChatGPT), checked by me.
def test_split_and_scale_training_only():

    X = [
        [float(i), float(i * i)]
        for i in range(40)
    ]

    y = [0] * 28 + [1] * 12

    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)

    assert len(a) == 30
    assert len(b) == 10
    assert sum(d) == 3

    assert a.mean(axis=0).tolist() == pytest.approx(
        [0.0, 0.0],
        abs=1e-6
    )
# AI-assisted (ChatGPT); checked by me.
def test_apply_threshold_boundaries():

    assert ml_utils.apply_threshold(
        [0.2, 0.5, 0.71]
    ) == [0, 1, 1]

    assert ml_utils.apply_threshold(
        [0.3, 0.29],
        threshold=0.3
    ) == [1, 0]
# AI-assisted (ChatGPT); checked by me.
def test_confusion_counts():

    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    result = ml_utils.confusion_counts(
        y_true, y_pred
    )

    assert result == (3, 1, 2, 2)
# AI-assisted (ChatGPT); checked by me.
def test_precision_recall_normal():

    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]

    precision, recall = ml_utils.precision_recall(
        y_true, y_pred
    )

    assert precision == pytest.approx(0.667, abs=0.001)
    assert recall == pytest.approx(0.5)
# AI-assisted (ChatGPT); checked by me.
def test_precision_recall_no_predicted_positives():

    y_true = [1, 1, 0]
    y_pred = [0, 0, 0]

    result = ml_utils.precision_recall(
        y_true, y_pred
    )

    assert result == (0.0, 0.0)
# AI-assisted (ChatGPT); checked by me.
def test_precision_recall_no_actual_positives():

    y_true = [0, 0, 0]
    y_pred = [1, 0, 0]

    result = ml_utils.precision_recall(
        y_true, y_pred
    )

    assert result == (0.0, 0.0)

# AI-assisted (ChatGPT), checked by me.
def test_f1_harmonic_mean():

    assert ml_utils.f1(1.0, 0.5) == pytest.approx(
        0.667, abs=0.001
    )

    assert ml_utils.f1(0.667, 0.5) == pytest.approx(
        0.572, abs=0.001
    )

    assert ml_utils.f1(1.0, 0.0) == 0.0


def test_f1_zero():

    assert ml_utils.f1(0.0, 0.0) == 0.0