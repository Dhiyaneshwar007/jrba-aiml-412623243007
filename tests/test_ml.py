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

# AI-assisted (ChatGPT); verification pending.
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