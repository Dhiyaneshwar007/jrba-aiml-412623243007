
import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


def load_raw(path):
    return pd.read_csv(
        path,
        dtype=str,
        keep_default_na=False
    )


def clean_customers(raw):
    df = raw.copy()

    # R1: Strip whitespace
    for column in df.columns:
        df[column] = df[column].str.strip()

    # R2: Normalize categorical values
    df["plan"] = df["plan"].str.title()
    df["area_type"] = df["area_type"].str.title()

    # R3: Clean monthly fee
    df["monthly_fee"] = (
        df["monthly_fee"]
        .str.replace("Rs", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(int)
    )

    # R4: Encode churn labels
    df["churned"] = (
        df["churned"]
        .str.lower()
        .map({"yes": 1, "no": 0})
    )

    df = df.dropna(subset=["churned"])
    df["churned"] = df["churned"].astype(int)

    # R5: Remove duplicate customers
    df = df.drop_duplicates(
        subset=["customer_id"],
        keep="first"
    )

    # R6: Validate tenure
    df["tenure_months"] = pd.to_numeric(
        df["tenure_months"],
        errors="coerce"
    )

    df = df[
        (df["tenure_months"] >= 1) &
        (df["tenure_months"] % 1 == 0)
    ].copy()

    df["tenure_months"] = (
        df["tenure_months"].astype(int)
    )

    # R7: Convert average speed to numeric
    df["avg_speed_mbps"] = pd.to_numeric(
        df["avg_speed_mbps"],
        errors="coerce"
    )

    # R8: Convert count columns
    count_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in count_columns:
        df[column] = df[column].astype(int)

    return df[raw.columns].reset_index(drop=True)


# AI-assisted (ChatGPT); verification pending.
def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


# AI-assisted (ChatGPT); verification pending.
def create_charts(df, output_dir):
    payment_churn = churn_rate_by(
        df, "payment_mode"
    )

    support_churn = churn_rate_by(
        df, "support_calls_last_3m"
    )

    fig, axes = plt.subplots(
        1, 2, figsize=(12, 5)
    )

    payment_churn.plot(
        kind="bar",
        ax=axes[0],
        color="steelblue"
    )

    axes[0].set_title("Churn by Payment Mode")
    axes[0].set_xlabel("Payment Mode")
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].tick_params(axis="x", rotation=0)

    support_churn.plot(
        kind="bar",
        ax=axes[1],
        color="orange"
    )

    axes[1].set_title("Churn by Support Calls")
    axes[1].set_xlabel("Support Calls in Last 3 Months")
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].tick_params(axis="x", rotation=0)

    fig.tight_layout()

    fig.savefig(
        output_dir / "eda.png",
        dpi=150
    )

    plt.close(fig)


# AI-assisted (ChatGPT); verification pending.
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    path = (
        argv[0] if argv
        else "data/customers.csv"
    )

    raw = load_raw(path)
    clean = clean_customers(raw)

    output_dir = Path("out")

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    clean.to_csv(
        output_dir / "customers_clean.csv",
        index=False
    )

    create_charts(clean, output_dir)

    churn_rate = clean["churned"].mean() * 100

    missing_speed = (
        clean["avg_speed_mbps"].isna().sum()
    )

    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {churn_rate:.1f}%")
    print(f"Missing avg_speed_mbps: {missing_speed}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
