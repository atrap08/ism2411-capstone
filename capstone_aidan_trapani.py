# AI USE: Generator (assisted with Python cleaning and plotting structure; I reviewed, adjusted, and verified the logic, metrics, and outputs)
"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Aidan John Trapani
Date: December 6, 2026

Business Questions:
 1. How do loan default rates (default_rate_pct) and profit margins (profit_margin_pct) change across credit score tiers?
 2. Which industries and regions generate the highest total profit and lowest default rates?
 3. Do higher-interest-rate loans produce higher profit_margin_pct after accounting for defaulted loans?
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# -- 1. LOAD ------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "data" / "capstone_finance.csv"
CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe(include="all"))

# -- 2. CLEAN -----------------------------------------------------------------
# Standardize column names so spacing and capitalization stay consistent across runs.
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)

# Remove exact row duplicates if present.
df = df.drop_duplicates()

# Require non-null identifiers and key numeric fields.
essential_cols = ["loan_id", "borrower_id", "loan_amount", "interest_rate"]
df = df.dropna(subset=[col for col in essential_cols if col in df.columns])

# Standardize text columns.
text_cols = ["industry", "region", "loan_purpose", "loan_status", "borrower_credit_tier"]
for col in text_cols:
    if col in df.columns:
        df[col] = df[col].astype(str).str.strip().str.title()

# Convert dates if available.
date_cols = ["issue_date", "maturity_date"]
for col in date_cols:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col], errors="coerce")

# Coerce numeric values and fill remaining missing values with domain defaults.
numeric_defaults = {
    "annual_revenue": 0.0,
    "payroll_expense": 0.0,
    "operating_expense": 0.0,
    "debt_service_amount": 0.0,
    "collateral_value": 0.0,
    "borrower_credit_score": df["borrower_credit_score"].median() if "borrower_credit_score" in df.columns else 650,
}
for col, default_val in numeric_defaults.items():
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(default_val)

if "interest_rate" in df.columns:
    df["interest_rate"] = pd.to_numeric(df["interest_rate"], errors="coerce")
    df["interest_rate"] = df["interest_rate"].fillna(df["interest_rate"].median())

if "loan_amount" in df.columns:
    df["loan_amount"] = pd.to_numeric(df["loan_amount"], errors="coerce")
    df["loan_amount"] = df["loan_amount"].fillna(df["loan_amount"].median())

# Binary flag for defaults.
if "loan_status" in df.columns:
    df["is_default"] = df["loan_status"].str.upper().str.contains("DEFAULT").astype(int)
else:
    df["is_default"] = 0

# -- 3. DERIVED COLUMNS -------------------------------------------------------
if "credit_tier" not in df.columns and "borrower_credit_score" in df.columns:
    bins = [0, 579, 669, 739, 799, 850]
    labels = ["Poor", "Fair", "Good", "Very Good", "Exceptional"]
    df["credit_tier"] = pd.cut(df["borrower_credit_score"], bins=bins, labels=labels, include_lowest=True)

df["estimated_interest_revenue"] = df["loan_amount"] * (df["interest_rate"] / 100.0)
df["estimated_loss"] = df["is_default"] * df["loan_amount"]
df["net_loan_profit"] = df["estimated_interest_revenue"] - df["estimated_loss"]

def summarize_portfolio(group):
    total_loans = len(group)
    total_volume = group["loan_amount"].sum()
    default_count = group["is_default"].sum()
    default_rate_pct = (default_count / total_loans * 100) if total_loans > 0 else 0.0
    total_profit = group["net_loan_profit"].sum()
    profit_margin_pct = (total_profit / total_volume * 100) if total_volume > 0 else 0.0
    avg_interest_rate = group["interest_rate"].mean() if "interest_rate" in group.columns else 0.0
    return pd.Series({
        "total_loans": total_loans,
        "total_volume": total_volume,
        "default_count": default_count,
        "default_rate_pct": default_rate_pct,
        "total_profit": total_profit,
        "profit_margin_pct": profit_margin_pct,
        "avg_interest_rate": avg_interest_rate,
    })

# -- 4. DESCRIPTIVE SUMMARY ---------------------------------------------------
print("\n--- OVERALL PORTFOLIO SUMMARY ---")
overall = summarize_portfolio(df)
print(overall)

summary_by_group = df.groupby("credit_tier", observed=False).apply(summarize_portfolio, include_groups=False)
print("\nPortfolio summary by credit tier:")
print(summary_by_group)

# -- 5. BUSINESS QUESTION 1 ---------------------------------------------------
q1_summary = df.groupby("credit_tier", observed=False).apply(summarize_portfolio, include_groups=False).reset_index()
print("\nQ1 Summary by Credit Tier:\n", q1_summary)

fig, ax1 = plt.subplots(figsize=(9, 5))
sns.barplot(data=q1_summary, x="credit_tier", y="default_rate_pct", color="#C0392B", ax=ax1, label="Default Rate (%)")
ax1.set_title("Loan Default Rate and Profit Margin by Credit Score Tier")
ax1.set_xlabel("Borrower Credit Score Tier")
ax1.set_ylabel("Default Rate (%)", color="#C0392B")
ax1.tick_params(axis="x", rotation=15)

ax2 = ax1.twinx()
sns.lineplot(
    data=q1_summary,
    x="credit_tier",
    y="profit_margin_pct",
    color="#1F618D",
    marker="o",
    linewidth=2.5,
    ax=ax2,
    label="Profit Margin (%)",
)
ax2.set_ylabel("Profit Margin (% of Loan Volume)", color="#1F618D")

plt.tight_layout()
plt.savefig(CHARTS_DIR / "q1_credit_tier_default_vs_margin.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 6. BUSINESS QUESTION 2 ---------------------------------------------------
q2_summary = (
    df.groupby("industry", observed=False)
    .apply(summarize_portfolio, include_groups=False)
    .sort_values("total_profit", ascending=False)
    .reset_index()
)
print("\nQ2 Summary by Industry:\n", q2_summary)

plt.figure(figsize=(10, 5))
sns.barplot(data=q2_summary, x="total_profit", y="industry", palette="Blues_d")
plt.title("Total Portfolio Profit by Small-Business Industry")
plt.xlabel("Total Profit ($)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q2_industry_total_profit.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 7. BUSINESS QUESTION 3 ---------------------------------------------------
q3_summary = (
    df.groupby("industry", observed=False)
    .apply(summarize_portfolio, include_groups=False)
    .reset_index()
)
print("\nQ3 Interest Rate vs Profit Margin by Industry:\n", q3_summary[["industry", "avg_interest_rate", "default_rate_pct", "profit_margin_pct"]])

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=q3_summary,
    x="avg_interest_rate",
    y="profit_margin_pct",
    hue="industry",
    s=120,
)
plt.title("Average Interest Rate vs Profit Margin Across Industries")
plt.xlabel("Average Interest Rate (%)")
plt.ylabel("Profit Margin (%)")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q3_rate_vs_profit_margin.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 8. SAVE CLEAN DATA -------------------------------------------------------
clean_output_path = DATA_FILE.parent / "clean_data.csv"
df.to_csv(clean_output_path, index=False)
print(f"\nClean data saved successfully to {clean_output_path}")
