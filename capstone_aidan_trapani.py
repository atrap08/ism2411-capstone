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

# -- 1. LOAD -------------------------------------------------------------------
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

# -- 2. CLEAN & DERIVE ---------------------------------------------------------
# Clean column names
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Handle missing values / types
numeric_cols = ["loan_amount", "interest_rate", "term_months", "borrower_credit_score", "annual_revenue", "default_status"]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Drop critical missing values
df = df.dropna(subset=["loan_amount", "interest_rate", "default_status"]).copy()

# Derived metric: total interest paid over loan term (simple interest approximation)
df["interest_rate_decimal"] = df["interest_rate"] / 100.0
df["expected_interest"] = df["loan_amount"] * df["interest_rate_decimal"] * (df["term_months"] / 12.0)

# Financial outcomes
# Defaulted loans lose remaining principal (approximated as 80% loss of loan amount minus interest paid)
df["total_revenue"] = df.apply(
    lambda r: r["expected_interest"] if r["default_status"] == 0 else -0.80 * r["loan_amount"],
    axis=1
)
df["total_profit"] = df["total_revenue"]

# Bin credit scores into tiers
credit_bins = [0, 579, 669, 739, 799, 850]
credit_labels = ["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Very Good (740-799)", "Exceptional (800+)"]
df["credit_tier"] = pd.cut(df["borrower_credit_score"], bins=credit_bins, labels=credit_labels, right=True)

# -- 3. PORTFOLIO SUMMARY FUNCTION ---------------------------------------------
def summarize_portfolio(data):
    total_loans = len(data)
    total_volume = data["loan_amount"].sum()
    total_profit = data["total_profit"].sum()
    defaults = (data["default_status"] == 1).sum()
    default_rate_pct = (defaults / total_loans * 100.0) if total_loans > 0 else 0.0
    profit_margin_pct = (total_profit / total_volume * 100.0) if total_volume > 0 else 0.0
    avg_interest_rate = data["interest_rate"].mean()

    return pd.Series({
        "total_loans": total_loans,
        "total_volume": total_volume,
        "total_profit": total_profit,
        "defaults": defaults,
        "default_rate_pct": default_rate_pct,
        "profit_margin_pct": profit_margin_pct,
        "avg_interest_rate": avg_interest_rate,
    })

# -- 4. DESCRIPTIVE SUMMARY ----------------------------------------------------
print("\n--- OVERALL PORTFOLIO SUMMARY ---")
overall = summarize_portfolio(df)
print(overall)

summary_by_group = df.groupby("credit_tier", observed=False).apply(summarize_portfolio, include_groups=False)
print("\nPortfolio summary by credit tier:")
print(summary_by_group)

# -- 5. BUSINESS QUESTION 1 ----------------------------------------------------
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
    label="Profit Margin (% of Loan Volume)",
)
ax2.set_ylabel("Profit Margin (% of Loan Volume)", color="#1F618D")

lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

plt.tight_layout()
plt.savefig(CHARTS_DIR / "q1_credit_tier_default_vs_margin.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 6. BUSINESS QUESTION 2 ----------------------------------------------------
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
plt.xlabel("Total Profit ($ USD)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q2_industry_total_profit.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 7. BUSINESS QUESTION 3 ----------------------------------------------------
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
plt.xlabel("Average Interest Rate (% APR)")
plt.ylabel("Profit Margin (% of Loan Volume)")
plt.legend(title="Industry", bbox_to_anchor=(1.05, 1), loc="upper left")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q3_rate_vs_profit_margin.png", dpi=150, bbox_inches="tight")
plt.show()

# -- 8. SAVE CLEAN DATA --------------------------------------------------------
clean_output_path = DATA_FILE.parent / "clean_data.csv"
df.to_csv(clean_output_path, index=False)
print(f"\nClean data saved successfully to {clean_output_path}")
