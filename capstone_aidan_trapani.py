
"""ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Aidan John Trapani
Date:   December 6 2026

Business Questions:
  1. How do loan default rates (default_rate_pct) and profit margins (profit_margin_pct) change across credit score tiers?
  2. Which industries and regions generate the highest total profit and lowest default rates?
  3. Do higher-interest-rate loans produce higher profit_margin_pct after accounting for defaulted loans?

AI Disclosure: Used Gemini for Python cleaning/plotting structure and syntax formatting; analysis interpretations, PDF report, and video are my own.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# ── 1. LOAD ───────────────────────────────────────────────────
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

# ── 2. CLEAN ──────────────────────────────────────────────────
# Standardize column names so spacing and capitalization stay consistent across runs.
df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(" ", "_", regex=False)
    .str.replace("-", "_", regex=False)
)

# Drop exact duplicate rows first so repeated loan records do not skew totals or rates.
df = df.drop_duplicates().copy()

# Drop rows missing essential loan identifiers or application dates.
# Reason: a loan record without loan_id or application_date cannot be reliably tracked or attributed.
required_cols = [c for c in ["loan_id", "application_date"] if c in df.columns]
if required_cols:
    df = df.dropna(subset=required_cols)

# Parse application_date and coerce invalid dates or text placeholders to NaT.
if "application_date" in df.columns:
    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")


def clean_currency_series(series: pd.Series) -> pd.Series:
    """Convert currency strings like '$12,500.00' or '-$4,200.00' to float."""
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)
    cleaned = (
        series.astype(str)
        .str.strip()
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    cleaned = cleaned.replace({"": None, "nan": None, "None": None, "TBD": None, "N/A": None})
    return pd.to_numeric(cleaned, errors="coerce")


# Clean currency and numeric columns while preserving negative profit values (losses on defaults).
if "loan_amount" in df.columns:
    df["loan_amount"] = clean_currency_series(df["loan_amount"])
    # Remove impossible non-positive or placeholder loan amounts.
    df = df[(df["loan_amount"].isna()) | ((df["loan_amount"] > 0) & (df["loan_amount"] < 1e8))]

if "profit" in df.columns:
    df["profit"] = clean_currency_series(df["profit"])

if "interest_rate" in df.columns:
    rate_clean = (
        df["interest_rate"]
        .astype(str)
        .str.strip()
        .str.replace("%", "", regex=False)
    )
    df["interest_rate"] = pd.to_numeric(rate_clean, errors="coerce")
    # Remove impossible interest rates outside realistic commercial lending bounds.
    df = df[(df["interest_rate"].isna()) | ((df["interest_rate"] >= 0) & (df["interest_rate"] <= 60))]

if "credit_score" in df.columns:
    df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
    # Standard FICO-style bounds filter out obvious data entry errors.
    df = df[(df["credit_score"].isna()) | ((df["credit_score"] >= 300) & (df["credit_score"] <= 850))]

for num_col in ["term_months", "employees"]:
    if num_col in df.columns:
        df[num_col] = pd.to_numeric(df[num_col], errors="coerce")
        df = df[(df[num_col].isna()) | (df[num_col] >= 0)]

# Standardize text categories and fix capitalization, spacing, and common typos.
if "industry" in df.columns:
    df["industry"] = df["industry"].astype(str).str.strip().str.title()
    df.loc[df["industry"].isin(["Nan", "None", ""]), "industry"] = pd.NA

if "region" in df.columns:
    df["region"] = df["region"].astype(str).str.strip().str.title()
    df.loc[df["region"].isin(["Nan", "None", ""]), "region"] = pd.NA

if "loan_status" in df.columns:
    df["loan_status"] = df["loan_status"].astype(str).str.strip().str.title()
    status_map = {
        "Charged Off": "Default",
        "Defaulted": "Default",
        "Paid-Off": "Paid Off",
        "Paidoff": "Paid Off",
    }
    df["loan_status"] = df["loan_status"].replace(status_map)
    df.loc[df["loan_status"].isin(["Nan", "None", ""]), "loan_status"] = pd.NA

# Impute remaining numeric missing values with median so skewed loan/profit values do not distort fills.
for col in ["loan_amount", "interest_rate", "term_months", "credit_score", "employees", "profit"]:
    if col in df.columns and df[col].isna().any():
        df[col] = df[col].fillna(df[col].median())

# Impute missing categorical values with mode or explicit label.
for col, fallback in [("industry", "Other"), ("region", "Unknown"), ("loan_status", "Unknown")]:
    if col in df.columns and df[col].isna().any():
        mode_vals = df[col].dropna().mode()
        df[col] = df[col].fillna(mode_vals.iloc[0] if not mode_vals.empty else fallback)

print("Clean shape:", df.shape)
print("Remaining nulls:\n", df.isnull().sum())

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["is_default"] = (df["loan_status"].str.lower() == "default").astype(int)
df["credit_tier"] = pd.cut(
    df["credit_score"],
    bins=[299, 579, 669, 739, 850],
    labels=["Poor (<580)", "Fair (580-669)", "Good (670-739)", "Very Good/Prime (740+)"],
)
df["app_year"] = df["application_date"].dt.year
df["app_month"] = df["application_date"].dt.month


def summarize_portfolio(group_df: pd.DataFrame) -> pd.Series:
    """Compute loan count, default rate (%), total loan volume, total profit, and profit margin (%)."""
    loan_count = len(group_df)
    total_loans = group_df["loan_amount"].sum()
    total_profit = group_df["profit"].sum()
    default_rate_pct = (group_df["is_default"].mean() * 100.0) if loan_count > 0 else 0.0
    profit_margin_pct = ((total_profit / total_loans) * 100.0) if total_loans != 0 else 0.0
    avg_rate_pct = group_df["interest_rate"].mean() if loan_count > 0 else 0.0
    return pd.Series(
        {
            "loan_count": loan_count,
            "default_rate_pct": round(default_rate_pct, 2),
            "total_loan_amount": round(total_loans, 2),
            "total_profit": round(total_profit, 2),
            "profit_margin_pct": round(profit_margin_pct, 2),
            "avg_interest_rate_pct": round(avg_rate_pct, 2),
        }
    )


# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

summary_by_group = df.groupby("credit_tier", observed=False).apply(summarize_portfolio, include_groups=False)
print("\nPortfolio summary by credit tier:")
print(summary_by_group)

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question 1: How do default_rate_pct and profit_margin_pct vary across credit score tiers?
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
# Finding 1 (state exact figures from q1_summary in your report/comment after running).

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question 2: Which industries generate the highest total profit and how do their default rates compare?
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
# Finding 2 (state exact industry dollar profit and share from q2_summary after running).

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question 3: Do higher interest rates yield higher profit_margin_pct across industries/tiers?
q3_summary = (
    df.groupby("industry", observed=False)
    .apply(summarize_portfolio, include_groups=False)
    .reset_index()
)
print("\nQ3 Interest Rate vs Profit Margin by Industry:\n", q3_summary[["industry", "avg_interest_rate_pct", "default_rate_pct", "profit_margin_pct"]])

plt.figure(figsize=(9, 5))
sns.scatterplot(
    data=q3_summary,
    x="avg_interest_rate_pct",
    y="profit_margin_pct",
    size="loan_count",
    hue="default_rate_pct",
    palette="YlOrRd",
    sizes=(80, 350),
)
for _, row in q3_summary.iterrows():
    plt.annotate(
        row["industry"],
        (row["avg_interest_rate_pct"], row["profit_margin_pct"]),
        textcoords="offset points",
        xytext=(5, 4),
        fontsize=8,
    )
plt.title("Average Interest Rate vs. Profit Margin by Industry")
plt.xlabel("Average Interest Rate (%)")
plt.ylabel("Profit Margin (%)")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "q3_rate_vs_profit_margin.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding 3 (state whether higher interest rates offset defaults in your portfolio after running).

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
clean_output_path = DATA_FILE.parent / "clean_data.csv"
df.to_csv(clean_output_path, index=False)
print(f"\nCapstone complete. Clean data saved to {clean_output_path}")
