# AI USE: Generator (assisted with Python cleaning and plotting structure; I reviewed, adjusted, and verified).

"""
ISM2411 Capstone - Small-Business Loan Portfolio Analysis
Author: Aidan John Trapani
Date: December 6, 2026

Business Questions:
  1. How do loan default rates (default_rate_pct) and profit margins (profit_margin_pct) change across credit score tier and region?
  2. Which industries and regions generate the highest total profit and lowest default rates?
  3. Do higher-interest-rate loans produce higher profit_margin_pct after accounting for defaulted loans?
"""

from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# -- 1. LOAD DATA --
BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "capstone_finance.csv"
if not DATA_FILE.exists():
    DATA_FILE = BASE_DIR / "data" / "capstone_finance.csv"

CHARTS_DIR = BASE_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()

# -- 2. CLEAN & TRANSFORM --
# Standardize column names (lowercase, replace spaces with underscores)
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Clean currency columns (Loan Amount, Profit)
for col in ["loan_amount", "profit"]:
    if col in df.columns:
        df[col] = (
            df[col]
            .astype(str)
            .str.replace("$", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip()
        )
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Ensure numeric types for metrics
numeric_cols = ["interest_rate", "term_months", "credit_score", "employees"]
for col in numeric_cols:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# Convert application_date to datetime if available
if "application_date" in df.columns:
    df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Create binary default indicator: 1 if Default/Charged Off, 0 otherwise
if "loan_status" in df.columns:
    df["default_status"] = (
        df["loan_status"]
        .astype(str)
        .str.strip()
        .str.lower()
        .isin(["default", "charged off"])
        .astype(int)
    )
else:
    df["default_status"] = 0

# Calculated metrics
df["total_profit"] = df["profit"]
df["profit_margin_pct"] = (df["profit"] / df["loan_amount"]) * 100

# Create Credit Score Tiers
def get_credit_tier(score):
    if pd.isna(score):
        return "Unknown"
    elif score >= 740:
        return "Excellent (740+)"
    elif score >= 670:
        return "Good (670-739)"
    elif score >= 580:
        return "Fair (580-669)"
    else:
        return "Poor (<580)"

if "credit_score" in df.columns:
    df["credit_score_tier"] = df["credit_score"].apply(get_credit_tier)

print("\nCleaned shape:", df.shape)
print(df.head())

# -- 3. SUMMARY METRICS --
print("\n--- Industry Summary ---")
ind_summary = df.groupby("industry").agg(
    total_loans=("loan_id", "count"),
    total_loan_amount=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
    avg_profit_margin_pct=("profit_margin_pct", "mean"),
    default_rate_pct=("default_status", lambda x: x.mean() * 100)
).reset_index()
print(ind_summary)

print("\n--- Region Summary ---")
reg_summary = df.groupby("region").agg(
    total_loans=("loan_id", "count"),
    total_loan_amount=("loan_amount", "sum"),
    total_profit=("profit", "sum"),
    avg_profit_margin_pct=("profit_margin_pct", "mean"),
    default_rate_pct=("default_status", lambda x: x.mean() * 100)
).reset_index()
print(reg_summary)

# -- 4. CHARTS & VISUALIZATIONS --
sns.set_theme(style="whitegrid")

# Chart 1: Total Profit by Industry
plt.figure(figsize=(10, 6))
sns.barplot(data=ind_summary, x="industry", y="total_profit", palette="viridis")
plt.title("Total Profit by Industry")
plt.xlabel("Industry")
plt.ylabel("Total Profit ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "profit_by_industry.png")
plt.close()

# Chart 2: Default Rate by Region
plt.figure(figsize=(10, 6))
sns.barplot(data=reg_summary, x="region", y="default_rate_pct", palette="magma")
plt.title("Default Rate (%) by Region")
plt.xlabel("Region")
plt.ylabel("Default Rate (%)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig(CHARTS_DIR / "default_rate_by_region.png")
plt.close()

# Chart 3: Profit Margin vs Interest Rate
plt.figure(figsize=(10, 6))
sns.scatterplot(data=df, x="interest_rate", y="profit_margin_pct", hue="loan_status", s=100)
plt.title("Profit Margin (%) vs Interest Rate (%)")
plt.xlabel("Interest Rate (%)")
plt.ylabel("Profit Margin (%)")
plt.tight_layout()
plt.savefig(CHARTS_DIR / "profit_margin_vs_interest_rate.png")
plt.close()

print("\nAnalysis complete. Charts saved to:", CHARTS_DIR)
