"""
CodeAlpha Data Analytics Internship
Task 2: Exploratory Data Analysis (EDA)
Dataset: Titanic Passenger Data
Author: Zeeshan

This script performs a complete EDA workflow:
1. Load & inspect the data
2. Check structure, data types, missing values
3. Univariate analysis (single variable distributions)
4. Bivariate analysis (relationships between variables)
5. Correlation analysis
6. Hypothesis testing (statistical validation)
7. Key insights summary
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ------------------------------------------------------------------
# 1. LOAD DATA
# ------------------------------------------------------------------
df = pd.read_csv("titanic.csv")
print("=" * 60)
print("STEP 1: DATA OVERVIEW")
print("=" * 60)
print(f"Shape: {df.shape}")
print("\nFirst 5 rows:\n", df.head())

# ------------------------------------------------------------------
# 2. STRUCTURE & DATA TYPES
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2: DATA TYPES & INFO")
print("=" * 60)
print(df.dtypes)

# ------------------------------------------------------------------
# 3. MISSING VALUES
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3: MISSING VALUES")
print("=" * 60)
missing = df.isnull().sum()
missing_pct = (missing / len(df) * 100).round(2)
missing_df = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
missing_df = missing_df[missing_df.missing_count > 0].sort_values("missing_count", ascending=False)
print(missing_df)

# ------------------------------------------------------------------
# 4. SUMMARY STATISTICS
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4: SUMMARY STATISTICS (numeric columns)")
print("=" * 60)
print(df.describe())

# ------------------------------------------------------------------
# 5. UNIVARIATE ANALYSIS
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

sns.histplot(df["age"].dropna(), bins=30, kde=True, ax=axes[0, 0], color="#4C72B0")
axes[0, 0].set_title("Age Distribution")

sns.countplot(x="pclass", data=df, ax=axes[0, 1], palette="viridis")
axes[0, 1].set_title("Passenger Class Distribution")

sns.countplot(x="survived", data=df, ax=axes[1, 0], palette="Set2")
axes[1, 0].set_title("Survival Count (0 = No, 1 = Yes)")

sns.histplot(df["fare"], bins=40, kde=True, ax=axes[1, 1], color="#DD8452")
axes[1, 1].set_title("Fare Distribution")

plt.tight_layout()
plt.savefig("charts/01_univariate_analysis.png")
plt.close()

# ------------------------------------------------------------------
# 6. BIVARIATE ANALYSIS
# ------------------------------------------------------------------
fig, axes = plt.subplots(2, 2, figsize=(11, 8))

sns.barplot(x="pclass", y="survived", data=df, ax=axes[0, 0], palette="Blues_d")
axes[0, 0].set_title("Survival Rate by Passenger Class")
axes[0, 0].set_ylabel("Survival Rate")

sns.barplot(x="sex", y="survived", data=df, ax=axes[0, 1], palette="Set1")
axes[0, 1].set_title("Survival Rate by Gender")
axes[0, 1].set_ylabel("Survival Rate")

sns.boxplot(x="survived", y="age", data=df, ax=axes[1, 0], palette="pastel")
axes[1, 0].set_title("Age Distribution by Survival")

sns.barplot(x="embarked", y="survived", data=df, ax=axes[1, 1], palette="magma")
axes[1, 1].set_title("Survival Rate by Embarkation Port")

plt.tight_layout()
plt.savefig("charts/02_bivariate_analysis.png")
plt.close()

# ------------------------------------------------------------------
# 7. CORRELATION HEATMAP
# ------------------------------------------------------------------
plt.figure(figsize=(8, 6))
numeric_df = df.select_dtypes(include=[np.number])
corr = numeric_df.corr()
sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
plt.title("Correlation Heatmap (Numeric Features)")
plt.tight_layout()
plt.savefig("charts/03_correlation_heatmap.png")
plt.close()

# ------------------------------------------------------------------
# 8. HYPOTHESIS TESTING
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5: HYPOTHESIS TESTING")
print("=" * 60)

# H1: Does passenger class affect survival? (Chi-square test)
contingency = pd.crosstab(df["pclass"], df["survived"])
chi2, p_val, dof, expected = stats.chi2_contingency(contingency)
print(f"\nH1: Passenger class vs Survival (Chi-Square Test)")
print(f"Chi2 = {chi2:.3f}, p-value = {p_val:.5f}")
print("=> Statistically significant relationship" if p_val < 0.05 else "=> No significant relationship")

# H2: Does gender affect survival? (Chi-square test)
contingency2 = pd.crosstab(df["sex"], df["survived"])
chi2_2, p_val2, _, _ = stats.chi2_contingency(contingency2)
print(f"\nH2: Gender vs Survival (Chi-Square Test)")
print(f"Chi2 = {chi2_2:.3f}, p-value = {p_val2:.5f}")
print("=> Statistically significant relationship" if p_val2 < 0.05 else "=> No significant relationship")

# H3: Do survivors have significantly different average age? (t-test)
age_survived = df[df.survived == 1]["age"].dropna()
age_died = df[df.survived == 0]["age"].dropna()
t_stat, p_val3 = stats.ttest_ind(age_survived, age_died, equal_var=False)
print(f"\nH3: Age difference between survivors and non-survivors (t-test)")
print(f"t-stat = {t_stat:.3f}, p-value = {p_val3:.5f}")
print("=> Statistically significant difference" if p_val3 < 0.05 else "=> No significant difference")

# ------------------------------------------------------------------
# 9. KEY INSIGHTS
# ------------------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6: KEY INSIGHTS")
print("=" * 60)

survival_rate_overall = df["survived"].mean() * 100
survival_by_class = df.groupby("pclass")["survived"].mean() * 100
survival_by_sex = df.groupby("sex")["survived"].mean() * 100

insights = f"""
1. Overall survival rate: {survival_rate_overall:.1f}%
2. Survival rate by class -> 1st: {survival_by_class[1]:.1f}%, 2nd: {survival_by_class[2]:.1f}%, 3rd: {survival_by_class[3]:.1f}%
   => Wealthier passengers (1st class) had a much higher chance of survival.
3. Survival rate by gender -> Female: {survival_by_sex['female']:.1f}%, Male: {survival_by_sex['male']:.1f}%
   => "Women and children first" policy is clearly reflected in the data.
4. The 'deck' and 'age' columns have the most missing data and would need imputation
   or removal before building predictive models.
5. Fare and Pclass are negatively correlated, confirming fare is a good proxy for class/wealth.
"""
print(insights)

with open("eda_summary_report.txt", "w") as f:
    f.write("CODEALPHA - EXPLORATORY DATA ANALYSIS SUMMARY REPORT\n")
    f.write("Dataset: Titanic Passenger Data\n\n")
    f.write(f"Missing Values:\n{missing_df.to_string()}\n\n")
    f.write(f"Hypothesis Test 1 (Class vs Survival): p={p_val:.5f}\n")
    f.write(f"Hypothesis Test 2 (Gender vs Survival): p={p_val2:.5f}\n")
    f.write(f"Hypothesis Test 3 (Age vs Survival): p={p_val3:.5f}\n")
    f.write(insights)

print("\nAll charts saved in 'charts/' folder.")
print("Summary report saved as 'eda_summary_report.txt'.")
