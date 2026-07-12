# CodeAlpha_ExploratoryDataAnalysis

**Internship:** CodeAlpha Data Analytics Internship
**Task:** Task 2 — Exploratory Data Analysis (EDA)
**Dataset:** Titanic Passenger Data (891 passengers, 15 columns)

## 📌 Objective
Perform a full exploratory data analysis on the Titanic dataset to understand
passenger demographics, survival patterns, and data quality issues — asking
meaningful questions before diving into conclusions.

## 🔧 Tools Used
- Python, Pandas, NumPy
- Matplotlib, Seaborn (visualization)
- SciPy (hypothesis testing: chi-square, t-test)

## 🗂️ Project Structure
```
CodeAlpha_ExploratoryDataAnalysis/
├── eda_titanic.py            # Main analysis script
├── titanic.csv                # Dataset
├── eda_summary_report.txt     # Generated text summary of findings
├── charts/
│   ├── 01_univariate_analysis.png
│   ├── 02_bivariate_analysis.png
│   └── 03_correlation_heatmap.png
└── README.md
```

## 🧭 Workflow
1. **Data overview** — shape, structure, sample rows
2. **Data types & missing values** — identified `deck` (77% missing) and
   `age` (20% missing) as the columns needing attention
3. **Summary statistics** for numeric fields
4. **Univariate analysis** — age, fare, class, survival distributions
5. **Bivariate analysis** — survival rate by class, gender, embarkation port
6. **Correlation heatmap** across numeric features
7. **Hypothesis testing**
   - Class vs Survival → Chi-square test
   - Gender vs Survival → Chi-square test
   - Age vs Survival → Independent t-test

## 📊 Key Insights
- Overall survival rate: **38.4%**
- 1st class passengers survived at **63%**, vs only **24.2%** for 3rd class
- Female survival rate (**74.2%**) was drastically higher than male (**18.9%**),
  confirming the "women and children first" evacuation policy
- Class, gender, and age all showed **statistically significant** relationships
  with survival (p < 0.05)
- `deck` and `age` need imputation/handling before any modeling step

## ▶️ How to Run
```bash
pip install pandas numpy matplotlib seaborn scipy
python eda_titanic.py
```

## 📤 Submission Checklist
- [x] Source code uploaded to GitHub as `CodeAlpha_ExploratoryDataAnalysis`
- [ ] LinkedIn post tagging @CodeAlpha with video explanation + repo link
- [ ] Submission form completed
