# Insurance Cross-Selling — Propensity Model

## Problem
An insurance company wants to identify which existing health insurance customers are likely to also purchase vehicle insurance — targeting the full customer base is expensive; a propensity model focuses outreach on high-probability customers.

## Dataset
Customer records with features: age, gender, driving license, region, vehicle age, vehicle damage history, previous insurance, annual premium, sales channel, days associated.

## Approach

| Step | Choice | Why |
|---|---|---|
| EDA | Bivariate analysis vs TARGET | Identify which features actually drive purchase intent |
| Statistical testing | Chi² for categoricals, Mann-Whitney for numerics | Non-parametric tests — avoids normality assumption on skewed distributions |
| Encoding | OrdinalEncoder / OHE based on cardinality | Low-cardinality → OHE; high-cardinality ordinal → label encoding |
| Model | Logistic Regression baseline + comparison | Interpretable coefficients = direct actionability for sales team |

## Key Insight
Vehicle damage history and vehicle age are the strongest discriminators — customers who have experienced damage and own older vehicles show significantly higher cross-sell propensity. This has direct implications for campaign targeting strategy.

## What I Would Do Differently
- Add a ranking metric (NDCG / Lift curve) — in cross-sell the order of contacts matters more than raw accuracy
- Test a gradient boosting model for comparison
- Segment analysis: propensity may differ significantly by region or sales channel

## Stack
`Python` · `pandas` · `scikit-learn` · `statsmodels` · `seaborn` · `matplotlib`

---
*Part of [Davide Incaini's data science portfolio](https://github.com/davideincaini)*
