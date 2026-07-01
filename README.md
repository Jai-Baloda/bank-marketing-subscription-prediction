# Predicting Term Deposit Subscriptions in Retail Banking

**Binary classification model on 40,964 customer interactions, built and validated in R using logistic regression.**

Mass marketing is expensive and wears customers out. This project builds a propensity model that predicts which customers are likely to subscribe to a term deposit, so a bank can target outreach, cut wasted contact, and protect customer relationships.

---

## Business problem

A retail bank running a direct marketing campaign wants to move away from contacting everyone and toward contacting the right people. The goal was to predict subscription likelihood from customer behaviour, demographics, financial profile, and the wider economic climate, then translate that into practical targeting rules the marketing team can act on.

## Approach

- **Data:** 40,964 customer interactions from a direct marketing campaign, cleaned for missing values and inconsistent category labels.
- **Method:** Logistic regression built through a four-stage hierarchical process (behavioural baseline, then social, financial, and macroeconomic blocks added in turn) to see what each layer of information contributes.
- **Interpretation:** Coefficients converted to odds ratios so the results read as plain-language business levers rather than raw statistics.
- **Validation:** 80/20 train-test split with stratified sampling, then diagnostics (VIF for multicollinearity, Cook's Distance for influential cases, residual analysis) and a confusion matrix on the held-out test set.
- **Tools:** R (`caret`, `car`, `ggplot2`, `stargazer`, `dplyr`, `psych`).

## Key findings

- The final model reached **91.4% overall accuracy** on unseen data, with a Nagelkerke R² of 0.477.
- **Previous campaign success is the single strongest predictor:** customers who subscribed before are roughly **9x** more likely to subscribe again, a clear "who to call first" signal.
- **Talk time matters:** longer, more engaged calls strongly raise subscription odds, so engagement quality is a better signal than contact volume.
- **More contacts hurt:** repeatedly calling the same customer lowers the chance of success, evidence of marketing fatigue and a case for capping outreach.
- **Economic timing counts:** a worsening employment rate sharply reduces subscription likelihood, so campaign timing should track the wider economy.
- The model is very good at correctly screening out uninterested customers; catching every "yes" is harder, which is the honest trade-off and a target for future work.

## Why this is relevant beyond banking

The core skill here is propensity and classification modelling: scoring a large population to prioritise where limited resources go, and converting model output into decision rules. That maps directly onto operations problems such as demand targeting, churn and risk scoring, and prioritising accounts or shipments, not just marketing.

## Visuals

![Hypothesis testing results](confusion_matrix.png)
*Bivariate tests across all five hypotheses, each significant at p < 0.001, confirming the predictors before modelling.*

![Contact duration vs subscription](key_driver_chart.png)
*Subscribers show substantially longer call durations, the strongest behavioural driver of subscription.*

## Repository contents

| File | Description |
|------|-------------|
| `bank_marketing_logistic_regression.R` | Full R script: cleaning, association tests, four-stage logistic regression, odds ratios, and diagnostics |
| `Bank_Marketing_Logistic_Report.pdf` | Full written report with methodology, results, and business recommendations |
| `confusion_matrix.png` / `key_driver_chart.png` | Key visuals (hypothesis-testing table and contact-duration chart) |

## Reproducing this

Place the dataset in the same folder as the script (or set your own working directory at the top), then run `bank_marketing_logistic_regression.R`. Required packages are listed at the top of the script.

> *Note: the original dataset is not redistributed here as it was provided for coursework. The methodology and code are fully reproducible with any comparable marketing dataset.*
