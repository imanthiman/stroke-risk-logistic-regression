### Stroke Risk Prediction Using Logistic Regression

PostgreSQL → Python Clinical Modeling Pipeline

## Project Objective

This project demonstrates an end-to-end data science workflow:
	•	Connect PostgreSQL database to Python using SQLAlchemy
	•	Perform multivariable logistic regression using statsmodels
	•	Interpret adjusted odds ratios with 95% confidence intervals
	•	Evaluate model discrimination using ROC-AUC
	•	Compare standardized vs unstandardized effect sizes
	•	Visualize results using forest plots

The goal is to showcase statistical modeling competence and SQL–Python integration in a clinical dataset.

⸻

## Tech Stack
	•	PostgreSQL
	•	SQLAlchemy
	•	Pandas
	•	Statsmodels
	•	Scikit-learn
	•	Matplotlib

⸻

## Dataset

Data was stored in PostgreSQL and engineered prior to modeling.

Features include:
	•	Age (per 10 years)
	•	Hypertension
	•	Heart disease
	•	Average glucose level
	•	BMI
	•	Smoking status
	•	Sex
	•	Marital status
	•	Residence type

Target variable:
	•	Stroke (binary outcome)

⸻

## Methods
	1.	Checked multicollinearity using Variance Inflation Factor (VIF)
	2.	Built unstandardized logistic regression for clinical interpretability
	3.	Built standardized logistic regression for effect size comparison
	4.	Calculated adjusted Odds Ratios and 95% Confidence Intervals
	5.	Evaluated model discrimination using ROC-AUC
	6.	Generated forest plots on log scale

⸻

## Results
	•	Sample size: 4,909 patients
	•	Pseudo R²: 0.208
	•	ROC-AUC: 0.852

Key Independent Predictors
	•	Age (per 10 years): OR ≈ 2.0
	•	Hypertension: OR ≈ 1.68
	•	Average glucose level: statistically significant independent predictor

No concerning multicollinearity detected (all VIF < 5).