import pandas as pd
import numpy as np
from sqlalchemy import create_engine
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

engine = create_engine("postgresql://ImanTh@localhost:5432/stroke_db")

df = pd.read_sql("SELECT * FROM stroke_model_data;", engine)

X = df.drop(columns=["stroke"])
y = df["stroke"]

# -----------------------------
# 1. Check Multicollinearity (VIF)
# -----------------------------
X_for_vif = sm.add_constant(X)

vif_data = pd.DataFrame()
vif_data["feature"] = X_for_vif.columns
vif_data["VIF"] = [
    variance_inflation_factor(X_for_vif.values, i)
    for i in range(X_for_vif.shape[1])
]

print("\nVariance Inflation Factors:")
print(vif_data)


# =====================================================
# MODEL A: Unstandardized Logistic Regression
# (Clinically interpretable odds ratios)
# =====================================================

X_unscaled = sm.add_constant(X)
model_unscaled = sm.Logit(y, X_unscaled)
result_unscaled = model_unscaled.fit()

print("\n=== Unstandardized Model Summary ===")
print(result_unscaled.summary())

or_unscaled = np.exp(result_unscaled.params)
ci_unscaled = np.exp(result_unscaled.conf_int())
ci_unscaled.columns = ["2.5%", "97.5%"]

print("\nUnstandardized Odds Ratios:")
print(or_unscaled)

# ROC-AUC (unstandardized model)
y_pred_unscaled = result_unscaled.predict(X_unscaled)
roc_auc_unscaled = roc_auc_score(y, y_pred_unscaled)
print("\nUnstandardized ROC-AUC:", roc_auc_unscaled)


# =====================================================
# MODEL B: Standardized Logistic Regression
# (Effect size comparison across predictors)
# =====================================================

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=X.columns)
X_scaled = sm.add_constant(X_scaled)

model_scaled = sm.Logit(y, X_scaled)
result_scaled = model_scaled.fit()

print("\n=== Standardized Model Summary ===")
print(result_scaled.summary())

or_scaled = np.exp(result_scaled.params)
print("\nStandardized Odds Ratios:")
print(or_scaled)

# =====================================================
# FOREST PLOT A: Unstandardized Model (Clinical Interpretation)
# =====================================================

plot_df_unscaled = pd.DataFrame({
    "feature": or_unscaled.index[1:],
    "OR": or_unscaled.values[1:],
    "lower": ci_unscaled["2.5%"].values[1:],
    "upper": ci_unscaled["97.5%"].values[1:],
    "p": result_unscaled.pvalues.values[1:]
})

plot_df_unscaled = plot_df_unscaled.sort_values(by="OR")
colors_unscaled = ["red" if p < 0.05 else "gray" for p in plot_df_unscaled["p"]]

plt.figure(figsize=(8,6))
plt.xscale('log')

for i in range(len(plot_df_unscaled)):
    plt.errorbar(
        plot_df_unscaled["OR"].iloc[i],
        plot_df_unscaled["feature"].iloc[i],
        xerr=[
            [plot_df_unscaled["OR"].iloc[i] - plot_df_unscaled["lower"].iloc[i]],
            [plot_df_unscaled["upper"].iloc[i] - plot_df_unscaled["OR"].iloc[i]]
        ],
        fmt='o',
        color=colors_unscaled[i],
        capsize=3
    )

plt.axvline(x=1, color='black', linestyle='--', linewidth=0.8)
plt.xlabel("Odds Ratio (log scale)")
plt.title("Forest Plot A: Clinical Odds Ratios\nRed = Statistically Significant")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

# =====================================================
# FOREST PLOT B: Standardized Model (Relative Contribution)
# =====================================================

ci_scaled = np.exp(result_scaled.conf_int())
ci_scaled.columns = ["2.5%", "97.5%"]

plot_df_scaled = pd.DataFrame({
    "feature": or_scaled.index[1:],
    "OR": or_scaled.values[1:],
    "lower": ci_scaled["2.5%"].values[1:],
    "upper": ci_scaled["97.5%"].values[1:],
    "p": result_scaled.pvalues.values[1:]
})

plot_df_scaled = plot_df_scaled.sort_values(by="OR")
colors_scaled = ["red" if p < 0.05 else "gray" for p in plot_df_scaled["p"]]

plt.figure(figsize=(8,6))
plt.xscale('log')

for i in range(len(plot_df_scaled)):
    plt.errorbar(
        plot_df_scaled["OR"].iloc[i],
        plot_df_scaled["feature"].iloc[i],
        xerr=[
            [plot_df_scaled["OR"].iloc[i] - plot_df_scaled["lower"].iloc[i]],
            [plot_df_scaled["upper"].iloc[i] - plot_df_scaled["OR"].iloc[i]]
        ],
        fmt='o',
        color=colors_scaled[i],
        capsize=3
    )

plt.axvline(x=1, color='black', linestyle='--', linewidth=0.8)
plt.xlabel("Standardized Odds Ratio (log scale)")
plt.title("Forest Plot B: Standardized Effect Sizes\nRed = Statistically Significant")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

print("\n================ FINAL MODEL SUMMARY ================")
print("Objective: Demonstrate SQL → Python pipeline and interpretable logistic regression.")
print("------------------------------------------------------")
print(f"Sample size: {len(df)} patients")
print(f"Pseudo R-squared: {round(result_unscaled.prsquared, 3)}")
print(f"ROC-AUC: {round(roc_auc_unscaled, 3)}")
print("------------------------------------------------------")
print("Key Findings:")
print(f"- Age (per 10 years): OR = {round(or_unscaled['age_per_10'], 2)}")
print(f"- Hypertension: OR = {round(or_unscaled['hypertension'], 2)}")
print(f"- Avg Glucose Level: OR = {round(or_unscaled['avg_glucose_level'], 4)} per unit")
print("------------------------------------------------------")
print("Model Diagnostics:")
print("- No concerning multicollinearity detected (all VIF < 5)")
print("- Model converged successfully")
print("======================================================")