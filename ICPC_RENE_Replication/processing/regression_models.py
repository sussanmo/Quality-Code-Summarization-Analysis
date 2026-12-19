"""Participant regression and leave-one-out calculations."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.stats.diagnostic import het_breuschpagan, linear_reset
from statsmodels.stats.outliers_influence import variance_inflation_factor
OUTCOME = "AggregateQuality_Mean"

CATEGORIES = [
    ("Function/Method Declaration", "FunctionMethodDeclaration"),
    ("Conditional Statement", "ConditionalStatement"),
    ("Parameter", "Parameter"),
    ("Variable Declaration", "VariableDeclaration"),
    ("Argument", "Argument"),
    ("Loop", "Loop"),
    ("Method Call", "MethodCall"),
    ("Conditional Block", "ConditionalBlock"),
]

OVERALL = [
    "FixationCount_PerAvailableToken", "MeanFixationDuration_Weighted",
    "TokenSwitches_MeanPerMethod", "CodeSummarySwitches_MeanPerMethod",
]

SEMANTIC = [f"SemanticFD_{suffix}_WeightedMean" for _, suffix in CATEGORIES]


def run_ols(frame, predictors):
    """Fit OLS with standardized predictors, preserving raw-scale outcome."""
    data = frame[["Participant", OUTCOME, *predictors]].dropna().copy()
    if len(data) <= len(predictors) + 1:
        raise ValueError("Insufficient residual degrees of freedom")
    matrix = data[predictors].to_numpy(dtype=float)
    if not np.isfinite(matrix).all() or not np.isfinite(data[OUTCOME]).all():
        raise ValueError("Non-finite model data")
    means = data[predictors].mean()
    sds = data[predictors].std(ddof=1)
    if sds.le(0).any() or not np.isfinite(sds).all():
        raise ValueError("Zero or invalid predictor SD")
    z = (data[predictors] - means) / sds
    design = sm.add_constant(z, has_constant="add")
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError("Rank-deficient design")
    fit = sm.OLS(data[OUTCOME], design, missing="raise").fit()
    params, p_values = {}, {}
    for predictor in predictors:
        params[predictor] = float(fit.params[predictor])
        p_values[predictor] = float(fit.pvalues[predictor])
    params["Intercept"] = float(fit.params["const"])
    p_values["Intercept"] = float(fit.pvalues["const"])
    return {
        "fit": fit,
        "participants": data["Participant"].tolist(),
        "N": len(data),
        "F": float(fit.fvalue),
        "df1": int(fit.df_model),
        "df2": int(fit.df_resid),
        "OmnibusP": float(fit.f_pvalue),
        "R2": float(fit.rsquared),
        "AdjustedR2": float(fit.rsquared_adj),
        "coefficients": params,
        "coefficient_p": p_values,
    }

def number(value):
    return f"{value:.5g}"


def model_results(data, name, predictors, expected_n):
    """Fit one OLS model and return inference, diagnostics, and readable text.

    Only the predictor columns are z-standardized, using sample SD (ddof=1)
    among complete cases. The outcome remains on its original AggregateQuality
    scale. Coefficients therefore represent outcome change per one-SD
    predictor increase, conditional on the other model predictors.

    The diagnostic p-values and influence thresholds below flag potential
    issues; they do not prove an assumption violation and do not alter the
    fitted sample.
    """
    subset = data[["Participant", OUTCOME, *predictors]].dropna().copy()
    if len(subset) != expected_n:
        raise ValueError(f"{name}: expected N={expected_n}, found {len(subset)}")
    values = subset[[OUTCOME, *predictors]].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"{name}: non-finite outcome or predictors")
    means = subset[predictors].mean()
    sds = subset[predictors].std(ddof=1)
    if (sds <= 0).any() or not np.isfinite(sds).all():
        raise ValueError(f"{name}: predictor has zero or invalid sample SD")
    x = (subset[predictors] - means) / sds
    x.columns = [f"{column}_z" for column in predictors]
    design = sm.add_constant(x, has_constant="add")
    if np.linalg.matrix_rank(design.to_numpy()) != design.shape[1]:
        raise ValueError(f"{name}: design matrix is rank deficient")
    fit = sm.OLS(subset[OUTCOME], design, missing="raise").fit()
    if fit.df_resid <= 1 or fit.mse_resid <= 0:
        raise ValueError(f"{name}: insufficient residual degrees of freedom or zero residual variance")

    reset = linear_reset(fit, power=2, test_type="fitted", use_f=True)
    _, bp_p, _, bp_fp = het_breuschpagan(fit.resid, design, robust=True)
    shapiro = stats.shapiro(fit.resid)
    residual_sorted = np.sort(np.asarray(fit.resid))
    quantiles = stats.norm.ppf((np.arange(len(subset)) + 0.5) / len(subset))
    qq_correlation = float(np.corrcoef(quantiles, residual_sorted)[0, 1])
    influence = fit.get_influence()
    cooks = np.asarray(influence.cooks_distance[0])
    studentized = np.asarray(influence.resid_studentized_external)
    leverage = np.asarray(influence.hat_matrix_diag)
    vif = pd.Series(
        [variance_inflation_factor(design.to_numpy(), i + 1)
         for i in range(len(predictors))],
        index=x.columns,
    )
    if (not np.isfinite([reset.pvalue, bp_p, bp_fp, shapiro.pvalue,
                         qq_correlation]).all()
            or not np.isfinite(cooks).all() or not np.isfinite(studentized).all()
            or not np.isfinite(vif).all()):
        raise ValueError(f"{name}: non-finite diagnostic values")
    cook_limit = 4 / len(subset)
    leverage_limit = 2 * design.shape[1] / len(subset)
    influential = [
        f"{participant} (Cook's D={number(cook)}, externally studentized residual={number(resid)})"
        for participant, cook, resid in zip(subset.Participant, cooks, studentized)
        if cook > cook_limit or abs(resid) > 2
    ]
    high_leverage = [
        f"{participant} (h={number(hat)})"
        for participant, hat in zip(subset.Participant, leverage)
        if hat > leverage_limit
    ]
    vif_concerns = [
        f"{column}={number(value)} ({'>=10 strong' if value >= 10 else '>=5 potential'})"
        for column, value in vif.items() if value >= 5
    ]
    linear_concern = float(reset.pvalue) < 0.05
    variance_concern = float(bp_p) < 0.05
    qq_concern = float(shapiro.pvalue) < 0.05
    diagnostic_concern = (
        linear_concern or variance_concern or qq_concern or bool(influential)
        or bool(high_leverage) or bool(vif_concerns)
    )
    coefficients = []
    confidence = fit.conf_int()
    for column in design.columns:
        coefficients.append({
            "Model": name,
            "Predictor": "Intercept" if column == "const" else column,
            "StandardizedEstimate": fit.params[column],
            "SE": fit.bse[column],
            "CI_Lower": confidence.loc[column, 0],
            "CI_Upper": confidence.loc[column, 1],
            "t": fit.tvalues[column],
            "p": fit.pvalues[column],
            "VIF": vif[column] if column != "const" else np.nan,
        })
    coefficient_frame = pd.DataFrame(coefficients)
    formula = f"{OUTCOME} ~ " + " + ".join(x.columns)
    omitted = data.loc[~data.Participant.isin(subset.Participant), "Participant"].tolist()
    issues = []
    if linear_concern:
        issues.append("RESET suggests possible nonlinearity")
    if variance_concern:
        issues.append("Breusch-Pagan suggests unequal residual variance")
    if qq_concern:
        issues.append("Shapiro-Wilk/Q-Q screen suggests non-normal residuals")
    if influential:
        issues.append("potentially influential/outlying participants")
    if high_leverage:
        issues.append("high-leverage participants")
    if vif_concerns:
        issues.append("elevated VIF")
    summary = {
        "Model": name, "Formula": formula, "N": len(subset),
        "ExcludedMissingParticipantIDs": "; ".join(omitted),
        "F": float(fit.fvalue), "df1": int(fit.df_model), "df2": int(fit.df_resid),
        "OmnibusP": float(fit.f_pvalue), "R2": fit.rsquared,
        "AdjustedR2": fit.rsquared_adj,
        "OmnibusSignificant": "Yes" if fit.f_pvalue < 0.05 else "No",
        "LinearityRESET_P": float(reset.pvalue), "ResidualVarianceBP_P": bp_p,
        "ResidualVarianceBP_F_P": bp_fp, "QQ_ShapiroP": float(shapiro.pvalue),
        "QQ_Correlation": qq_correlation, "MaximumVIF": float(vif.max()),
        "VIFConcerns": "; ".join(vif_concerns),
        "InfluentialParticipants": "; ".join(influential),
        "HighLeverageParticipants": "; ".join(high_leverage),
        "DiagnosticsFlag": "Concern" if diagnostic_concern else "No screen flagged",
        "DiagnosticIssues": "; ".join(issues),
    }

    rows = [
        f"MODEL: {name}",
        f"Formula: {formula}",
        f"N: {len(subset)}" + (f" (excluded for missing data: {', '.join(omitted)})" if omitted else ""),
        f"Overall model: F({int(fit.df_model)}, {int(fit.df_resid)}) = {number(fit.fvalue)} "
        f"p = {number(fit.f_pvalue)} R² = {number(fit.rsquared)} "
        f"Adjusted R² = {number(fit.rsquared_adj)}",
        "",
        "Diagnostics:",
        f"- Linearity check: {'concern' if linear_concern else 'no screen flagged'} "
        f"(quadratic fitted-value RESET p={number(reset.pvalue)})",
        f"- Residual variance check: {'concern' if variance_concern else 'no screen flagged'} "
        f"(Koenker Breusch-Pagan LM p={number(bp_p)})",
        f"- Q-Q check: {'concern' if qq_concern else 'no screen flagged'} "
        f"(Shapiro-Wilk p={number(shapiro.pvalue)}; numerical Q-Q correlation={number(qq_correlation)}; no plot)",
        f"- Influential participants (Cook's D > {number(cook_limit)} or |external studentized residual| > 2): "
        + ("; ".join(influential) if influential else "None"),
        f"- High leverage participants (h > {number(leverage_limit)}): "
        + ("; ".join(high_leverage) if high_leverage else "None"),
        "- VIF concerns: " + ("; ".join(vif_concerns) if vif_concerns else "None"),
        "- Model diagnostic flag: " + ("CONCERN: " + "; ".join(issues) if issues else "No screen flagged"),
        "",
        "Coefficients:",
        "Predictor | Standardized Estimate | SE | 95% CI | t | p",
    ]
    for row in coefficients:
        rows.append(
            f"{row['Predictor']} | {number(row['StandardizedEstimate'])} | "
            f"{number(row['SE'])} | [{number(row['CI_Lower'])}, {number(row['CI_Upper'])}] | "
            f"{number(row['t'])} | {number(row['p'])}"
        )
    rows.extend(["", "Interpretation:"])
    if diagnostic_concern:
        rows.append("- Diagnostics flag this model; p-values and coefficient directions are provisional, "
                    "not robust inferential conclusions.")
    rows.append(
        f"- Nominal omnibus p {'is' if fit.f_pvalue < 0.05 else 'is not'} below .05"
        + ("; do not overinterpret individual coefficients when the omnibus is not significant."
           if fit.f_pvalue >= 0.05 else ".")
    )
    for row in coefficients[1:]:
        direction = "positive" if row["StandardizedEstimate"] > 0 else (
            "negative" if row["StandardizedEstimate"] < 0 else "zero")
        significance = "; nominal p < .05" if row["p"] < 0.05 else ""
        rows.append(f"- {row['Predictor']}: {direction}{significance}.")
    return summary, coefficient_frame, "\n".join(rows)
