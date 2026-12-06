"""估計議題二 OLS，並輸出模型診斷、影響點與預先指定的敏感度分析。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from statsmodels.graphics.gofplots import qqplot
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.config import find_project_root, load_config, package_versions, set_random_seed
from src.io_utils import resolve_path


Q2_REQUIRED_COLUMNS = ["SubjectID", "Age", "Sex", "eTIV", "CDR", "nWBV"]
ALPHA = 0.05


def _cdr_term(label: str) -> str:
    """將合併後的 CDR 類別轉成可讀且穩定的 dummy 欄位名稱。"""
    return {
        "0.5": "CDR_0.5",
        ">=1": "CDR_ge1",
        "0 / 0.5": "CDR_0_or_0.5",
        "0.5 / >=1": "CDR_0.5_or_ge1",
        "0 / 0.5 / >=1": "CDR_all",
    }.get(label, "CDR_" + label.replace(">=", "ge").replace(" / ", "_or_"))


def _merge_rare_cdr_groups(
    cdr: pd.Series, min_cell_n: int
) -> tuple[pd.Series, list[str]]:
    """依序合併相鄰稀少 CDR 組，避免以極少數類別估計不穩定係數。"""
    if min_cell_n < 1:
        raise ValueError("min_cell_n must be a positive integer")
    numeric = pd.to_numeric(cdr, errors="coerce")
    invalid = cdr.notna() & numeric.isna()
    if invalid.any() or numeric.isna().any():
        raise ValueError("Q2 requires observed numeric CDR labels")
    unexpected = sorted(set(numeric.unique()) - {0.0, 0.5, 1.0, 2.0})
    if unexpected:
        raise ValueError(f"Q2 found unsupported CDR values: {unexpected}")

    labels = pd.Series(index=numeric.index, dtype="object")
    labels.loc[numeric == 0] = "0"
    labels.loc[numeric == 0.5] = "0.5"
    labels.loc[numeric >= 1] = ">=1"
    groups: list[tuple[str, set[str]]] = [
        ("0", {"0"}),
        ("0.5", {"0.5"}),
        (">=1", {">=1"}),
    ]
    while len(groups) > 1:
        counts = [
            int(labels.isin(group_values).sum())
            for _, group_values in groups
        ]
        rare_index = next(
            (index for index, count in enumerate(counts) if count < min_cell_n),
            None,
        )
        if rare_index is None:
            break
        neighbors = [
            index
            for index in (rare_index - 1, rare_index + 1)
            if 0 <= index < len(groups)
        ]
        neighbor_index = max(neighbors, key=lambda index: counts[index])
        first_index = min(rare_index, neighbor_index)
        second_index = max(rare_index, neighbor_index)
        first_label, first_values = groups[first_index]
        second_label, second_values = groups[second_index]
        merged_label = f"{first_label} / {second_label}"
        merged_values = first_values | second_values
        groups[first_index : second_index + 1] = [
            (merged_label, merged_values)
        ]

    group_counts = [
        int(labels.isin(group_values).sum()) for _, group_values in groups
    ]
    if len(groups) < 2 or any(count < min_cell_n for count in group_counts):
        raise ValueError(
            "Q2 cannot form at least two CDR groups meeting the configured "
            f"minimum cell count of {min_cell_n}"
        )

    merged = pd.Series(index=numeric.index, dtype="object")
    for label, values in groups:
        merged.loc[labels.isin(values)] = label
    return merged, [label for label, _ in groups]


def prepare_q2_data(data: pd.DataFrame, min_cell_n: int = 10) -> pd.DataFrame:
    """驗證主分析欄位、合併稀少 CDR 類別並以 100 mL 換算 eTIV 單位。"""
    missing_columns = [
        column for column in Q2_REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(f"Q2 input is missing required columns: {missing_columns}")
    frame = data[Q2_REQUIRED_COLUMNS].copy()
    for column in ("Age", "Sex", "eTIV", "CDR", "nWBV"):
        numeric = pd.to_numeric(frame[column], errors="coerce")
        invalid = frame[column].notna() & numeric.isna()
        if invalid.any():
            raise ValueError(f"Q2 column {column} contains non-numeric values")
        frame[column] = numeric
    if frame[Q2_REQUIRED_COLUMNS].isna().any().any():
        raise ValueError(
            "Q2 clean population contains missing model fields; do not impute "
            "CDR or MMSE"
        )
    if frame["SubjectID"].duplicated().any():
        raise ValueError("Q2 population must contain one retained row per subject")
    if not np.isfinite(frame[["Age", "Sex", "eTIV", "CDR", "nWBV"]]).all().all():
        raise ValueError("Q2 input contains infinite values")
    unexpected_sex = sorted(set(frame["Sex"].unique()) - {0, 1})
    if unexpected_sex:
        raise ValueError(f"Q2 found unsupported Sex values: {unexpected_sex}")

    frame["CDR_group"], group_labels = _merge_rare_cdr_groups(
        frame["CDR"], min_cell_n
    )
    frame["CDR_group"] = pd.Categorical(
        frame["CDR_group"], categories=group_labels, ordered=True
    )
    for label in group_labels[1:]:
        frame[_cdr_term(label)] = frame["CDR_group"].astype("string").eq(label).astype(int)
    frame["eTIV_100"] = frame["eTIV"] / 100
    frame.attrs["cdr_group_labels"] = group_labels
    return frame


def _cdr_columns(data: pd.DataFrame) -> list[str]:
    """回傳實際建立的 CDR dummy 欄位，第一組始終作為參考組。"""
    return [
        column
        for column in data.columns
        if column.startswith("CDR_") and column != "CDR_group"
    ]


def _build_design(
    data: pd.DataFrame,
    *,
    include_cdr: bool = True,
    age_origin: float | None = None,
    age_quadratic: bool = False,
    age_cdr_interaction: bool = False,
) -> pd.DataFrame:
    """依指定假說建立 OLS 特徵矩陣；平移連續變項但保留原始單位斜率。"""
    design = pd.DataFrame(index=data.index)
    if age_origin is None:
        design["Age"] = data["Age"]
    else:
        design["Age"] = data["Age"] - age_origin
    age_term = "Age"
    design["Sex"] = data["Sex"]
    # 中心化只改變截距，不改變 Age 每歲及 eTIV 每 100 mL 的係數解讀。
    design["eTIV_100"] = data["eTIV_100"] - data["eTIV_100"].mean()
    if age_quadratic:
        design["Age_sq"] = design[age_term] ** 2

    cdr_columns = _cdr_columns(data) if include_cdr else []
    for column in cdr_columns:
        design[column] = data[column]
    if age_cdr_interaction:
        if age_origin is None:
            raise ValueError("Age-CDR interactions require centered Age")
        for column in cdr_columns:
            interaction_name = f"{age_term}_x_{column}"
            design[interaction_name] = design[age_term] * data[column]
    return design


def _fit_ols(outcome: pd.Series, design: pd.DataFrame) -> tuple[Any, Any]:
    """估計傳統 OLS 與 HC3 協方差結果，並檢查設計矩陣是否可識別。"""
    exog = sm.add_constant(design, has_constant="add")
    if np.linalg.matrix_rank(exog.to_numpy(dtype=float)) < exog.shape[1]:
        raise ValueError("Q2 design matrix is rank deficient")
    ordinary = sm.OLS(outcome, exog).fit()
    robust_hc3 = ordinary.get_robustcov_results(cov_type="HC3")
    return ordinary, robust_hc3


def _coefficient_table(
    ordinary: Any, robust_hc3: Any, cdr_columns: list[str]
) -> pd.DataFrame:
    """整理 OLS/HC3 係數、信賴區間及 CDR 係數相當年齡換算。"""
    classic_ci = ordinary.conf_int()
    hc3_ci = robust_hc3.conf_int()
    age_coefficient = float(ordinary.params.get("Age", np.nan))
    rows = []
    for index, term in enumerate(ordinary.model.exog_names):
        coefficient = float(ordinary.params.iloc[index])
        rows.append(
            {
                "term": term,
                "n": int(ordinary.nobs),
                "coefficient": coefficient,
                "standard_error": float(ordinary.bse.iloc[index]),
                "t_statistic": float(ordinary.tvalues.iloc[index]),
                "p_value": float(ordinary.pvalues.iloc[index]),
                "ci_lower": float(classic_ci.iloc[index, 0]),
                "ci_upper": float(classic_ci.iloc[index, 1]),
                "hc3_standard_error": float(robust_hc3.bse[index]),
                "hc3_t_statistic": float(robust_hc3.tvalues[index]),
                "hc3_p_value": float(robust_hc3.pvalues[index]),
                "hc3_ci_lower": float(hc3_ci[index, 0]),
                "hc3_ci_upper": float(hc3_ci[index, 1]),
                "age_equivalent_years": (
                    coefficient / age_coefficient
                    if term in cdr_columns and age_coefficient != 0
                    else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def _diagnostics(
    ordinary: Any,
    data: pd.DataFrame,
    design: pd.DataFrame,
    alpha: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray]:
    """計算殘差檢定、VIF、影響點門檻與外部 studentized residuals。"""
    influence = ordinary.get_influence()
    studentized = np.asarray(influence.resid_studentized_external)
    shapiro_stat, shapiro_p = stats.shapiro(studentized)
    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(
        ordinary.resid, ordinary.model.exog
    )
    n = int(ordinary.nobs)
    parameter_n = int(ordinary.model.exog.shape[1])
    leverage_threshold = 2 * parameter_n / n
    cooks_threshold = 4 / n
    leverage = np.asarray(influence.hat_matrix_diag)
    cooks_d = np.asarray(influence.cooks_distance[0])
    flagged = (leverage > leverage_threshold) | (cooks_d > cooks_threshold)
    row_source = data.loc[:, ["SubjectID", "Age", "CDR", "CDR_group"]].copy()
    influence_rows = row_source.loc[flagged].copy()
    influence_rows["n"] = n
    influence_rows["leverage"] = leverage[flagged]
    influence_rows["leverage_threshold"] = leverage_threshold
    influence_rows["cooks_d"] = cooks_d[flagged]
    influence_rows["cooks_d_threshold"] = cooks_threshold
    influence_rows["high_leverage"] = leverage[flagged] > leverage_threshold
    influence_rows["high_cooks_d"] = cooks_d[flagged] > cooks_threshold
    influence_rows["studentized_residual"] = studentized[flagged]
    influence_rows = influence_rows.reset_index(drop=True)
    if influence_rows.empty:
        influence_rows = pd.DataFrame(
            columns=[
                "SubjectID",
                "Age",
                "CDR",
                "CDR_group",
                "n",
                "leverage",
                "leverage_threshold",
                "cooks_d",
                "cooks_d_threshold",
                "high_leverage",
                "high_cooks_d",
                "studentized_residual",
            ]
        )

    diagnostic_rows = [
        ("Shapiro-Wilk studentized residuals", shapiro_stat, shapiro_p),
        ("Breusch-Pagan LM", bp_lm, bp_lm_p),
        ("Breusch-Pagan F", bp_f, bp_f_p),
    ]
    diagnostics = pd.DataFrame(
        [
            {
                "test": name,
                "n": n,
                "statistic": float(statistic),
                "p_value": float(p_value),
                "alpha": alpha,
                "interpretation": (
                    "assumption not rejected"
                    if p_value >= alpha
                    else "assumption rejected"
                ),
            }
            for name, statistic, p_value in diagnostic_rows
        ]
    )

    exog = ordinary.model.exog
    exog_names = ordinary.model.exog_names
    vif_rows = [
        {
            "feature": feature,
            "n": n,
            "vif": float(variance_inflation_factor(exog, exog_names.index(feature))),
        }
        for feature in design.columns
    ]
    vif = pd.DataFrame(vif_rows)
    diagnostics.attrs["leverage_threshold"] = leverage_threshold
    diagnostics.attrs["cooks_threshold"] = cooks_threshold
    diagnostics.attrs["max_leverage"] = float(leverage.max())
    diagnostics.attrs["high_leverage_05_n"] = int((leverage >= 0.5).sum())
    diagnostics.attrs["studentized_residuals"] = studentized
    diagnostics.attrs["leverage"] = leverage
    diagnostics.attrs["cooks_d"] = cooks_d
    return diagnostics, vif, influence_rows, studentized


def _compare_nested(full: Any, restricted: Any) -> tuple[float, float, float]:
    """執行巢狀 OLS 模型的部分 F 檢定，回傳 F、p 與 R² 增量。"""
    f_statistic, p_value, _ = full.compare_f_test(restricted)
    return float(f_statistic), float(p_value), float(full.rsquared - restricted.rsquared)


def _sensitivity_row(
    name: str,
    ordinary: Any,
    comparison: tuple[float, float, float] | None = None,
) -> dict[str, Any]:
    """將敏感度模型摘要轉成一列，並附上選用的巢狀 F 檢定。"""
    f_stat, f_p, delta_r2 = comparison or (np.nan, np.nan, np.nan)
    return {
        "analysis": name,
        "n": int(ordinary.nobs),
        "r_squared": float(ordinary.rsquared),
        "adjusted_r_squared": float(ordinary.rsquared_adj),
        "model_f_statistic": float(ordinary.fvalue),
        "model_f_p_value": float(ordinary.f_pvalue),
        "nested_f_statistic": f_stat,
        "nested_f_p_value": f_p,
        "delta_r_squared": delta_r2,
    }


def _sensitivity_analyses(
    clean_core: pd.DataFrame,
    clean_full: pd.DataFrame,
    clean_core65: pd.DataFrame,
    min_cell_n: int,
    age_min: int,
) -> pd.DataFrame:
    """比較 full、Age²、Age×CDR 與 65+ 母體，不改動主分析樣本。"""
    rows = []
    full_data = prepare_q2_data(clean_full, min_cell_n)
    full_design = _build_design(full_data, age_origin=age_min)
    full_fit, _ = _fit_ols(full_data["nWBV"], full_design)
    rows.append(_sensitivity_row("clean_full", full_fit))

    core_data = prepare_q2_data(clean_core, min_cell_n)
    centered_base = _build_design(core_data, age_origin=age_min)
    centered_base_fit, _ = _fit_ols(core_data["nWBV"], centered_base)
    quadratic_design = _build_design(
        core_data, age_origin=age_min, age_quadratic=True
    )
    quadratic_fit, _ = _fit_ols(core_data["nWBV"], quadratic_design)
    rows.append(
        _sensitivity_row(
            "clean_core_age_quadratic",
            quadratic_fit,
            _compare_nested(quadratic_fit, centered_base_fit),
        )
    )

    interaction_design = _build_design(
        core_data, age_origin=age_min, age_cdr_interaction=True
    )
    interaction_fit, _ = _fit_ols(core_data["nWBV"], interaction_design)
    rows.append(
        _sensitivity_row(
            "clean_core_age_cdr_interaction",
            interaction_fit,
            _compare_nested(interaction_fit, centered_base_fit),
        )
    )

    core65_data = prepare_q2_data(clean_core65, min_cell_n)
    core65_design = _build_design(core65_data, age_origin=age_min)
    core65_fit, _ = _fit_ols(core65_data["nWBV"], core65_design)
    rows.append(_sensitivity_row("clean_core_age65", core65_fit))
    return pd.DataFrame(rows)


def _save_validation_plots(
    ordinary: Any,
    coefficients: pd.DataFrame,
    studentized: np.ndarray,
    leverage: np.ndarray,
    output_dir: Path,
) -> None:
    """存下帶樣本數的殘差、studentized Q-Q、係數及影響點診斷圖。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    n = int(ordinary.nobs)
    parameter_n = int(ordinary.model.exog.shape[1])
    leverage_threshold = 2 * parameter_n / n
    cooks_threshold = 4 / n

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(ordinary.fittedvalues, ordinary.resid, alpha=0.75)
    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set(
        xlabel="Fitted nWBV",
        ylabel="Residual",
        title=f"Residuals vs fitted values (n={n})",
    )
    figure.tight_layout()
    figure.savefig(output_dir / "residuals_vs_fitted.png", dpi=150)
    plt.close(figure)

    figure = plt.figure(figsize=(7, 5))
    axis = figure.add_subplot(111)
    qqplot(studentized, line="s", ax=axis)
    axis.set_title(f"Studentized residual Q-Q plot (n={n})")
    figure.tight_layout()
    figure.savefig(output_dir / "residual_qq.png", dpi=150)
    plt.close(figure)

    plotted = coefficients.loc[coefficients["term"] != "const"].copy()
    y_positions = np.arange(len(plotted))
    lower_error = plotted["coefficient"] - plotted["hc3_ci_lower"]
    upper_error = plotted["hc3_ci_upper"] - plotted["coefficient"]
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.errorbar(
        plotted["coefficient"],
        y_positions,
        xerr=np.vstack([lower_error, upper_error]),
        fmt="o",
        capsize=3,
    )
    axis.axvline(0, color="black", linewidth=1, linestyle="--")
    axis.set_yticks(y_positions, plotted["term"])
    axis.set(
        xlabel="Coefficient (HC3 95% CI)",
        title=f"OLS coefficients (n={n})",
    )
    figure.tight_layout()
    figure.savefig(output_dir / "coefficient_plot.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.scatter(leverage, studentized, alpha=0.75)
    axis.axvline(
        leverage_threshold,
        color="darkorange",
        linestyle="--",
        label=f"Leverage threshold = {leverage_threshold:.3f}",
    )
    axis.axhline(0, color="black", linewidth=1, linestyle="--")
    axis.set(
        xlabel="Leverage",
        ylabel="Externally studentized residual",
        title=f"Leverage vs studentized residual (n={n})",
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "leverage_vs_residual.png", dpi=150)
    plt.close(figure)


def run_q2_regression(project_root: Path | None = None) -> dict[str, Any]:
    """執行 core 主分析及 full、年齡曲線、交互作用、65+ 敏感度分析。"""
    root, config = load_config(project_root or find_project_root())
    set_random_seed(int(config["random_seed"]))
    print(f"Project: {config.get('project', {}).get('name', root.name)}")
    print("Package versions:")
    print("\n".join(f"{name}: {version}" for name, version in package_versions().items()))

    processed_dir = resolve_path(root, config["paths"]["processed_output"])
    required_files = {
        name: processed_dir / filename
        for name, filename in {
            "core": "clean_core.csv",
            "full": "clean_full.csv",
            "core65": "clean_core65.csv",
            "sample_flow": "sample_flow.csv",
        }.items()
    }
    for name, path in required_files.items():
        if not path.is_file():
            raise FileNotFoundError(f"Required processed Q2 {name} data not found: {path}")
    clean_core = pd.read_csv(required_files["core"])
    clean_full = pd.read_csv(required_files["full"])
    clean_core65 = pd.read_csv(required_files["core65"])
    sample_flow = pd.read_csv(required_files["sample_flow"])

    analysis_config = config["preprocessing"]
    min_cell_n = int(analysis_config["cdr_min_cell_n"])
    age_min = int(analysis_config["age_min"])
    age_sensitive_min = int(analysis_config["age_sensitive_min"])
    alpha = float(config["q2"]["alpha"])
    etiv_unit_ml = int(config["q2"]["etiv_unit_ml"])
    if etiv_unit_ml != 100:
        raise ValueError("The documented Q2 eTIV scaling unit must be 100 mL")
    for name, frame, minimum_age in (
        ("clean_core", clean_core, age_min),
        ("clean_core65", clean_core65, age_sensitive_min),
    ):
        if (pd.to_numeric(frame["Age"], errors="raise") < minimum_age).any():
            raise ValueError(f"{name} contains rows below its configured age limit")

    # 主分析固定使用 clean_core；clean_full 及 65+ 只作預先規定的敏感度分析。
    data = prepare_q2_data(clean_core, min_cell_n)
    design = _build_design(data, age_origin=age_min)
    ordinary, robust_hc3 = _fit_ols(data["nWBV"], design)
    cdr_columns = _cdr_columns(data)
    coefficients = _coefficient_table(ordinary, robust_hc3, cdr_columns)
    cdr_group_counts = (
        data.groupby("CDR_group", observed=False)
        .size()
        .rename("n")
        .reset_index()
    )
    cdr_group_counts["is_reference"] = (
        cdr_group_counts["CDR_group"].astype("string")
        == str(data["CDR_group"].cat.categories[0])
    )
    cdr_group_counts["dataset_n"] = len(data)
    diagnostics, vif, influence_rows, studentized = _diagnostics(
        ordinary, data, design, alpha
    )
    reduced_design = _build_design(data, include_cdr=False, age_origin=age_min)
    reduced_fit, _ = _fit_ols(data["nWBV"], reduced_design)
    cdr_f, cdr_p, cdr_delta_r2 = _compare_nested(ordinary, reduced_fit)

    shapiro_p = float(
        diagnostics.loc[
            diagnostics["test"] == "Shapiro-Wilk studentized residuals", "p_value"
        ].iloc[0]
    )
    bp_p = float(
        diagnostics.loc[
            diagnostics["test"] == "Breusch-Pagan LM", "p_value"
        ].iloc[0]
    )
    flagged_tests = []
    if shapiro_p < alpha:
        flagged_tests.append("Shapiro-Wilk")
    if bp_p < alpha:
        flagged_tests.append("Breusch-Pagan")
    high_leverage_05_n = int(diagnostics.attrs["high_leverage_05_n"])
    inference_method = (
        "HC3"
        if flagged_tests and high_leverage_05_n == 0
        else "OLS"
    )

    sensitivity = _sensitivity_analyses(
        clean_core,
        clean_full,
        clean_core65,
        min_cell_n=min_cell_n,
        age_min=age_min,
    )
    sample_summary = sample_flow.copy()
    sample_summary = pd.concat(
        [
            sample_summary,
            pd.DataFrame(
                [
                    {
                        "stage": "q2_core_complete_cases",
                        "n": len(data),
                        "excluded_from_previous_n": len(clean_core) - len(data),
                        "reason": "Complete Age, Sex, eTIV, CDR and nWBV for OLS",
                    }
                ]
            ),
        ],
        ignore_index=True,
        sort=False,
    )
    metrics = pd.DataFrame(
        [
            {
                "n": int(ordinary.nobs),
                "r_squared": float(ordinary.rsquared),
                "adjusted_r_squared": float(ordinary.rsquared_adj),
                "f_statistic": float(ordinary.fvalue),
                "f_p_value": float(ordinary.f_pvalue),
                "cdr_nested_f": cdr_f,
                "cdr_nested_f_p_value": cdr_p,
                "cdr_delta_r_squared": cdr_delta_r2,
                "cdr_coefficients_all_negative": bool(
                    (coefficients.loc[
                        coefficients["term"].isin(cdr_columns), "coefficient"
                    ] < 0).all()
                ),
                "sex_coefficient": float(
                    coefficients.loc[coefficients["term"] == "Sex", "coefficient"].iloc[0]
                ),
                "sex_p_value": float(
                    coefficients.loc[coefficients["term"] == "Sex", "p_value"].iloc[0]
                ),
                "condition_number": float(ordinary.condition_number),
                "max_leverage": float(diagnostics.attrs["max_leverage"]),
                "high_leverage_05_n": high_leverage_05_n,
                "inference_method": inference_method,
                "diagnostic_flags": ", ".join(flagged_tests) or "none",
            }
        ]
    )
    model_output_dir = resolve_path(root, config["paths"]["q2_model_output"])
    validation_output_dir = resolve_path(
        root, config["paths"]["q2_validation_output"]
    )
    model_output_dir.mkdir(parents=True, exist_ok=True)
    validation_output_dir.mkdir(parents=True, exist_ok=True)

    coefficients.to_csv(model_output_dir / "coefficients.csv", index=False)
    cdr_group_counts.to_csv(
        model_output_dir / "cdr_group_counts.csv", index=False
    )
    metrics.to_csv(model_output_dir / "model_metrics.csv", index=False)
    sample_summary.to_csv(model_output_dir / "sample_summary.csv", index=False)
    diagnostics.to_csv(validation_output_dir / "diagnostics.csv", index=False)
    vif.to_csv(validation_output_dir / "vif.csv", index=False)
    influence_rows.to_csv(validation_output_dir / "influence.csv", index=False)
    sensitivity.to_csv(validation_output_dir / "sensitivity.csv", index=False)
    joblib.dump(
        {
            "ols": ordinary,
            "hc3": robust_hc3,
            "cdr_reference": str(data["CDR_group"].cat.categories[0]),
            "cdr_terms": cdr_columns,
        },
        model_output_dir / "ols_model.joblib",
    )
    summary = (
        "議題二 OLS 主分析：clean_core（Age >= 60）\n"
        f"{ordinary.summary().as_text()}\n\n"
        "HC3 robust standard errors（敏感度參考）\n"
        f"{robust_hc3.summary().as_text()}\n\n"
        f"CDR nested F-test: F={cdr_f:.6g}, p={cdr_p:.6g}, "
        f"delta R-squared={cdr_delta_r2:.6g}\n"
        f"Inference method: {inference_method}\n"
        f"Diagnostic flags: {', '.join(flagged_tests) or 'none'}\n"
        f"Leverage > 0.5 count: {high_leverage_05_n}; HC3 alone is not reliable "
        "when such observations exist.\n"
        f"Age is shifted by {age_min} (slope remains per year); eTIV is centered "
        "and expressed per 100 mL.\n"
        "CDR effects are descriptive adjusted associations, not causal effects.\n"
    )
    (model_output_dir / "ols_summary.txt").write_text(summary, encoding="utf-8")
    _save_validation_plots(
        ordinary,
        coefficients,
        studentized,
        np.asarray(ordinary.get_influence().hat_matrix_diag),
        validation_output_dir,
    )
    print(f"Q2 primary observations: {len(data)} / {len(clean_core)}")
    print(metrics.to_string(index=False))
    print(f"Model outputs: {model_output_dir}")
    print(f"Validation outputs: {validation_output_dir}")
    return {
        "data": data,
        "ols": ordinary,
        "hc3": robust_hc3,
        "coefficients": coefficients,
        "cdr_group_counts": cdr_group_counts,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "vif": vif,
        "influence": influence_rows,
        "sensitivity": sensitivity,
        "sample_summary": sample_summary,
    }
