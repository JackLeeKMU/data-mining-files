"""產生原始資料缺值、年齡關係、分布與相關性探索結果。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from IPython import get_ipython
from scipy.stats import mannwhitneyu

from src.config import load_config, package_versions, set_random_seed
from src.io_utils import read_oasis_csv, resolve_path


def _numeric_frame(data: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """確認探索欄位存在，並轉為數值型別以供統計與繪圖。"""
    missing_columns = [column for column in columns if column not in data.columns]
    if missing_columns:
        raise ValueError(f"Configured EDA columns are missing from the CSV: {missing_columns}")
    return data[columns].apply(pd.to_numeric, errors="coerce")


def _save_figure(figure: plt.Figure, path: Path) -> None:
    """將圖表存至指定輸出路徑，並在 notebook 顯示後釋放圖形資源。"""
    figure.savefig(path, dpi=160, bbox_inches="tight")
    if get_ipython() is not None:
        plt.show()
    plt.close(figure)


def _missingness_outputs(data: pd.DataFrame, output_dir: Path, top_patterns: int) -> None:
    """輸出各欄缺值比例、缺值組合及其概覽圖。"""
    total_rows = len(data)
    missing_n = data.isna().sum()
    missing_report = pd.DataFrame(
        {
            "column": data.columns,
            "dtype": data.dtypes.astype(str).values,
            "dataset_n": total_rows,
            "missing_n": missing_n.values,
            "missing_pct": (missing_n / total_rows * 100).round(2).values,
            "observed_n": (total_rows - missing_n).values,
        }
    ).sort_values(["missing_n", "column"], ascending=[False, True])
    missing_report.to_csv(output_dir / "missingness_report.csv", index=False)
    print(f"Missingness report (n={total_rows} rows):")
    print(missing_report.to_string(index=False))

    pattern_labels = data.isna().apply(
        lambda row: "; ".join(row.index[row].tolist()) or "No missing values",
        axis=1,
    )
    pattern_counts = (
        pattern_labels.value_counts()
        .rename_axis("missing_columns")
        .reset_index(name="row_count")
    )
    pattern_counts["row_pct"] = (
        pattern_counts["row_count"] / total_rows * 100
    ).round(2)
    pattern_counts["dataset_n"] = total_rows
    pattern_counts.to_csv(output_dir / "missingness_patterns.csv", index=False)

    shown = pattern_counts.head(top_patterns).sort_values("row_count")
    figure, axis = plt.subplots(figsize=(11, max(4, 0.38 * len(shown))))
    axis.barh(shown["missing_columns"], shown["row_count"], color="#4472C4")
    axis.set_title(f"Most common missing-value patterns (n={total_rows} rows)")
    axis.set_xlabel("Rows")
    axis.set_ylabel("Columns with missing values")
    for index, value in enumerate(shown["row_count"]):
        axis.text(value, index, f" {value}", va="center")
    _save_figure(figure, output_dir / "missingness_patterns.png")

    figure, axis = plt.subplots(figsize=(11, 5))
    ordered = missing_report.sort_values("missing_pct")
    axis.barh(ordered["column"], ordered["missing_pct"], color="#70AD47")
    axis.set_title(f"Missing values by column (n={total_rows} rows)")
    axis.set_xlabel("Missing (%)")
    axis.set_ylabel("Column")
    for index, row in enumerate(ordered.itertuples(index=False)):
        axis.text(row.missing_pct, index, f" {row.missing_n}/{total_rows}", va="center")
    _save_figure(figure, output_dir / "missingness_by_column.png")


def _compare_missingness_groups(
    data: pd.DataFrame,
    outcome_columns: list[str],
    output_dir: Path,
) -> None:
    """比較各欄缺值與非缺值列的 Age、CDR、nWBV 分布，不推論缺值機制。"""
    numeric = _numeric_frame(data, outcome_columns)
    records: list[dict[str, Any]] = []
    for missing_column in data.columns[data.isna().any()]:
        missing_group = data[missing_column].isna()
        for outcome_column in outcome_columns:
            missing_values = numeric.loc[missing_group, outcome_column].dropna()
            observed_values = numeric.loc[~missing_group, outcome_column].dropna()
            record: dict[str, Any] = {
                "missingness_variable": missing_column,
                "compared_variable": outcome_column,
                "rows_with_missingness": int(missing_group.sum()),
                "rows_without_missingness": int((~missing_group).sum()),
                "n_with_missingness": len(missing_values),
                "n_without_missingness": len(observed_values),
                "median_with_missingness": (
                    float(missing_values.median()) if not missing_values.empty else np.nan
                ),
                "median_without_missingness": (
                    float(observed_values.median()) if not observed_values.empty else np.nan
                ),
                "mann_whitney_p": np.nan,
                "comparison_status": "available",
            }
            if missing_values.empty or observed_values.empty:
                record["comparison_status"] = "unavailable: one group has no valid values"
            else:
                result = mannwhitneyu(
                    missing_values,
                    observed_values,
                    alternative="two-sided",
                    method="auto",
                )
                record["mann_whitney_p"] = float(result.pvalue)
            records.append(record)

    comparisons = pd.DataFrame(records)
    comparisons.to_csv(output_dir / "missingness_group_comparison.csv", index=False)
    print(
        "\nExploratory comparison of Age, CDR and nWBV between rows with/without "
        "missingness (Mann-Whitney U; descriptive, not a proof of MCAR/MAR):"
    )
    print(comparisons.to_string(index=False))


def _distribution_outputs(
    data: pd.DataFrame,
    numeric_columns: list[str],
    categorical_columns: list[str],
    output_dir: Path,
) -> None:
    """輸出數值及類別欄位分布表與圖，並保留各欄有效樣本數。"""
    numeric = _numeric_frame(data, numeric_columns)
    valid_columns = [column for column in numeric if numeric[column].notna().any()]
    if valid_columns:
        column_count = min(3, len(valid_columns))
        row_count = int(np.ceil(len(valid_columns) / column_count))
        figure, axes = plt.subplots(
            row_count, column_count, figsize=(5 * column_count, 3.8 * row_count)
        )
        axes = np.atleast_1d(axes).ravel()
        for axis, column in zip(axes, valid_columns):
            values = numeric[column].dropna()
            axis.hist(values, bins="auto", color="#4472C4", edgecolor="white")
            axis.set_title(f"{column} (n={len(values)})")
            axis.set_xlabel(column)
            axis.set_ylabel("Frequency")
        for axis in axes[len(valid_columns):]:
            axis.set_visible(False)
        figure.suptitle(f"Numeric-variable distributions (dataset n={len(data)})")
        _save_figure(figure, output_dir / "numeric_distributions.png")

    category_records = []
    for column in categorical_columns:
        if column not in data.columns:
            raise ValueError(f"Configured categorical EDA column is missing: {column}")
        values = data[column].astype("string").fillna("(Missing)")
        counts = values.value_counts(sort=False)
        category_records.extend(
            {
                "column": column,
                "category": str(category),
                "count": int(count),
                "dataset_n": len(data),
            }
            for category, count in counts.items()
        )
    category_counts = pd.DataFrame(category_records)
    category_counts.to_csv(output_dir / "categorical_distributions.csv", index=False)
    cdr_counts = category_counts.loc[category_counts["column"] == "CDR"].copy()
    cdr_counts.to_csv(output_dir / "cdr_distribution.csv", index=False)
    print(f"\nCDR distribution (dataset n={len(data)}):")
    print(cdr_counts.to_string(index=False))

    figure, axes = plt.subplots(
        len(categorical_columns),
        1,
        figsize=(8, 3.4 * len(categorical_columns)),
        squeeze=False,
    )
    for axis, column in zip(axes[:, 0], categorical_columns):
        counts = (
            data[column]
            .astype("string")
            .fillna("(Missing)")
            .value_counts(sort=False)
        )
        axis.bar(counts.index.astype(str), counts.values, color="#ED7D31")
        axis.set_title(f"{column} (n={int(counts.sum())})")
        axis.set_xlabel(column)
        axis.set_ylabel("Rows")
        axis.tick_params(axis="x", rotation=20)
    figure.suptitle(f"Categorical-variable distributions (dataset n={len(data)})")
    _save_figure(figure, output_dir / "categorical_distributions.png")


def _spearman_outputs(
    data: pd.DataFrame, numeric_columns: list[str], output_dir: Path
) -> None:
    """計算 Spearman 相關與 pairwise n，並將樣本數標在熱力圖。"""
    numeric = _numeric_frame(data, numeric_columns)
    correlation = numeric.corr(method="spearman", min_periods=2)
    pairwise_n = numeric.notna().astype(int).T.dot(numeric.notna().astype(int))
    correlation.to_csv(output_dir / "spearman_correlation.csv")
    pairwise_n.to_csv(output_dir / "spearman_pairwise_n.csv")

    annotations = np.empty(correlation.shape, dtype=object)
    for row_index, row_name in enumerate(correlation.index):
        for column_index, column_name in enumerate(correlation.columns):
            rho = correlation.loc[row_name, column_name]
            n = int(pairwise_n.loc[row_name, column_name])
            annotations[row_index, column_index] = (
                f"{rho:.2f}\nn={n}" if pd.notna(rho) else f"NA\nn={n}"
            )

    figure, axis = plt.subplots(
        figsize=(max(8, 0.9 * len(numeric_columns)), max(6, 0.75 * len(numeric_columns)))
    )
    sns.heatmap(
        correlation,
        annot=annotations,
        fmt="",
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.5,
        cbar_kws={"label": "Spearman correlation (rho)"},
        ax=axis,
    )
    axis.set_title(f"Spearman correlation with pairwise sample size (dataset n={len(data)})")
    _save_figure(figure, output_dir / "spearman_heatmap.png")


def _age_missingness_outputs(
    data: pd.DataFrame,
    columns: list[str],
    age_min: int,
    output_dir: Path,
) -> pd.DataFrame:
    """按年齡門檻彙整結構性欄位缺值，輸出比例表與比較圖。"""
    available = [column for column in columns if column in data.columns]
    age = pd.to_numeric(data["Age"], errors="raise")
    age_groups = pd.Series(
        np.where(age < age_min, f"<{age_min}", f">={age_min}"),
        index=data.index,
        name="age_group",
    )
    records = []
    for column in available:
        for age_group in (f"<{age_min}", f">={age_min}"):
            group_mask = age_groups == age_group
            missing_n = int(data.loc[group_mask, column].isna().sum())
            n = int(group_mask.sum())
            records.append(
                {
                    "column": column,
                    "age_group": age_group,
                    "n": n,
                    "missing_n": missing_n,
                    "observed_n": n - missing_n,
                    "missing_pct": (missing_n / n * 100) if n else np.nan,
                }
            )

    summary = pd.DataFrame(records)
    summary.to_csv(output_dir / "missingness_by_age.csv", index=False)
    figure, axis = plt.subplots(figsize=(8, 5))
    positions = np.arange(len(available))
    width = 0.36
    for offset, age_group in ((-width / 2, f"<{age_min}"), (width / 2, f">={age_min}")):
        values = (
            summary.loc[summary["age_group"] == age_group]
            .set_index("column")
            .reindex(available)
        )
        bars = axis.bar(
            positions + offset,
            values["missing_pct"],
            width,
            label=f"Age {age_group}",
        )
        for bar, row in zip(bars, values.itertuples()):
            axis.annotate(
                f"{row.missing_n}/{row.n}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                fontsize=8,
            )
    axis.set_xticks(positions, available)
    axis.set(
        ylabel="Missing (%)",
        ylim=(0, 110),
        title=f"Structural-field missingness by age (dataset n={len(data)})",
    )
    axis.legend()
    figure.tight_layout()
    _save_figure(figure, output_dir / "missingness_by_age.png")
    print("\nStructural-field missingness by age group:")
    print(summary.to_string(index=False))
    return summary


def _age_stratified_cdr_outputs(
    data: pd.DataFrame,
    age_min: int,
    age_band_width: int,
    output_dir: Path,
) -> pd.DataFrame:
    """輸出含缺值類別的年齡分層 CDR 人數與組內比例。"""
    if age_band_width <= 0:
        raise ValueError("age_band_width must be a positive integer")
    age = pd.to_numeric(data["Age"], errors="raise")
    cdr = pd.to_numeric(data["CDR"], errors="coerce")
    max_age = int(age.max())
    final_edge = ((max_age // age_band_width) + 1) * age_band_width
    upper_edges = list(range(age_min, final_edge + age_band_width, age_band_width))
    age_labels = [f"<{age_min}"] + [
        f"{lower}-{lower + age_band_width - 1}" for lower in upper_edges[:-1]
    ]
    age_bins = [-np.inf, *upper_edges]
    age_group = pd.cut(
        age,
        bins=age_bins,
        labels=age_labels,
        right=False,
        ordered=True,
    )
    cdr_labels = cdr.map(
        {
            0.0: "0",
            0.5: "0.5",
            1.0: "1",
            2.0: "2",
        }
    ).astype("string").fillna("Missing")
    unknown_cdr = cdr.notna() & cdr_labels.eq("Missing")
    if unknown_cdr.any():
        raise ValueError(
            f"Unexpected CDR values in EDA: {sorted(cdr[unknown_cdr].unique())}"
        )
    cdr_levels = ["0", "0.5", "1", "2", "Missing"]
    counts = (
        pd.crosstab(age_group, cdr_labels)
        .reindex(index=age_labels, columns=cdr_levels, fill_value=0)
        .rename_axis(index="age_group", columns="CDR")
    )
    summary = counts.stack(future_stack=True).rename("count").reset_index()
    group_sizes = pd.Series(age_group).value_counts(sort=False).reindex(age_labels)
    summary["age_group_n"] = summary["age_group"].map(group_sizes).astype(int)
    summary["pct_within_age_group"] = (
        summary["count"] / summary["age_group_n"] * 100
    ).round(2)
    summary["dataset_n"] = len(data)
    summary.to_csv(output_dir / "age_cdr_distribution.csv", index=False)

    percentages = counts.div(group_sizes, axis=0).fillna(0) * 100
    figure, axis = plt.subplots(figsize=(11, 6))
    bottom = np.zeros(len(age_labels))
    for category in cdr_levels:
        values = percentages[category].to_numpy(dtype=float)
        axis.bar(age_labels, values, bottom=bottom, label=f"CDR {category}")
        bottom += values
    axis.set_xticks(
        np.arange(len(age_labels)),
        [
            f"{label}\nn={int(group_sizes[label])}"
            for label in age_labels
        ],
        rotation=35,
        ha="right",
    )
    axis.set(
        ylabel="Within-age-group rows (%)",
        title=f"CDR distribution by age band (dataset n={len(data)})",
    )
    axis.legend(title="CDR")
    figure.tight_layout()
    _save_figure(figure, output_dir / "age_cdr_distribution.png")
    print("\nAge-stratified CDR distribution:")
    print(summary.to_string(index=False))
    return summary


def run_eda(project_root: Path | None = None) -> dict[str, Any]:
    """依設定執行原始資料 EDA，輸出缺值、年齡關係、分布與相關性結果。"""
    root, config = load_config(project_root)
    set_random_seed(int(config["random_seed"]))
    print(f"Project: {config.get('project', {}).get('name', root.name)}")
    print(f"Random seed: {config['random_seed']}")
    print("Package versions:")
    print("\n".join(f"{name}: {version}" for name, version in package_versions().items()))
    csv_path = resolve_path(root, config["paths"]["cross_sectional_csv"])
    data = read_oasis_csv(csv_path)
    output_dir = resolve_path(root, config["paths"]["eda_output"])
    output_dir.mkdir(parents=True, exist_ok=True)
    eda_config = config["eda"]

    print(f"Cross-sectional dataset: {csv_path.relative_to(root)}")
    print(f"Rows: {len(data)}, columns: {len(data.columns)}")
    print(f"Outputs: {output_dir}")
    _missingness_outputs(
        data,
        output_dir,
        int(eda_config["top_missing_patterns"]),
    )
    _compare_missingness_groups(
        data,
        eda_config["missingness_comparison_columns"],
        output_dir,
    )
    age_min = int(config["preprocessing"]["age_min"])
    age_missingness = _age_missingness_outputs(
        data,
        eda_config["structural_missing_columns"],
        age_min,
        output_dir,
    )
    age_cdr_distribution = _age_stratified_cdr_outputs(
        data,
        age_min,
        int(eda_config["age_band_width"]),
        output_dir,
    )
    _distribution_outputs(
        data,
        eda_config["numeric_columns"],
        eda_config["categorical_columns"],
        output_dir,
    )
    _spearman_outputs(data, eda_config["numeric_columns"], output_dir)
    print("\nEDA complete. Missingness comparisons are exploratory and do not identify "
          "the missing-data mechanism on their own.")
    return {
        "root": root,
        "data": data,
        "output_dir": output_dir,
        "age_missingness": age_missingness,
        "age_cdr_distribution": age_cdr_distribution,
    }