import numpy as np
import pandas as pd
import pytest

from src.models_q2 import prepare_q2_data, run_q2_regression


def _q2_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(42)
    rows = 120
    cdr = np.repeat([0.0, 0.5, 1.0, 2.0], [40, 35, 25, 20])
    age = rng.integers(60, 86, size=rows)
    sex = rng.integers(0, 2, size=rows)
    etiv = rng.normal(1500, 90, size=rows)
    effect = np.select([cdr == 0.5, cdr >= 1], [0.015, 0.035], default=0.0)
    nwbv = 0.95 - 0.002 * (age - 60) - effect + rng.normal(0, 0.008, rows)
    core = pd.DataFrame(
        {
            "SubjectID": [f"OAS1_{index:04d}" for index in range(rows)],
            "Age": age,
            "Sex": sex,
            "eTIV": etiv,
            "CDR": cdr,
            "nWBV": nwbv,
        }
    )
    young_n = 40
    full_extra = pd.DataFrame(
        {
            "SubjectID": [
                f"OAS1_{index + rows:04d}" for index in range(young_n)
            ],
            "Age": rng.integers(45, 60, size=young_n),
            "Sex": rng.integers(0, 2, size=young_n),
            "eTIV": rng.normal(1450, 90, size=young_n),
            "CDR": np.zeros(young_n),
            "nWBV": rng.normal(0.91, 0.01, size=young_n),
        }
    )
    return core, pd.concat([core, full_extra], ignore_index=True)


def _write_project(tmp_path) -> None:
    core, full = _q2_data()
    core65 = core.loc[core["Age"] >= 65].copy()
    processed = tmp_path / "data" / "processed"
    processed.mkdir(parents=True)
    core.to_csv(processed / "clean_core.csv", index=False)
    full.to_csv(processed / "clean_full.csv", index=False)
    core65.to_csv(processed / "clean_core65.csv", index=False)
    pd.DataFrame(
        [
            {"stage": "raw_source", "n": 300},
            {"stage": "clean_core", "n": len(core)},
        ]
    ).to_csv(processed / "sample_flow.csv", index=False)
    (tmp_path / "config.yaml").write_text(
        "\n".join(
            [
                "project:",
                "  name: q2-test",
                "random_seed: 42",
                "paths:",
                "  processed_output: data/processed",
                "  q2_model_output: outputs/03_models/q2",
                "  q2_validation_output: outputs/04_validation/q2",
                "preprocessing:",
                "  age_min: 60",
                "  age_sensitive_min: 65",
                "  cdr_min_cell_n: 10",
                "q2:",
                "  alpha: 0.05",
                "  etiv_unit_ml: 100",
            ]
        ),
        encoding="utf-8",
    )


def test_prepare_q2_data_merges_sparse_cdr_two_into_ge_one() -> None:
    cdr = pd.Series([0.0] * 20 + [0.5] * 15 + [1.0] * 8 + [2.0] * 2)
    source = pd.DataFrame(
        {
            "SubjectID": [f"OAS1_{index:04d}" for index in range(len(cdr))],
            "Age": [70] * len(cdr),
            "Sex": [0, 1] * (len(cdr) // 2) + ([0] if len(cdr) % 2 else []),
            "eTIV": [1500] * len(cdr),
            "CDR": cdr,
            "nWBV": [0.7] * len(cdr),
        }
    )

    prepared = prepare_q2_data(source, min_cell_n=10)

    assert prepared["CDR_group"].cat.categories.tolist() == ["0", "0.5", ">=1"]
    assert prepared.loc[prepared["CDR"] >= 1, "CDR_ge1"].eq(1).all()
    assert prepared["eTIV_100"].eq(15).all()


def test_prepare_q2_data_rejects_missing_model_fields() -> None:
    source = pd.DataFrame(
        {
            "SubjectID": ["OAS1_0001"],
            "Age": [70],
            "Sex": [0],
            "eTIV": [1500],
            "CDR": [np.nan],
            "nWBV": [0.7],
        }
    )

    with pytest.raises(ValueError, match="missing model fields"):
        prepare_q2_data(source)


def test_run_q2_regression_writes_v12_models_and_diagnostics(tmp_path) -> None:
    _write_project(tmp_path)

    result = run_q2_regression(tmp_path)

    model_dir = tmp_path / "outputs" / "03_models" / "q2"
    validation_dir = tmp_path / "outputs" / "04_validation" / "q2"
    assert result["metrics"].loc[0, "n"] == 120
    assert result["metrics"].loc[0, "cdr_nested_f_p_value"] < 0.05
    assert "eTIV_100" in result["coefficients"]["term"].tolist()
    assert "CDR_ge1" in result["coefficients"]["term"].tolist()
    assert set(result["sensitivity"]["analysis"]) == {
        "clean_full",
        "clean_core_age_quadratic",
        "clean_core_age_cdr_interaction",
        "clean_core_age65",
    }
    for filename in (
        "ols_model.joblib",
        "ols_summary.txt",
        "coefficients.csv",
        "cdr_group_counts.csv",
        "model_metrics.csv",
        "sample_summary.csv",
    ):
        assert (model_dir / filename).is_file()
    for filename in (
        "diagnostics.csv",
        "vif.csv",
        "influence.csv",
        "sensitivity.csv",
        "residuals_vs_fitted.png",
        "residual_qq.png",
        "coefficient_plot.png",
        "leverage_vs_residual.png",
    ):
        assert (validation_dir / filename).is_file()
