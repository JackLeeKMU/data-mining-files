import pandas as pd
import pytest

from src.preprocessing import (
    build_analysis_populations,
    deduplicate_subjects,
    encode_sex,
    extract_subject_id,
    run_preprocessing,
)


def _raw_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "ID": [
                "OAS1_0001_MR1",
                "OAS1_0001_MR2",
                "OAS1_0002_MR1",
                "OAS1_0003_MR1",
            ],
            "M/F": ["M", "M", "F", "F"],
            "Hand": ["R", "R", "R", "R"],
            "Age": [70, 71, 55, 66],
            "Educ": [12, 12, None, 14],
            "SES": [2, 2, None, 3],
            "MMSE": [28, 27, None, 29],
            "CDR": [0.0, None, None, 0.5],
            "eTIV": [1500, 1490, 1400, 1450],
            "nWBV": [0.7, 0.69, 0.8, 0.72],
            "ASF": [1.1, 1.1, 1.2, 1.1],
            "Delay": [None, 12, None, None],
        }
    )


def test_extract_subject_id_and_encode_sex() -> None:
    source = _raw_rows()
    subject_ids = extract_subject_id(source["ID"])
    encoded = encode_sex(source["M/F"])

    assert subject_ids.tolist() == [
        "OAS1_0001",
        "OAS1_0001",
        "OAS1_0002",
        "OAS1_0003",
    ]
    assert encoded.tolist() == [1, 1, 0, 0]


def test_deduplicate_subjects_excludes_mr2_and_keeps_mr1() -> None:
    retained, audit = deduplicate_subjects(_raw_rows())

    assert len(retained) == 3
    assert "OAS1_0001_MR2" not in retained["ID"].tolist()
    assert audit.loc[audit["SubjectID"] == "OAS1_0001", "kept_id"].item() == (
        "OAS1_0001_MR1"
    )
    assert audit["excluded_mr2_n"].sum() == 1


def test_analysis_populations_do_not_impute_structural_missing_values() -> None:
    source = pd.DataFrame(
        {
            "Age": [55, 60, 70],
            "CDR": [None, 0.0, 0.5],
            "MMSE": [None, 28, 27],
        }
    )

    clean_full, clean_core, clean_core65 = build_analysis_populations(
        source, age_min=60, age_sensitive_min=65
    )

    assert len(clean_full) == 2
    assert len(clean_core) == 2
    assert len(clean_core65) == 1
    assert clean_core["MMSE"].notna().all()
    assert pd.isna(source.loc[0, "CDR"])


def test_build_analysis_populations_rejects_reversed_age_thresholds() -> None:
    with pytest.raises(ValueError, match="age_sensitive_min"):
        build_analysis_populations(
            pd.DataFrame({"Age": [60], "CDR": [0]}),
            age_min=65,
            age_sensitive_min=60,
        )


def test_run_preprocessing_writes_populations_and_sample_flow(tmp_path) -> None:
    raw_dir = tmp_path / "data" / "raw"
    raw_dir.mkdir(parents=True)
    _raw_rows().to_csv(raw_dir / "oasis_cross-sectional.csv", index=False)
    (tmp_path / "data").mkdir(exist_ok=True)
    (tmp_path / "config.yaml").write_text(
        "\n".join(
            [
                "project:",
                "  name: test",
                "random_seed: 42",
                "paths:",
                "  cross_sectional_csv: data/raw/oasis_cross-sectional.csv",
                "  processed_output: data/processed",
                "  preprocessing_output: outputs/02_preprocessing",
                "  interim_output: data/interim",
                "preprocessing:",
                "  age_min: 60",
                "  age_sensitive_min: 65",
                "  drop_columns: [Hand, Delay, ASF]",
            ]
        ),
        encoding="utf-8",
    )

    result = run_preprocessing(tmp_path)

    assert len(result["deduplicated"]) == 3
    assert len(result["clean_full"]) == 2
    assert len(result["clean_core"]) == 2
    assert len(result["clean_core65"]) == 2
    assert (
        tmp_path / "data" / "processed" / "clean_core.csv"
    ).is_file()
    flow = pd.read_csv(
        tmp_path / "outputs" / "02_preprocessing" / "sample_flow.csv"
    )
    assert flow["n"].tolist() == [4, 3, 2, 2, 2]
