from pathlib import Path

from pandas import DataFrame

from src.preprocessing import (
    deduplicate_subjects,
    encode_sex,
    extract_subject_id,
    make_outlier_report,
    split_by_subject,
)


def test_extract_subject_id() -> None:
    ids = extract_subject_id(
        DataFrame({"ID": ["OAS1_0001_MR1", "OAS1_0002_MR2"]})["ID"]
    )
    assert ids.tolist() == ["OAS1_0001", "OAS1_0002"]


def test_encode_sex() -> None:
    encoded = encode_sex(DataFrame({"M/F": ["M", "F", "M"]})["M/F"])
    assert encoded.tolist() == [1, 0, 1]


def test_deduplicate_keeps_latest_subject_scan() -> None:
    data = DataFrame(
        {
            "ID": ["OAS1_0001_MR1", "OAS1_0001_MR2", "OAS1_0002_MR1"],
            "Age": [70, 71, 60],
        }
    )
    deduplicated, retention = deduplicate_subjects(data)
    assert len(deduplicated) == 2
    assert deduplicated.loc[
        deduplicated["SubjectID"] == "OAS1_0001", "ID"
    ].tolist() == ["OAS1_0001_MR2"]
    assert len(retention) == 2


def test_subject_split_has_no_overlap() -> None:
    data = DataFrame(
        {
            "SubjectID": [f"OAS1_{index:04d}" for index in range(20)],
            "CDR": [0.0, 0.5] * 10,
        }
    )
    train, test, split_table = split_by_subject(
        data, test_size=0.20, random_seed=42, cv_folds=5
    )
    assert set(train["SubjectID"]).isdisjoint(test["SubjectID"])
    assert len(split_table) == len(data)
    assert set(split_table["split"]) == {"train", "test"}


def test_outlier_report_returns_iqr_bounds() -> None:
    data = DataFrame({"Age": [20, 21, 22, 23, 100]})
    report = make_outlier_report(data, ["Age"])
    assert report.loc[0, "outlier_n"] == 1
