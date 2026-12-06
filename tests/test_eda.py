import pandas as pd
import matplotlib

matplotlib.use("Agg")

from src.eda_utils import _age_missingness_outputs, _age_stratified_cdr_outputs


def test_age_missingness_summary_distinguishes_under_and_over_threshold(tmp_path) -> None:
    data = pd.DataFrame(
        {
            "Age": [40, 55, 60, 70],
            "Educ": [None, None, 12, 14],
            "MMSE": [None, None, 28, 29],
            "CDR": [None, None, 0.0, 0.5],
        }
    )

    summary = _age_missingness_outputs(
        data, ["Educ", "MMSE", "CDR"], age_min=60, output_dir=tmp_path
    )

    under_60 = summary.loc[summary["age_group"] == "<60"]
    at_least_60 = summary.loc[summary["age_group"] == ">=60"]
    assert under_60["missing_pct"].eq(100).all()
    assert at_least_60["missing_pct"].eq(0).all()
    assert (tmp_path / "missingness_by_age.png").is_file()


def test_age_stratified_cdr_table_includes_missing_labels_and_group_n(tmp_path) -> None:
    data = pd.DataFrame(
        {
            "Age": [40, 55, 60, 65],
            "CDR": [None, None, 0.0, 0.5],
        }
    )

    summary = _age_stratified_cdr_outputs(
        data, age_min=60, age_band_width=5, output_dir=tmp_path
    )

    under_60 = summary.loc[summary["age_group"] == "<60"]
    assert under_60.loc[under_60["CDR"] == "Missing", "count"].item() == 2
    assert under_60["age_group_n"].eq(2).all()
    assert (tmp_path / "age_cdr_distribution.csv").is_file()
    assert (tmp_path / "age_cdr_distribution.png").is_file()
