"""v0.3 data and observation tests.

Fixtures use explicit synthetic values for math checks. The workbook
tests use the bundled source file; they skip when it is absent.
"""

from pathlib import Path

import numpy as np
import pytest
from openpyxl import Workbook

from seir_qc import InitialState, Params, simulate
from seir_qc.data import (
    DATA_VERSION,
    QC_COLUMNS,
    load_qc_weekly,
    qc_index,
    workbook_sha256,
)
from seir_qc.observe import (
    ObservationModel,
    apply_covid_policy,
    expected_cases,
    mae,
    poisson_deviance,
    rmse,
)

WORKBOOK = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "aug2026-upri-noah-dengue-environmental-dataset-main"
    / "Dengue_Environmental Vars_Dataset.xlsx"
)


def need_workbook():
    if not WORKBOOK.is_file():
        pytest.skip(f"source workbook absent: {WORKBOOK}")
    return WORKBOOK


def make_params(**over) -> Params:
    base = dict(
        beta_mh=0.3,
        beta_hm=0.25,
        sigma_h=0.5,
        gamma_h=0.2,
        sigma_m=0.1,
        mu_m=0.12,
        Lambda_m=5000.0,
        N_h=100000.0,
    )
    base.update(over)
    return Params(**base)


def make_init(**over) -> InitialState:
    base = dict(
        S_h=99000.0,
        E_h=500.0,
        I_h=300.0,
        R_h=200.0,
        S_m=40000.0,
        E_m=500.0,
        I_m=200.0,
    )
    base.update(over)
    return InitialState(**base)


def write_qc_workbook(path, rows):
    book = Workbook()
    sheet = book.active
    sheet.title = "QC Data"
    sheet.append(list(QC_COLUMNS))
    for row in rows:
        sheet.append([row[c] for c in QC_COLUMNS])
    book.save(path)


def base_row(**over):
    row = {c: None for c in QC_COLUMNS}
    row.update(
        YR=2010,
        WN=1,
        DC_QC=10,
        RF_NASA=5.0,
    )
    row["Temp_ERA5-Land"] = 26.0
    row.update(
        FLAG_COVID=0,
        FLAG_SINGLE_CELL_RF=1,
        FLAG_PLAUSIBILITY=0,
        FLAG_PRESSURE_SH_GAP=0,
    )
    row.update(over)
    return row


def full_grid_rows():
    rows = []
    for year in range(2010, 2026):
        for week in range(1, 53):
            rows.append(base_row(YR=year, WN=week))
    return rows


def test_row_count_chronology_no_dups():
    rows = load_qc_weekly(need_workbook())
    assert len(rows) == 832
    keys = [(r["YR"], r["WN"]) for r in rows]
    assert len(set(keys)) == 832
    assert keys == sorted(keys)
    assert keys[0] == (2010, 1)
    assert keys[-1] == (2025, 52)
    index = qc_index(rows)
    assert len(index) == 832
    assert index[(2010, 1)] == 0
    assert index[(2025, 52)] == 831
    assert all(index[k] == pos for pos, k in enumerate(keys))
    assert isinstance(DATA_VERSION, str) and DATA_VERSION


def test_missing_preserved_not_zero():
    rows = load_qc_weekly(need_workbook())
    rf = [r["RF_PAGASA"] for r in rows]
    assert any(v is None for v in rf)
    assert sum(v is None for v in rf) == 572
    press = [(r["YR"], r["WN"], r["Pressure_ERA5-Land"]) for r in rows]
    gaps = [p for p in press if p[2] is None]
    assert len(gaps) == 13
    assert all(y == 2025 and 40 <= w <= 52 for y, w, _ in gaps)
    assert all(r["DC_QC"] is not None and r["DC_QC"] >= 0 for r in rows)


def test_covid_flags_survive_policy():
    rows = load_qc_weekly(need_workbook())
    assert sum(r["FLAG_COVID"] for r in rows) == 104
    assert len(apply_covid_policy(rows, "include")) == 832
    excluded = apply_covid_policy(rows, "exclude")
    flagged = apply_covid_policy(rows, "flag_only")
    assert len(excluded) == 728
    assert len(flagged) == 104
    assert all(rows[i]["FLAG_COVID"] == 0 for i in excluded)
    assert all(rows[i]["FLAG_COVID"] == 1 for i in flagged)
    assert all("FLAG_COVID" in r for r in rows)
    with pytest.raises(ValueError):
        apply_covid_policy(rows, "drop")


def test_reported_cases_are_not_Ih():
    res = simulate(make_params(), make_init(), days=28)
    model = ObservationModel(rho=0.25, delay_weeks=1)
    assert model.source_flow == "h_inf"
    flow = model.select_flow(res.weekly_h_exp, res.weekly_h_inf)
    np.testing.assert_array_equal(flow, res.weekly_h_inf)
    exp = model.predict(flow)
    assert len(exp) == 4
    assert exp[0] == 0.0
    np.testing.assert_allclose(exp[1:], 0.25 * flow[:-1])
    prevalence = res.I_h[[7, 14, 21, 28]]
    assert not np.allclose(exp, prevalence)


def test_synthetic_recovery_known_rho_flow():
    flow = np.array([10.0, 20.0, 30.0, 40.0])
    np.testing.assert_allclose(
        expected_cases(flow, 0.4, 1), [0.0, 4.0, 8.0, 12.0]
    )
    np.testing.assert_allclose(expected_cases(flow, 1.0, 0), flow)
    np.testing.assert_allclose(expected_cases(flow, 0.0, 2), [0.0, 0.0, 0.0, 0.0])
    truth = expected_cases(flow, 0.4, 1)
    assert poisson_deviance(truth, truth) == pytest.approx(0.0)
    assert mae(truth, truth) == pytest.approx(0.0)
    assert rmse(truth, truth) == pytest.approx(0.0)


def test_missing_observed_skipped():
    observed = [0.0, None, 8.0, 12.0]
    expected = [0.0, 4.0, 8.0, 12.0]
    assert mae(observed, expected) == pytest.approx(0.0)
    assert rmse(observed, expected) == pytest.approx(0.0)
    assert poisson_deviance(observed, expected) == pytest.approx(0.0)
    assert poisson_deviance([0.0], [3.0]) == pytest.approx(6.0)
    assert poisson_deviance([5.0], [0.0]) == float("inf")


def test_invalid_observation_inputs_raise():
    flow = [10.0, 20.0]
    with pytest.raises(ValueError):
        expected_cases(flow, 1.5, 0)
    with pytest.raises(ValueError):
        expected_cases(flow, 0.5, -1)
    with pytest.raises(ValueError):
        expected_cases([1.0, float("nan")], 0.5, 0)
    with pytest.raises(ValueError):
        ObservationModel(rho=2.0)
    with pytest.raises(ValueError):
        ObservationModel(rho=0.5, source_flow="I_h")
    with pytest.raises(ValueError):
        poisson_deviance([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        poisson_deviance([-1.0], [1.0])
    with pytest.raises(ValueError):
        mae([None, None], [1.0, 2.0])
    with pytest.raises(ValueError):
        rmse([1.0], [float("inf")])


def test_loader_rejects_bad_files(tmp_path):
    rows = full_grid_rows()
    bad = tmp_path / "bad.xlsx"
    write_qc_workbook(bad, rows[:100])
    with pytest.raises(ValueError):
        load_qc_weekly(bad)
    rows_dup = full_grid_rows()
    rows_dup[1] = dict(rows_dup[0])
    write_qc_workbook(bad, rows_dup)
    with pytest.raises(ValueError):
        load_qc_weekly(bad)
    rows_wn = full_grid_rows()
    rows_wn[-1]["WN"] = 53
    write_qc_workbook(bad, rows_wn)
    with pytest.raises(ValueError):
        load_qc_weekly(bad)
    book = Workbook()
    book.active.title = "Other"
    other = tmp_path / "other.xlsx"
    book.save(other)
    with pytest.raises(ValueError):
        load_qc_weekly(other)
    with pytest.raises(FileNotFoundError):
        load_qc_weekly(tmp_path / "absent.xlsx")


def test_workbook_sha256(tmp_path):
    target = tmp_path / "tiny.bin"
    target.write_bytes(b"abc")
    assert workbook_sha256(target) == (
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    )
    if WORKBOOK.is_file():
        digest = workbook_sha256(WORKBOOK)
        assert len(digest) == 64
        assert workbook_sha256(WORKBOOK) == digest
