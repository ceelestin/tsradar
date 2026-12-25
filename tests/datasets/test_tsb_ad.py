"""Tests for the TSB-AD dataset."""

import inspect
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from benchopt.benchmark import Benchmark

BENCHMARK_DIR = Path(__file__).parents[2]
(Dataset,) = Benchmark(BENCHMARK_DIR).check_dataset_patterns(
    ["TSB-AD"], class_only=True
)
tsb_ad = inspect.getmodule(Dataset)


@pytest.fixture
def load(tmp_path, monkeypatch):
    """Load a source from fake files, given as ``{name: values}``."""

    def _load(series, source="NAB", **params):
        for name, values in series.items():
            labels = (np.arange(len(values)) % 3 == 0).astype(int)
            pd.DataFrame({"Data": values, "Label": labels}).to_csv(
                tmp_path / name, index=False
            )
        monkeypatch.setattr(tsb_ad, "fetch_tsb_ad", lambda: (tmp_path, sorted(series)))
        return Dataset.get_instance(source=source, **params).get_data()

    return _load


def test_split_and_shapes(load):
    data = load({"001_NAB_id_1_Facility_tr_4_1st_7.csv": np.arange(10.0)})
    assert data["X_train"][0].shape == (4, 1)
    assert data["X_test"][0].shape == (6, 1)
    np.testing.assert_array_equal(data["y_test"][0], [0, 0, 1, 0, 0, 1])


def test_scaled_with_the_training_portion_only(load):
    x = np.array([1.0, 3.0, 1.0, 3.0, 102.0])  # train: mean 2, std 1
    data = load({"001_NAB_id_1_Facility_tr_4_1st_7.csv": x})
    np.testing.assert_allclose(data["X_train"][0][:, 0], [-1, 1, -1, 1])
    np.testing.assert_allclose(data["X_test"][0][:, 0], [100])


def test_constant_training_portion(load):
    x = np.array([5.0, 5.0, 5.0, 6.0])
    data = load({"001_NAB_id_1_Facility_tr_3_1st_7.csv": x})
    np.testing.assert_allclose(data["X_test"][0][:, 0], [1])


def test_keeps_new_series_of_the_source(load):
    x = np.arange(10.0)
    files = {
        "001_LTDB_id_1_Medical_tr_4_1st_7.csv": x,
        "002_LTDB_id_2_Medical_tr_5_1st_7.csv": x,  # copy of the first
        "219_LTDB_id_4_Medical_tr_6_1st_7.csv": x**2,  # left out
        "222_LTDB_id_7_Medical_tr_6_1st_7.csv": x**3,  # left out
        "223_LTDB_id_8_Medical_tr_7_1st_8.csv": x**4,
        "300_NAB_id_1_Medical_tr_8_1st_9.csv": x**5,
    }
    data = load(files, source="LTDB")
    assert [len(x) for x in data["X_train"]] == [4, 7]


def test_source_and_split_are_read_from_the_file_name(load):
    x = np.arange(20.0)
    files = {
        "226_CATSv2_id_12_Sensor_tr_12_1st_15.csv": x,
        "001_NAB_id_1_Facility_tr_4_1st_7.csv": x,
    }
    assert [len(x) for x in load(files, source="CATSv2")["X_train"]] == [12]


def test_source_without_series_raises(load):
    with pytest.raises(ValueError, match="No series found"):
        load({"001_NAB_id_1_Facility_tr_4_1st_7.csv": np.arange(10.0)}, source="UCR")


def test_debug_loads_two_series(load):
    files = {
        f"00{i}_NAB_id_{i}_Facility_tr_4_1st_7.csv": np.arange(10.0) ** i
        for i in range(1, 5)
    }
    assert len(load(files)["X_test"]) == 4
    assert len(load(files, debug=True)["X_test"]) == 2


@pytest.mark.parametrize("source", ["YAHOO", "SVDB", "MITDB", "SWaT"])
def test_left_out_sources_raise(load, source):
    with pytest.raises(ValueError, match="Unknown TSB-AD source"):
        load({}, source=source)
