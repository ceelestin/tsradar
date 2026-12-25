"""Univariate anomaly detection datasets from TSB-AD.

TSB-AD (Liu and Paparrizos, NeurIPS 2024, https://github.com/TheDatumOrg/TSB-AD)
is a curated successor of TSB-UAD. This loads the series of its official
evaluation list, one source (NAB, SMD, UCR, ...) at a time, split at the training
index given by TSB-AD. Only the steps after the split are scored, while TSB-AD
scores the whole series, so the numbers do not compare with its leaderboard.

Left out:

- YAHOO, SVDB and MITDB, whose recordings TSRadar already has.
- SWaT, whose terms of use forbid sharing the data.
- Exact copies within a source (14 of the 30 series of Exathlon, 1 of NEK).
- The series of ``LEFT_OUT``.

Some of the remaining series are not independent. UCR has noisy or distorted
versions of the same series, and Exathlon, LTDB, OPPORTUNITY and SMD have several
channels of the same recording.

The licences are listed on https://thedatumorg.github.io/TSB-AD/. It gives none
for IOPS, NEK, Power, SED, Stock, TAO, UCR and WSD.

Data contract output
--------------------
X_train : List[np.ndarray (T_i, 1)]   training portions, unlabelled. In some
                                      series they contain anomalies.
y_train : None                        unsupervised task
X_test  : List[np.ndarray (T_j, 1)]   test portions
y_test  : List[np.ndarray (T_j,)]     point-level binary labels
task    : "anomaly_detection"
metrics : ["auc_roc", "auc_pr", "f1_pa", "vus_roc", "vus_pr"]
"""

import re

import numpy as np
import pandas as pd
from benchopt import BaseDataset

from benchmark_utils.download_pooch import fetch_tsb_ad
from benchmark_utils.metrics import AD_METRICS

SOURCES = (
    "CATSv2",
    "Daphnet",
    "Exathlon",
    "IOPS",
    "LTDB",
    "MGAB",
    "MSL",
    "NAB",
    "NEK",
    "OPPORTUNITY",
    "Power",
    "SED",
    "SMAP",
    "SMD",
    "Stock",
    "TAO",
    "TODS",
    "UCR",
    "WSD",
)

# Series that would count the same data twice, or that have nothing to detect.
LEFT_OUT = (
    "219_LTDB_id_4_",  # record 14046, which our ECG dataset comes from
    "222_LTDB_id_7_",  # its other lead
    "277_NEK_id_1_",  # no anomaly after the training portion
    "234_SED_id_1_",  # start of 236_SED_id_3
    "206_SMD_id_29_",  # start of 196_SMD_id_19
    "214_SMD_id_37_",  # near copy of 179_SMD_id_2
    "049_WSD_id_21_",  # part of 266_IOPS_id_7
    "130_WSD_id_102_",  # part of 273_IOPS_id_14
)

# e.g. 001_NAB_id_1_Facility_tr_1007_1st_2014.csv: the first 1007 steps are the
# training portion.
_FILE_NAME = re.compile(r"\d+_(?P<source>.+)_id_\d+_.+_tr_(?P<split>\d+)_1st_\d+\.csv")


def _standardize(values, split):
    """Scale a series by the mean and std of its training portion.

    AUC and F1 pool the scores of all the series of a dataset, and forecast
    errors follow the scale of the series, which varies by up to 1e8 within a
    source (Exathlon). Unscaled, the series with the largest values decide these
    metrics.
    """
    train = values[:split]
    std = train.std()
    return (values - train.mean()) / (std if std > 0 else 1.0)


class Dataset(BaseDataset):
    """Univariate anomaly detection datasets from TSB-AD.

    Parameters
    ----------
    source : str
        Source of the series, one of ``SOURCES``, e.g. ``"NAB"`` or ``"UCR"``.
        Each one is a dataset of its own in the results.
    debug : bool
        If True, keep only the first 2 series of the source.
    """

    name = "TSB-AD"
    # Read by the solvers' skip without loading the data.
    task = "anomaly_detection"

    requirements = ["pip::pooch", "pip::tqdm"]

    parameters = {
        "source": ["NAB"],
        "debug": [False],
    }

    # All the sources come in one archive.
    prepare_cache_ignore = "all"

    @classmethod
    def get_all_parameter_values(cls, name):
        if name == "source":
            return list(SOURCES)
        return None

    def prepare(self):
        """Download and extract the archive, once for all the sources."""
        fetch_tsb_ad()

    def get_data(self):
        if self.source not in SOURCES:
            raise ValueError(
                f"Unknown TSB-AD source {self.source!r}, expected one of {SOURCES}."
            )

        path, files = fetch_tsb_ad()

        X_train, X_test, y_test = [], [], []
        seen = set()
        for file in files:
            match = _FILE_NAME.fullmatch(file)
            if match["source"] != self.source or file.startswith(LEFT_OUT):
                continue

            df = pd.read_csv(path / file)
            values = df["Data"].to_numpy(dtype=np.float64)
            if values.tobytes() in seen:
                continue
            seen.add(values.tobytes())

            split = int(match["split"])
            x = _standardize(values, split).astype(np.float32)[:, None]
            X_train.append(x[:split])
            X_test.append(x[split:])
            y_test.append(df["Label"].to_numpy(dtype=np.int32)[split:])
            if self.debug and len(X_test) == 2:
                break

        if not X_test:
            raise ValueError(f"No series found for TSB-AD source {self.source!r}.")

        return dict(
            X_train=X_train,
            y_train=None,
            X_test=X_test,
            y_test=y_test,
            task=self.task,
            metrics=list(AD_METRICS),
        )
