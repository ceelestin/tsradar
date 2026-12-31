from benchopt import BaseDataset

from benchmark_utils.download_pooch import fetch_tsb_uad, load_data_tsb_uad
from benchmark_utils.metrics import AD_METRICS


class Dataset(BaseDataset):
    """YAHOO anomaly detection dataset (TSB-UAD).

    Parameters
    ----------
    record_ids : list of str or "all"
        Which recordings to include.
    debug : bool
        If True, keep only the first 100 steps of each portion.
    train_ratio : float
        Fraction of each recording used as the training portion.
    number : int
        Maximum number of recordings to load (-1 = all).
    """

    name = "YAHOO"
    # Read by the solvers' skip without loading the data.
    task = "anomaly_detection"

    requirements = ["pip::pooch", "pip::tqdm"]

    parameters = {
        "record_ids": [["all"]],
        "debug": [False],
        "train_ratio": [0.1],
        "number": [5],
    }

    def get_data(self):
        """Load the YAHOO dataset."""

        path = fetch_tsb_uad("YAHOO")
        X_train, X_test, y_test = load_data_tsb_uad(
            path=path,
            records_ids=self.record_ids,
            train_ratio=self.train_ratio,
            number=self.number,
        )

        if len(X_test) == 0:
            raise ValueError("No valid YAHOO records")

        if self.debug:
            X_train = [x[:100] for x in X_train]
            X_test = [x[:100] for x in X_test]
            y_test = [y[:100] for y in y_test]

        return dict(
            X_train=X_train,
            y_train=None,
            y_test=y_test,
            X_test=X_test,
            task=self.task,
            metrics=list(AD_METRICS.keys()),
        )
