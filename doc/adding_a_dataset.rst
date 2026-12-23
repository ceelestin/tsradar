Adding a dataset
================

A dataset is a file in ``datasets/`` with a ``Dataset`` class that subclasses
benchopt's ``BaseDataset``. It serves one of the four tasks: forecasting,
classification, anomaly detection or event detection. In the results, a
dataset (or a suite of datasets, such as Monash or UCR) is usually one axis
of the radar, so a new dataset should bring something the others lack: a
domain, a modality, a task, or data published after the models were trained.


Before writing code
-------------------

- **Licence.** Data that anyone can download or redistribute is preferable.
  Give the licence in the PR, and in the docstring if it restricts use.
- **Duplicates.** Check that the series are not already in the benchmark,
  under another name or inside a suite: GIFT-Eval, fev and Monash, for
  instance, share many forecasting series. A duplicate counts twice in an average and
  gives a second axis to the same data. If a source overlaps, keep only the
  series that are new, and say which ones you dropped.
- **Freshness.** For forecasting, series published after the models'
  training cut-offs are the cleanest guard against leakage of the test set
  into the pre-training data.


What a dataset defines
----------------------

- ``name``, ``requirements`` and ``parameters``, as for any benchopt dataset.
  The ``Parameters`` section of the class docstring describes every entry of
  ``parameters``. :doc:`datasets` shows it, and the doc build warns on a
  missing one.
- ``task``: the task, as a **class attribute**. Solvers read it in ``skip()``,
  before the data is loaded.
- A ``debug`` parameter that loads a few series only, used in
  ``Objective.test_config`` so that tests stay fast.
- ``meta`` (optional): a property with what the parameters alone tell about
  the data, such as ``n_classes`` or ``multivariate`` (see
  ``datasets/ucr.py``). Solvers read it in ``skip()``, so computing it must
  not load the data. Leave out the keys you do not know.
- ``prepare()`` (optional): heavy one-off work, such as downloads, run once
  by ``benchopt install``.
- ``get_data()``: returns the dict below.


What ``get_data`` returns
-------------------------

Every series is an ``np.ndarray`` of shape ``(T, C)``, even when univariate.
Every task returns ``X_train``, ``y_train``, ``X_test``, ``y_test``, ``task``
and ``metrics``. The reference is the docstring of ``Objective.set_data``,
rendered in :doc:`interface`. In short:

==================== ============================== =================================
Task                 Labels                         Extra keys
==================== ============================== =================================
forecasting          ``y_train = None``,            ``cutoff_indexes`` (per series),
                     ``y_test``: one                ``prediction_length``, ``freq``,
                     ``(n_cutoffs, H, C)`` per      ``covariates``
                     series. ``X_test`` holds full
                     series, the model reads
                     ``x[:cutoff]``.
classification       ``(N,)`` integers              ``n_classes``
anomaly_detection    ``y_train = None``,            none
                     ``y_test``: one ``(T,)``
                     binary array per series
event_detection      one ``(N_i, 2+K)`` array of    ``n_classes``
                     boxes per series
==================== ============================== =================================

``metrics`` lists names from the task's group in ``benchmark_utils/metrics.py``,
e.g. ``list(AD_METRICS.keys())``. A new metric goes in that file, with a test,
and in ``HIGHER_IS_BETTER`` when higher is better.

Test labels must never reach the training part. For forecasting, no target
after a cutoff is used to build ``X_train``. For the other tasks, the split
is fixed by the source or seeded.

Examples per task:

==================== ===============================================
Task                 Dataset
==================== ===============================================
forecasting          ``monash.py``, ``enedis.py`` (with covariates)
classification       ``ucr.py``, ``p2s.py``
anomaly_detection    ``svdb.py``, ``yahoo.py``
event_detection      ``mitdb.py``
==================== ===============================================


Downloads
---------

Download in ``prepare()`` or lazily in ``get_data()``, into benchopt's data
folder, and cache the result. ``benchmark_utils/download_hf.py`` fetches
files from a Hugging Face dataset repo. For a plain URL, use ``pooch`` with a
checksum, as ``benchmark_utils/download_pooch.py`` does.


Testing
-------

.. code-block::

   $ benchopt install . -d <Name> -y
   $ benchopt test . --skip-install
   $ benchopt run . -d "<Name>[debug=True]" -s Naive -n 1

The ``Naive`` baseline must run on every dataset, and ``SeasonalNaive`` on
forecasting and anomaly detection ones: they give the floor of the task. If
the download is blocked or too slow on CI runners, add the dataset to
``_CI_FLAKY_DATASETS`` in ``test_config.py``, and say so in the PR.
