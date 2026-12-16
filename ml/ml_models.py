"""Model definitions: every hyperparameter, and fits that return the fitted model.

``fit_member(name, train, features)`` fits one model on ``train`` and returns
a ``FittedMember`` that carries the estimator, the feature set and the
training category vocabulary, so prediction is ``member.predict(frame)``
with no re-fitting and no access to the training frame.

Members:
  * hgb        - sklearn HistGradientBoostingClassifier
  * lgbm       - LightGBM binary classifier (config a/b/c)
  * logreg     - median impute -> standardise -> logistic regression, numeric block only
  * extratrees - sklearn ExtraTreesClassifier, categoricals as ordinal codes
  * ranker     - LightGBM lambdarank within (date, tims) groups, with a
                 pairwise-logistic fallback when lightgbm is not installed

The deployed ensemble is the mean of within-(date, tims) rank percentiles of
ENSEMBLE_MEMBERS (``ensemble_rank``); the published probability is the mean
member probability (``mean_probability``) through ``make_calibrator``.
"""

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from ml_features import DEFAULT_FEATURES, encode, vocabulary

ENSEMBLE_MEMBERS = ("hgb", "lgbm", "logreg")
POINTWISE_MODELS = ("hgb", "lgbm", "extratrees")

LGBM_CONFIGS = {
    "a": dict(n_estimators=400, learning_rate=0.03, num_leaves=31, min_child_samples=50),
    "b": dict(
        n_estimators=600,
        learning_rate=0.02,
        num_leaves=15,
        min_child_samples=50,
        reg_lambda=5.0,
    ),
    "c": dict(n_estimators=800, learning_rate=0.02, num_leaves=63, min_child_samples=20),
}


def make_hgb():
    # Small grid on data/ml caches: lowest leaves + gentle LR won over deeper
    # trees and l2; differences were within ~1pp (pick noise).
    return HistGradientBoostingClassifier(
        learning_rate=0.03,
        max_iter=1200,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        categorical_features="from_dtype",
        early_stopping=False,
        random_state=0,
    )


def make_lgbm(config="a"):
    from lightgbm import LGBMClassifier  # noqa: PLC0415  (optional dependency)

    return LGBMClassifier(
        objective="binary",
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "4")),
        verbose=-1,
        **LGBM_CONFIGS[config],
    )


def make_extratrees():
    return ExtraTreesClassifier(n_estimators=400, min_samples_leaf=20, n_jobs=-1, random_state=0)


def make_logreg():
    return make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        LogisticRegression(max_iter=2000),
    )


def make_lgbm_ranker():
    from lightgbm import LGBMRanker  # noqa: PLC0415  (optional dependency)

    return LGBMRanker(
        objective="lambdarank",
        n_estimators=400,
        learning_rate=0.03,
        num_leaves=31,
        min_child_samples=50,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=0,
        n_jobs=4,
        verbose=-1,
    )


def _codes(x, features, missing=np.nan):
    """Categoricals as float ordinal codes; a missing value becomes ``missing``
    (ExtraTrees has always been fitted with -1, the ranker fallback with NaN)."""
    x = x.copy()
    for col in features.categorical:
        x[col] = x[col].cat.codes.astype(float).replace(-1, missing)
    return x


@dataclass
class FittedMember:
    """A fitted model plus everything needed to score new rows."""

    name: str
    estimator: object
    features: object
    vocab: dict
    kind: str  # proba | logreg | codes | ranker | pairwise

    def predict(self, frame):
        """Scores for ``frame`` (higher = more likely to score), indexed like it."""
        x = encode(frame, self.vocab, self.features)
        if self.kind == "logreg":
            scores = self.estimator.predict_proba(x[list(self.features.numeric)])[:, 1]
        elif self.kind == "proba":
            scores = self.estimator.predict_proba(x)[:, 1]
        elif self.kind == "codes":
            scores = self.estimator.predict_proba(_codes(x, self.features, missing=-1.0))[:, 1]
        elif self.kind == "ranker":
            scores = self.estimator.predict(x)
        elif self.kind == "pairwise":
            if self.estimator is None:
                scores = np.zeros(len(frame))
            else:
                scores = self.estimator.decision_function(_codes(x, self.features).to_numpy(dtype=np.float32))
        else:
            raise ValueError(f"unknown member kind: {self.kind}")
        return pd.Series(np.asarray(scores, dtype=float), index=frame.index)


def fit_member(name, train, features=DEFAULT_FEATURES, lgbm_config="a"):
    """Fit one named model on every row of ``train`` (label: ``scored``)."""
    if name == "ranker":
        return fit_ranker(train, features)
    vocab = vocabulary(train, features)
    x = encode(train, vocab, features)
    y = train["scored"].astype(int)
    if name == "hgb":
        estimator, kind = make_hgb().fit(x, y), "proba"
    elif name == "lgbm":
        estimator, kind = make_lgbm(lgbm_config).fit(x, y), "proba"
    elif name == "extratrees":
        estimator, kind = make_extratrees().fit(_codes(x, features, missing=-1.0), y), "codes"
    elif name == "logreg":
        estimator, kind = make_logreg().fit(x[list(features.numeric)], y), "logreg"
    else:
        raise ValueError(f"unknown model: {name}")
    return FittedMember(name, estimator, features, vocab, kind)


def _group_order(frame):
    """Row order and group sizes for (date, tims) groups.

    tims=0 rows group together per date, separately from the 1/2/3 challenge
    groups, which is the grain the daily pick sim ranks inside.
    """
    order = np.lexsort((frame["tims"].to_numpy(), frame["date"].to_numpy()))
    sizes = frame.iloc[order].groupby(["date", "tims"], sort=False).size().to_numpy()
    return order, sizes


def _fit_pairwise_logistic(x_train, y_train, groups):
    """Fallback ranker: logistic on within-group positive/negative pairs.

    A pair (winner, loser) becomes the feature difference; a linear model on
    differences ranks by w . x, so ``decision_function`` is the score.
    Returns None when no group has both a scorer and a non-scorer.
    """
    rng = np.random.default_rng(0)
    max_pairs = 120
    diffs, labels = [], []
    for _, idx in groups:
        y = y_train[idx]
        pos = idx[y == 1]
        neg = idx[y == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        n = min(max_pairs, len(pos) * len(neg))
        left = rng.choice(pos, size=n)
        right = rng.choice(neg, size=n)
        diff = x_train[left] - x_train[right]
        # Both directions: (winner-loser, 1) and (loser-winner, 0), so the
        # logistic loss has two classes and w . x orders the group.
        diffs.append(np.vstack([diff, -diff]))
        labels.append(np.concatenate([np.ones(n, dtype=int), np.zeros(n, dtype=int)]))
    if not diffs:
        return None
    model = make_pipeline(
        SimpleImputer(strategy="median", keep_empty_features=True),
        StandardScaler(),
        SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=30, tol=None, random_state=0),
    )
    model.fit(np.vstack(diffs), np.concatenate(labels))
    return model


def fit_ranker(train, features=DEFAULT_FEATURES):
    """Within-(date, tims)-group lambdarank over the same feature set.

    LightGBM's LGBMRanker is used when importable; otherwise the pairwise
    logistic fallback keeps the option usable on a bare install. Scores are
    higher-is-better, so the daily pick rule consumes them unchanged.
    """
    vocab = vocabulary(train, features)
    x = encode(train, vocab, features)
    order, sizes = _group_order(train)
    x_ordered = x.iloc[order]
    y_ordered = train["scored"].astype(int).to_numpy()[order]
    try:
        ranker = make_lgbm_ranker()
    except ImportError:
        print("  ranker: lightgbm unavailable, using pairwise logistic fallback", flush=True)
        groups = train.iloc[order].groupby(["date", "tims"], sort=False).indices
        positional = [(key, np.asarray(vals)) for key, vals in groups.items()]
        x_num = _codes(x_ordered, features).to_numpy(dtype=np.float32)
        return FittedMember("ranker", _fit_pairwise_logistic(x_num, y_ordered, positional), features, vocab, "pairwise")
    ranker.fit(x_ordered, y_ordered, group=sizes)
    return FittedMember("ranker", ranker, features, vocab, "ranker")


def ensemble_rank(sim, members=ENSEMBLE_MEMBERS):
    """Mean of each member's within-(date, tims) rank percentile.

    ``sim`` carries one score column per member, NaN already filled.
    """
    ranks = sim.groupby(["date", "tims"])[list(members)].rank(pct=True)
    return ranks.mean(axis=1)


def mean_probability(sim, members=ENSEMBLE_MEMBERS):
    """Mean of the members' probabilities: the published ``stat`` before
    calibration, and the score the deployed pick rule ranks on."""
    return sim[list(members)].mean(axis=1)


PROB_FLOOR = 1e-4


def make_calibrator():
    """Platt scaling on the logit of the mean member probability.

    Strictly increasing, so it never reorders players and never creates ties
    (isotonic regression's flat steps did, which made the site's pick depend
    on row order). It must be fitted on predictions for rows the members did
    NOT train on; see train_export.fit_calibrator. Input: a one-column frame
    named ``prob``; ``predict_proba(...)[:, 1]`` is the calibrated value.
    """
    return make_pipeline(
        FunctionTransformer(np.clip, kw_args={"a_min": PROB_FLOOR, "a_max": 1 - PROB_FLOOR}),
        FunctionTransformer(logit),
        LogisticRegression(),
    )
