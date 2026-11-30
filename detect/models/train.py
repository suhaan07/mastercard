"""L4: train the behaviour model and the onboarding model.

Run:  python -m detect.models.train --data data/<scenario>
Writes models/<scenario>/behaviour.pkl and models/<scenario>/onboarding.pkl.

This module was rebuilt after the original was lost: a ``models/`` rule in
.gitignore (meant for saved model files) also matched this source folder, so it
was never committed. The rebuild follows every contract the rest of the repo
relies on (scorer, report, red team, tests) and the rules the README records:

* **Labels are what a bank would actually have.** Training uses ``labels.jsonl``
  (late, incomplete chargebacks and analyst confirmations), never ground truth.
  A label is usable only once ``label_available_at`` has passed.
* **Ground truth is for grading only.** Fields in ``EVAL_ONLY_FIELDS`` can never
  be features; ground truth is used only to report holdout metrics.
* **Out-of-time split.** Fit on events before ``split_ts``, measure after it.
  The split is recorded in ``metrics["split_ts"]`` so ``eval/report.py`` scores
  exactly the same holdout.
* **Probabilities, not hard labels.** ``predict`` returns ``predict_proba`` so
  the graduated decision bands can fire.
* **Saved as a plain dict**, so loading never depends on which module was
  ``__main__`` at training time.
* **Refuse to train on too few positives** rather than return a confident but
  meaningless model.
* **Fixed-FPR thresholds survive ties**: the threshold is the lowest score at
  which the false-positive budget actually holds.

Gradient-boosted trees: LightGBM when it is installed, otherwise scikit-learn's
``HistGradientBoostingClassifier`` (the same histogram-based algorithm family).
"""

from __future__ import annotations

import argparse
import json
import pickle
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import numpy as np

from contracts.schemas import EVAL_ONLY_FIELDS, AuthEvent, GroundTruth, Label, OnboardingEvent

TARGET_FPR = 0.001
#: Below this many labelled positives in the training window, refuse to train.
MIN_POSITIVES_BEHAVIOUR = 25
MIN_POSITIVES_ONBOARDING = 10
#: Share of the timeline (by event count) used for training; the rest is holdout.
DEFAULT_SPLIT_QUANTILE = 0.7


class LeakageError(RuntimeError):
    """Raised when training would use information it could not have had."""


# --------------------------------------------------------------------------
# Leakage guards
# --------------------------------------------------------------------------


def assert_no_eval_fields(feature_names) -> None:
    """Ground-truth fields must never be accepted as features."""
    bad = sorted(set(feature_names) & EVAL_ONLY_FIELDS)
    if bad:
        raise LeakageError(f"evaluation-only fields in the feature set: {bad}")


def assert_labels_available(labels: list[Label], cutoff: datetime) -> None:
    """Every label used must have *arrived* by ``cutoff`` -- not merely happened."""
    early = [lb.event_id for lb in labels if lb.label_available_at > cutoff]
    if early:
        raise LeakageError(
            f"{len(early)} label(s) not yet available at {cutoff.isoformat()} "
            f"(e.g. {early[:3]}); filter on label_available_at, not event_ts"
        )


def labels_available_by(labels: list[Label], cutoff: datetime | None) -> list[Label]:
    """The labels a bank would hold at ``cutoff`` (all of them if ``cutoff`` is None)."""
    if cutoff is None:
        return list(labels)
    usable = [lb for lb in labels if lb.label_available_at <= cutoff]
    assert_labels_available(usable, cutoff)
    return usable


# --------------------------------------------------------------------------
# Model container
# --------------------------------------------------------------------------


def _make_booster(n_pos: int, n_neg: int):
    """A gradient-boosted tree classifier: LightGBM if present, else scikit-learn."""
    try:
        from lightgbm import LGBMClassifier

        return "lightgbm", LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=0,
            verbose=-1,
        )
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier

        return "sklearn-hgb", HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=0,
        )


@dataclass
class TrainedModel:
    """A fitted model plus everything needed to serve and audit it."""

    name: str
    booster: object
    feature_names: list[str]
    metrics: dict = field(default_factory=dict)
    threshold_at_target_fpr: float = 0.5
    target_fpr: float = TARGET_FPR
    backend: str = ""

    def predict(self, rows) -> np.ndarray:
        """Fraud *probability* per row. Never hard 0/1 labels."""
        return np.asarray(self.booster.predict_proba(to_matrix(rows, self.feature_names))[:, 1])

    def save(self, directory: Path) -> Path:
        """Pickle a plain dict, so loading carries no reference to this class."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.pkl"
        payload = {
            "name": self.name,
            "booster": self.booster,
            "feature_names": list(self.feature_names),
            "metrics": self.metrics,
            "threshold_at_target_fpr": self.threshold_at_target_fpr,
            "target_fpr": self.target_fpr,
            "backend": self.backend,
        }
        with path.open("wb") as fh:
            pickle.dump(payload, fh)
        return path

    @classmethod
    def load(cls, path: Path) -> "TrainedModel":
        with Path(path).open("rb") as fh:
            payload = pickle.load(fh)
        return cls(**payload)


# --------------------------------------------------------------------------
# Matrices, thresholds, metrics
# --------------------------------------------------------------------------


def to_matrix(rows, feature_names) -> np.ndarray:
    """Feature dicts -> a 2-D float array in a fixed column order (missing -> 0)."""
    return np.array(
        [[float(r.get(n, 0.0)) for n in feature_names] for r in rows], dtype=np.float64
    ).reshape(len(rows), len(feature_names))


def threshold_for_fpr(y, scores, target_fpr: float) -> float:
    """Lowest threshold at which the realised FPR is within budget, ties included.

    Flag when ``score >= threshold``. Taking a percentile of the negative scores
    breaks when many negatives tie at the same value; here the threshold is
    placed just above the (k+1)-th highest negative, where k is the number of
    false positives the budget allows, so tied negatives can never overspend it.
    """
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    neg = np.sort(scores[y == 0])[::-1]
    if neg.size == 0:
        return float(scores.min()) if scores.size else 0.5
    allowed = int(np.floor(target_fpr * neg.size))
    if allowed >= neg.size:
        return float(neg[-1])
    return float(np.nextafter(neg[allowed], np.inf))


def metrics_at_threshold(y, scores, threshold: float) -> dict:
    y = np.asarray(y).astype(int)
    scores = np.asarray(scores, dtype=np.float64)
    flag = scores >= threshold
    tp = int((flag & (y == 1)).sum())
    fp = int((flag & (y == 0)).sum())
    fn = int((~flag & (y == 1)).sum())
    tn = int((~flag & (y == 0)).sum())
    auc = float("nan")
    if 0 < y.sum() < y.size:
        from sklearn.metrics import roc_auc_score

        auc = float(roc_auc_score(y, scores))
    return {
        "threshold": float(threshold),
        "detection_rate": tp / max(1, tp + fn),
        "false_positive_rate": fp / max(1, fp + tn),
        "precision": tp / max(1, tp + fp),
        "auc": auc,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


# --------------------------------------------------------------------------
# Behaviour (card-testing) dataset
# --------------------------------------------------------------------------


def auth_ground_truth(events: list[AuthEvent], truth: list[GroundTruth]) -> np.ndarray:
    """EVAL ONLY: 1 for card-testing attempts, by the simulator's answer key.

    An attempt is fraud if it belongs to a synthetic identity and happens at or
    after that identity's first fraudulent attempt. A ring member's earlier
    warm-up traffic is deliberately normal-looking and counts as 0.
    """
    by_id = {t.identity_id: t for t in truth}
    out = np.zeros(len(events), dtype=int)
    for i, ev in enumerate(events):
        t = by_id.get(ev.identity_id)
        if t is not None and t.is_synthetic and t.first_fraud_ts is not None:
            out[i] = int(ev.ts >= t.first_fraud_ts)
    return out


def build_behaviour_dataset(
    events: list[AuthEvent],
    labels: list[Label],
    cutoffs: list[datetime] | None = None,
):
    """Rolling-window features and training labels for a list of auth events.

    Features come from ``StreamFeatureStore`` -- the exact code the scorer runs
    -- replayed in time order so every row sees only events before it. Rows are
    returned in the same order as ``events``.

    ``y`` marks an event 1 if ``labels`` contain a fraud label for it that had
    arrived by ``max(cutoffs)`` (all labels if no cutoff is given). Pass
    ``labels=[]`` to build features only.

    Returns ``(rows, y, events, feature_names)``.
    """
    from detect.features.stream import FEATURE_NAMES, StreamFeatureStore

    cutoff = max(cutoffs) if cutoffs else None
    usable = labels_available_by(labels, cutoff)
    fraud_ids = {
        lb.subject_id for lb in usable if lb.subject_type == "auth_event" and lb.is_fraud
    }

    order = sorted(range(len(events)), key=lambda i: events[i].ts)
    store = StreamFeatureStore()
    rows: list[dict] = [{} for _ in events]
    for i in order:
        ev = events[i]
        rows[i] = store.features(ev)
        store.update(ev)

    y = np.array([int(ev.event_id in fraud_ids) for ev in events], dtype=int)
    names = list(FEATURE_NAMES)
    assert_no_eval_fields(names)
    return rows, y, list(events), names


def _default_label_cutoff(labels: list[Label], fallback: datetime) -> datetime:
    """When the model is trained: once the last delayed label has arrived.

    Chargebacks land 20-60 days after the attempt, so a model trained on the
    last day of the stream would hold almost none of them. Training is treated
    as happening after the labels arrive. Labels are only ever used for events
    in the *training* period; the holdout is graded on ground truth.
    """
    return max((lb.label_available_at for lb in labels), default=fallback)


def _split_point(times: list[datetime], quantile: float) -> datetime:
    ordered = sorted(times)
    idx = min(len(ordered) - 1, max(0, int(len(ordered) * quantile)))
    return ordered[idx]


def _labelled_split_point(
    times: list[datetime], positive_times: list[datetime], quantile: float
) -> datetime:
    """Time split placed so ``quantile`` of the *labelled* fraud falls before it.

    Card testing arrives in bursts, often late in a run, so splitting on event
    count can leave every positive on one side and the holdout structurally
    fraud-free. Placing the split on the timeline of labelled fraud -- labels a
    bank actually holds, never ground truth -- keeps positives on both sides.
    Falls back to an event-count split when there are no labelled positives.
    """
    if len(positive_times) >= 2:
        return _split_point(positive_times, quantile)
    return _split_point(times, quantile)


def train_behaviour(
    auth: list[AuthEvent],
    labels: list[Label],
    ground_truth: list[GroundTruth] | None = None,
    split_quantile: float = DEFAULT_SPLIT_QUANTILE,
    label_cutoff: datetime | None = None,
    target_fpr: float = TARGET_FPR,
) -> TrainedModel:
    """Fit the card-testing model on the early part of the stream.

    * Train: events at or before ``split_ts`` with fraud labels that had arrived
      by ``label_cutoff`` (default: when the last delayed label arrived, i.e.
      the day the model is trained). Unlabelled events count as legitimate, as
      at a bank.
    * Holdout: events after ``split_ts``. The operating threshold is set there
      from *labels* at the target FPR; ground truth, if supplied, is used only
      to report how well that worked.
    """
    events = sorted(auth, key=lambda e: e.ts)
    if not events:
        raise ValueError("no auth events to train on")
    if label_cutoff is None:
        label_cutoff = _default_label_cutoff(labels, events[-1].ts)

    rows, y_label, _, names = build_behaviour_dataset(events, labels, cutoffs=[label_cutoff])
    split_ts = _labelled_split_point(
        [e.ts for e in events],
        [e.ts for e, yv in zip(events, y_label) if yv],
        split_quantile,
    )
    is_train = np.array([e.ts <= split_ts for e in events])

    X = to_matrix(rows, names)
    X_tr, y_tr = X[is_train], y_label[is_train]
    n_pos = int(y_tr.sum())
    if n_pos < MIN_POSITIVES_BEHAVIOUR:
        raise ValueError(
            f"only {n_pos} labelled fraud events before the split ({split_ts}); need "
            f">= {MIN_POSITIVES_BEHAVIOUR}. Widen the run (`days`) or start the rings "
            "earlier so card testing happens inside the training window."
        )

    backend, booster = _make_booster(n_pos, int(y_tr.size - n_pos))
    booster.fit(X_tr, y_tr)
    model = TrainedModel(
        name="behaviour", booster=booster, feature_names=names, backend=backend,
        target_fpr=target_fpr,
    )

    hold = ~is_train
    hold_scores = model.booster.predict_proba(X[hold])[:, 1] if hold.any() else np.array([])
    thr = threshold_for_fpr(y_label[hold], hold_scores, target_fpr) if hold.any() else 0.5
    model.threshold_at_target_fpr = thr

    metrics: dict = {
        "split_ts": split_ts.isoformat(),
        "label_cutoff": label_cutoff.isoformat(),
        "backend": backend,
        "train_events": int(is_train.sum()),
        "train_positives_labelled": n_pos,
        "holdout_events": int(hold.sum()),
        "threshold_at_target_fpr": thr,
        "target_fpr": target_fpr,
    }
    if ground_truth is not None and hold.any():
        held = [e for e, h in zip(events, hold) if h]
        y_true = auth_ground_truth(held, ground_truth)
        metrics["holdout_fraud_events_true"] = int(y_true.sum())
        # Grade at a threshold re-fit on the truth, matching eval/report.py.
        thr_true = threshold_for_fpr(y_true, hold_scores, target_fpr)
        metrics.update(
            {k: v for k, v in metrics_at_threshold(y_true, hold_scores, thr_true).items()
             if k in ("detection_rate", "false_positive_rate", "precision", "auc")}
        )
    model.metrics = metrics
    return model


# --------------------------------------------------------------------------
# Onboarding (t=0) model
# --------------------------------------------------------------------------


def train_onboarding(
    onboarding: list[OnboardingEvent],
    auth: list[AuthEvent],
    labels: list[Label],
    ground_truth: list[GroundTruth] | None = None,
    split_quantile: float = DEFAULT_SPLIT_QUANTILE,
    label_cutoff: datetime | None = None,
    target_fpr: float = TARGET_FPR,
) -> TrainedModel:
    """Score an application at the moment it is made.

    Training target: did this identity later receive a fraud label that had
    arrived by ``label_cutoff``? That is what a bank can actually know.

    Only applications made *inside* the observation window are used. Most of
    the simulated population onboarded long before it, so a time split over
    everyone puts every positive on one side (the README's AUC 0.500 bug); it is
    also the honest framing, since this model scores *new* applications.
    """
    from detect.features.onboarding import OnboardingFeatureBuilder

    if not auth:
        raise ValueError("auth events are needed to define the observation window")
    window_start = min(e.ts for e in auth)
    if label_cutoff is None:
        label_cutoff = _default_label_cutoff(labels, max(e.ts for e in auth))

    in_window = sorted((e for e in onboarding if e.ts >= window_start), key=lambda e: e.ts)
    if not in_window:
        raise ValueError("no applications inside the observation window")

    usable = labels_available_by(labels, label_cutoff)
    fraud_auth = {lb.subject_id for lb in usable if lb.subject_type == "auth_event" and lb.is_fraud}
    fraud_identity = {lb.subject_id for lb in usable if lb.subject_type == "identity" and lb.is_fraud}
    fraud_identity |= {e.identity_id for e in auth if e.event_id in fraud_auth}

    # Population statistics (shared devices, addresses...) over the whole book,
    # as the module docstring describes; rows only for in-window applications.
    builder = OnboardingFeatureBuilder(onboarding)
    rows = [builder.row(ev) for ev in in_window]
    names = sorted(rows[0].keys())
    assert_no_eval_fields(names)
    y_label = np.array([int(ev.identity_id in fraud_identity) for ev in in_window])

    split_ts = _labelled_split_point(
        [e.ts for e in in_window],
        [e.ts for e, yv in zip(in_window, y_label) if yv],
        split_quantile,
    )
    is_train = np.array([e.ts <= split_ts for e in in_window])
    X = to_matrix(rows, names)
    n_pos = int(y_label[is_train].sum())
    if n_pos < MIN_POSITIVES_ONBOARDING:
        raise ValueError(
            f"only {n_pos} in-window applications with a fraud label before {split_ts}; "
            f"need >= {MIN_POSITIVES_ONBOARDING}"
        )

    backend, booster = _make_booster(n_pos, int(is_train.sum()) - n_pos)
    booster.fit(X[is_train], y_label[is_train])
    model = TrainedModel(
        name="onboarding", booster=booster, feature_names=names, backend=backend,
        target_fpr=target_fpr,
    )

    hold = ~is_train
    hold_scores = model.booster.predict_proba(X[hold])[:, 1] if hold.any() else np.array([])
    model.threshold_at_target_fpr = (
        threshold_for_fpr(y_label[hold], hold_scores, target_fpr) if hold.any() else 0.5
    )
    metrics: dict = {
        "split_ts": split_ts.isoformat(),
        "label_cutoff": label_cutoff.isoformat(),
        "window_start": window_start.isoformat(),
        "backend": backend,
        "applications_in_window": len(in_window),
        "train_applications": int(is_train.sum()),
        "train_positives_labelled": n_pos,
        "holdout_applications": int(hold.sum()),
    }
    if ground_truth is not None and hold.any():
        synthetic = {t.identity_id for t in ground_truth if t.is_synthetic}
        held = [e for e, h in zip(in_window, hold) if h]
        y_true = np.array([int(e.identity_id in synthetic) for e in held])
        metrics["holdout_synthetic_true"] = int(y_true.sum())
        thr_true = threshold_for_fpr(y_true, hold_scores, target_fpr)
        metrics.update(
            {k: v for k, v in metrics_at_threshold(y_true, hold_scores, thr_true).items()
             if k in ("detection_rate", "false_positive_rate", "precision", "auc")}
        )
    model.metrics = metrics
    return model


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def main() -> None:
    from contracts.decisions import ViewScope
    from detect import ingest

    ap = argparse.ArgumentParser(description="Train the behaviour and onboarding models")
    ap.add_argument("--data", default="data/sloppy")
    ap.add_argument("--models", default="models")
    ap.add_argument("--fpr", type=float, default=TARGET_FPR)
    ap.add_argument("--split", type=float, default=DEFAULT_SPLIT_QUANTILE,
                    help="share of the timeline used for training")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = Path(args.models) / data_dir.name
    ds = ingest.load(data_dir, view=ViewScope.NETWORK)
    print(ds.summary())

    beh = train_behaviour(ds.auth, ds.labels, ds.ground_truth, split_quantile=args.split,
                          target_fpr=args.fpr)
    print(f"behaviour  -> {beh.save(out_dir)}")
    print("  " + json.dumps(beh.metrics, default=str))

    try:
        onb = train_onboarding(ds.onboarding, ds.auth, ds.labels, ds.ground_truth,
                               split_quantile=args.split, target_fpr=args.fpr)
        print(f"onboarding -> {onb.save(out_dir)}")
        print("  " + json.dumps(onb.metrics, default=str))
    except ValueError as exc:
        # The scorer runs without an onboarding model (onboarding score 0.0),
        # so a scenario too small for it should not block the behaviour model.
        print(f"onboarding model skipped: {exc}")


if __name__ == "__main__":
    main()
