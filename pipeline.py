"""Validation and evaluation pipeline for ECG5000 reconstruction-based anomaly detection.

Every model (PCA, MLP autoencoder, 1D conv autoencoder) goes through the same
protocol, so the comparison is fair and the test set is only used once.

Protocol
--------
1. Data split (``make_splits``), from the predefined TRAIN file only:
   * fit split: a random 70 % of the TRAIN normals (class 1). Models are fitted
     on these alone.
   * validation split: the other 30 % of TRAIN normals plus *all* TRAIN
     abnormals (classes 2-5). Abnormals are never used for fitting, so putting
     all of them here wastes nothing.
   * The validation split is ~30 % normal while TRAIN (and TEST) are ~58 %
     normal. Precision, F1 and PR-AUC depend on prevalence, so validation
     metrics use sample weights that restore the TRAIN class prior. Recall,
     specificity, balanced accuracy and ROC-AUC are unaffected by the weights.
   * The TEST file is only loaded inside ``Experiment.evaluate_test``.
2. Anomaly score = per-heartbeat reconstruction error (MSE by default; MAE and
   max-absolute error are also available). Higher score = more anomalous.
3. Thresholds are chosen on the validation split with several strategies:
   ``p95``/``p99`` (percentile of normal validation errors, which needs no
   abnormal labels), ``max_f1`` and ``max_balanced_accuracy``.
4. Model selection: the hyperparameters of each family (e.g. latent dimension)
   are chosen by mean validation PR-AUC over seeds. PR-AUC needs no threshold.
5. Final evaluation: the selected models are scored on TEST with thresholds
   fixed from validation. We report mean ± std over seeds, 95 % bootstrap
   CIs, per-class detection rates and paired bootstrap comparisons.

Plugging in a model
-------------------
A model only needs two methods (see ``ReconstructionModel``)::

    model.fit(X_normal)          # X_normal: (n, 140), normal heartbeats only
    model.reconstruct(X)         # returns an array of the same shape as X

For PyTorch autoencoders, write the ``nn.Module`` (input and output are
(batch, 140)) and wrap it in ``TorchReconstructor``. The wrapper uses one
training loop for every architecture: Adam, early stopping on an internal
hold-out of the fit normals, and seeding. Example::

    from pipeline import Experiment, ModelSpec, TorchReconstructor, make_splits

    def mlp_spec(latent):
        return ModelSpec(
            name=f"MLP-z{latent}", family="MLP", params={"latent_dim": latent},
            build=lambda seed, latent=latent: TorchReconstructor(
                lambda: MyMLPAutoencoder(140, [64, 32], latent), seed=seed),
        )

    exp = Experiment(make_splits(), seeds=(0, 1, 2))
    exp.run_validation([mlp_spec(z) for z in (4, 8, 16, 32)])
    print(exp.validation_summary())
    report = exp.evaluate_test()          # once, at the very end
    print(format_summary(report.summary))

Lambdas created in a loop should bind loop variables as default arguments
(``latent=latent`` above), or every spec ends up with the last value.

Run ``python pipeline.py`` for a PCA demo that writes tables and figures to
``results/``.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

DATA_DIR = Path(__file__).resolve().parent / "ECG5000"
NORMAL_CLASS = 1
CLASS_NAMES = {
    1: "Normal",
    2: "R-on-T PVC",
    3: "PVC",
    4: "SP or EB",
    5: "Unclassified",
}
DEFAULT_STRATEGIES = ("p95", "p99", "max_f1", "max_balanced_accuracy")
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Split:
    X: np.ndarray            # (n, 140) heartbeats; already z-normalised per beat in UCR
    y_class: np.ndarray      # original labels 1-5
    weights: np.ndarray | None = None  # prior-correcting sample weights (validation only)

    @property
    def y(self) -> np.ndarray:
        """Binary label: 1 = abnormal, 0 = normal."""
        return (self.y_class != NORMAL_CLASS).astype(int)

    def __len__(self) -> int:
        return len(self.y_class)


@dataclass(frozen=True)
class DataSplits:
    fit: Split               # normal heartbeats only
    val: Split               # held-out normals + all TRAIN abnormals
    abnormal_prior: float    # fraction abnormal in the full TRAIN file

    def describe(self) -> pd.DataFrame:
        rows = {}
        for name, s in (("fit", self.fit), ("val", self.val)):
            rows[name] = pd.Series(s.y_class).value_counts().reindex(CLASS_NAMES, fill_value=0)
        df = pd.DataFrame(rows).T
        df.columns = [f"{c} {CLASS_NAMES[c]}" for c in df.columns]
        return df


def load_ucr(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.loadtxt(path)
    return data[:, 1:], data[:, 0].astype(int)


def make_splits(
    val_normal_fraction: float = 0.3,
    seed: int = 0,
    data_dir: Path = DATA_DIR,
    reweight_to_prior: bool = True,
) -> DataSplits:
    """Split the TRAIN file into a normal-only fit set and a labelled validation set.

    Keep ``seed`` fixed across all models so they all see the same split.
    """
    X, y = load_ucr(Path(data_dir) / "ECG5000_TRAIN.txt")
    rng = np.random.default_rng(seed)

    normal_idx = rng.permutation(np.flatnonzero(y == NORMAL_CLASS))
    n_val_normal = int(round(val_normal_fraction * len(normal_idx)))
    val_normal_idx = np.sort(normal_idx[:n_val_normal])
    fit_idx = np.sort(normal_idx[n_val_normal:])
    abnormal_idx = np.flatnonzero(y != NORMAL_CLASS)
    val_idx = np.concatenate([val_normal_idx, abnormal_idx])

    prior = float(np.mean(y != NORMAL_CLASS))
    weights = None
    if reweight_to_prior:
        is_abn = y[val_idx] != NORMAL_CLASS
        weights = np.where(is_abn, prior / is_abn.sum(), (1 - prior) / (~is_abn).sum())
        weights *= len(val_idx) / weights.sum()

    return DataSplits(
        fit=Split(X[fit_idx], y[fit_idx]),
        val=Split(X[val_idx], y[val_idx], weights),
        abnormal_prior=prior,
    )


def load_test(data_dir: Path = DATA_DIR) -> Split:
    """Load the TEST file. Only ``Experiment.evaluate_test`` should call this."""
    X, y = load_ucr(Path(data_dir) / "ECG5000_TEST.txt")
    return Split(X, y)


# ---------------------------------------------------------------------------
# Model interface and reference adapters
# ---------------------------------------------------------------------------

class ReconstructionModel(Protocol):
    def fit(self, X: np.ndarray) -> object: ...
    def reconstruct(self, X: np.ndarray) -> np.ndarray: ...


@dataclass
class ModelSpec:
    """One model configuration.

    ``build(seed)`` must return a *fresh, unfitted* model. ``params`` holds the
    hyperparameters for tables and sweep plots. Set ``deterministic=True`` when
    the seed changes nothing (e.g. PCA), so the model is fitted only once.
    """
    name: str
    family: str
    build: Callable[[int], ReconstructionModel]
    params: dict = field(default_factory=dict)
    deterministic: bool = False


class PCAReconstructor:
    """Reference baseline: project onto the first k principal components and back."""

    def __init__(self, n_components: int):
        self.n_components = n_components

    def fit(self, X: np.ndarray) -> "PCAReconstructor":
        self.pca = PCA(n_components=self.n_components).fit(X)
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        return self.pca.inverse_transform(self.pca.transform(X))


class TorchReconstructor:
    """Shared training loop for any PyTorch autoencoder.

    ``build_module()`` returns an ``nn.Module`` that maps (batch, 140) to
    (batch, 140). A conv model reshapes to (batch, 1, 140) inside its own
    ``forward``. ``early_stop_fraction`` of the fit normals is held out for
    early stopping, so the validation split stays untouched for thresholds and
    model selection.
    """

    LOSSES = ("mse", "mae", "huber")

    def __init__(
        self,
        build_module: Callable[[], "object"],
        seed: int = 0,
        epochs: int = 300,
        batch_size: int = 32,
        lr: float = 1e-3,
        weight_decay: float = 0.0,
        patience: int = 20,
        early_stop_fraction: float = 0.15,
        loss: str = "mse",
        device: str = "cpu",
        verbose: bool = False,
    ):
        if loss not in self.LOSSES:
            raise ValueError(f"loss must be one of {self.LOSSES}")
        self.build_module = build_module
        self.seed = seed
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.early_stop_fraction = early_stop_fraction
        self.loss = loss
        self.device = device
        self.verbose = verbose

    def fit(self, X: np.ndarray) -> "TorchReconstructor":
        import torch
        import torch.nn as nn

        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        perm = rng.permutation(len(X))
        n_es = max(1, int(round(self.early_stop_fraction * len(X))))
        X_es = torch.tensor(X[perm[:n_es]], dtype=torch.float32, device=self.device)
        X_tr = torch.tensor(X[perm[n_es:]], dtype=torch.float32, device=self.device)

        self.module = self.build_module().to(self.device)
        criterion = {"mse": nn.MSELoss(), "mae": nn.L1Loss(), "huber": nn.SmoothL1Loss()}[self.loss]
        optimizer = torch.optim.Adam(self.module.parameters(), lr=self.lr, weight_decay=self.weight_decay)

        best_loss, best_state, best_epoch, wait = np.inf, None, 0, 0
        self.history = {"train": [], "early_stop": []}
        for epoch in range(self.epochs):
            self.module.train()
            order = torch.as_tensor(rng.permutation(len(X_tr)), device=self.device)
            running = 0.0
            for start in range(0, len(X_tr), self.batch_size):
                batch = X_tr[order[start:start + self.batch_size]]
                optimizer.zero_grad()
                loss = criterion(self.module(batch), batch)
                loss.backward()
                optimizer.step()
                running += loss.item() * len(batch)
            self.module.eval()
            with torch.no_grad():
                es_loss = criterion(self.module(X_es), X_es).item()
            self.history["train"].append(running / len(X_tr))
            self.history["early_stop"].append(es_loss)
            if self.verbose:
                print(f"epoch {epoch + 1:3d}  train {running / len(X_tr):.5f}  es {es_loss:.5f}")

            if es_loss < best_loss:
                best_loss, best_epoch, wait = es_loss, epoch, 0
                best_state = {k: v.detach().clone() for k, v in self.module.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:
                    break

        self.module.load_state_dict(best_state)
        self.best_epoch = best_epoch + 1
        self.n_parameters = sum(p.numel() for p in self.module.parameters())
        return self

    def reconstruct(self, X: np.ndarray) -> np.ndarray:
        import torch

        self.module.eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(X), 1024):
                batch = torch.tensor(X[start:start + 1024], dtype=torch.float32, device=self.device)
                out.append(self.module(batch).cpu().numpy())
        return np.concatenate(out).astype(np.float64)


# ---------------------------------------------------------------------------
# Scores, thresholds, metrics
# ---------------------------------------------------------------------------

SCORE_FUNCTIONS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "mse": lambda X, R: np.mean((X - R) ** 2, axis=1),
    "mae": lambda X, R: np.mean(np.abs(X - R), axis=1),
    "max_abs": lambda X, R: np.max(np.abs(X - R), axis=1),
}


def select_threshold(y: np.ndarray, scores: np.ndarray, strategy: str,
                     weights: np.ndarray | None = None) -> float:
    """Return threshold t; a heartbeat is flagged abnormal when score >= t."""
    if strategy.startswith("p") and strategy[1:].replace(".", "", 1).isdigit():
        return float(np.percentile(scores[y == 0], float(strategy[1:])))
    if strategy == "max_f1":
        precision, recall, thresholds = precision_recall_curve(y, scores, sample_weight=weights)
        precision, recall = precision[:-1], recall[:-1]
        f1 = np.divide(2 * precision * recall, precision + recall,
                       out=np.zeros_like(precision), where=(precision + recall) > 0)
        return float(thresholds[np.argmax(f1)])
    if strategy == "max_balanced_accuracy":
        fpr, tpr, thresholds = roc_curve(y, scores, sample_weight=weights)
        return float(thresholds[np.argmax(tpr - fpr)])
    raise ValueError(f"Unknown threshold strategy {strategy!r}")


def threshold_free_metrics(y, scores, weights=None) -> dict[str, float]:
    return {
        "pr_auc": float(average_precision_score(y, scores, sample_weight=weights)),
        "roc_auc": float(roc_auc_score(y, scores, sample_weight=weights)),
    }


def threshold_metrics(y, scores, threshold, weights=None) -> dict[str, float]:
    """Thresholded metrics. With weights, the precision-based ones reflect the target prior."""
    w = np.ones(len(y)) if weights is None else weights
    pred = scores >= threshold
    pos = y == 1
    tp, fp = w[pred & pos].sum(), w[pred & ~pos].sum()
    fn, tn = w[~pred & pos].sum(), w[~pred & ~pos].sum()
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    specificity = tn / (tn + fp) if tn + fp > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return {
        "f1": f1,
        "balanced_accuracy": (recall + specificity) / 2,
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "accuracy": (tp + tn) / w.sum(),
    }


def confusion_counts(y, scores, threshold) -> dict[str, int]:
    pred = scores >= threshold
    pos = y == 1
    return {"TP": int((pred & pos).sum()), "FP": int((pred & ~pos).sum()),
            "FN": int((~pred & pos).sum()), "TN": int((~pred & ~pos).sum())}


def _metric(name, y, scores, threshold, weights=None) -> float:
    if name in ("pr_auc", "roc_auc"):
        return threshold_free_metrics(y, scores, weights)[name]
    return threshold_metrics(y, scores, threshold, weights)[name]


def per_class_rates(y_class, scores, threshold) -> pd.DataFrame:
    """Fraction of each original class flagged abnormal.

    For class 1 this is the false-positive rate. For classes 2-5 it is the
    detection rate (recall).
    """
    df = pd.DataFrame({"cls": y_class, "score": scores, "flagged": scores >= threshold})
    out = df.groupby("cls").agg(n=("score", "size"), flagged_rate=("flagged", "mean"),
                                median_score=("score", "median"), mean_score=("score", "mean"))
    out.index = [f"{c} {CLASS_NAMES.get(c, '')}" for c in out.index]
    return out


# ---------------------------------------------------------------------------
# Bootstrap (resamples test heartbeats *and* picks a random seed-run each time,
# so the interval covers both sampling noise and initialisation noise)
# ---------------------------------------------------------------------------

def _stratified_index(rng, pos, neg):
    return np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(y, runs: Sequence[tuple[np.ndarray, float]], metric: str,
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    samples = np.empty(n_boot)
    for b in range(n_boot):
        scores, thr = runs[rng.integers(len(runs))]
        idx = _stratified_index(rng, pos, neg)
        samples[b] = _metric(metric, y[idx], scores[idx], thr)
    lo, hi = np.quantile(samples, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)


def paired_bootstrap_diff(y, runs_a, runs_b, metric: str, n_boot: int = 2000,
                          alpha: float = 0.05, seed: int = 0) -> dict[str, float]:
    """Bootstrap distribution of metric(A) - metric(B) on the same resampled heartbeats."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        idx = _stratified_index(rng, pos, neg)
        sa, ta = runs_a[rng.integers(len(runs_a))]
        sb, tb = runs_b[rng.integers(len(runs_b))]
        diffs[b] = _metric(metric, y[idx], sa[idx], ta) - _metric(metric, y[idx], sb[idx], tb)
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2])
    return {"diff": float(diffs.mean()), "ci_low": float(lo), "ci_high": float(hi),
            "p_a_not_better": float(np.mean(diffs <= 0))}


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

@dataclass
class Run:
    spec: ModelSpec
    seed: int
    model: ReconstructionModel
    fit_seconds: float
    val_scores: np.ndarray
    thresholds: dict[str, float]
    test_scores: np.ndarray | None = None


@dataclass
class TestReport:
    summary: pd.DataFrame        # one row per model, primary threshold, mean/std/CI
    by_strategy: pd.DataFrame    # every threshold strategy, mean over seeds
    per_class: pd.DataFrame      # flagged rate per original class
    per_seed: pd.DataFrame       # raw per-run rows


class Experiment:
    def __init__(
        self,
        splits: DataSplits | None = None,
        score: str | Callable = "mse",
        seeds: Sequence[int] = (0, 1, 2),
        threshold_strategies: Sequence[str] = DEFAULT_STRATEGIES,
        primary_threshold: str = "max_f1",
        selection_metric: str = "pr_auc",
    ):
        self.splits = splits or make_splits()
        self.score_fn = SCORE_FUNCTIONS[score] if isinstance(score, str) else score
        self.score_name = score if isinstance(score, str) else getattr(score, "__name__", "custom")
        self.seeds = tuple(seeds)
        self.strategies = tuple(threshold_strategies)
        if primary_threshold not in self.strategies:
            self.strategies += (primary_threshold,)
        self.primary = primary_threshold
        self.selection_metric = selection_metric
        self.specs: dict[str, ModelSpec] = {}
        self.runs: dict[str, list[Run]] = {}
        self._test: Split | None = None
        self.report: TestReport | None = None

    # -- validation ---------------------------------------------------------

    def run_validation(self, specs: Sequence[ModelSpec], verbose: bool = True) -> pd.DataFrame:
        val = self.splits.val
        for spec in specs:
            if spec.name in self.specs:
                raise ValueError(f"Duplicate model name {spec.name!r}")
            self.specs[spec.name] = spec
            self.runs[spec.name] = []
            for seed in (self.seeds[:1] if spec.deterministic else self.seeds):
                model = spec.build(seed)
                t0 = time.perf_counter()
                model.fit(self.splits.fit.X)
                fit_seconds = time.perf_counter() - t0
                scores = self.score_fn(val.X, model.reconstruct(val.X))
                thresholds = {s: select_threshold(val.y, scores, s, val.weights) for s in self.strategies}
                self.runs[spec.name].append(Run(spec, seed, model, fit_seconds, scores, thresholds))
            if verbose:
                pr = np.mean([threshold_free_metrics(val.y, r.val_scores, val.weights)["pr_auc"]
                              for r in self.runs[spec.name]])
                print(f"[val] {spec.name:<20} PR-AUC {pr:.4f}  ({len(self.runs[spec.name])} run(s))")
        return self.validation_runs()

    def validation_runs(self) -> pd.DataFrame:
        val = self.splits.val
        rows = []
        for name, runs in self.runs.items():
            for r in runs:
                row = {"model": name, "family": r.spec.family, **r.spec.params, "seed": r.seed,
                       "fit_seconds": r.fit_seconds,
                       **threshold_free_metrics(val.y, r.val_scores, val.weights)}
                for s in self.strategies:
                    m = threshold_metrics(val.y, r.val_scores, r.thresholds[s], val.weights)
                    row.update({f"{k}@{s}": v for k, v in m.items()})
                    row[f"threshold@{s}"] = r.thresholds[s]
                rows.append(row)
        return pd.DataFrame(rows)

    def validation_summary(self) -> pd.DataFrame:
        """Mean and std over seeds of the main validation metrics."""
        runs = self.validation_runs()
        p = self.primary
        cols = ["pr_auc", "roc_auc", f"f1@{p}", f"balanced_accuracy@{p}",
                f"precision@{p}", f"recall@{p}", "fit_seconds"]
        agg = runs.groupby("model", sort=False)[cols].agg(["mean", "std"])
        agg.columns = [c if s == "mean" else f"{c}_std" for c, s in agg.columns]
        agg.insert(0, "family", runs.groupby("model", sort=False)["family"].first())
        agg.insert(1, "n_runs", runs.groupby("model", sort=False).size())
        return agg

    def validation_per_class(self, name: str, strategy: str | None = None) -> pd.DataFrame:
        """Per-class flagged rate on validation. Classes 3 and 5 have very few beats here."""
        s = strategy or self.primary
        tables = [per_class_rates(self.splits.val.y_class, r.val_scores, r.thresholds[s])
                  for r in self.runs[name]]
        return pd.concat(tables).groupby(level=0, sort=False).mean()

    def select(self, per_family: bool = True) -> list[str]:
        """Best model by mean validation ``selection_metric`` (per family by default)."""
        summary = self.validation_summary()
        key = self.selection_metric
        if not per_family:
            return [summary[key].idxmax()]
        return [g[key].idxmax() for _, g in summary.groupby("family", sort=False)]

    # -- test ---------------------------------------------------------------

    def evaluate_test(self, names: Sequence[str] | None = None, n_boot: int = 1000,
                      ci_metrics: Sequence[str] = ("f1", "balanced_accuracy", "pr_auc")) -> TestReport:
        """Final evaluation. Thresholds come from validation and nothing is refitted.

        Run this once, after every choice has been made on validation. If you go
        back and tune after seeing these numbers, the test set stops being an
        unbiased estimate.
        """
        if self.report is not None:
            warnings.warn("evaluate_test() was already called on this Experiment. "
                          "Do not tune anything based on test results.", stacklevel=2)
        names = list(names) if names is not None else self.select()
        if self._test is None:
            self._test = load_test()
        test = self._test

        per_seed, by_strategy, per_class = [], [], []
        for name in names:
            for r in self.runs[name]:
                if r.test_scores is None:
                    r.test_scores = self.score_fn(test.X, r.model.reconstruct(test.X))
                base = {"model": name, "family": r.spec.family, "seed": r.seed,
                        **threshold_free_metrics(test.y, r.test_scores)}
                for s in self.strategies:
                    row = {**base, "strategy": s, "threshold": r.thresholds[s],
                           **threshold_metrics(test.y, r.test_scores, r.thresholds[s]),
                           **confusion_counts(test.y, r.test_scores, r.thresholds[s])}
                    by_strategy.append(row)
                pc = per_class_rates(test.y_class, r.test_scores, r.thresholds[self.primary])
                per_class.append(pc.assign(model=name, seed=r.seed))

        per_seed_df = pd.DataFrame(by_strategy)
        metric_cols = ["pr_auc", "roc_auc", "f1", "balanced_accuracy", "precision",
                       "recall", "specificity", "accuracy"]
        strat_df = (per_seed_df.groupby(["model", "strategy"], sort=False)[metric_cols]
                    .mean().reset_index())

        prim = per_seed_df[per_seed_df.strategy == self.primary]
        summary = prim.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
        summary.columns = [c if s == "mean" else f"{c}_std" for c, s in summary.columns]
        summary.insert(0, "family", prim.groupby("model", sort=False)["family"].first())
        summary.insert(1, "n_runs", prim.groupby("model", sort=False).size())
        for name in names:
            runs = self._test_runs(name)
            for m in ci_metrics:
                lo, hi = bootstrap_ci(test.y, runs, m, n_boot=n_boot)
                summary.loc[name, f"{m}_ci_low"] = lo
                summary.loc[name, f"{m}_ci_high"] = hi

        pc_df = pd.concat(per_class).rename_axis("class").reset_index()
        pc_df = (pc_df.groupby(["model", "class"], sort=False)
                 .agg(n=("n", "first"), flagged_rate=("flagged_rate", "mean"),
                      flagged_rate_std=("flagged_rate", "std"), median_score=("median_score", "mean"))
                 .reset_index())

        self.report = TestReport(summary, strat_df, pc_df, per_seed_df)
        return self.report

    def _test_runs(self, name: str) -> list[tuple[np.ndarray, float]]:
        runs = [(r.test_scores, r.thresholds[self.primary]) for r in self.runs[name]]
        if any(s is None for s, _ in runs):
            raise RuntimeError(f"{name} has not been evaluated on test")
        return runs

    def compare(self, a: str, b: str, metric: str = "pr_auc", n_boot: int = 2000) -> dict[str, float]:
        """Paired bootstrap of test metric(a) - metric(b). Positive diff means a is better."""
        return paired_bootstrap_diff(self._test.y, self._test_runs(a), self._test_runs(b),
                                     metric, n_boot=n_boot)

    def misclassified(self, name: str, seed_index: int = 0) -> pd.DataFrame:
        """Test heartbeats the model gets wrong at the primary threshold, worst first."""
        r = self.runs[name][seed_index]
        thr = r.thresholds[self.primary]
        y = self._test.y
        pred = (r.test_scores >= thr).astype(int)
        df = pd.DataFrame({"index": np.arange(len(y)), "class": self._test.y_class,
                           "score": r.test_scores, "pred": pred, "y": y})
        df = df[df.pred != df.y].assign(kind=lambda d: np.where(d.y == 1, "FN", "FP"),
                                        margin=lambda d: np.abs(np.log(d.score / thr)))
        return df.sort_values("margin", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def format_summary(summary: pd.DataFrame,
                   metrics: Sequence[str] = ("pr_auc", "roc_auc", "f1", "balanced_accuracy",
                                             "precision", "recall")) -> pd.DataFrame:
    """Readable table: 'mean ± std [ci_low, ci_high]'."""
    out = pd.DataFrame(index=summary.index)
    out["family"] = summary["family"]
    for m in metrics:
        if m not in summary:
            continue
        cell = summary[m].map("{:.3f}".format)
        if f"{m}_std" in summary:
            std = summary[f"{m}_std"]
            cell += np.where(std.notna(), " ± " + std.fillna(0).map("{:.3f}".format), "")
        if f"{m}_ci_low" in summary:
            cell += (" [" + summary[f"{m}_ci_low"].map("{:.3f}".format) + ", "
                     + summary[f"{m}_ci_high"].map("{:.3f}".format) + "]")
        out[m] = cell
    return out


def _style(ax):
    ax.grid(alpha=0.25, linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)


def plot_validation_sweep(exp: Experiment, param: str, metric: str = "pr_auc"):
    """Validation metric vs a hyperparameter, one line per family, error bars = std over seeds."""
    import matplotlib.pyplot as plt

    runs = exp.validation_runs().dropna(subset=[param])
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (family, g) in enumerate(runs.groupby("family", sort=False)):
        agg = g.groupby(param)[metric].agg(["mean", "std"]).fillna(0)
        ax.errorbar(agg.index, agg["mean"], yerr=agg["std"], marker="o", markersize=6,
                    linewidth=2, capsize=3, color=COLORS[i % len(COLORS)], label=family)
    ax.set_xlabel(param)
    ax.set_ylabel(f"validation {metric}")
    ax.set_title(f"Validation {metric} vs {param}")
    ax.legend(frameon=False)
    _style(ax)
    fig.tight_layout()
    return fig


def plot_test_pr_curves(exp: Experiment):
    import matplotlib.pyplot as plt

    y = exp._test.y
    fig, ax = plt.subplots(figsize=(6, 5))
    for i, name in enumerate(exp.report.summary.index):
        r = exp.runs[name][0]
        precision, recall, _ = precision_recall_curve(y, r.test_scores)
        ax.plot(recall, precision, linewidth=2, color=COLORS[i % len(COLORS)],
                label=f"{name} (AP {average_precision_score(y, r.test_scores):.3f})")
        op = threshold_metrics(y, r.test_scores, r.thresholds[exp.primary])
        ax.plot(op["recall"], op["precision"], "o", markersize=8, color=COLORS[i % len(COLORS)],
                markeredgecolor="white", markeredgewidth=2)
    ax.axhline(y.mean(), color="#9c9c9c", linewidth=1, linestyle="--", label="chance")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"Test precision-recall (dot = {exp.primary} threshold from validation)")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    _style(ax)
    fig.tight_layout()
    return fig


def plot_test_scores_by_class(exp: Experiment):
    """Anomaly-score distribution per original class, with the validation threshold."""
    import matplotlib.pyplot as plt

    names = list(exp.report.summary.index)
    fig, axes = plt.subplots(1, len(names), figsize=(4.5 * len(names), 4), squeeze=False, sharey=True)
    classes = sorted(CLASS_NAMES)
    for ax, name in zip(axes[0], names):
        r = exp.runs[name][0]
        data = [r.test_scores[exp._test.y_class == c] for c in classes]
        bp = ax.boxplot(data, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops={"markersize": 2, "alpha": 0.4})
        for patch, c in zip(bp["boxes"], classes):
            patch.set_facecolor("#cce3fd" if c == NORMAL_CLASS else "#fbd3bd")
            patch.set_edgecolor("#4a4a4a")
        ax.axhline(r.thresholds[exp.primary], color="#4a4a4a", linestyle="--", linewidth=1.5,
                   label=f"{exp.primary} threshold")
        ax.set_yscale("log")
        ax.set_xticks(range(1, len(classes) + 1), [f"{c}\n{CLASS_NAMES[c]}" for c in classes], fontsize=8)
        ax.set_title(name)
        _style(ax)
    axes[0, 0].set_ylabel(f"anomaly score ({exp.score_name}, log)")
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_misclassified_examples(exp: Experiment, name: str, n: int = 4):
    """Most confident false positives (top row) and false negatives (bottom row)."""
    import matplotlib.pyplot as plt

    r = exp.runs[name][0]
    wrong = exp.misclassified(name)
    fig, axes = plt.subplots(2, n, figsize=(3.2 * n, 5.5), sharex=True, sharey=True)
    for row, kind in enumerate(("FP", "FN")):
        subset = wrong[wrong.kind == kind].head(n)
        for col in range(n):
            ax = axes[row, col]
            _style(ax)
            if col >= len(subset):
                ax.axis("off")
                continue
            item = subset.iloc[col]
            x = exp._test.X[int(item["index"])]
            ax.plot(x, color=COLORS[0], linewidth=2, label="original")
            ax.plot(r.model.reconstruct(x[None])[0], color=COLORS[1], linewidth=2,
                    linestyle="--", label="reconstruction")
            ax.set_title(f"{kind} · class {int(item['class'])} · score {item['score']:.3f}", fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle(f"{name}: most confident errors (threshold {r.thresholds[exp.primary]:.3f})")
    fig.tight_layout()
    return fig


def save_report(exp: Experiment, out_dir: str | Path = "results", sweep_param: str | None = None):
    """Write validation and test tables (CSV) and figures (PNG) to ``out_dir``."""
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exp.validation_runs().to_csv(out / "validation_runs.csv", index=False)
    exp.validation_summary().to_csv(out / "validation_summary.csv")
    figures = {}
    if sweep_param:
        figures["validation_sweep.png"] = plot_validation_sweep(exp, sweep_param)
    if exp.report is not None:
        rep = exp.report
        rep.summary.to_csv(out / "test_summary.csv")
        rep.by_strategy.to_csv(out / "test_by_threshold_strategy.csv", index=False)
        rep.per_class.to_csv(out / "test_per_class.csv", index=False)
        rep.per_seed.to_csv(out / "test_per_run.csv", index=False)
        figures["test_pr_curves.png"] = plot_test_pr_curves(exp)
        figures["test_scores_by_class.png"] = plot_test_scores_by_class(exp)
        for name in rep.summary.index:
            figures[f"test_errors_{name}.png"] = plot_misclassified_examples(exp, name)
    for fname, fig in figures.items():
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
    print(f"Saved {len(figures)} figures and tables to {out.resolve()}")


# ---------------------------------------------------------------------------
# Demo: PCA baseline through the full pipeline
# ---------------------------------------------------------------------------

def pca_spec(k: int) -> ModelSpec:
    return ModelSpec(name=f"PCA-k{k}", family="PCA", params={"latent_dim": k},
                     build=lambda seed, k=k: PCAReconstructor(k), deterministic=True)


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    splits = make_splits()
    print("Split sizes by class:\n", splits.describe(), "\n")
    print(f"TRAIN abnormal prior used for validation weighting: {splits.abnormal_prior:.3f}\n")

    exp = Experiment(splits)
    exp.run_validation([pca_spec(k) for k in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)])
    print("\nValidation summary:\n", exp.validation_summary().round(4).iloc[:, :8])

    chosen = exp.select()
    print(f"\nSelected on validation: {chosen}")
    print("Per-class flagged rate on validation:\n", exp.validation_per_class(chosen[0]).round(3))

    # Final, one-off test evaluation: the validation pick plus k=4 (the earlier
    # trial's choice), decided before looking at test, for a paired comparison.
    report = exp.evaluate_test(list(dict.fromkeys(chosen + ["PCA-k4"])))
    print("\nTest summary (mean ± std over seeds [95% bootstrap CI]):\n", format_summary(report.summary))
    print("\nTest, every threshold strategy:\n", report.by_strategy.round(3))
    print("\nTest per-class flagged rate:\n", report.per_class.round(3))
    if len(report.summary) > 1:
        a, b = report.summary.index[:2]
        print(f"\nPaired bootstrap {a} vs {b} (PR-AUC):", exp.compare(a, b))
    save_report(exp, sweep_param="latent_dim")
