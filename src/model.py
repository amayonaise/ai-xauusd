"""Walk-forward LightGBM training (V1, Phase 2, Phase 3 Ensemble, Phase 3.5 Pure LGBM)."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline

try:
    from scipy.optimize import minimize_scalar
except ImportError:  # pragma: no cover - numpy grid fallback
    minimize_scalar = None
from sklearn.preprocessing import StandardScaler

import config
from src.backtester import build_rule_baseline_probs, run_backtest


class CalibratedBinaryMetaModel:
    """Pickle-safe wrapper combining a binary LightGBM classifier with 1D Platt calibration."""

    def __init__(
        self,
        clf: lgb.LGBMClassifier,
        calibrator: LogisticRegression | None = None,
    ) -> None:
        self.clf = clf
        self.calibrator = calibrator

    def predict_proba_win(self, X: pd.DataFrame) -> np.ndarray:
        raw_p = np.clip(self.clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        if self.calibrator is None:
            return raw_p
        logits = np.log(raw_p / (1.0 - raw_p)).reshape(-1, 1)
        return self.calibrator.predict_proba(logits)[:, 1]


class CalibratedEnsembleMetaModel:
    """Pickle-safe ensemble combining regularized LightGBM + L2 LogisticRegression + Platt calibration."""

    def __init__(
        self,
        clf: lgb.LGBMClassifier,
        linear_pipe: Pipeline,
        lgbm_weight: float = 0.5,
        calibrator: LogisticRegression | None = None,
    ) -> None:
        self.clf = clf
        self.linear_pipe = linear_pipe
        self.lgbm_weight = float(lgbm_weight)
        self.calibrator = calibrator

    def predict_components(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        p_lgbm = np.clip(self.clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        p_linear = np.clip(self.linear_pipe.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)
        p_blend = np.clip(
            self.lgbm_weight * p_lgbm + (1.0 - self.lgbm_weight) * p_linear,
            1e-6,
            1.0 - 1e-6,
        )
        if self.calibrator is None:
            return p_blend, p_lgbm, p_linear
        logits = np.log(p_blend / (1.0 - p_blend)).reshape(-1, 1)
        p_cal = self.calibrator.predict_proba(logits)[:, 1]
        return p_cal, p_lgbm, p_linear

    def predict_proba_win(self, X: pd.DataFrame) -> np.ndarray:
        p_cal, _, _ = self.predict_components(X)
        return p_cal


class PureLightGBMMetaModel:
    """Phase 3.5 pickle-safe Pure LightGBM meta-classifier without linear/Platt damping."""

    def __init__(self, clf: lgb.LGBMClassifier) -> None:
        self.clf = clf

    def predict_proba_win(self, X: pd.DataFrame) -> np.ndarray:
        return np.clip(self.clf.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6)


class BaggedTempLightGBMMetaModel:
    """Phase 4.2 pickle-safe 10-seed bagged LightGBM + causal temperature-scaled meta-model."""

    def __init__(
        self,
        models: list[lgb.LGBMClassifier],
        temperature: float,
        seeds: list[int],
    ) -> None:
        if not models:
            raise ValueError("BaggedTempLightGBMMetaModel requires at least one fitted model.")
        self.models = list(models)
        self.temperature = float(temperature)
        self.seeds = [int(s) for s in seeds]

    @property
    def clf(self) -> lgb.LGBMClassifier:
        """Primary estimator alias for backward compatibility."""
        return self.models[0]

    def predict_raw_proba_win(self, X: pd.DataFrame) -> np.ndarray:
        preds = [np.clip(m.predict_proba(X)[:, 1], 1e-6, 1.0 - 1e-6) for m in self.models]
        return np.clip(np.mean(preds, axis=0), 1e-6, 1.0 - 1e-6)

    def predict_proba_win(self, X: pd.DataFrame) -> np.ndarray:
        raw_p = self.predict_raw_proba_win(X)
        logits = np.log(raw_p / (1.0 - raw_p))
        scaled = np.clip(logits / max(self.temperature, 1e-6), -30.0, 30.0)
        return np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-6, 1.0 - 1e-6)

    def mean_shap_contrib(self, X: pd.DataFrame) -> np.ndarray:
        """Average TreeSHAP contributions across all bagged estimators."""
        contribs = [np.asarray(m.booster_.predict(X, pred_contrib=True), dtype=float) for m in self.models]
        return np.mean(contribs, axis=0)


def _make_lgbm_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="multiclass",
        num_class=3,
        n_estimators=1200,
        learning_rate=0.03,
        max_depth=5,
        num_leaves=23,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=1.0,
        reg_lambda=5.0,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _make_binary_meta_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=800,
        learning_rate=0.02,
        max_depth=4,
        num_leaves=15,
        min_child_samples=40,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=2.0,
        reg_lambda=10.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _make_phase3_lgbm_classifier() -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        objective="binary",
        n_estimators=800,
        learning_rate=0.02,
        max_depth=3,
        num_leaves=10,
        min_child_samples=50,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.7,
        reg_alpha=3.0,
        reg_lambda=15.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )


def _fit_with_purged_val(
    X: pd.DataFrame,
    y: np.ndarray,
    avail_end: int,
    embargo_bars: int,
    val_fraction: float,
) -> lgb.LGBMClassifier:
    """Fit multiclass LightGBM on [0:inner_train_end] with purged validation."""
    val_count = max(200, int(avail_end * val_fraction))
    inner_val_start = avail_end - val_count
    inner_train_end = inner_val_start - embargo_bars
    if inner_train_end <= 200:
        raise ValueError(f"Insufficient training bars ({avail_end}) for purged split.")

    X_tr = X.iloc[:inner_train_end]
    y_tr = y[:inner_train_end]
    X_va = X.iloc[inner_val_start:avail_end]
    y_va = y[inner_val_start:avail_end]

    clf = _make_lgbm_classifier()
    clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[lgb.early_stopping(stopping_rounds=60, verbose=False)],
    )
    return clf


def _fit_binary_meta_model(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    val_fraction: float,
) -> CalibratedBinaryMetaModel:
    """Fit binary Meta-LightGBM + Platt sigmoid calibrator with bar-index embargo purging."""
    eligible_mask = bar_indices < (test_first_bar_idx - embargo_bars)
    X_elig = X_cand.loc[eligible_mask]
    y_elig = y_cand[eligible_mask]
    idx_elig = bar_indices[eligible_mask]

    n_elig = len(X_elig)
    if n_elig < 200:
        raise ValueError(f"Insufficient eligible meta-candidates ({n_elig}) before bar {test_first_bar_idx}.")

    val_count = max(80, int(n_elig * val_fraction))
    if n_elig - val_count < 80:
        val_count = max(40, n_elig // 5)

    inner_val_first_bar = int(idx_elig[-val_count])
    tr_mask = idx_elig < (inner_val_first_bar - embargo_bars)

    X_tr = X_elig.loc[tr_mask]
    y_tr = y_elig[tr_mask]
    X_va = X_elig.iloc[-val_count:]
    y_va = y_elig[-val_count:]

    if len(X_tr) < 80:
        raise ValueError(f"Insufficient inner-train meta-candidates ({len(X_tr)}) after embargo.")

    clf = _make_binary_meta_classifier()
    clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    calibrator: LogisticRegression | None = None
    if len(np.unique(y_va)) == 2:
        raw_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        logits_va = np.log(raw_va / (1.0 - raw_va)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1.0)
        calibrator.fit(logits_va, y_va)

    return CalibratedBinaryMetaModel(clf=clf, calibrator=calibrator)


def _deduplicate_candidate_positions(bar_indices: np.ndarray, min_step: int) -> np.ndarray:
    """Greedily keep chronological candidate positions separated by at least min_step bars."""
    if min_step <= 1 or len(bar_indices) == 0:
        return np.arange(len(bar_indices), dtype=int)
    kept: list[int] = []
    last_bar = -min_step - 1
    for pos, bar_idx in enumerate(bar_indices):
        if int(bar_idx) >= last_bar + min_step:
            kept.append(pos)
            last_bar = int(bar_idx)
    return np.asarray(kept, dtype=int)


def _split_purged_spaced_train_val(
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    val_fraction: float,
    min_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select de-overlapped, embargo-purged chronological train/val candidate positions."""
    eligible_pos = np.flatnonzero(bar_indices < (test_first_bar_idx - embargo_bars))
    if len(eligible_pos) < 200:
        raise ValueError(
            f"Insufficient eligible meta-candidates ({len(eligible_pos)}) before bar {test_first_bar_idx}."
        )

    spaced_rel = _deduplicate_candidate_positions(bar_indices[eligible_pos], min_step=min_step)
    spaced_pos = eligible_pos[spaced_rel]
    n_spaced = len(spaced_pos)
    if n_spaced < 160:
        spaced_pos = eligible_pos
        n_spaced = len(spaced_pos)

    val_count = max(80, int(n_spaced * val_fraction))
    if n_spaced - val_count < 80:
        val_count = max(40, n_spaced // 5)

    val_pos = spaced_pos[-val_count:]
    inner_val_first_bar = int(bar_indices[val_pos[0]])
    tr_pos = spaced_pos[bar_indices[spaced_pos] < (inner_val_first_bar - embargo_bars)]
    if len(tr_pos) < 80:
        raise ValueError(f"Insufficient inner-train spaced candidates ({len(tr_pos)}) after embargo.")
    return tr_pos, val_pos


def _fit_ensemble_meta_model(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    val_fraction: float,
    min_step: int = config.PHASE3_TRAIN_CANDIDATE_STEP,
) -> CalibratedEnsembleMetaModel:
    """Fit de-overlapped LightGBM + L2 LogisticRegression ensemble with Platt calibration."""
    tr_pos, val_pos = _split_purged_spaced_train_val(
        bar_indices, test_first_bar_idx, embargo_bars, val_fraction, min_step
    )
    X_tr, y_tr = X_cand.iloc[tr_pos], y_cand[tr_pos]
    X_va, y_va = X_cand.iloc[val_pos], y_cand[val_pos]

    clf = _make_phase3_lgbm_classifier()
    clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
    )

    linear_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("logreg", LogisticRegression(C=0.2, max_iter=1000)),
        ]
    )
    linear_pipe.fit(X_tr, y_tr)

    lgbm_weight = 0.5
    calibrator: LogisticRegression | None = None
    if len(np.unique(y_va)) == 2:
        p_lgbm_va = np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        p_lin_va = np.clip(linear_pipe.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6)
        p_blend_va = np.clip(lgbm_weight * p_lgbm_va + (1.0 - lgbm_weight) * p_lin_va, 1e-6, 1.0 - 1e-6)
        logits_va = np.log(p_blend_va / (1.0 - p_blend_va)).reshape(-1, 1)
        calibrator = LogisticRegression(C=1.0)
        calibrator.fit(logits_va, y_va)

    return CalibratedEnsembleMetaModel(
        clf=clf,
        linear_pipe=linear_pipe,
        lgbm_weight=lgbm_weight,
        calibrator=calibrator,
    )


def _fit_pure_lgbm_meta_model(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    val_fraction: float,
    min_step: int = config.PHASE3_TRAIN_CANDIDATE_STEP,
    sample_weight: np.ndarray | None = None,
) -> PureLightGBMMetaModel:
    """Fit Phase 3.5 de-overlapped Pure LightGBM meta-classifier with purged validation."""
    tr_pos, val_pos = _split_purged_spaced_train_val(
        bar_indices, test_first_bar_idx, embargo_bars, val_fraction, min_step
    )
    X_tr, y_tr = X_cand.iloc[tr_pos], y_cand[tr_pos]
    X_va, y_va = X_cand.iloc[val_pos], y_cand[val_pos]

    clf = _make_phase3_lgbm_classifier()
    fit_kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight[tr_pos]
        fit_kwargs["eval_sample_weight"] = [sample_weight[val_pos]]
    clf.fit(
        X_tr,
        y_tr,
        eval_X=X_va,
        eval_y=y_va,
        callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
        **fit_kwargs,
    )
    return PureLightGBMMetaModel(clf=clf)


def run_walk_forward(
    df: pd.DataFrame,
    feature_cols: list[str],
    labels: pd.Series,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """V1 expanding-window walk-forward multiclass LightGBM training."""
    models_dir.mkdir(parents=True, exist_ok=True)

    valid_mask = labels.notna().to_numpy()
    labeled_df = df.loc[valid_mask].reset_index(drop=True)
    y_all = labels.loc[valid_mask].astype(int).to_numpy()
    X_all = labeled_df[feature_cols]

    times = labeled_df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[-1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_indices: list[np.ndarray] = []
    oos_probs_list: list[np.ndarray] = []
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start < end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        test_idx = np.flatnonzero(((times >= cur_start) & (times < cur_end)).to_numpy())
        if len(test_idx) == 0:
            cur_start = cur_end
            continue

        avail_end = int(test_idx[0]) - config.EMBARGO_BARS
        if avail_end < 500:
            cur_start = cur_end
            continue

        fold_id += 1
        clf = _fit_with_purged_val(X_all, y_all, avail_end, config.EMBARGO_BARS, config.VAL_FRACTION)
        probs = clf.predict_proba(X_all.iloc[test_idx])
        oos_indices.append(test_idx)
        oos_probs_list.append(probs)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_bars": int(avail_end),
                "test_bars": int(len(test_idx)),
                "test_start": times.iloc[test_idx[0]].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_idx[-1]].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(clf.best_iteration_ or clf.n_estimators),
                "raw_3class_acc": round(float((np.argmax(probs, axis=1) == y_all[test_idx]).mean()), 4),
            }
        )
        cur_start = cur_end

    cat_idx = np.concatenate(oos_indices)
    cat_probs = np.vstack(oos_probs_list)
    oos_df = labeled_df.iloc[cat_idx].reset_index(drop=True)

    sweep_results: list[dict[str, Any]] = []
    bt_by_thresh: dict[float, Any] = {}
    for thr in config.THRESHOLD_CANDIDATES:
        bt = run_backtest(oos_df, cat_probs, threshold=thr)
        sweep_results.append(bt.summary)
        bt_by_thresh[thr] = bt

    eligible = [s for s in sweep_results if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_summary = max(
        eligible if eligible else sweep_results,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_summary["threshold"])
    best_bt = bt_by_thresh[best_thr]
    baseline_bt = run_backtest(oos_df, build_rule_baseline_probs(oos_df), threshold=0.50)

    final_clf = _fit_with_purged_val(X_all, y_all, len(X_all), config.EMBARGO_BARS, config.VAL_FRACTION)
    importances = pd.Series(final_clf.feature_importances_, index=feature_cols).sort_values(ascending=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "folds": fold_reports,
        "threshold_sweep": sweep_results,
        "selected_ai": best_summary,
        "rule_baseline": baseline_bt.summary,
        "top_features": [{"feature": str(k), "importance": int(v)} for k, v in importances.head(15).items()],
    }
    bundle = {
        "model": final_clf,
        "feature_columns": feature_cols,
        "selected_threshold": best_thr,
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "class_names": config.CLASS_NAMES,
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary": best_summary,
    }

    model_path = models_dir / "lgbm_xauusd_h1.joblib"
    report_path = models_dir / "walkforward_report.json"
    trades_path = models_dir / "oos_trades.csv"
    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best_bt.trades_df.to_csv(trades_path, index=False)

    return {"report": report, "model_path": model_path, "report_path": report_path, "trades_path": trades_path}


def run_meta_walk_forward(
    df: pd.DataFrame,
    primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Phase 2 expanding-window walk-forward training & OOS evaluation for Binary Meta-Labeling."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero((cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx))

        fold_id += 1
        meta_model = _fit_binary_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
        )

        if len(cand_pos) > 0:
            p_win_fold = meta_model.predict_proba_win(X_cand.iloc[cand_pos])
            oos_p_win_full[cand_bar_indices[cand_pos]] = p_win_fold
            oos_cand_probs_list.append(p_win_fold)
            oos_cand_y_list.append(y_cand[cand_pos])
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win_fold)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_candidates": int(np.sum(cand_bar_indices < (test_first_bar_idx - config.EMBARGO_BARS))),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(meta_model.clf.best_iteration_ or meta_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_sides = primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    oos_roc_auc = float(roc_auc_score(cat_cand_y, cat_cand_probs)) if len(np.unique(cat_cand_y)) == 2 else 0.5
    oos_brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    n_oos = len(oos_df)
    unfiltered_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_probs[oos_sides == 1, 1] = 1.0
    unfiltered_probs[oos_sides == -1, 2] = 1.0
    unfiltered_probs[oos_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_sides == 1, 1] = oos_p_win[oos_sides == 1]
    meta_probs[oos_sides == -1, 2] = oos_p_win[oos_sides == -1]
    meta_probs[oos_sides == 0, 0] = 1.0

    unfiltered_bt = run_backtest(oos_df, unfiltered_probs, threshold=0.50)
    rule_bt = run_backtest(oos_df, build_rule_baseline_probs(oos_df), threshold=0.50)

    sweep_results: list[dict[str, Any]] = []
    bt_by_thresh: dict[float, Any] = {}
    for thr in config.META_THRESHOLD_CANDIDATES:
        bt = run_backtest(oos_df, meta_probs, threshold=thr)
        sweep_results.append(bt.summary)
        bt_by_thresh[thr] = bt

    eligible = [s for s in sweep_results if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_summary = max(
        eligible if eligible else sweep_results,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_summary["threshold"])
    best_bt = bt_by_thresh[best_thr]

    final_meta_model = _fit_binary_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
    )
    importances = pd.Series(final_meta_model.clf.feature_importances_, index=meta_feature_cols).sort_values(ascending=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Phase 2 - Meta-Labeling (Donchian24 London/NY Breakout)",
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc": round(oos_roc_auc, 4),
            "brier_score": round(oos_brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
        },
        "folds": fold_reports,
        "threshold_sweep": sweep_results,
        "selected_meta_ai": best_summary,
        "unfiltered_primary": unfiltered_bt.summary,
        "rule_baseline": rule_bt.summary,
        "top_features": [{"feature": str(k), "importance": int(v)} for k, v in importances.head(15).items()],
    }
    bundle = {
        "phase": 2,
        "model": final_meta_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary": best_summary,
    }
    model_path = models_dir / config.META_MODEL_PATH.name
    report_path = models_dir / config.META_REPORT_PATH.name
    trades_path = models_dir / config.META_TRADES_PATH.name
    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best_bt.trades_df.to_csv(trades_path, index=False)

    return {"report": report, "model_path": model_path, "report_path": report_path, "trades_path": trades_path}


def run_phase3_walk_forward(
    df: pd.DataFrame,
    ema_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    donchian_primary_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Phase 3 expanding-window walk-forward for EMA+ADX Primary + Ensemble Meta-Labeling."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (ema_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_cal_list: list[np.ndarray] = []
    oos_cand_lgbm_list: list[np.ndarray] = []
    oos_cand_lin_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero((cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx))

        fold_id += 1
        ensemble_model = _fit_ensemble_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_cal, p_lgbm, p_lin = ensemble_model.predict_components(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_cal
            oos_cand_cal_list.append(p_cal)
            oos_cand_lgbm_list.append(p_lgbm)
            oos_cand_lin_list.append(p_lin)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_cal)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(np.sum(cand_bar_indices < (test_first_bar_idx - config.EMBARGO_BARS))),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(ensemble_model.clf.best_iteration_ or ensemble_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_ema_sides = ema_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_don_sides = donchian_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_cal = np.concatenate(oos_cand_cal_list)
    cat_cand_lgbm = np.concatenate(oos_cand_lgbm_list)
    cat_cand_lin = np.concatenate(oos_cand_lin_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)
    spaced_auc = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_cal[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )

    n_oos = len(oos_df)
    unfiltered_ema_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_ema_probs[oos_ema_sides == 1, 1] = 1.0
    unfiltered_ema_probs[oos_ema_sides == -1, 2] = 1.0
    unfiltered_ema_probs[oos_ema_sides == 0, 0] = 1.0

    donchian_probs = np.zeros((n_oos, 3), dtype=float)
    donchian_probs[oos_don_sides == 1, 1] = 1.0
    donchian_probs[oos_don_sides == -1, 2] = 1.0
    donchian_probs[oos_don_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_ema_sides == 1, 1] = oos_p_win[oos_ema_sides == 1]
    meta_probs[oos_ema_sides == -1, 2] = oos_p_win[oos_ema_sides == -1]
    meta_probs[oos_ema_sides == 0, 0] = 1.0

    unfiltered_ema_bt = run_backtest(oos_df, unfiltered_ema_probs, threshold=0.50)
    donchian_bt = run_backtest(oos_df, donchian_probs, threshold=0.50)

    sweep_results: list[dict[str, Any]] = []
    bt_by_thresh: dict[float, Any] = {}
    for thr in config.PHASE3_THRESHOLD_CANDIDATES:
        bt = run_backtest(oos_df, meta_probs, threshold=thr)
        sweep_results.append(bt.summary)
        bt_by_thresh[thr] = bt

    eligible = [s for s in sweep_results if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_summary = max(
        eligible if eligible else sweep_results,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_summary["threshold"])
    best_bt = bt_by_thresh[best_thr]

    final_model = _fit_ensemble_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
    )
    importances = pd.Series(final_model.clf.feature_importances_, index=meta_feature_cols).sort_values(ascending=False)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Phase 3 - EMA+ADX Primary + De-Overlapped Ensemble Meta-Labeling",
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_ensemble": round(float(roc_auc_score(cat_cand_y, cat_cand_cal)), 4),
            "roc_auc_lgbm": round(float(roc_auc_score(cat_cand_y, cat_cand_lgbm)), 4),
            "roc_auc_linear": round(float(roc_auc_score(cat_cand_y, cat_cand_lin)), 4),
            "roc_auc_spaced": round(spaced_auc, 4),
            "brier_score": round(float(brier_score_loss(cat_cand_y, cat_cand_cal)), 4),
            "mean_pred_prob": round(float(cat_cand_cal.mean()), 4),
        },
        "folds": fold_reports,
        "threshold_sweep": sweep_results,
        "selected_phase3_ai": best_summary,
        "unfiltered_ema_adx": unfiltered_ema_bt.summary,
        "phase2_donchian24": donchian_bt.summary,
        "top_features": [{"feature": str(k), "importance": int(v)} for k, v in importances.head(15).items()],
    }
    bundle = {
        "phase": 3,
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary": best_summary,
    }
    model_path = models_dir / config.PHASE3_MODEL_PATH.name
    report_path = models_dir / config.PHASE3_REPORT_PATH.name
    trades_path = models_dir / config.PHASE3_TRADES_PATH.name
    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    best_bt.trades_df.to_csv(trades_path, index=False)

    return {"report": report, "model_path": model_path, "report_path": report_path, "trades_path": trades_path}


def run_phase35_walk_forward(
    df: pd.DataFrame,
    ema_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Phase 3.5 walk-forward: Pure LightGBM Meta-AI + Overnight Swap + Pre-Weekend Guard."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (ema_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]

    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy())
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero((cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx))

        fold_id += 1
        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(np.sum(cand_bar_indices < (test_first_bar_idx - config.EMBARGO_BARS))),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(pure_model.clf.best_iteration_ or pure_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_ema_sides = ema_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP)
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))
    prob_quantiles = {
        "min": round(float(np.min(cat_cand_probs)), 4),
        "p25": round(float(np.percentile(cat_cand_probs, 25)), 4),
        "p50": round(float(np.percentile(cat_cand_probs, 50)), 4),
        "p75": round(float(np.percentile(cat_cand_probs, 75)), 4),
        "max": round(float(np.max(cat_cand_probs)), 4),
    }

    n_oos = len(oos_df)
    unfiltered_ema_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_ema_probs[oos_ema_sides == 1, 1] = 1.0
    unfiltered_ema_probs[oos_ema_sides == -1, 2] = 1.0
    unfiltered_ema_probs[oos_ema_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_ema_sides == 1, 1] = oos_p_win[oos_ema_sides == 1]
    meta_probs[oos_ema_sides == -1, 2] = oos_p_win[oos_ema_sides == -1]
    meta_probs[oos_ema_sides == 0, 0] = 1.0

    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }

    unfiltered_ema_bt = run_backtest(oos_df, unfiltered_ema_probs, threshold=0.50, prob_sizing=False, **bt_kwargs)

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.PHASE35_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    eligible_fixed = [s for s in fixed_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_fixed_summary = max(
        eligible_fixed if eligible_fixed else fixed_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_fixed_summary["threshold"])
    best_fixed_bt = bt_fixed_by_thr[best_thr]
    scaled_at_best_thr_bt = bt_scaled_by_thr[best_thr]

    eligible_scaled = [s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
    )

    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=meta_feature_cols,
    ).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(val)}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Phase 3.5 - Pure LightGBM Meta-AI + Swap + Pre-Weekend Guard + Prob-Scaled Sizing",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "ema_adx_mtf",
            "adx_min": config.PHASE3_ADX_MIN,
            "train_candidate_step": config.PHASE3_TRAIN_CANDIDATE_STEP,
        },
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "candidate_win_rate_all": round(float(y_cand.mean()), 4),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
            "prob_quantiles": prob_quantiles,
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_pure_lgbm_fixed": best_fixed_summary,
        "selected_pure_lgbm_scaled_same_thr": scaled_at_best_thr_bt.summary,
        "best_pure_lgbm_scaled": best_scaled_summary,
        "unfiltered_ema_adx": unfiltered_ema_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": 3.5,
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": best_fixed_summary,
        "oos_summary_scaled": scaled_at_best_thr_bt.summary,
        "unfiltered_ema_oos_summary": unfiltered_ema_bt.summary,
    }

    model_path = models_dir / config.PHASE35_MODEL_PATH.name
    report_path = models_dir / config.PHASE35_REPORT_PATH.name
    trades_path = models_dir / config.PHASE35_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_at_best_thr_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }


def run_mean_reversion_walk_forward(
    df: pd.DataFrame,
    mr_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Mean-Reversion H1 walk-forward: Sideways (ADX <= 20) + Pure LightGBM Meta-AI."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (mr_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.MR_HORIZON_BARS - 1]

    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        fold_id += 1
        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.MR_EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.MR_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(
                    np.sum(cand_bar_indices < (test_first_bar_idx - config.MR_EMBARGO_BARS))
                ),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(pure_model.clf.best_iteration_ or pure_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_mr_sides = mr_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.MR_TRAIN_CANDIDATE_STEP
    )
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))
    prob_quantiles = {
        "min": round(float(np.min(cat_cand_probs)), 4),
        "p25": round(float(np.percentile(cat_cand_probs, 25)), 4),
        "p50": round(float(np.percentile(cat_cand_probs, 50)), 4),
        "p75": round(float(np.percentile(cat_cand_probs, 75)), 4),
        "max": round(float(np.max(cat_cand_probs)), 4),
    }

    n_oos = len(oos_df)
    unfiltered_mr_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_mr_probs[oos_mr_sides == 1, 1] = 1.0
    unfiltered_mr_probs[oos_mr_sides == -1, 2] = 1.0
    unfiltered_mr_probs[oos_mr_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_mr_sides == 1, 1] = oos_p_win[oos_mr_sides == 1]
    meta_probs[oos_mr_sides == -1, 2] = oos_p_win[oos_mr_sides == -1]
    meta_probs[oos_mr_sides == 0, 0] = 1.0

    bt_kwargs = {
        "horizon": config.MR_HORIZON_BARS,
        "tp_mult": config.MR_TP_ATR_MULT,
        "sl_mult": config.MR_SL_ATR_MULT,
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }

    unfiltered_mr_bt = run_backtest(
        oos_df, unfiltered_mr_probs, threshold=0.50, prob_sizing=False, **bt_kwargs
    )

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.MR_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    eligible_fixed = [
        s for s in fixed_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_fixed_summary = max(
        eligible_fixed if eligible_fixed else fixed_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_fixed_summary["threshold"])
    scaled_at_best_thr_bt = bt_scaled_by_thr[best_thr]

    eligible_scaled = [
        s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.MR_EMBARGO_BARS + 1,
        embargo_bars=config.MR_EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.MR_TRAIN_CANDIDATE_STEP,
    )

    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=meta_feature_cols,
    ).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(val)}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Mean-Reversion H1 (Sideways ADX <= 20) + Pure LightGBM Meta-AI",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "bb_rsi_low_adx_mr",
            "adx_max": config.MR_ADX_MAX,
            "bb_window": config.MR_BB_WINDOW,
            "zscore_min": config.MR_ZSCORE_MIN,
            "rsi_low": config.MR_RSI_LOW,
            "rsi_high": config.MR_RSI_HIGH,
            "train_candidate_step": config.MR_TRAIN_CANDIDATE_STEP,
        },
        "triple_barrier": {
            "horizon_bars": config.MR_HORIZON_BARS,
            "tp_atr_mult": config.MR_TP_ATR_MULT,
            "sl_atr_mult": config.MR_SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "candidate_win_rate_all": round(float(y_cand.mean()), 4),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
            "prob_quantiles": prob_quantiles,
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_mr_lgbm_fixed": best_fixed_summary,
        "selected_mr_lgbm_scaled_same_thr": scaled_at_best_thr_bt.summary,
        "best_mr_lgbm_scaled": best_scaled_summary,
        "unfiltered_mean_reversion": unfiltered_mr_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": "mr_h1",
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": best_fixed_summary,
        "oos_summary_scaled": scaled_at_best_thr_bt.summary,
        "unfiltered_mr_oos_summary": unfiltered_mr_bt.summary,
    }

    model_path = models_dir / config.MR_MODEL_PATH.name
    report_path = models_dir / config.MR_REPORT_PATH.name
    trades_path = models_dir / config.MR_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_at_best_thr_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }


def run_session_breakout_walk_forward(
    df: pd.DataFrame,
    sb_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """London/NY Session Breakout H1 walk-forward with Pure LightGBM Meta-AI."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (sb_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.SB_HORIZON_BARS - 1]

    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        fold_id += 1
        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.SB_EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.SB_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(
                    np.sum(cand_bar_indices < (test_first_bar_idx - config.SB_EMBARGO_BARS))
                ),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(pure_model.clf.best_iteration_ or pure_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_sb_sides = sb_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.SB_TRAIN_CANDIDATE_STEP
    )
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))
    prob_quantiles = {
        "min": round(float(np.min(cat_cand_probs)), 4),
        "p25": round(float(np.percentile(cat_cand_probs, 25)), 4),
        "p50": round(float(np.percentile(cat_cand_probs, 50)), 4),
        "p75": round(float(np.percentile(cat_cand_probs, 75)), 4),
        "max": round(float(np.max(cat_cand_probs)), 4),
    }

    n_oos = len(oos_df)
    unfiltered_sb_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_sb_probs[oos_sb_sides == 1, 1] = 1.0
    unfiltered_sb_probs[oos_sb_sides == -1, 2] = 1.0
    unfiltered_sb_probs[oos_sb_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_sb_sides == 1, 1] = oos_p_win[oos_sb_sides == 1]
    meta_probs[oos_sb_sides == -1, 2] = oos_p_win[oos_sb_sides == -1]
    meta_probs[oos_sb_sides == 0, 0] = 1.0

    bt_kwargs = {
        "horizon": config.SB_HORIZON_BARS,
        "tp_mult": config.SB_TP_ATR_MULT,
        "sl_mult": config.SB_SL_ATR_MULT,
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }

    unfiltered_sb_bt = run_backtest(
        oos_df, unfiltered_sb_probs, threshold=0.50, prob_sizing=False, **bt_kwargs
    )

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.SB_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    eligible_fixed = [
        s for s in fixed_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_fixed_summary = max(
        eligible_fixed if eligible_fixed else fixed_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_fixed_summary["threshold"])
    scaled_at_best_thr_bt = bt_scaled_by_thr[best_thr]

    eligible_scaled = [
        s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.SB_EMBARGO_BARS + 1,
        embargo_bars=config.SB_EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.SB_TRAIN_CANDIDATE_STEP,
    )

    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=meta_feature_cols,
    ).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(val)}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "London/NY Session Breakout H1 + Pure LightGBM Meta-AI",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "asia_range_london_ny_breakout",
            "asia_start_utc": config.SB_ASIA_START_UTC,
            "asia_end_utc": config.SB_ASIA_END_UTC,
            "breakout_start_utc": config.SB_BREAKOUT_START_UTC,
            "breakout_end_utc": config.SB_BREAKOUT_END_UTC,
            "min_asia_bars": config.SB_MIN_ASIA_BARS,
            "train_candidate_step": config.SB_TRAIN_CANDIDATE_STEP,
        },
        "triple_barrier": {
            "horizon_bars": config.SB_HORIZON_BARS,
            "tp_atr_mult": config.SB_TP_ATR_MULT,
            "sl_atr_mult": config.SB_SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "candidate_win_rate_all": round(float(y_cand.mean()), 4),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
            "prob_quantiles": prob_quantiles,
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_sb_lgbm_fixed": best_fixed_summary,
        "selected_sb_lgbm_scaled_same_thr": scaled_at_best_thr_bt.summary,
        "best_sb_lgbm_scaled": best_scaled_summary,
        "unfiltered_session_breakout": unfiltered_sb_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": "sb_h1",
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": best_fixed_summary,
        "oos_summary_scaled": scaled_at_best_thr_bt.summary,
        "unfiltered_sb_oos_summary": unfiltered_sb_bt.summary,
    }

    model_path = models_dir / config.SB_MODEL_PATH.name
    report_path = models_dir / config.SB_REPORT_PATH.name
    trades_path = models_dir / config.SB_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_at_best_thr_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }


def run_trend_pullback_walk_forward(
    df: pd.DataFrame,
    pb_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Trend-Pullback H1 walk-forward with Pure LightGBM Meta-AI."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (pb_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.PB_HORIZON_BARS - 1]

    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        fold_id += 1
        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.PB_EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PB_TRAIN_CANDIDATE_STEP,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(
                    np.sum(cand_bar_indices < (test_first_bar_idx - config.PB_EMBARGO_BARS))
                ),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(pure_model.clf.best_iteration_ or pure_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_pb_sides = pb_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PB_TRAIN_CANDIDATE_STEP
    )
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))
    prob_quantiles = {
        "min": round(float(np.min(cat_cand_probs)), 4),
        "p25": round(float(np.percentile(cat_cand_probs, 25)), 4),
        "p50": round(float(np.percentile(cat_cand_probs, 50)), 4),
        "p75": round(float(np.percentile(cat_cand_probs, 75)), 4),
        "max": round(float(np.max(cat_cand_probs)), 4),
    }

    n_oos = len(oos_df)
    unfiltered_pb_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_pb_probs[oos_pb_sides == 1, 1] = 1.0
    unfiltered_pb_probs[oos_pb_sides == -1, 2] = 1.0
    unfiltered_pb_probs[oos_pb_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_pb_sides == 1, 1] = oos_p_win[oos_pb_sides == 1]
    meta_probs[oos_pb_sides == -1, 2] = oos_p_win[oos_pb_sides == -1]
    meta_probs[oos_pb_sides == 0, 0] = 1.0

    bt_kwargs = {
        "horizon": config.PB_HORIZON_BARS,
        "tp_mult": config.PB_TP_ATR_MULT,
        "sl_mult": config.PB_SL_ATR_MULT,
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }

    unfiltered_pb_bt = run_backtest(
        oos_df, unfiltered_pb_probs, threshold=0.50, prob_sizing=False, **bt_kwargs
    )

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.PB_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    eligible_fixed = [
        s for s in fixed_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_fixed_summary = max(
        eligible_fixed if eligible_fixed else fixed_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )
    best_thr = float(best_fixed_summary["threshold"])
    scaled_at_best_thr_bt = bt_scaled_by_thr[best_thr]

    eligible_scaled = [
        s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.PB_EMBARGO_BARS + 1,
        embargo_bars=config.PB_EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PB_TRAIN_CANDIDATE_STEP,
    )

    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=meta_feature_cols,
    ).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(val)}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Trend-Pullback H1 (D1+H4 Aligned Pullback) + Pure LightGBM Meta-AI",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "d1_h4_ema20_pullback",
            "rsi_buy_max": config.PB_RSI_BUY_MAX,
            "rsi_sell_min": config.PB_RSI_SELL_MIN,
            "train_candidate_step": config.PB_TRAIN_CANDIDATE_STEP,
        },
        "triple_barrier": {
            "horizon_bars": config.PB_HORIZON_BARS,
            "tp_atr_mult": config.PB_TP_ATR_MULT,
            "sl_atr_mult": config.PB_SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "candidate_win_rate_all": round(float(y_cand.mean()), 4),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
            "prob_quantiles": prob_quantiles,
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_pb_lgbm_fixed": best_fixed_summary,
        "selected_pb_lgbm_scaled_same_thr": scaled_at_best_thr_bt.summary,
        "best_pb_lgbm_scaled": best_scaled_summary,
        "unfiltered_trend_pullback": unfiltered_pb_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": "pb_h1",
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": best_thr,
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": best_fixed_summary,
        "oos_summary_scaled": scaled_at_best_thr_bt.summary,
        "unfiltered_pb_oos_summary": unfiltered_pb_bt.summary,
    }

    model_path = models_dir / config.PB_MODEL_PATH.name
    report_path = models_dir / config.PB_REPORT_PATH.name
    trades_path = models_dir / config.PB_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_at_best_thr_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }


def run_phase4_walk_forward(
    df: pd.DataFrame,
    ema_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Phase 4 walk-forward: Pure LightGBM Meta-AI trained with |R-multiple| sample weights."""
    models_dir.mkdir(parents=True, exist_ok=True)

    cand_mask = (ema_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]

    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        fold_id += 1
        pure_model = _fit_pure_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
            sample_weight=weights,
        )

        if len(cand_pos) > 0:
            p_win = pure_model.predict_proba_win(X_cand.iloc[cand_pos])
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(
                    np.sum(cand_bar_indices < (test_first_bar_idx - config.EMBARGO_BARS))
                ),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "best_iteration": int(pure_model.clf.best_iteration_ or pure_model.clf.n_estimators),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_ema_sides = ema_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)

    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )
    roc_auc_all = (
        float(roc_auc_score(cat_cand_y, cat_cand_probs))
        if len(np.unique(cat_cand_y)) == 2
        else 0.5
    )
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))
    prob_quantiles = {
        "min": round(float(np.min(cat_cand_probs)), 4),
        "p25": round(float(np.percentile(cat_cand_probs, 25)), 4),
        "p50": round(float(np.percentile(cat_cand_probs, 50)), 4),
        "p75": round(float(np.percentile(cat_cand_probs, 75)), 4),
        "max": round(float(np.max(cat_cand_probs)), 4),
    }

    n_oos = len(oos_df)
    unfiltered_ema_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_ema_probs[oos_ema_sides == 1, 1] = 1.0
    unfiltered_ema_probs[oos_ema_sides == -1, 2] = 1.0
    unfiltered_ema_probs[oos_ema_sides == 0, 0] = 1.0

    meta_probs = np.zeros((n_oos, 3), dtype=float)
    meta_probs[oos_ema_sides == 1, 1] = oos_p_win[oos_ema_sides == 1]
    meta_probs[oos_ema_sides == -1, 2] = oos_p_win[oos_ema_sides == -1]
    meta_probs[oos_ema_sides == 0, 0] = 1.0

    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }

    unfiltered_ema_bt = run_backtest(
        oos_df, unfiltered_ema_probs, threshold=0.50, prob_sizing=False, **bt_kwargs
    )

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}

    for thr in config.PHASE4_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, meta_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    selected_thr = float(config.PHASE4_SELECTED_THRESHOLD)
    selected_fixed_bt = bt_fixed_by_thr[selected_thr]
    scaled_at_selected_thr_bt = bt_scaled_by_thr[selected_thr]

    eligible_scaled = [
        s for s in scaled_sweep if s["total_trades"] >= config.MIN_OOS_TRADES_FOR_SELECTION
    ]
    best_scaled_summary = max(
        eligible_scaled if eligible_scaled else scaled_sweep,
        key=lambda s: (s["sharpe_daily"], s["profit_factor"], s["expectancy_r"]),
    )

    final_model = _fit_pure_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        sample_weight=weights,
    )

    importances = pd.Series(
        final_model.clf.feature_importances_,
        index=meta_feature_cols,
    ).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(val)}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Phase 4 - R-Weighted Pure LightGBM Meta-AI (thr=0.50)",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "ema_adx_mtf",
            "adx_min": config.PHASE3_ADX_MIN,
            "train_candidate_step": config.PHASE3_TRAIN_CANDIDATE_STEP,
            "r_weight_clip": [config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX],
        },
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "candidate_win_rate_all": round(float(y_cand.mean()), 4),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
            "prob_quantiles": prob_quantiles,
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_pure_lgbm_fixed": selected_fixed_bt.summary,
        "selected_pure_lgbm_scaled_same_thr": scaled_at_selected_thr_bt.summary,
        "best_pure_lgbm_scaled": best_scaled_summary,
        "unfiltered_ema_adx": unfiltered_ema_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": 4.0,
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": selected_thr,
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": selected_fixed_bt.summary,
        "oos_summary_scaled": scaled_at_selected_thr_bt.summary,
        "unfiltered_ema_oos_summary": unfiltered_ema_bt.summary,
    }

    model_path = models_dir / config.PHASE4_MODEL_PATH.name
    report_path = models_dir / config.PHASE4_REPORT_PATH.name
    trades_path = models_dir / config.PHASE4_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    scaled_at_selected_thr_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }


def _fit_temperature_scalar(
    p_va: np.ndarray,
    y_va: np.ndarray,
    bounds: tuple[float, float] = config.PHASE42_TEMP_BOUNDS,
) -> float:
    """Fit 1D causal temperature T minimizing binary log-loss on inner validation predictions."""
    if len(p_va) == 0 or len(np.unique(y_va)) < 2:
        return 1.0
    p_clip = np.clip(np.asarray(p_va, dtype=float), 1e-6, 1.0 - 1e-6)
    z_va = np.log(p_clip / (1.0 - p_clip))

    def _loss(temp: float) -> float:
        scaled = np.clip(z_va / max(float(temp), 1e-6), -30.0, 30.0)
        probs = np.clip(1.0 / (1.0 + np.exp(-scaled)), 1e-6, 1.0 - 1e-6)
        return float(log_loss(y_va, probs, labels=[0, 1]))

    lo, hi = float(bounds[0]), float(bounds[1])
    if minimize_scalar is not None:
        res = minimize_scalar(_loss, bounds=(lo, hi), method="bounded")
        return float(res.x)
    grid = np.linspace(lo, hi, 151)
    return float(min(grid, key=_loss))


def _fit_bagged_temp_lgbm_meta_model(
    X_cand: pd.DataFrame,
    y_cand: np.ndarray,
    bar_indices: np.ndarray,
    test_first_bar_idx: int,
    embargo_bars: int,
    val_fraction: float,
    min_step: int = config.PHASE3_TRAIN_CANDIDATE_STEP,
    sample_weight: np.ndarray | None = None,
    seeds: list[int] | None = None,
    temp_bounds: tuple[float, float] = config.PHASE42_TEMP_BOUNDS,
) -> BaggedTempLightGBMMetaModel:
    """Fit N-seed bagged LightGBM meta-classifiers + inner-val Temperature Scaling."""
    seed_list = [int(s) for s in (seeds if seeds is not None else config.PHASE42_SEEDS)]
    tr_pos, val_pos = _split_purged_spaced_train_val(
        bar_indices, test_first_bar_idx, embargo_bars, val_fraction, min_step
    )
    X_tr, y_tr = X_cand.iloc[tr_pos], y_cand[tr_pos]
    X_va, y_va = X_cand.iloc[val_pos], y_cand[val_pos]

    fit_kwargs: dict[str, Any] = {}
    if sample_weight is not None:
        fit_kwargs["sample_weight"] = sample_weight[tr_pos]
        fit_kwargs["eval_sample_weight"] = [sample_weight[val_pos]]

    fitted_models: list[lgb.LGBMClassifier] = []
    va_preds: list[np.ndarray] = []
    for sd in seed_list:
        clf = _make_phase3_lgbm_classifier()
        clf.set_params(random_state=sd)
        clf.fit(
            X_tr,
            y_tr,
            eval_X=X_va,
            eval_y=y_va,
            callbacks=[lgb.early_stopping(stopping_rounds=50, verbose=False)],
            **fit_kwargs,
        )
        fitted_models.append(clf)
        va_preds.append(np.clip(clf.predict_proba(X_va)[:, 1], 1e-6, 1.0 - 1e-6))

    mean_va = np.clip(np.mean(va_preds, axis=0), 1e-6, 1.0 - 1e-6)
    temp = _fit_temperature_scalar(mean_va, y_va, bounds=temp_bounds)
    return BaggedTempLightGBMMetaModel(models=fitted_models, temperature=temp, seeds=seed_list)


def run_phase42_walk_forward(
    df: pd.DataFrame,
    ema_primary_df: pd.DataFrame,
    meta_X: pd.DataFrame,
    meta_feature_cols: list[str],
    meta_labels_df: pd.DataFrame,
    models_dir: Path = config.MODELS_DIR,
) -> dict[str, Any]:
    """Phase 4.2 walk-forward: 10-seed Bagged LightGBM + Causal Temp Scaling + Sniper Guard."""
    models_dir.mkdir(parents=True, exist_ok=True)
    seeds = list(config.PHASE42_SEEDS)

    cand_mask = (ema_primary_df["primary_side"] != 0) & meta_labels_df["meta_label"].notna()
    cand_bar_indices = np.flatnonzero(cand_mask.to_numpy())
    X_cand = meta_X.iloc[cand_bar_indices][meta_feature_cols].reset_index(drop=True)
    y_cand = meta_labels_df["meta_label"].iloc[cand_bar_indices].astype(int).to_numpy()
    r_cand = meta_labels_df["meta_r_mult"].iloc[cand_bar_indices].astype(float).to_numpy()
    weights = np.clip(np.abs(r_cand), config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX)

    n_total = len(df)
    times = df["time"]
    start_time = times.iloc[0]
    end_time = times.iloc[n_total - config.HORIZON_BARS - 1]
    fold_start_time = start_time + pd.Timedelta(days=config.INITIAL_TRAIN_DAYS)
    if fold_start_time >= end_time:
        raise RuntimeError("Dataset span is shorter than INITIAL_TRAIN_DAYS.")

    oos_bar_indices: list[np.ndarray] = []
    oos_cand_probs_list: list[np.ndarray] = []
    oos_cand_raw_list: list[np.ndarray] = []
    oos_cand_y_list: list[np.ndarray] = []
    oos_cand_bars_list: list[np.ndarray] = []
    oos_p_win_full = np.zeros(n_total, dtype=float)
    fold_reports: list[dict[str, Any]] = []

    fold_id = 0
    cur_start = fold_start_time
    while cur_start <= end_time:
        cur_end = cur_start + pd.Timedelta(days=config.TEST_FOLD_DAYS)
        fold_bars = np.flatnonzero(
            ((times >= cur_start) & (times < cur_end) & (times <= end_time)).to_numpy()
        )
        if len(fold_bars) == 0:
            cur_start = cur_end
            continue

        test_first_bar_idx = int(fold_bars[0])
        test_last_bar_idx = int(fold_bars[-1])
        cand_pos = np.flatnonzero(
            (cand_bar_indices >= test_first_bar_idx) & (cand_bar_indices <= test_last_bar_idx)
        )

        fold_id += 1
        bag_model = _fit_bagged_temp_lgbm_meta_model(
            X_cand=X_cand,
            y_cand=y_cand,
            bar_indices=cand_bar_indices,
            test_first_bar_idx=test_first_bar_idx,
            embargo_bars=config.EMBARGO_BARS,
            val_fraction=config.VAL_FRACTION,
            min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
            sample_weight=weights,
            seeds=seeds,
            temp_bounds=config.PHASE42_TEMP_BOUNDS,
        )

        if len(cand_pos) > 0:
            X_te = X_cand.iloc[cand_pos]
            p_raw = bag_model.predict_raw_proba_win(X_te)
            p_win = bag_model.predict_proba_win(X_te)
            fold_cand_bars = cand_bar_indices[cand_pos]
            oos_p_win_full[fold_cand_bars] = p_win
            oos_cand_raw_list.append(p_raw)
            oos_cand_probs_list.append(p_win)
            oos_cand_y_list.append(y_cand[cand_pos])
            oos_cand_bars_list.append(fold_cand_bars)
            fold_auc = (
                round(float(roc_auc_score(y_cand[cand_pos], p_win)), 4)
                if len(np.unique(y_cand[cand_pos])) == 2
                else None
            )
        else:
            fold_auc = None

        oos_bar_indices.append(fold_bars)
        fold_reports.append(
            {
                "fold": fold_id,
                "train_raw_candidates": int(
                    np.sum(cand_bar_indices < (test_first_bar_idx - config.EMBARGO_BARS))
                ),
                "test_bars": int(len(fold_bars)),
                "test_candidates": int(len(cand_pos)),
                "test_start": times.iloc[test_first_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "test_end": times.iloc[test_last_bar_idx].strftime("%Y-%m-%d %H:%M UTC"),
                "temperature": round(float(bag_model.temperature), 4),
                "fold_roc_auc": fold_auc,
            }
        )
        cur_start = cur_end

    if not oos_bar_indices:
        raise RuntimeError("No walk-forward test folds were produced.")

    cat_bars = np.concatenate(oos_bar_indices)
    oos_df = df.iloc[cat_bars].reset_index(drop=True)
    oos_ema_sides = ema_primary_df["primary_side"].iloc[cat_bars].to_numpy(dtype=int)
    oos_p_win = oos_p_win_full[cat_bars]

    # Sniper guards: Non-Asia actual entry (07-23 UTC, avoiding rollover gaps) + SELL only when D1 aligns down
    next_hr = (oos_df["time"] + pd.Timedelta(hours=1)).dt.hour.to_numpy()
    actual_entry_hr = (
        oos_df["time"].shift(-1).dt.hour.fillna(pd.Series(next_hr, index=oos_df.index)).to_numpy(dtype=int)
    )
    non_asia_start = int(config.PHASE4_SNIPER_NON_ASIA_START_UTC)
    non_asia_mask = (next_hr >= non_asia_start) & (actual_entry_hr >= non_asia_start)
    sell_d1_down_mask = meta_X["aligned_d1_trend"].iloc[cat_bars].to_numpy(dtype=float) > 0.0

    sniper_sides = oos_ema_sides.copy()
    sniper_sides[~non_asia_mask] = 0
    if config.PHASE4_SNIPER_SELL_D1_DOWN_ONLY:
        sniper_sides[(sniper_sides == -1) & (~sell_d1_down_mask)] = 0

    cat_cand_probs = np.concatenate(oos_cand_probs_list)
    cat_cand_raw = np.concatenate(oos_cand_raw_list)
    cat_cand_y = np.concatenate(oos_cand_y_list)
    cat_cand_bars = np.concatenate(oos_cand_bars_list)
    spaced_oos_rel = _deduplicate_candidate_positions(
        cat_cand_bars, min_step=config.PHASE3_TRAIN_CANDIDATE_STEP
    )

    roc_auc_all = float(roc_auc_score(cat_cand_y, cat_cand_probs)) if len(np.unique(cat_cand_y)) == 2 else 0.5
    roc_auc_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_probs[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    roc_auc_raw_spaced = (
        float(roc_auc_score(cat_cand_y[spaced_oos_rel], cat_cand_raw[spaced_oos_rel]))
        if len(np.unique(cat_cand_y[spaced_oos_rel])) == 2
        else 0.5
    )
    brier = float(brier_score_loss(cat_cand_y, cat_cand_probs))

    n_oos = len(oos_df)
    unfiltered_ema_probs = np.zeros((n_oos, 3), dtype=float)
    unfiltered_ema_probs[oos_ema_sides == 1, 1] = 1.0
    unfiltered_ema_probs[oos_ema_sides == -1, 2] = 1.0
    unfiltered_ema_probs[oos_ema_sides == 0, 0] = 1.0

    sniper_probs = np.zeros((n_oos, 3), dtype=float)
    sniper_probs[sniper_sides == 1, 1] = oos_p_win[sniper_sides == 1]
    sniper_probs[sniper_sides == -1, 2] = oos_p_win[sniper_sides == -1]
    sniper_probs[sniper_sides == 0, 0] = 1.0

    bt_kwargs = {
        "swap_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
        "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
        "friday_cutoff_utc": config.FRIDAY_CUTOFF_UTC_HOUR,
    }
    unfiltered_ema_bt = run_backtest(oos_df, unfiltered_ema_probs, threshold=0.50, prob_sizing=False, **bt_kwargs)

    fixed_sweep: list[dict[str, Any]] = []
    scaled_sweep: list[dict[str, Any]] = []
    bt_fixed_by_thr: dict[float, Any] = {}
    bt_scaled_by_thr: dict[float, Any] = {}
    for thr in config.PHASE4_THRESHOLD_CANDIDATES:
        bt_fix = run_backtest(oos_df, sniper_probs, threshold=thr, prob_sizing=False, **bt_kwargs)
        bt_scl = run_backtest(oos_df, sniper_probs, threshold=thr, prob_sizing=True, **bt_kwargs)
        fixed_sweep.append(bt_fix.summary)
        scaled_sweep.append(bt_scl.summary)
        bt_fixed_by_thr[thr] = bt_fix
        bt_scaled_by_thr[thr] = bt_scl

    selected_thr = float(config.PHASE4_SNIPER_THRESHOLD)
    selected_sniper_fixed_bt = bt_fixed_by_thr[selected_thr]
    selected_sniper_scaled_bt = bt_scaled_by_thr[selected_thr]

    final_model = _fit_bagged_temp_lgbm_meta_model(
        X_cand=X_cand,
        y_cand=y_cand,
        bar_indices=cand_bar_indices,
        test_first_bar_idx=n_total + config.EMBARGO_BARS + 1,
        embargo_bars=config.EMBARGO_BARS,
        val_fraction=config.VAL_FRACTION,
        min_step=config.PHASE3_TRAIN_CANDIDATE_STEP,
        sample_weight=weights,
        seeds=seeds,
        temp_bounds=config.PHASE42_TEMP_BOUNDS,
    )

    mean_imps = np.mean([m.feature_importances_ for m in final_model.models], axis=0)
    importances = pd.Series(mean_imps, index=meta_feature_cols).sort_values(ascending=False)
    top_features = [
        {"feature": str(name), "importance": int(round(val))}
        for name, val in importances.head(15).items()
    ]

    report: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "phase": "Phase 4.2 - Bag10 + Causal Temperature Scaling + Sniper (Non-Asia + SELL D1-Down)",
        "symbol": config.PRIMARY_SYMBOL,
        "timeframe": "H1",
        "seeds": seeds,
        "final_temperature": round(float(final_model.temperature), 4),
        "intermarket_symbols": list(config.INTERMARKET_SYMBOLS),
        "primary_strategy": {
            "name": "ema_adx_mtf",
            "adx_min": config.PHASE3_ADX_MIN,
            "train_candidate_step": config.PHASE3_TRAIN_CANDIDATE_STEP,
            "r_weight_clip": [config.PHASE4_R_WEIGHT_MIN, config.PHASE4_R_WEIGHT_MAX],
            "non_asia_start_utc": config.PHASE4_SNIPER_NON_ASIA_START_UTC,
            "sell_d1_down_only": config.PHASE4_SNIPER_SELL_D1_DOWN_ONLY,
        },
        "triple_barrier": {
            "horizon_bars": config.HORIZON_BARS,
            "tp_atr_mult": config.TP_ATR_MULT,
            "sl_atr_mult": config.SL_ATR_MULT,
        },
        "friction_and_protection": {
            "min_spread_usd": config.MIN_SPREAD_USD,
            "slippage_usd_per_side": config.SLIPPAGE_USD_PER_SIDE,
            "swap_usd_per_oz_per_night": config.SWAP_USD_PER_OZ_PER_NIGHT,
            "close_before_weekend": config.CLOSE_BEFORE_WEEKEND,
            "friday_cutoff_utc_hour": config.FRIDAY_CUTOFF_UTC_HOUR,
            "base_risk_per_trade": config.RISK_PER_TRADE,
            "prob_sizing_range": f"{config.PROB_SIZING_MIN_MULT:.1f}x - {config.PROB_SIZING_MAX_MULT:.1f}x over +{config.PROB_SIZING_SPAN:.2f}",
        },
        "total_bars": int(n_total),
        "total_candidate_bars": int(len(cand_bar_indices)),
        "oos_bars": int(n_oos),
        "oos_span": {
            "start": oos_df["time"].iloc[0].strftime("%Y-%m-%d %H:%M UTC"),
            "end": oos_df["time"].iloc[-1].strftime("%Y-%m-%d %H:%M UTC"),
        },
        "oos_classification": {
            "candidate_count": int(len(cat_cand_y)),
            "spaced_candidate_count": int(len(spaced_oos_rel)),
            "base_win_rate": round(float(cat_cand_y.mean()), 4),
            "roc_auc_all": round(roc_auc_all, 4),
            "roc_auc_spaced": round(roc_auc_spaced, 4),
            "roc_auc_raw_bag10_spaced": round(roc_auc_raw_spaced, 4),
            "brier_score": round(brier, 4),
            "mean_pred_prob": round(float(cat_cand_probs.mean()), 4),
        },
        "folds": fold_reports,
        "fixed_threshold_sweep": fixed_sweep,
        "scaled_threshold_sweep": scaled_sweep,
        "selected_sniper_fixed": selected_sniper_fixed_bt.summary,
        "selected_sniper_scaled": selected_sniper_scaled_bt.summary,
        "selected_pure_lgbm_fixed": selected_sniper_fixed_bt.summary,
        "selected_pure_lgbm_scaled_same_thr": selected_sniper_scaled_bt.summary,
        "unfiltered_ema_adx": unfiltered_ema_bt.summary,
        "top_features": top_features,
    }

    bundle = {
        "phase": 4.2,
        "model": final_model,
        "meta_feature_columns": meta_feature_cols,
        "selected_threshold": selected_thr,
        "seeds": seeds,
        "temperature": round(float(final_model.temperature), 4),
        "primary_strategy": report["primary_strategy"],
        "triple_barrier": report["triple_barrier"],
        "prob_sizing": {
            "min_mult": config.PROB_SIZING_MIN_MULT,
            "max_mult": config.PROB_SIZING_MAX_MULT,
            "span": config.PROB_SIZING_SPAN,
        },
        "trained_at_utc": report["generated_at_utc"],
        "oos_summary_fixed": selected_sniper_fixed_bt.summary,
        "oos_summary_scaled": selected_sniper_scaled_bt.summary,
        "unfiltered_ema_oos_summary": unfiltered_ema_bt.summary,
    }

    model_path = models_dir / config.PHASE42_MODEL_PATH.name
    report_path = models_dir / config.PHASE42_REPORT_PATH.name
    trades_path = models_dir / config.PHASE42_TRADES_PATH.name

    joblib.dump(bundle, model_path)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    selected_sniper_scaled_bt.trades_df.to_csv(trades_path, index=False)

    return {
        "report": report,
        "model_path": model_path,
        "report_path": report_path,
        "trades_path": trades_path,
    }
