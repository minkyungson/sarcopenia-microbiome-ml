"""ROC/AUROC 및 5-fold OOF 평가 — Table2·ROC Figure 단일 파이프라인."""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.base import clone

# 논문·CM·ROC 공통
DEFAULT_THRESHOLD = 0.5
DEFAULT_POS_LABEL = 0


def _slice_X(X, idx):
    if hasattr(X, "iloc"):
        return X.iloc[idx]
    return np.asarray(X)[idx]


def metrics_from_proba(y_true, y_proba, threshold=DEFAULT_THRESHOLD, pos_label=DEFAULT_POS_LABEL):
    """단일 fold 또는 전체: P(class 0) + pos_label=0 기준 지표."""
    y_true = np.asarray(y_true).ravel()
    p = np.asarray(y_proba).ravel()
    if y_true.size == 0 or len(np.unique(y_true)) < 2:
        return {
            "auc": float("nan"),
            "recall": float("nan"),
            "precision": float("nan"),
            "f1": float("nan"),
            "accuracy": float("nan"),
            "brier": float("nan"),
        }
    y_pred = (p >= threshold).astype(int)
    fpr, tpr, _ = roc_curve(y_true, p, pos_label=pos_label)
    return {
        "auc": float(auc(fpr, tpr)),
        "recall": float(recall_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=pos_label, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "brier": float(brier_score_loss(y_true, p, pos_label=pos_label)),
    }


def mean_fold_auroc(y_true, y_proba, fold_ids=None, pos_label=DEFAULT_POS_LABEL):
    """fold별 test AUC 산술평균 (= Table2 AUROC Mean, ROC 범례)."""
    y_all = np.asarray(y_true).ravel()
    p_all = np.asarray(y_proba).ravel()
    if y_all.size != p_all.size or y_all.size == 0:
        return float("nan")

    fold_aucs = []
    if fold_ids is None:
        m = metrics_from_proba(y_all, p_all, pos_label=pos_label)
        if not np.isnan(m["auc"]):
            fold_aucs.append(m["auc"])
    else:
        f_arr = np.asarray(fold_ids).ravel()
        if f_arr.size != p_all.size:
            m = metrics_from_proba(y_all, p_all, pos_label=pos_label)
            if not np.isnan(m["auc"]):
                fold_aucs.append(m["auc"])
        else:
            for fid in np.unique(f_arr):
                mask = f_arr == fid
                m = metrics_from_proba(y_all[mask], p_all[mask], pos_label=pos_label)
                if not np.isnan(m["auc"]):
                    fold_aucs.append(m["auc"])

    return float(np.mean(fold_aucs)) if fold_aucs else float("nan")


def resolve_legend_auroc_mean(items, y_true, pos_label=DEFAULT_POS_LABEL):
    """ByModel ROC 범례: AUROC_Mean 우선, 없으면 OOF+fold로 계산."""
    for it in items:
        v = it.get("AUROC_Mean")
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    if not items:
        return float("nan")
    it0 = items[0]
    y_use = it0.get("y_true")
    if y_use is None:
        y_use = y_true
    return mean_fold_auroc(y_use, it0.get("y_proba"), it0.get("fold"), pos_label=pos_label)


def _mean_std(values):
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return float("nan"), float("nan")
    return float(arr.mean()), float(arr.std(ddof=0))


def evaluate_pipeline_5fold(
    pipeline,
    X,
    y,
    cv,
    threshold=DEFAULT_THRESHOLD,
    pos_label=DEFAULT_POS_LABEL,
):
    """
    5-fold: fold마다 fit → train/test 예측 → OOF test 확률 + fold별 train/test 지표.
    Table2·ROC·재현용 pkl의 단일 원본.
    """
    y = np.asarray(y).ravel()
    n = len(y)
    oof_proba = np.full(n, np.nan, dtype=float)
    fold_labels = np.zeros(n, dtype=int)

    fold_records = []
    test_aucs, train_aucs = [], []
    test_recalls, train_recalls = [], []
    test_precisions, train_precisions = [], []
    test_f1s, train_f1s = [], []
    test_accs, train_accs = [], []
    test_briers, train_briers = [], []

    for fold_no, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):
        X_tr = _slice_X(X, train_idx)
        X_te = _slice_X(X, test_idx)
        y_tr, y_te = y[train_idx], y[test_idx]

        est = clone(pipeline)
        est.fit(X_tr, y_tr)

        p_te = est.predict_proba(X_te)[:, 0]
        p_tr = est.predict_proba(X_tr)[:, 0]

        oof_proba[test_idx] = p_te
        fold_labels[test_idx] = fold_no

        m_te = metrics_from_proba(y_te, p_te, threshold=threshold, pos_label=pos_label)
        m_tr = metrics_from_proba(y_tr, p_tr, threshold=threshold, pos_label=pos_label)

        fold_records.append({
            "fold": int(fold_no),
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "test": m_te,
            "train": m_tr,
        })

        test_aucs.append(m_te["auc"])
        train_aucs.append(m_tr["auc"])
        test_recalls.append(m_te["recall"])
        train_recalls.append(m_tr["recall"])
        test_precisions.append(m_te["precision"])
        train_precisions.append(m_tr["precision"])
        test_f1s.append(m_te["f1"])
        train_f1s.append(m_tr["f1"])
        test_accs.append(m_te["accuracy"])
        train_accs.append(m_tr["accuracy"])
        test_briers.append(m_te["brier"])
        train_briers.append(m_tr["brier"])

    test_auc_mean, test_auc_std = _mean_std(test_aucs)
    train_auc_mean, _ = _mean_std(train_aucs)

    return {
        "y_true": y.copy(),
        "y_proba": oof_proba,
        "fold": fold_labels,
        "threshold": float(threshold),
        "pos_label": int(pos_label),
        "fold_metrics": fold_records,
        "AUROC_Mean": test_auc_mean,
        "AUROC_Std": test_auc_std,
        "AUROC_Train": train_auc_mean,
        "Gap": train_auc_mean - test_auc_mean if not (np.isnan(train_auc_mean) or np.isnan(test_auc_mean)) else float("nan"),
        "Test_Recall": _mean_std(test_recalls)[0],
        "Train_Recall": _mean_std(train_recalls)[0],
        "Test_Precision": _mean_std(test_precisions)[0],
        "Train_Precision": _mean_std(train_precisions)[0],
        "Test_F1": _mean_std(test_f1s)[0],
        "Train_F1": _mean_std(train_f1s)[0],
        "Test_Accuracy": _mean_std(test_accs)[0],
        "Train_Accuracy": _mean_std(train_accs)[0],
        "Test_Brier": _mean_std(test_briers)[0],
        "Train_Brier": _mean_std(train_briers)[0],
        "fold_test_aucs": test_aucs,
    }


def build_table2_row(set_name, model_name, ev, grid_params_note=""):
    """evaluate_pipeline_5fold 결과 → Table2 long format 행."""
    return {
        "Set": set_name,
        "Model": model_name,
        "AUROC (Mean)": ev["AUROC_Mean"],
        "AUROC (Train)": ev["AUROC_Train"],
        "Gap": ev["Gap"],
        "AUROC (Std)": ev["AUROC_Std"],
        "Train_Recall": ev["Train_Recall"],
        "Test_Recall": ev["Test_Recall"],
        "Train_Precision": ev["Train_Precision"],
        "Test_Precision": ev["Test_Precision"],
        "Train_F1": ev["Train_F1"],
        "Test_F1": ev["Test_F1"],
        "Train_Accuracy": ev["Train_Accuracy"],
        "Test_Accuracy": ev["Test_Accuracy"],
        "Train_Brier": ev["Train_Brier"],
        "Test_Brier": ev["Test_Brier"],
        "GridSearch_Best_Params": grid_params_note,
    }


def build_repro_dict(set_name, model_name, ev, grid_params_note=""):
    """ROC_data pkl / 재현용 항목."""
    return {
        "Set": set_name,
        "Model": model_name,
        "y_proba": ev["y_proba"],
        "fold": ev["fold"].copy(),
        "y_true": ev["y_true"],
        "AUROC_Mean": float(ev["AUROC_Mean"]),
        "threshold": ev["threshold"],
        "pos_label": ev["pos_label"],
        "fold_metrics": ev["fold_metrics"],
        "metrics_summary": {
            "AUROC_Mean": ev["AUROC_Mean"],
            "AUROC_Train": ev["AUROC_Train"],
            "Gap": ev["Gap"],
            "Test_Recall": ev["Test_Recall"],
            "Test_F1": ev["Test_F1"],
            "Test_Brier": ev["Test_Brier"],
        },
        "GridSearch_Best_Params": grid_params_note,
    }
