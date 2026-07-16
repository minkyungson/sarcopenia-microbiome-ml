"""
Figure 2 ROC 재현용 통합 엑셀 (plot_roc_curves와 동일 규칙: pos_label=0, fpr_grid 101).
main_p.py 등 파이프라인에서 호출.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import auc, roc_curve

from src.roc_metrics import resolve_legend_auroc_mean


def save_figure2_roc_rebuild_excel(
    output_dir,
    y_true,
    best_models_predictions,
    best_models_names=None,
    best_auc_per_set=None,
    predictions_all_models_by_set=None,
):
    """
    Figure 2 ROC (베스트 모델 / Set별 모델 평균 / 모델별 5-fold mean) 재현용 통합 데이터.
    `src.visualization_p.plot_roc_curves`와 동일한 pos_label=0, FPR 격자(101), 보간·평균 규칙.
    저장 위치: output_dir/04_Excel 및 output_dir/03_ModelPerformance (동일 파일명).
    """
    perf_dir = os.path.join(output_dir, "03_ModelPerformance")
    excel_dir_out = os.path.join(output_dir, "04_Excel")
    os.makedirs(perf_dir, exist_ok=True)
    os.makedirs(excel_dir_out, exist_ok=True)
    fname = "Figure2_ROC_Rebuild_Package.xlsx"
    out_paths = [
        os.path.join(perf_dir, fname),
        os.path.join(excel_dir_out, fname),
    ]

    y_arr = np.asarray(y_true).ravel()
    fpr_grid = np.linspace(0, 1, 101)
    best_models_names = best_models_names or {}
    best_auc_per_set = best_auc_per_set or {}

    best_parts = []
    for set_name, y_proba in best_models_predictions.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=0)
        roc_auc = float(best_auc_per_set[set_name]) if set_name in best_auc_per_set else float(auc(fpr, tpr))
        model_name = best_models_names.get(set_name, "")
        best_parts.append(
            pd.DataFrame(
                {
                    "Set": set_name,
                    "Model": model_name,
                    "FPR": fpr,
                    "TPR": tpr,
                    "Legend_AUC": roc_auc,
                }
            )
        )

    mean_parts = []
    bymodel_parts = []
    if predictions_all_models_by_set and len(predictions_all_models_by_set) > 0:
        for set_name, list_items in predictions_all_models_by_set.items():
            if not list_items:
                continue
            if isinstance(list_items[0], dict):
                list_y_proba = [d.get("y_proba") for d in list_items if d.get("y_proba") is not None]
            else:
                list_y_proba = list_items
            if not list_y_proba:
                continue
            tpr_list = []
            for y_proba in list_y_proba:
                fpr_m, tpr_m, _ = roc_curve(y_true, y_proba, pos_label=0)
                tpr_interp = np.interp(fpr_grid, fpr_m, tpr_m)
                tpr_list.append(tpr_interp)
            tpr_mean = np.mean(tpr_list, axis=0)
            tpr_mean[0], tpr_mean[-1] = 0.0, 1.0
            roc_auc_mean = auc(fpr_grid, tpr_mean)
            mean_parts.append(
                pd.DataFrame(
                    {
                        "Set": set_name,
                        "FPR": fpr_grid,
                        "TPR": tpr_mean,
                        "AUC": roc_auc_mean,
                    }
                )
            )

        for set_name, list_items in predictions_all_models_by_set.items():
            if not list_items or not isinstance(list_items[0], dict):
                continue
            model_to_items = {}
            for item in list_items:
                m = item.get("Model")
                p = item.get("y_proba")
                f = item.get("fold")
                yt = item.get("y_true")
                if m is None or p is None:
                    continue
                model_to_items.setdefault(m, []).append({
                    "y_proba": p,
                    "fold": f,
                    "y_true": yt,
                    "AUROC_Mean": item.get("AUROC_Mean"),
                })
            if not model_to_items:
                continue

            for model_name, items in model_to_items.items():
                tpr_folds = []
                for it in items:
                    p_all = np.asarray(it.get("y_proba")).ravel()
                    if p_all.size == 0:
                        continue
                    y_all = (
                        np.asarray(it.get("y_true")).ravel()
                        if it.get("y_true") is not None
                        else np.asarray(y_true).ravel()
                    )
                    if y_all.size != p_all.size:
                        y_all = np.asarray(y_true).ravel()
                        if y_all.size != p_all.size:
                            continue

                    fold_info = it.get("fold")
                    if isinstance(fold_info, (list, tuple, np.ndarray, pd.Series)):
                        f_arr = np.asarray(fold_info).ravel()
                        if f_arr.size == p_all.size:
                            for fid in np.unique(f_arr):
                                mask = f_arr == fid
                                y_fold = y_all[mask]
                                p_fold = p_all[mask]
                                if y_fold.size == 0 or len(np.unique(y_fold)) < 2:
                                    continue
                                fpr_b, tpr_b, _ = roc_curve(y_fold, p_fold, pos_label=0)
                                tpr_interp = np.interp(fpr_grid, fpr_b, tpr_b)
                                tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                                tpr_folds.append(tpr_interp)
                        else:
                            if len(np.unique(y_all)) >= 2:
                                fpr_b, tpr_b, _ = roc_curve(y_all, p_all, pos_label=0)
                                tpr_interp = np.interp(fpr_grid, fpr_b, tpr_b)
                                tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                                tpr_folds.append(tpr_interp)
                    else:
                        if len(np.unique(y_all)) >= 2:
                            fpr_b, tpr_b, _ = roc_curve(y_all, p_all, pos_label=0)
                            tpr_interp = np.interp(fpr_grid, fpr_b, tpr_b)
                            tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                            tpr_folds.append(tpr_interp)

                if not tpr_folds:
                    continue
                tpr_mean = np.mean(np.vstack(tpr_folds), axis=0)
                auc_legend = resolve_legend_auroc_mean(items, y_true, pos_label=0)
                bymodel_parts.append(
                    pd.DataFrame(
                        {
                            "Set": set_name,
                            "Model": model_name,
                            "FPR": fpr_grid,
                            "TPR": tpr_mean,
                            "AUC": auc_legend,
                            "Legend_AUC": auc_legend,
                        }
                    )
                )

    meta_df = pd.DataFrame(
        [
            {
                "pos_label_ROC": 0,
                "y_true_n": int(y_arr.size),
                "fpr_grid": "np.linspace(0,1,101)",
                "note_MeanBySet": "모델별 전체표본 ROC를 fpr_grid에 interp 후 모델 간 평균",
                "note_ByModel5Fold": "곡선=fold별 TPR 보간 후 평균; AUC/Legend_AUC=Table2와 동일한 AUROC(Mean, fold test AUC 평균)",
            }
        ]
    )

    if not best_parts and not mean_parts and not bymodel_parts:
        return

    try:
        for out_path in out_paths:
            with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
                meta_df.to_excel(writer, sheet_name="Meta", index=False)
                if best_parts:
                    pd.concat(best_parts, ignore_index=True).round(6).to_excel(
                        writer, sheet_name="BestPerSet_Full", index=False
                    )
                if mean_parts:
                    pd.concat(mean_parts, ignore_index=True).round(6).to_excel(
                        writer, sheet_name="MeanBySet_Long", index=False
                    )
                if bymodel_parts:
                    pd.concat(bymodel_parts, ignore_index=True).round(6).to_excel(
                        writer, sheet_name="ByModel5Fold_Long", index=False
                    )
        print(f"  [Output] Figure2 ROC 재현용 통합 엑셀 저장: {fname} (03_ModelPerformance, 04_Excel)")
    except Exception as e:
        print(f"  [WARN] Figure2 ROC 재현용 통합 엑셀 저장 실패: {e}")
