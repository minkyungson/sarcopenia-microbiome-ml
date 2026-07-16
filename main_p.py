import builtins
import atexit
import pandas as pd
import numpy as np
import os
import re
import warnings
import shutil
from datetime import datetime
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict, GridSearchCV
from sklearn.metrics import (
    roc_auc_score, f1_score, roc_curve, auc,
    recall_score, precision_score, accuracy_score, confusion_matrix,
)
from sklearn.base import clone
from scipy import stats
import shap

# GitHub 업로드를 위한 상대 경로 적용 (프로젝트 최상위를 기준으로 import)
import sys
import subprocess
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))  # GitHub 업로드를 위한 상대 경로 적용
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)  # 외부 프로젝트가 아닌 현재 저장소만 path에 추가

_ORIGINAL_PRINT = builtins.print
_LOG_FILE_HANDLE = None

def start_print_logging(log_path):
    global _LOG_FILE_HANDLE
    if _LOG_FILE_HANDLE:
        return
    _LOG_FILE_HANDLE = open(log_path, "w", encoding="utf-8")

    def _logging_print(*args, **kwargs):
        _ORIGINAL_PRINT(*args, **kwargs)
        text = kwargs.get("sep", " ").join(str(arg) for arg in args) + kwargs.get("end", "\n")
        try:
            _LOG_FILE_HANDLE.write(text)
        except ValueError:
            pass
        if kwargs.get("flush", False):
            _LOG_FILE_HANDLE.flush()

    builtins.print = _logging_print

def stop_print_logging():
    global _LOG_FILE_HANDLE
    if _LOG_FILE_HANDLE:
        try:
            _LOG_FILE_HANDLE.flush()
            _LOG_FILE_HANDLE.close()
        except Exception:
            pass
        _LOG_FILE_HANDLE = None

atexit.register(stop_print_logging)

# ==========================================
# 경고 필터링 설정 (진행상황 print는 정상 출력)
# ==========================================
# 모든 경고 무시 (print 문은 영향받지 않음)
warnings.filterwarnings('ignore')

# 사용자 정의 모듈 Import (src/ 내부 모듈만 사용 — 외부 프로젝트 참조 제거)
from src.preprocessing import CLRTransformer
from src.feature_selection import get_lasso_selector
from src.roc_metrics import (
    evaluate_pipeline_5fold,
    build_table2_row,
    build_repro_dict,
    DEFAULT_THRESHOLD,
    DEFAULT_POS_LABEL,
)
from src.models import get_ml_models
from src.model_search import get_gridsearch_config_for_model
from src.visualization_p import Visualizer, calculate_nri, calculate_idi, get_radar_metrics
from src.excel_charts import add_lasso_features_image_to_excel, add_slope_chart_image_to_excel
from src.save_figure2_roc_rebuild import save_figure2_roc_rebuild_excel
from src.shared_features import (
    MICROBIOME_FEATURES_MANUAL as MICROBIOME_VARS,
    CLINICAL_FEATURES_MANUAL as CLINICAL_VARS,
)

# Bootstrap 실행 ON/OFF (True: 실행, False: 건너뜀)
ENABLE_BOOTSTRAP = True

# GitHub: 대화형 확인 없이 자동 진행 (확인이 필요하면 AUTO_CONFIRM=0)
AUTO_CONFIRM = os.environ.get("AUTO_CONFIRM", "1") != "0"

# Step 3: True면 분류기 하이퍼파라미터를 Smart Conservative 그리드로 GridSearchCV (roc_auc) 후 동일 CV로 다지표 보고
# False면 기존처럼 src.models.get_ml_models() 고정 하이퍼파라미터만 사용
USE_SMART_CONSERVATIVE_GRIDSEARCH = True

# SHAP(Set C)만: sklearn predict_proba 열 인덱스.
# 데이터 정의는 그대로 y=0 근감소증, y=1 정상.
# 0 → P(y=0) 근감소증 쪽 기여(기존), 1 → P(y=1) 정상 쪽 기여(가로 오른쪽=정상 가능성↑로 읽기 쉬움)
SHAP_EXPLAIN_CLASS_INDEX = 0


def _add_used_variables_sheet(writer, var_list, sheet_name='Used_Variables'):
    """ExcelWriter에 사용 변수 시트 추가 (모든 엑셀에 어떤 변수를 사용했는지 기록)"""
    if var_list is None:
        var_list = []
    var_list = list(var_list) if hasattr(var_list, '__iter__') and not isinstance(var_list[0] if var_list else None, (str, bytes)) or isinstance(var_list, (list, set)) else list(var_list)
    try:
        var_list = sorted(set(str(v) for v in var_list if v is not None and str(v).strip()))
    except Exception:
        var_list = [str(v) for v in var_list if v is not None]
    if len(var_list) == 0:
        return
    name = sheet_name if len(sheet_name) <= 31 else sheet_name[:31]
    pd.DataFrame({'Variable': var_list}).to_excel(writer, sheet_name=name, index=False)


def _evaluate_step3_single_model(
    set_name,
    preprocessor,
    model_name,
    model_inst,
    X,
    y,
    fold_labels,
    best_c,
    best_c_clinical,
    threshold_val,
    cv_final,
    results,
    fold_scores_list,
    fold_metrics_rows,
    best_models_predictions,
    best_auc_per_set,
    best_models_names,
    all_models_predictions_by_set,
    use_gridsearch,
):
    """
    Pipeline: preprocessor -> LASSO selector -> classifier.
    GridSearch(선택) 후 5-fold 루프 1회로 OOF 예측 + train/test 지표 → Table2·ROC·재현 pkl.
    """
    if set_name == "Set_A (Clinical)":
        current_selector = get_lasso_selector(C=best_c_clinical, threshold=threshold_val)
    elif set_name == "Set_C (Integrated)":
        best_c_integrated = max(best_c_clinical, best_c)
        current_selector = get_lasso_selector(C=best_c_integrated, threshold=threshold_val)
    else:
        current_selector = get_lasso_selector(C=best_c, threshold=threshold_val)

    grid_params_note = ""
    try:
        if use_gridsearch:
            cfg = get_gridsearch_config_for_model(model_name)
            if cfg is not None:
                pipeline_gs = Pipeline([
                    ("preprocessor", preprocessor),
                    ("selector", current_selector),
                    ("classifier", cfg["base"]),
                ])
                grid = GridSearchCV(
                    pipeline_gs,
                    cfg["param_grid"],
                    cv=cv_final,
                    scoring="roc_auc",
                    n_jobs=-1,
                    refit=True,
                    error_score=0.5,
                )
                grid.fit(X, y)
                pipeline_eval = grid.best_estimator_
                grid_params_note = str(grid.best_params_)
                print(f"   [{model_name}] GridSearchCV best CV AUROC: {grid.best_score_:.4f} | {grid_params_note}")
            else:
                pipeline_eval = Pipeline([
                    ("preprocessor", preprocessor),
                    ("selector", current_selector),
                    ("classifier", model_inst),
                ])
        else:
            pipeline_eval = Pipeline([
                ("preprocessor", preprocessor),
                ("selector", current_selector),
                ("classifier", model_inst),
            ])

        ev = evaluate_pipeline_5fold(
            pipeline_eval,
            X,
            y,
            cv_final,
            threshold=DEFAULT_THRESHOLD,
            pos_label=DEFAULT_POS_LABEL,
        )

        mean_test_auc = ev["AUROC_Mean"]
        mean_train_auc = ev["AUROC_Train"]
        gap = ev["Gap"]

        print(f"   [{model_name}]")
        print(f"     - Train AUC: {mean_train_auc:.3f}")
        print(f"     - Test AUC : {mean_test_auc:.3f}")
        print(f"     - Gap      : {gap:.3f} {'[WARN] overfitting risk' if gap > 0.15 else '(stable)'}")

        for score in ev["fold_test_aucs"]:
            fold_scores_list.append({"Set": set_name, "Model": model_name, "AUROC": score})

        for rec in ev["fold_metrics"]:
            row_fm = {"Set": set_name, "Model": model_name, "Fold": rec["fold"]}
            for k, v in rec["test"].items():
                row_fm[f"Test_{k.upper() if k == 'auc' else k.capitalize()}"] = v
            for k, v in rec["train"].items():
                row_fm[f"Train_{k.upper() if k == 'auc' else k.capitalize()}"] = v
            fold_metrics_rows.append(row_fm)

        y_proba = ev["y_proba"]
        results.append(build_table2_row(set_name, model_name, ev, grid_params_note))

        if mean_test_auc > best_auc_per_set[set_name]:
            best_auc_per_set[set_name] = mean_test_auc
            best_models_predictions[set_name] = y_proba
            best_models_names[set_name] = model_name
        all_models_predictions_by_set[set_name].append(
            build_repro_dict(set_name, model_name, ev, grid_params_note)
        )

    except Exception as e:
        print(f"   Error ({model_name}): {e}")


def _safe_name(text):
    """파일/시트명 안전 문자열."""
    return re.sub(r"[^\w\-.() ]+", "_", str(text)).strip().replace("/", "_").replace("\\", "_")


def _extract_shap_2d(shap_values_raw, class_index=0):
    """SHAP 출력 포맷(list/Explanation/ndarray)을 2D ndarray로 통일."""
    if isinstance(shap_values_raw, list):
        idx = class_index if len(shap_values_raw) > class_index else 0
        arr = shap_values_raw[idx]
    elif hasattr(shap_values_raw, "values"):
        arr = shap_values_raw.values
    else:
        arr = shap_values_raw
    arr = np.asarray(arr)
    if arr.ndim == 3:
        idx = class_index if arr.shape[2] > class_index else 0
        arr = arr[:, :, idx]
    if arr.ndim != 2:
        arr = arr.reshape(arr.shape[0], -1)
    return arr


def _get_preprocessed_feature_names(preprocessor, X_ref, transformed_width):
    """
    ColumnTransformer에서 feature 이름을 안정적으로 추출.
    get_feature_names_out 실패 시 transformers_의 column spec을 사용한다.
    """
    names = []
    try:
        out = list(preprocessor.get_feature_names_out())
        out = [str(n).split("__", 1)[-1] for n in out]
        if len(out) == transformed_width:
            return out
    except Exception:
        pass

    try:
        for tr_name, tr_obj, tr_cols in getattr(preprocessor, "transformers_", []):
            if tr_name == "remainder":
                continue
            if tr_cols is None:
                continue
            if isinstance(tr_cols, slice):
                cols = list(X_ref.columns[tr_cols])
            elif isinstance(tr_cols, (list, tuple, np.ndarray, pd.Index)):
                cols = list(tr_cols)
            else:
                cols = [tr_cols]
            names.extend([str(c) for c in cols])
    except Exception:
        names = []

    if len(names) != transformed_width:
        # 최후 fallback: 입력 열 이름 기준
        names = [str(c) for c in X_ref.columns[:transformed_width]]
    return names


def _collect_cv_cm_shap_for_best_models(
    df,
    y,
    preprocessors,
    models,
    best_models_names,
    best_c,
    best_c_clinical,
    threshold_val,
    cv_final,
    excel_dir,
    viz,
    set_c_lasso_feature_names=None,
):
    """
    Set A/B: best model 기준 5-fold CM. Set C: ML 전 모델(예: 7개)에 대해 동일하게 CM 집계.
    SHAP은 Set C 전 모델만 별도 수행(기존과 동일).

    set_c_lasso_feature_names: Figure1 Set C LASSO(bar chart)에 나온 변수명 목록.
    지정 시 SHAP 집계 후 이 변수들만 남겨, 해석을 Figure1과 동일한 변수 집합으로 맞춘다.
    """
    if not best_models_names:
        return

    X_all = df.drop(columns=['DH', 'target']) if 'DH' in df.columns and 'target' in df.columns else df.copy()
    y_all = np.asarray(y)
    cm_rows = []
    shap_store = {}  # key: "Set|Model" -> {'X': [df...], 'S_DF': [df...], 'sheet': 'SHAP_xxx'}
    set_c_name = "Set_C (Integrated)"

    for set_name, best_model_name in best_models_names.items():
        if set_name not in preprocessors or best_model_name not in models:
            continue
        # Set C는 아래 블록에서 ML 전 모델별 CM 수집
        if set_name == set_c_name:
            continue

        if set_name == "Set_A (Clinical)":
            sel_c = best_c_clinical
        else:
            sel_c = best_c

        model_label = f"{set_name} | {best_model_name}"

        for fold_no, (train_idx, test_idx) in enumerate(cv_final.split(X_all, y_all), start=1):
            X_tr = X_all.iloc[train_idx].copy()
            X_te = X_all.iloc[test_idx].copy()
            y_tr = y.iloc[train_idx] if hasattr(y, "iloc") else y_all[train_idx]
            y_te = y.iloc[test_idx] if hasattr(y, "iloc") else y_all[test_idx]

            pipeline = Pipeline([
                ('preprocessor', clone(preprocessors[set_name])),
                ('selector', get_lasso_selector(C=sel_c, threshold=threshold_val)),
                ('classifier', clone(models[best_model_name])),
            ])

            try:
                pipeline.fit(X_tr, y_tr)

                # class 0 확률(P(sarcopenia)) 기준
                y_prob0 = pipeline.predict_proba(X_te)[:, 0]
                y_pred = np.where(y_prob0 >= 0.5, 0, 1)
                cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
                tn, fp, fn, tp = cm.ravel()
                cm_rows.append({
                    "Fold": int(fold_no),
                    "Set": set_name,
                    "Model": best_model_name,
                    "Model_Label": model_label,
                    "TN": float(tn),
                    "FP": float(fp),
                    "FN": float(fn),
                    "TP": float(tp),
                    "Total": float(cm.sum()),
                })

            except Exception as e_fold:
                print(f"   [WARN] CM fold skip ({model_label}, fold {fold_no}): {e_fold}")

    # 2) Set C + ML 전 모델: 5-fold CM + SHAP 집계
    # LASSO C는 Figure1 Set C와 동일하게 best_c (전처리 후 통합 행렬에 단일 LASSO)
    if set_c_name in preprocessors:
        sel_c = best_c
        shap_model_names = list(models.keys())
        print(f"   [CM] Set C 대상 모델(ML 전체): {', '.join(shap_model_names) if shap_model_names else '없음'}")
        print(f"   [SHAP] Set C 대상 모델(ML 전체): {', '.join(shap_model_names) if shap_model_names else '없음'}")

        for model_name in shap_model_names:
            if model_name not in models:
                continue
            model_label = f"{set_c_name} | {model_name}"
            safe_model_label = _safe_name(model_label)
            shap_sheet_name = f"SHAP_{safe_model_label}"[:31]
            shap_store[model_label] = {"X": [], "S_DF": [], "sheet": shap_sheet_name}

            for fold_no, (train_idx, test_idx) in enumerate(cv_final.split(X_all, y_all), start=1):
                X_tr = X_all.iloc[train_idx].copy()
                X_te = X_all.iloc[test_idx].copy()
                y_tr = y.iloc[train_idx] if hasattr(y, "iloc") else y_all[train_idx]
                y_te = y.iloc[test_idx] if hasattr(y, "iloc") else y_all[test_idx]

                pipeline = Pipeline([
                    ('preprocessor', clone(preprocessors[set_c_name])),
                    ('selector', get_lasso_selector(C=sel_c, threshold=threshold_val)),
                    ('classifier', clone(models[model_name])),
                ])
                try:
                    pipeline.fit(X_tr, y_tr)
                    try:
                        y_prob0 = pipeline.predict_proba(X_te)[:, 0]
                        y_pred = np.where(y_prob0 >= 0.5, 0, 1)
                        cm = confusion_matrix(y_te, y_pred, labels=[0, 1])
                        tn, fp, fn, tp = cm.ravel()
                        cm_rows.append({
                            "Fold": int(fold_no),
                            "Set": set_c_name,
                            "Model": model_name,
                            "Model_Label": model_label,
                            "TN": float(tn),
                            "FP": float(fp),
                            "FN": float(fn),
                            "TP": float(tp),
                            "Total": float(cm.sum()),
                        })
                    except Exception as e_cm:
                        print(f"   [WARN] Set C CM fold skip ({model_label}, fold {fold_no}): {e_cm}")
                    pre = pipeline.named_steps["preprocessor"]
                    sel = pipeline.named_steps["selector"]
                    clf = pipeline.named_steps["classifier"]

                    X_tr_pre = pre.transform(X_tr)
                    X_te_pre = pre.transform(X_te)
                    X_tr_sel = sel.transform(X_tr_pre)
                    X_te_sel = sel.transform(X_te_pre)

                    pre_names = _get_preprocessed_feature_names(pre, X_tr, X_te_pre.shape[1])

                    if hasattr(sel, "get_support"):
                        support = np.asarray(sel.get_support())
                        if support.shape[0] == len(pre_names):
                            sel_names = [n for n, keep in zip(pre_names, support) if keep]
                        else:
                            sel_names = pre_names[:X_te_sel.shape[1]]
                    else:
                        sel_names = pre_names[:X_te_sel.shape[1]]

                    X_tr_sel_df = pd.DataFrame(X_tr_sel, columns=sel_names)
                    X_te_sel_df = pd.DataFrame(X_te_sel, columns=sel_names)

                    clf_name = clf.__class__.__name__
                    _ci = SHAP_EXPLAIN_CLASS_INDEX
                    if clf_name in {"DecisionTreeClassifier", "RandomForestClassifier", "GradientBoostingClassifier", "XGBClassifier"}:
                        # TreeExplainer만 쓰면 이진 분류에서 (n,f) 2D만 올 때가 있어 class_index가 무시됨 →
                        # predict_proba의 클래스별 SHAP을 우선 사용(Explainer), 실패 시 리스트/3D만 안전하게 슬라이스.
                        shap_arr = None
                        try:
                            exp_tree = shap.Explainer(clf.predict_proba, X_tr_sel_df)
                            out_tree = exp_tree(X_te_sel_df)
                            vals_t = np.asarray(
                                out_tree.values if hasattr(out_tree, "values") else out_tree
                            )
                            if vals_t.ndim == 3 and vals_t.shape[2] > _ci:
                                shap_arr = vals_t[:, :, _ci]
                        except Exception:
                            pass
                        if shap_arr is None:
                            shap_raw = shap.TreeExplainer(clf).shap_values(X_te_sel_df)
                            if isinstance(shap_raw, list) and len(shap_raw) > _ci:
                                shap_arr = np.asarray(shap_raw[_ci])
                            else:
                                arr_t = np.asarray(shap_raw)
                                if arr_t.ndim == 3 and arr_t.shape[2] > _ci:
                                    shap_arr = arr_t[:, :, _ci]
                                else:
                                    shap_arr = _extract_shap_2d(shap_raw, class_index=_ci)
                    elif clf_name == "LogisticRegression":
                        # LinearExplainer는 이진 LR에서 (n,f)만 주는 경우가 많아 _ci가 무시됨.
                        # predict_proba의 클래스별 SHAP → (n, f, 2)에서 [:, :, _ci] 선택.
                        shap_arr = None
                        try:
                            explainer_lr = shap.Explainer(clf.predict_proba, X_tr_sel_df)
                            shap_exp = explainer_lr(X_te_sel_df)
                            vals = np.asarray(
                                shap_exp.values if hasattr(shap_exp, "values") else shap_exp
                            )
                            if vals.ndim == 3 and vals.shape[2] > _ci:
                                shap_arr = vals[:, :, _ci]
                        except Exception:
                            pass
                        if shap_arr is None:
                            bg_n = min(100, len(X_tr_sel_df))
                            X_bg_small = shap.sample(X_tr_sel_df, bg_n, random_state=42)

                            def _predict_shap_target_lr(arr):
                                arr_df = pd.DataFrame(arr, columns=X_te_sel_df.columns)
                                return clf.predict_proba(arr_df)[:, _ci]

                            shap_raw = shap.KernelExplainer(
                                _predict_shap_target_lr, X_bg_small
                            ).shap_values(X_te_sel_df, nsamples=150)
                            if isinstance(shap_raw, list) and len(shap_raw) > _ci:
                                shap_arr = np.asarray(shap_raw[_ci])
                            else:
                                shap_arr = np.asarray(shap_raw)
                                if shap_arr.ndim == 3 and shap_arr.shape[2] > _ci:
                                    shap_arr = shap_arr[:, :, _ci]
                                else:
                                    shap_arr = _extract_shap_2d(shap_raw, class_index=0)
                    else:
                        bg_n = min(50, len(X_tr_sel_df))
                        te_n = min(120, len(X_te_sel_df))
                        X_bg_small = shap.sample(X_tr_sel_df, bg_n, random_state=42)
                        X_te_small = X_te_sel_df.iloc[:te_n, :].copy()

                        def _predict_shap_target(arr):
                            arr_df = pd.DataFrame(arr, columns=X_te_sel_df.columns)
                            return clf.predict_proba(arr_df)[:, _ci]

                        shap_raw = shap.KernelExplainer(_predict_shap_target, X_bg_small).shap_values(X_te_small, nsamples=100)
                        shap_arr = _extract_shap_2d(shap_raw, class_index=_ci)
                        X_te_sel_df = X_te_small

                    if shap_arr.shape[0] == X_te_sel_df.shape[0]:
                        if shap_arr.shape[1] != X_te_sel_df.shape[1]:
                            shap_arr = shap_arr.reshape(X_te_sel_df.shape[0], -1)[:, :X_te_sel_df.shape[1]]
                        x_fold_df = X_te_sel_df.reset_index(drop=True).copy()
                        s_fold_df = pd.DataFrame(np.asarray(shap_arr), columns=x_fold_df.columns)
                        shap_store[model_label]["X"].append(x_fold_df)
                        shap_store[model_label]["S_DF"].append(s_fold_df)
                except Exception as e_shap:
                    print(f"   [WARN] SHAP fold skip ({model_label}, fold {fold_no}): {e_shap}")

    # 1) CM 집계 엑셀 + 평균 CM 시각화
    if cm_rows:
        cm_df = pd.DataFrame(cm_rows).sort_values(["Set", "Model", "Fold"])
        cm_mean_df = (
            cm_df.groupby("Model_Label")[["TN", "FP", "FN", "TP", "Total"]]
            .mean()
            .sort_index()
        )
        pred_xlsx_path = os.path.join(excel_dir, "ML_Predictions_Original.xlsx")
        writer_mode = "a" if os.path.isfile(pred_xlsx_path) else "w"
        if writer_mode == "a":
            with pd.ExcelWriter(pred_xlsx_path, engine="openpyxl", mode="a", if_sheet_exists="replace") as writer:
                cm_df.to_excel(writer, sheet_name="CM_By_Fold", index=False, float_format="%.4f")
                cm_mean_df.to_excel(writer, sheet_name="CM_Mean_5Fold", index=True, float_format="%.4f")
        else:
            with pd.ExcelWriter(pred_xlsx_path, engine="openpyxl", mode="w") as writer:
                cm_df.to_excel(writer, sheet_name="CM_By_Fold", index=False, float_format="%.4f")
                cm_mean_df.to_excel(writer, sheet_name="CM_Mean_5Fold", index=True, float_format="%.4f")
        print(f"[OK] CM 집계 저장 완료: {pred_xlsx_path} (CM_By_Fold, CM_Mean_5Fold)")
        viz.plot_mean_confusion_matrix_from_excel(pred_xlsx_path, sheet_name="CM_Mean_5Fold", use_smote=False)

    # 2) SHAP 집계 엑셀(모델별) + SHAP 시각화
    for model_label, item in shap_store.items():
        if not item["X"] or not item["S_DF"]:
            continue
        try:
            # fold마다 selector가 달라 변수 수가 달라질 수 있으므로, union 컬럼 기준 정렬 후 concat
            union_cols = []
            seen = set()
            for df_fold in item["X"]:
                for c in df_fold.columns:
                    if c not in seen:
                        seen.add(c)
                        union_cols.append(c)

            x_aligned = [df_fold.reindex(columns=union_cols, fill_value=0.0) for df_fold in item["X"]]
            s_aligned = [df_fold.reindex(columns=union_cols, fill_value=0.0) for df_fold in item["S_DF"]]

            X_cat = pd.concat(x_aligned, axis=0, ignore_index=True)
            S_cat_df = pd.concat(s_aligned, axis=0, ignore_index=True)
            if S_cat_df.shape[0] != X_cat.shape[0]:
                continue

            if set_c_lasso_feature_names:
                keep_cols = [c for c in set_c_lasso_feature_names if c in X_cat.columns]
                if keep_cols:
                    X_cat = X_cat[keep_cols]
                    S_cat_df = S_cat_df[keep_cols]
                else:
                    print(f"   [WARN] SHAP Set C: Figure1 LASSO 변수와 열 이름이 맞지 않아 필터를 건너뜁니다.")

            safe_model_label = _safe_name(model_label)
            shap_excel = os.path.join(excel_dir, f"ML_SHAP_Data_Mean5fold_{safe_model_label}_Original.xlsx")
            with pd.ExcelWriter(shap_excel, engine="openpyxl") as writer:
                X_cat.to_excel(writer, sheet_name="X_All_Folds")
                S_cat_df.to_excel(writer, sheet_name=item["sheet"])

            viz.plot_shap_summary_from_excel(
                shap_excel,
                model_name=item["sheet"],  # 이미 SHAP_ prefix 포함
                use_smote=False,
                filename=f"SHAP_Summary_{safe_model_label}_Mean5fold_Original.png",
            )
            print(f"[OK] SHAP 집계 저장 완료: {shap_excel}")
        except Exception as e:
            print(f"   [WARN] SHAP 집계 저장 실패 ({model_label}): {e}")

def _run_setc_selector_pca(df, y, preprocessors, best_c, best_c_clinical, threshold_val, excel_dir, viz=None):
    """
    Set C(Integrated)에서 전처리 + LASSO selector 이후 feature 공간으로 PCA 수행.
    """
    set_c_name = "Set_C (Integrated)"
    if set_c_name not in preprocessors:
        print("   [WARN] Set C preprocessor가 없어 PCA를 건너뜁니다.")
        return

    try:
        X_all = df.drop(columns=['DH', 'target']) if 'DH' in df.columns and 'target' in df.columns else df.copy()
        y_series = y if isinstance(y, pd.Series) else pd.Series(y)

        selector_c = max(best_c_clinical, best_c)
        pipe = Pipeline([
            ('preprocessor', clone(preprocessors[set_c_name])),
            ('selector', get_lasso_selector(C=selector_c, threshold=threshold_val)),
        ])
        pipe.fit(X_all, y_series)

        pre = pipe.named_steps['preprocessor']
        sel = pipe.named_steps['selector']
        X_pre = pre.transform(X_all)
        X_sel = sel.transform(X_pre)

        if X_sel.shape[1] == 0:
            print("   [WARN] Set C selector 이후 변수 0개로 PCA를 건너뜁니다.")
            return

        pre_names = _get_preprocessed_feature_names(pre, X_all, X_pre.shape[1])
        if hasattr(sel, "get_support"):
            support = np.asarray(sel.get_support())
            if support.shape[0] == len(pre_names):
                sel_names = [n for n, keep in zip(pre_names, support) if keep]
            else:
                sel_names = pre_names[:X_sel.shape[1]]
        else:
            sel_names = pre_names[:X_sel.shape[1]]
        if len(sel_names) != X_sel.shape[1]:
            sel_names = [f"feature_{i+1}" for i in range(X_sel.shape[1])]

        X_sel_df = pd.DataFrame(X_sel, columns=sel_names, index=X_all.index)

        n_components = int(min(20, X_sel_df.shape[0], X_sel_df.shape[1]))
        if n_components < 2:
            print("   [WARN] PCA 최소 차원(2) 미만으로 PCA를 건너뜁니다.")
            return

        y_aligned = y_series.reindex(X_all.index)
        if y_aligned.isna().any() or len(y_aligned) != len(X_all.index):
            y_aligned = pd.Series(
                np.asarray(y_series.values)[: len(X_all.index)],
                index=X_all.index,
            )
        y_codes = np.asarray(y_aligned.values)

        pca = PCA(n_components=n_components, random_state=42)
        X_pca = pca.fit_transform(X_sel_df.values)

        n_clusters = max(1, len(np.unique(y_codes)))
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(X_pca[:, :2])

        pc_cols = [f"PC{i+1}" for i in range(n_components)]
        pca_scores_df = pd.DataFrame(X_pca, columns=pc_cols, index=X_all.index)
        pca_scores_df.insert(0, "target", y_codes)

        n_pc_coords = min(20, n_components)
        pca_data_df = pd.DataFrame(
            X_pca[:, :n_pc_coords],
            columns=[f"PC{i+1}" for i in range(n_pc_coords)],
            index=X_all.index,
        )
        pca_data_df["Cluster"] = clusters + 1
        pca_data_df["Cluster_0based"] = clusters
        pca_data_df["Diagnosis_Code"] = y_codes
        pca_data_df["Diagnosis"] = pca_data_df["Diagnosis_Code"].map({0: "DH<18", 1: "DH≥18"})

        viz_info_df = pd.DataFrame(
            [{"Version_Title": "Set C After LASSO Selector", "File_Suffix": "setc_after_selector"}]
        )

        exp_var_df = pd.DataFrame({
            "PC": pc_cols,
            "Explained_Variance_Ratio": pca.explained_variance_ratio_,
            "Cumulative_Explained_Variance": np.cumsum(pca.explained_variance_ratio_),
        })

        loadings_df = pd.DataFrame(
            pca.components_.T,
            index=sel_names,
            columns=pc_cols,
        ).reset_index().rename(columns={"index": "Feature"})

        selected_features_df = pd.DataFrame({"Selected_Feature": sel_names})

        pca_excel = os.path.join(excel_dir, "PCA_SetC_AfterSelector.xlsx")
        with pd.ExcelWriter(pca_excel, engine="openpyxl") as writer:
            viz_info_df.to_excel(writer, sheet_name="Visualization_Info", index=False)
            pca_data_df.to_excel(writer, sheet_name="PCA_Coordinates", index=True)
            selected_features_df.to_excel(writer, sheet_name="Selected_Features", index=False)
            X_sel_df.to_excel(writer, sheet_name="Selected_Transformed_Data", index=False)
            pca_scores_df.to_excel(writer, sheet_name="PCA_Scores", index=False)
            exp_var_df.to_excel(writer, sheet_name="Explained_Variance", index=False)
            loadings_df.to_excel(writer, sheet_name="Loadings", index=False)
        print(f"[OK] Set C selector 후 PCA 저장 완료: {pca_excel}")

        # [추가] PCA 엑셀 기반 시각화 자동 생성
        if viz is not None:
            try:
                viz.plot_pca_comparison_from_excel(pca_excel, file_suffix="setc_after_selector")
                viz.plot_scree_from_excel(pca_excel, file_suffix="setc_after_selector")
                viz.plot_loadings_from_excel(pca_excel, file_suffix="setc_after_selector")
            except Exception as e_viz:
                print(f"   [WARN] Set C PCA 시각화 실패: {e_viz}")
    except Exception as e:
        print(f"   [WARN] Set C selector 후 PCA 실패: {e}")


def _resolve_merged_data_file():
    """더미 데이터 경로 설정: 원본 엑셀 대신 input/Data/Final/dummy_data.xlsx 사용."""
    # GitHub 업로드를 위한 상대 경로 적용
    return os.path.normpath(
        os.path.join(_REPO_ROOT, "input", "Data", "Final", "dummy_data.xlsx")
    )


def _resolve_base_output_dir(existing_merged_xlsx=None):
    """결과 저장용 output 루트 — 프로젝트 최상위 기준 상대 경로."""
    # GitHub 업로드를 위한 상대 경로 적용
    env_out = os.environ.get("BASE_OUTPUT_DIR", "").strip()
    if env_out:
        return os.path.normpath(env_out)
    return os.path.normpath(os.path.join(_REPO_ROOT, "output"))


def run_or_and_spearman_heatmap_scripts(data_xlsx_path):
    """
    OR/OR.py, Heatmap/spearman_heatmap.py 를 서브프로세스로 실행.
    AI_PROJECT_BASE는 현재 저장소 루트(_REPO_ROOT)로 설정한다.
    """
    if not data_xlsx_path or not os.path.isfile(data_xlsx_path):
        print("   [WARN] OR / Spearman 히트맵: 데이터 파일이 없어 보조 스크립트를 건너뜁니다.")
        return
    scripts = [
        ("OR (단변량 로짓·Forest)", os.path.join(_REPO_ROOT, "OR", "OR.py")),
        # GitHub 업로드를 위한 상대 경로 적용 (실제 폴더명 Heatmap)
        ("Spearman 히트맵 (DH 상관)", os.path.join(_REPO_ROOT, "Heatmap", "spearman_heatmap.py")),
    ]
    env = os.environ.copy()
    env["AI_PROJECT_BASE"] = _REPO_ROOT  # 외부 절대경로 대신 저장소 루트 사용
    env["MERGED_DATA_SHEET"] = "Merged"
    for label, script_path in scripts:
        if not os.path.isfile(script_path):
            print(f"   [WARN] 보조 스크립트 없음: {script_path}")
            continue
        print(f"\n--- 보조 분석 실행: {label} ---")
        try:
            proc = subprocess.run(
                [sys.executable, script_path],
                cwd=_REPO_ROOT,
                env=env,
            )
            if proc.returncode != 0:
                print(f"   [WARN] 종료 코드 {proc.returncode}: {label}")
        except Exception as e:
            print(f"   [WARN] 보조 분석 실패 ({label}): {e}")


# ==========================================
# 0. 헬퍼 함수 정의 (Pre-filtering)
# ==========================================
def run_full_analysis_pipeline(df, y, micro_cols_to_use, clinic_cols, output_dir_suffix="", 
                                analysis_name="Full_Microbiome", parent_output_dir=None):
    """
    전체 분석 파이프라인을 실행하는 함수
    
    Args:
        df: 전체 데이터프레임
        y: 타겟 변수
        micro_cols_to_use: 사용할 미생물 변수 리스트
        clinic_cols: 임상 변수 리스트
        output_dir_suffix: output 디렉토리 접미사
        analysis_name: 분석 이름 (파일명에 사용)
        parent_output_dir: 상위 출력 디렉토리 (None이면 자체 생성)
    
    Returns:
        분석 결과 딕셔너리
    """
    # Output 디렉토리 생성 (GitHub 업로드를 위한 상대 경로 적용)
    current_date = datetime.now().strftime("%Y%m%d")
    base_output_dir = _resolve_base_output_dir()  # GitHub 업로드를 위한 상대 경로 적용
    
    if parent_output_dir:
        # 상위 폴더를 그대로 사용 (하위 폴더 생성 안 함)
        output_dir = parent_output_dir
    else:
        # 상위 폴더가 없으면 자체 생성 (기존 방식)
        base_folder_name = f"{current_date}_123_Optimization_{analysis_name}_DH18,p015,clincalC값"
        if output_dir_suffix:
            base_folder_name += f"_{output_dir_suffix}"
        output_dir = os.path.join(base_output_dir, base_folder_name)
        counter = 1
        while os.path.exists(output_dir):
            output_dir = os.path.join(base_output_dir, f"{base_folder_name}_({counter})")
            counter += 1
    
    os.makedirs(output_dir, exist_ok=True)
    print(f"\n{'='*60}")
    print(f"[DIR] [{analysis_name}] 결과 저장 폴더 생성: {output_dir}")
    print(f"{'='*60}")
    
    # Visualizer는 상위 폴더를 base_dir로 사용하여 01_Preprocessing, 02_FeatureSelection 등에 저장
    viz = Visualizer(save_dir=parent_output_dir if parent_output_dir else output_dir)
    date_suffix = f"{current_date}_final"
    
    # 엑셀 파일 목록 초기화 (함수 내부에서 사용)
    excel_files_list = []
    
    # 04_Excel 폴더 경로 (상위 폴더 기준)
    excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(parent_output_dir if parent_output_dir else output_dir, "04_Excel")
    if not os.path.exists(excel_dir):
        os.makedirs(excel_dir, exist_ok=True)
    
    # 탐색할 C 값 후보
    c_values = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 3.0, 5.0, 10.0]
    cv_opt = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    # ==============================================================================
    # Step 1: 미생물 최적화
    # ==============================================================================
    print(f"\n--- [{analysis_name}] Step 1: Microbiome Optimization ---")
    X_micro_raw = df[micro_cols_to_use]
    lasso_path_results = []
    
    for c_val in c_values:
        pipeline = Pipeline([
            ('preprocessor', CLRTransformer()), 
            ('classifier', LogisticRegression(
                penalty='l1', solver='liblinear', C=c_val, 
                random_state=42, class_weight='balanced', max_iter=5000
            ))
        ])
        
        scores = cross_val_score(pipeline, X_micro_raw, y, cv=cv_opt, scoring='roc_auc')
        mean_auc = scores.mean()
        
        pipeline.fit(X_micro_raw, y)
        coefs = pipeline.named_steps['classifier'].coef_.flatten()
        n_features = np.sum(coefs != 0)
        
        lasso_path_results.append({
            'C_value': c_val,
            'Num_Features': n_features,
            'AUROC': mean_auc
        })
        print(f"   C={c_val:<5} -> Features={n_features:<3} | Test AUC={mean_auc:.3f}")
    
    lasso_path_df = pd.DataFrame(lasso_path_results)
    viz.plot_lasso_path(lasso_path_df, filename_suffix=analysis_name)
    
    # LASSO Path 결과를 엑셀에 저장 (04_Excel 폴더에 figure 이름으로, 원래 위치에도 기존 이름으로)
    excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(parent_output_dir if parent_output_dir else output_dir, "04_Excel")
    if not os.path.exists(excel_dir):
        os.makedirs(excel_dir, exist_ok=True)
    # 04_Excel 폴더에 figure 이름으로 저장 (Microbiome 시트에 사용 변수 목록 포함)
    lasso_path_excel = os.path.join(excel_dir, f"Figure_Optimization_FeatureCount_Microbiome.xlsx")
    with pd.ExcelWriter(lasso_path_excel) as writer:
        lasso_path_df.round(4).to_excel(writer, sheet_name='Data', index=False)
        pd.DataFrame({'Variable': list(X_micro_raw.columns)}).to_excel(writer, sheet_name='Microbiome', index=False)
    excel_files_list.append(lasso_path_excel)
    
    best_row = lasso_path_df.loc[lasso_path_df['AUROC'].idxmax()]
    best_c = best_row['C_value']
    print(f"\n[OK] [{analysis_name}] Best C (Microbiome) = {best_c}")
    
    # Step 1.5: Clinical 최적화
    best_c_clinical = best_c
    if clinic_cols:
        print(f"\n--- [{analysis_name}] Step 1.5: Clinical Optimization ---")
        X_clinic_raw = df[clinic_cols]
        lasso_path_results_clinical = []
        
        for c_val in c_values:
            pipeline_clinical = Pipeline([
                ('preprocessor', RobustScaler()), 
                ('classifier', LogisticRegression(
                    penalty='l1', solver='liblinear', C=c_val, 
                    random_state=42, class_weight='balanced', max_iter=5000
                ))
            ])
            
            scores_clinical = cross_val_score(pipeline_clinical, X_clinic_raw, y, cv=cv_opt, scoring='roc_auc')
            mean_auc_clinical = scores_clinical.mean()
            
            pipeline_clinical.fit(X_clinic_raw, y)
            coefs_clinical = pipeline_clinical.named_steps['classifier'].coef_.flatten()
            n_features_clinical = np.sum(coefs_clinical != 0)
            
            lasso_path_results_clinical.append({
                'C_value': c_val,
                'Num_Features': n_features_clinical,
                'AUROC': mean_auc_clinical
            })
            print(f"   C={c_val:<5} -> Features={n_features_clinical:<3} | Test AUC={mean_auc_clinical:.3f}")
        
        lasso_path_df_clinical = pd.DataFrame(lasso_path_results_clinical)
        viz.plot_lasso_path(lasso_path_df_clinical, filename_suffix=f"{analysis_name}_Clinical")
        
        # Clinical LASSO Path 결과를 엑셀에 저장 (Clinical 시트에 사용 변수 목록 포함)
        lasso_path_clinical_excel = os.path.join(excel_dir, f"Figure_Optimization_FeatureCount_Clinical.xlsx")
        with pd.ExcelWriter(lasso_path_clinical_excel) as writer:
            lasso_path_df_clinical.round(4).to_excel(writer, sheet_name='Data', index=False)
            pd.DataFrame({'Variable': list(clinic_cols)}).to_excel(writer, sheet_name='Clinical', index=False)
        excel_files_list.append(lasso_path_clinical_excel)
        
        valid_clinical = lasso_path_df_clinical[lasso_path_df_clinical['Num_Features'] > 0]
        if len(valid_clinical) > 0:
            best_row_clinical = valid_clinical.loc[valid_clinical['AUROC'].idxmax()]
            best_c_clinical = best_row_clinical['C_value']
            print(f"\n[OK] [{analysis_name}] Best C (Clinical) = {best_c_clinical}")
        else:
            best_c_clinical = 10.0
            print(f"\n[WARN] [{analysis_name}] Clinical Optimization: C=10.0 사용")
    
    # threshold 설정
    threshold_val = 'mean'
    pipeline_check = Pipeline([
        ('preprocessor', CLRTransformer()), 
        ('classifier', LogisticRegression(
            penalty='l1', solver='liblinear', C=best_c, 
            random_state=42, class_weight='balanced', max_iter=5000
        ))
    ])
    pipeline_check.fit(X_micro_raw, y)
    coefs_check = pipeline_check.named_steps['classifier'].coef_.flatten()
    n_features_check = np.sum(coefs_check != 0)
    
    if n_features_check == 0:
        threshold_val = 1e-5
        selector_test = get_lasso_selector(C=best_c, threshold=threshold_val)
        model_test = selector_test.estimator
        model_test.fit(X_micro_raw, y)
        coefs_test = model_test.coef_.flatten()
        n_features_test = np.sum(coefs_test != 0)
        
        if n_features_test == 0:
            valid_c = lasso_path_df[lasso_path_df['Num_Features'] > 0]
            if len(valid_c) > 0:
                best_c = valid_c.loc[valid_c['C_value'].idxmin(), 'C_value']
                threshold_val = 'mean'
            else:
                best_c = 10.0
                threshold_val = 1e-5
    
    # ==============================================================================
    # Step 2: 시각화
    # ==============================================================================
    print(f"\n--- [{analysis_name}] Step 2: Visualization ---")
    scaler = RobustScaler()
    X_clinic_scaled = scaler.fit_transform(df[clinic_cols]) if clinic_cols else None
    clr = CLRTransformer()
    X_micro_clr = clr.fit_transform(df[micro_cols_to_use])
    
    if clinic_cols:
        X_combined_viz = pd.concat([
            pd.DataFrame(X_clinic_scaled, columns=clinic_cols),
            pd.DataFrame(X_micro_clr, columns=micro_cols_to_use)
        ], axis=1)
    else:
        X_combined_viz = pd.DataFrame(X_micro_clr, columns=micro_cols_to_use)
    
    selector = get_lasso_selector(C=best_c, threshold=threshold_val)
    model_viz = selector.estimator
    model_viz.fit(X_combined_viz, y)
    viz.plot_lasso_coefs(model_viz, X_combined_viz.columns, top_n=None, filename_suffix="")
    
    # Set A, B, C 시각화
    lasso_df_a = pd.DataFrame()
    if clinic_cols:
        X_set_a = pd.DataFrame(X_clinic_scaled, columns=clinic_cols)
        selector_a = get_lasso_selector(C=best_c_clinical, threshold=threshold_val)
        model_a = selector_a.estimator
        model_a.fit(X_set_a, y)
        viz.plot_lasso_coefs(model_a, X_set_a.columns, top_n=None, filename_suffix="SetA")
        
        if hasattr(model_a, 'coef_'):
            coefs_a = model_a.coef_.flatten()
            lasso_df_a = pd.DataFrame({
                'Feature': X_set_a.columns,
                'Coefficient': coefs_a,
                'Abs_Coefficient': np.abs(coefs_a)
            })
            lasso_df_a = lasso_df_a[lasso_df_a['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)
    
    X_set_b = pd.DataFrame(X_micro_clr, columns=micro_cols_to_use)
    selector_b = get_lasso_selector(C=best_c, threshold=threshold_val)
    model_b = selector_b.estimator
    model_b.fit(X_set_b, y)
    viz.plot_lasso_coefs(model_b, X_set_b.columns, top_n=None, filename_suffix="SetB")
    
    lasso_df_b = pd.DataFrame()
    if hasattr(model_b, 'coef_'):
        coefs_b = model_b.coef_.flatten()
        lasso_df_b = pd.DataFrame({
            'Feature': X_set_b.columns,
            'Coefficient': coefs_b,
            'Abs_Coefficient': np.abs(coefs_b)
        })
        lasso_df_b = lasso_df_b[lasso_df_b['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)
    
    if clinic_cols:
        X_set_c = pd.concat([
            pd.DataFrame(X_clinic_scaled, columns=clinic_cols),
            pd.DataFrame(X_micro_clr, columns=micro_cols_to_use)
        ], axis=1)
    else:
        X_set_c = X_set_b
    
    # Figure1 Set C: 기존과 같이 best_c 기준 LASSO (변수 목록은 SHAP 필터의 기준으로 사용)
    selector_c = get_lasso_selector(C=best_c, threshold=threshold_val)
    model_c = selector_c.estimator
    model_c.fit(X_set_c, y)
    viz.plot_lasso_coefs(model_c, X_set_c.columns, top_n=None, filename_suffix="SetC")
    
    lasso_df_c = pd.DataFrame()
    if hasattr(model_c, 'coef_'):
        coefs_c = model_c.coef_.flatten()
        lasso_df_c = pd.DataFrame({
            'Feature': X_set_c.columns,
            'Coefficient': coefs_c,
            'Abs_Coefficient': np.abs(coefs_c)
        })
        lasso_df_c = lasso_df_c[lasso_df_c['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)
    
    # 엑셀 저장 (04_Excel 폴더에, figure 이름으로)
    # 각 Set별로 별도 엑셀 파일 생성
    excel_files_to_save = []
    
    # SetA 엑셀 저장 (SetA 시트에 사용 변수 목록 포함)
    if not lasso_df_a.empty:
        lasso_excel_a = os.path.join(excel_dir, "Figure1_LASSO_Features_SetA.xlsx")
        with pd.ExcelWriter(lasso_excel_a) as writer:
            lasso_df_a_rounded = lasso_df_a.copy()
            numeric_cols = lasso_df_a_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_a_rounded[numeric_cols] = lasso_df_a_rounded[numeric_cols].round(4)
            lasso_df_a_rounded.to_excel(writer, sheet_name='SetA_Clinical', index=False)
            pd.DataFrame({'Variable': lasso_df_a['Feature'].tolist()}).to_excel(writer, sheet_name='SetA', index=False)
        excel_files_to_save.append(lasso_excel_a)
        excel_files_list.append(lasso_excel_a)
        # 그래프 이미지 삽입
        add_lasso_features_image_to_excel(lasso_excel_a, "SetA")
    
    # SetB 엑셀 저장 (SetB 시트에 사용 변수 목록 포함)
    if not lasso_df_b.empty:
        lasso_excel_b = os.path.join(excel_dir, "Figure1_LASSO_Features_SetB.xlsx")
        with pd.ExcelWriter(lasso_excel_b) as writer:
            lasso_df_b_rounded = lasso_df_b.copy()
            numeric_cols = lasso_df_b_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_b_rounded[numeric_cols] = lasso_df_b_rounded[numeric_cols].round(4)
            lasso_df_b_rounded.to_excel(writer, sheet_name='SetB_Microbiome', index=False)
            pd.DataFrame({'Variable': lasso_df_b['Feature'].tolist()}).to_excel(writer, sheet_name='SetB', index=False)
        excel_files_to_save.append(lasso_excel_b)
        excel_files_list.append(lasso_excel_b)
        # 그래프 이미지 삽입
        add_lasso_features_image_to_excel(lasso_excel_b, "SetB")
    
    # SetC 엑셀 저장 (SetC 시트에 통합 변수 목록 포함)
    if not lasso_df_c.empty:
        lasso_excel_c = os.path.join(excel_dir, "Figure1_LASSO_Features_SetC.xlsx")
        with pd.ExcelWriter(lasso_excel_c) as writer:
            lasso_df_c_rounded = lasso_df_c.copy()
            numeric_cols = lasso_df_c_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_c_rounded[numeric_cols] = lasso_df_c_rounded[numeric_cols].round(4)
            lasso_df_c_rounded.to_excel(writer, sheet_name='SetC_Integrated_All', index=False)
            pd.DataFrame({'Variable': lasso_df_c['Feature'].tolist()}).to_excel(writer, sheet_name='SetC', index=False)
            
            if clinic_cols:
                c_clinical = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(clinic_cols)]
                if not c_clinical.empty:
                    c_clinical.to_excel(writer, sheet_name='SetC_Clinical', index=False)
            
            c_micro = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(micro_cols_to_use)]
            if not c_micro.empty:
                c_micro.to_excel(writer, sheet_name='SetC_Microbiome', index=False)
        excel_files_to_save.append(lasso_excel_c)
        excel_files_list.append(lasso_excel_c)
        # 그래프 이미지 삽입 (SetC_Integrated_All 시트 기준)
        add_lasso_features_image_to_excel(lasso_excel_c, "SetC")
    
    # 기존 통합 엑셀 파일 생성 (하위 호환성)
    lasso_save_path = os.path.join(excel_dir, f"LASSO_Selected_Features_Coefficients_{analysis_name}_{date_suffix}.xlsx")
    
    with pd.ExcelWriter(lasso_save_path) as writer:
        if not lasso_df_a.empty:
            lasso_df_a_rounded = lasso_df_a.copy()
            numeric_cols = lasso_df_a_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_a_rounded[numeric_cols] = lasso_df_a_rounded[numeric_cols].round(4)
            lasso_df_a_rounded.to_excel(writer, sheet_name='SetA_Clinical', index=False)
        
        if not lasso_df_b.empty:
            lasso_df_b_rounded = lasso_df_b.copy()
            numeric_cols = lasso_df_b_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_b_rounded[numeric_cols] = lasso_df_b_rounded[numeric_cols].round(4)
            lasso_df_b_rounded.to_excel(writer, sheet_name='SetB_Microbiome', index=False)
        
        if not lasso_df_c.empty:
            lasso_df_c_rounded = lasso_df_c.copy()
            numeric_cols = lasso_df_c_rounded.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                lasso_df_c_rounded[numeric_cols] = lasso_df_c_rounded[numeric_cols].round(4)
            lasso_df_c_rounded.to_excel(writer, sheet_name='SetC_Integrated_All', index=False)
            
            if clinic_cols:
                c_clinical = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(clinic_cols)]
                if not c_clinical.empty:
                    c_clinical.to_excel(writer, sheet_name='SetC_Clinical', index=False)
            
            c_micro = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(micro_cols_to_use)]
            if not c_micro.empty:
                c_micro.to_excel(writer, sheet_name='SetC_Microbiome', index=False)
    
    print(f"  [Output] LASSO 중요 변수 계수 엑셀 저장 완료")
    for excel_file in excel_files_to_save:
        print(f"    - {os.path.basename(excel_file)}")
    
    # 통합 엑셀 파일도 목록에 추가
    excel_files_list.append(lasso_save_path)
    
    # ==============================================================================
    # Step 3: 최종 성능 평가
    # ==============================================================================
    print(f"\n--- [{analysis_name}] Step 3: Final Model Evaluation ---")
    if USE_SMART_CONSERVATIVE_GRIDSEARCH:
        print("   ℹ  분류기: GridSearchCV(roc_auc) 튜닝 → 5-fold OOF 단일 루프로 Table2·ROC·재현 pkl 산출")
    
    preprocessors = {}
    if clinic_cols:
        preprocessors["Set_A (Clinical)"] = ColumnTransformer([
            ('num', RobustScaler(), clinic_cols)
        ])
    
    preprocessors["Set_B (Microbiome)"] = ColumnTransformer([
        ('micro', CLRTransformer(), micro_cols_to_use)
    ])
    
    if clinic_cols:
        preprocessors["Set_C (Integrated)"] = ColumnTransformer([
            ('num', RobustScaler(), clinic_cols),
            ('micro', CLRTransformer(), micro_cols_to_use)
        ])
    
    models = get_ml_models()
    # NN 모델 제거 (사용자 요청)
    if 'MLP_NeuralNet' in models:
        del models['MLP_NeuralNet']
        print("   ℹ  MLP_NeuralNet 모델이 비활성화되었습니다.")
    
    cv_final = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    results = []
    fold_scores_list = []
    fold_metrics_rows = []
    best_models_predictions = {}
    all_models_predictions_by_set = {k: [] for k in preprocessors.keys()}  # Set별 모든 모델 예측(모델 라벨 포함)
    best_auc_per_set = {k: 0 for k in preprocessors.keys()}
    best_models_names = {}  # 각 Set별 최고 성능 모델 이름 저장
    
    X = df.drop(columns=['DH', 'target']) if 'DH' in df.columns and 'target' in df.columns else df
    # cross_val_predict와 동일 CV 기준으로 샘플별 fold 라벨 생성
    fold_labels = np.zeros(len(y), dtype=int)
    for fold_no, (_, test_idx) in enumerate(cv_final.split(X, y), start=1):
        fold_labels[test_idx] = fold_no
    
    for set_name, preprocessor in preprocessors.items():
        print(f" > Analyzing {set_name} ...")
        
        for model_name, model_inst in models.items():
            _evaluate_step3_single_model(
                set_name,
                preprocessor,
                model_name,
                model_inst,
                X,
                y,
                fold_labels,
                best_c,
                best_c_clinical,
                threshold_val,
                cv_final,
                results,
                fold_scores_list,
                fold_metrics_rows,
                best_models_predictions,
                best_auc_per_set,
                best_models_names,
                all_models_predictions_by_set,
                USE_SMART_CONSERVATIVE_GRIDSEARCH,
            )
    
    for _set, _list in all_models_predictions_by_set.items():
        print(f"   [평균 ROC용] {_set}: 모델 {len(_list)}개 수집")
    
    # 재현용 CV 설정 (논문 Methods·Figure 재계산)
    step3_cv_meta = {
        "cv": "StratifiedKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": 42,
        "threshold": DEFAULT_THRESHOLD,
        "pos_label": DEFAULT_POS_LABEL,
        "score_proba": "P(class 0) sarcopenia",
        "metrics_source": "single 5-fold loop (OOF test proba + per-fold train/test)",
    }
    
    # ==============================================================================
    # Step 4: 결과 저장
    # ==============================================================================
    print(f"\n--- [{analysis_name}] Step 4: Saving Results ---")
    
    if len(results) > 0:
        res_df = pd.DataFrame(results).sort_values(by=['Set', 'AUROC (Mean)'], ascending=[True, False])
        res_df_rounded = res_df.copy()
        numeric_cols = res_df_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            res_df_rounded[numeric_cols] = res_df_rounded[numeric_cols].round(4)
        
        # Performance 엑셀 저장 (04_Excel 폴더에, figure 이름으로)
        # Set별 ML 모델 AUROC(Mean) 데이터 저장 - 피벗 형태 (모델이 행, Set이 열)
        performance_path = os.path.join(excel_dir, "Figure2_Alternative_BarChart.xlsx")
        with pd.ExcelWriter(performance_path) as writer:
            # 원본 데이터 (long format)
            res_df_rounded.to_excel(writer, sheet_name='Long_Format', index=False)
            # 피벗 형태 (모델이 행, Set이 열)
            pivot_df = res_df_rounded.pivot(index='Model', columns='Set', values='AUROC (Mean)')
            # Set A, Set B, Set C 순서로 정렬
            set_order = ['Set_A (Clinical)', 'Set_B (Microbiome)', 'Set_C (Integrated)']
            existing_sets = [col for col in set_order if col in pivot_df.columns]
            pivot_df = pivot_df[existing_sets]
            pivot_df_rounded = pivot_df.round(4)
            pivot_df_rounded.to_excel(writer, sheet_name='Pivot_Format', index=True)
        excel_files_list.append(performance_path)
        
        # 추가로 명확한 이름으로도 저장 (피벗 + 계산기준 메타데이터)
        table2_path = os.path.join(excel_dir, "Table2_Performance_AUROC.xlsx")
        with pd.ExcelWriter(table2_path, engine='openpyxl') as writer:
            pivot_df_rounded.to_excel(writer, sheet_name='Table2_Pivot', index=True)
            res_df_rounded.to_excel(writer, sheet_name='Table2_Long_MultiMetric', index=False)
            pd.DataFrame([{
                "AUC_Calc_Method": "mean(test fold AUC) from 5-fold OOF pipeline",
                "Recall/Precision/F1": f"pos_label={DEFAULT_POS_LABEL}, threshold={DEFAULT_THRESHOLD}, zero_division=0",
                "Brier_Calc_Method": "mean(test fold brier) per fold",
                "Train_Test": "per-fold train and test from same CV split",
                "Description": "Table2·ROC·pkl 동일 OOF 파이프라인(evaluate_pipeline_5fold). ROC_data/step3_cv_meta.json 참고.",
            }]).to_excel(writer, sheet_name='Meta', index=False)
        excel_files_list.append(table2_path)
        if fold_metrics_rows:
            fold_detail_path = os.path.join(excel_dir, "Table2_FoldMetrics_Detail.xlsx")
            pd.DataFrame(fold_metrics_rows).round(4).to_excel(fold_detail_path, index=False)
            excel_files_list.append(fold_detail_path)
    else:
        res_df = pd.DataFrame()
    
    fold_df = pd.DataFrame(fold_scores_list)
    if not fold_df.empty:
        # Fold Scores 엑셀 저장 (04_Excel 폴더에, figure 이름으로)
        fold_scores_path = os.path.join(excel_dir, "Figure2_Performance_Boxplot.xlsx")
        fold_df.round(4).to_excel(fold_scores_path, index=False)
        excel_files_list.append(fold_scores_path)
        viz.plot_performance_boxplots(fold_df)
    
    # P-value 계산 (slope chart 그리기 전에 먼저 계산)
    print(f"\n--- [{analysis_name}] Step 5: Calculating P-value ---")
    p_value_results = []
    target_models = res_df['Model'].unique() if not res_df.empty else []
    
    for model_name in target_models:
        scores_A = fold_df[(fold_df['Set'] == 'Set_A (Clinical)') & 
                           (fold_df['Model'] == model_name)]['AUROC'].values if clinic_cols else []
        scores_C = fold_df[(fold_df['Set'] == 'Set_C (Integrated)') & 
                           (fold_df['Model'] == model_name)]['AUROC'].values if clinic_cols else []
        
        if len(scores_A) == len(scores_C) and len(scores_A) > 0:
            t_stat, p_val = stats.ttest_rel(scores_A, scores_C, alternative='less')
            
            p_value_results.append({
                'Model': model_name,
                'Mean_AUC_A': scores_A.mean(),
                'Mean_AUC_C': scores_C.mean(),
                'P-value': p_val,
                'Significant': 'Yes' if p_val < 0.05 else 'No'
            })
    
    p_val_df_local = None
    if p_value_results:
        # P-value 엑셀 저장 (04_Excel 폴더에)
        p_val_path = os.path.join(excel_dir, f"Statistical_Significance_P_values_{analysis_name}.xlsx")
        p_val_df_local = pd.DataFrame(p_value_results)
        p_val_df_local.round(4).to_excel(p_val_path, index=False)
        excel_files_list.append(p_val_path)
        print(f"[OK] [{analysis_name}] P-value 계산 완료!")
    
    if not res_df.empty:
        # P-value 정보가 있으면 전달
        if p_val_df_local is not None and not p_val_df_local.empty:
            viz.plot_slope_chart(res_df, p_value_df=p_val_df_local)
        else:
            viz.plot_slope_chart(res_df)
        viz.plot_bar_chart(res_df)
    
    if best_models_predictions:
        # 범례 AUC를 Table2와 동일한 기준(mean(AUC_fold))으로 통일
        auc_for_legend = {}
        if not res_df.empty:
            for set_name in best_models_predictions.keys():
                model_name = best_models_names.get(set_name)
                if model_name is None:
                    continue
                row = res_df[(res_df['Set'] == set_name) & (res_df['Model'] == model_name)]
                if not row.empty:
                    auc_for_legend[set_name] = float(row.iloc[0]['AUROC (Mean)'])
        if not auc_for_legend:
            auc_for_legend = best_auc_per_set

        viz.plot_roc_curves(best_models_predictions, y, best_auc_per_set=auc_for_legend, best_models_names=best_models_names,
                            predictions_all_models_by_set=all_models_predictions_by_set if any(all_models_predictions_by_set.values()) else None,
                            bymodel_filename_suffix=current_date)
        try:
            save_figure2_roc_rebuild_excel(
                output_dir,
                y,
                best_models_predictions,
                best_models_names=best_models_names,
                best_auc_per_set=auc_for_legend,
                predictions_all_models_by_set=(
                    all_models_predictions_by_set
                    if any(all_models_predictions_by_set.values())
                    else None
                ),
            )
        except Exception as e:
            print(f"  [WARN] Figure2 ROC 재현용 통합 엑셀 저장 실패: {e}")
        dca_excel_path = os.path.join(output_dir, '04_Excel', 'Figure3_DCA.xlsx')
        viz.plot_dca(best_models_predictions, y, save_excel_path=dca_excel_path)
        # [추가] Best model 기준 5-fold CM/SHAP 집계 저장 + 시각화 (기존 로직은 유지)
        _collect_cv_cm_shap_for_best_models(
            df=df,
            y=y,
            preprocessors=preprocessors,
            models=models,
            best_models_names=best_models_names,
            best_c=best_c,
            best_c_clinical=best_c_clinical,
            threshold_val=threshold_val,
            cv_final=cv_final,
            excel_dir=excel_dir,
            viz=viz,
            set_c_lasso_feature_names=list(lasso_df_c["Feature"]) if not lasso_df_c.empty else None,
        )
        # [추가] Set C 전처리+selector 이후 PCA
        _run_setc_selector_pca(
            df=df,
            y=y,
            preprocessors=preprocessors,
            best_c=best_c,
            best_c_clinical=best_c_clinical,
            threshold_val=threshold_val,
            excel_dir=excel_dir,
            viz=viz,
        )
        # ROC Curves 엑셀 저장 (03_ModelPerformance, 04_Excel) — main에서 처리
        try:
            roc_data_list = []
            for set_name, y_proba in best_models_predictions.items():
                fpr, tpr, _ = roc_curve(y, y_proba, pos_label=0)
                roc_auc = best_auc_per_set[set_name] if best_auc_per_set and set_name in best_auc_per_set else auc(fpr, tpr)
                model_name = best_models_names.get(set_name, "")
                step = max(1, len(fpr) // 100)
                roc_data_list.append(pd.DataFrame({
                    'Set': set_name, 'Model': model_name,
                    'FPR': fpr[::step], 'TPR': tpr[::step], 'AUC': roc_auc
                }))
            if roc_data_list:
                roc_data = pd.concat(roc_data_list, ignore_index=True)
                perf_dir = os.path.join(output_dir, '03_ModelPerformance')
                excel_dir = os.path.join(output_dir, '04_Excel')
                os.makedirs(perf_dir, exist_ok=True)
                os.makedirs(excel_dir, exist_ok=True)
                roc_data.round(4).to_excel(os.path.join(perf_dir, 'Figure2_ROC_Curves_Data.xlsx'), index=False)
                roc_data.round(4).to_excel(os.path.join(excel_dir, 'Figure2_ROC_Curves_Data.xlsx'), index=False)
                print(f"  [Output] ROC Curves 엑셀 저장 완료 (03_ModelPerformance, 04_Excel)")
        except Exception as e:
            print(f"  [WARN] ROC Curves 엑셀 저장 실패: {e}")
        # test.py에서 ROC만 다시 그리기 위해 npy 저장 (ROC_data 폴더)
        roc_dir = os.path.join(output_dir, 'ROC_data')
        os.makedirs(roc_dir, exist_ok=True)
        np.save(os.path.join(roc_dir, 'y_true.npy'), y)
        _set_to_file = {'Set_A (Clinical)': 'proba_Set_A.npy', 'Set_B (Microbiome)': 'proba_Set_B.npy', 'Set_C (Integrated)': 'proba_Set_C.npy'}
        _set_to_file_all = {'Set_A (Clinical)': 'proba_Set_A_all.npy', 'Set_B (Microbiome)': 'proba_Set_B_all.npy', 'Set_C (Integrated)': 'proba_Set_C_all.npy'}
        for set_name, proba in best_models_predictions.items():
            fname = _set_to_file.get(set_name) or ('proba_' + set_name.replace(' ', '_').replace('(', '').replace(')', '') + '.npy')
            np.save(os.path.join(roc_dir, fname), proba)
        n_expected = len(y)
        for set_name, list_pred in all_models_predictions_by_set.items():
            list_proba = [d.get('y_proba') for d in list_pred if isinstance(d, dict) and d.get('y_proba') is not None]
            if not list_proba:
                print(f"  [ROC_data] {set_name}: 모델 0개 → *_all.npy 건너뜀 (평균 ROC 불가)")
                continue
            fname_all = _set_to_file_all.get(set_name) or ('proba_' + set_name.replace(' ', '_').replace('(', '').replace(')', '') + '_all.npy')
            try:
                arr = np.stack([p for p in list_proba if getattr(p, 'shape', (0,))[0] == n_expected])
                if arr.shape[0] == 0:
                    print(f"  [ROC_data] {set_name}: 길이 맞는 예측 0개 → {fname_all} 건너뜀")
                    continue
                np.save(os.path.join(roc_dir, fname_all), arr)
            except Exception as e:
                print(f"  [WARN] ROC_data {fname_all} 저장 실패: {e}")
        print(f"  [Output] ROC용 npy 저장: {roc_dir}")
        try:
            import pickle

            _pkl_path = os.path.join(roc_dir, "all_models_predictions_by_set.pkl")
            with open(_pkl_path, "wb") as _pf:
                pickle.dump(all_models_predictions_by_set, _pf)
            print(f"  [ROC_data] all_models_predictions_by_set.pkl 저장: {_pkl_path}")
            import json
            _meta_path = os.path.join(roc_dir, "step3_cv_meta.json")
            with open(_meta_path, "w", encoding="utf-8") as _mf:
                json.dump(step3_cv_meta, _mf, ensure_ascii=False, indent=2)
            print(f"  [ROC_data] step3_cv_meta.json 저장: {_meta_path}")
            if best_models_names:
                with open(os.path.join(roc_dir, "best_models_names.json"), "w", encoding="utf-8") as _bf:
                    json.dump(best_models_names, _bf, ensure_ascii=False, indent=2)
        except Exception as e:
            print(f"  [WARN] ROC_data pickle 저장 실패: {e}")
        # ROC Curves 엑셀 차트 추가 (main에서 실행 시 src 경로 인식)
        excel_path_04 = os.path.join(output_dir, '04_Excel', 'Figure2_ROC_Curves_Data.xlsx')
        if os.path.isfile(excel_path_04):
            try:
                from src.excel_charts import add_roc_curves_chart
                if add_roc_curves_chart(excel_path_04, "ROC Curves Comparison"):
                    print(f"  [Output] ROC Curves 엑셀 차트 추가 완료")
            except Exception as e:
                print(f"  [WARN] ROC Curves 엑셀 차트 추가 실패: {e}")
    
    print(f"\n[DONE] [{analysis_name}] 분석 완료! 결과 경로: {output_dir}")
    
    return {
        'output_dir': output_dir,
        'best_c': best_c,
        'best_c_clinical': best_c_clinical,
        'results': res_df,
        'fold_scores': fold_df,
        'excel_files': excel_files_list,
        'best_models_predictions': best_models_predictions,
        'best_models_names': best_models_names,
        'all_models_predictions_by_set': all_models_predictions_by_set,
        'best_auc_per_set': best_auc_per_set,
        'step3_cv_meta': step3_cv_meta,
    }

def filter_rare_microbiome(df, microbiome_vars, min_prevalence=0.05):
    """희소 미생물 제거 (통계적 노이즈 제거)"""
    valid_vars = [col for col in microbiome_vars if col in df.columns]
    micro_df = df[valid_vars]
    
    if micro_df.empty: return []

    prevalence = (micro_df > 0).mean()
    keep_vars = prevalence[prevalence >= min_prevalence].index.tolist()
    
    print(f"[CHART] [Pre-filtering] 전체 {len(valid_vars)}개 중 -> {len(keep_vars)}개 선택됨 (기준: {min_prevalence*100}% 이상)")
    return keep_vars

# ----------------------------------------------------------------
# 0.1 Mann-Whitney U Test Helper 함수 정의
# ----------------------------------------------------------------
def filter_significant_microbiome(df, microbiome_vars, target_col='target', p_threshold=0.05, save_path=None):
    """
    Mann-Whitney U Test를 수행하여 통계적으로 유의미한 미생물만 선별
    결과는 엑셀 파일로 저장됨.
    """
    significant_vars = []
    results = []
    
    # 그룹 나누기
    group0 = df[df[target_col] == 0]
    group1 = df[df[target_col] == 1]
    
    print(f"\n[INFO] [Mann-Whitney U Test] P-value Threshold: {p_threshold}")
    print(f"   그룹 크기: sarcopenia(0)={len(group0)}명, normal(1)={len(group1)}명")
    
    for col in microbiome_vars:
        if col not in df.columns: continue
        
        # 데이터 추출 (결측치 제외)
        data0 = group0[col].dropna()
        data1 = group1[col].dropna()
        
        # 테스트 수행 (양측 검정)
        try:
            stat, p_val = stats.mannwhitneyu(data0, data1, alternative='two-sided')
            
            results.append({
                'Microbiome': col,
                'U-Statistic': stat,
                'P-value': p_val,
                'Significant': 'Yes' if p_val < p_threshold else 'No'
            })
            
            if p_val < p_threshold:
                significant_vars.append(col)
                
        except Exception as e:
            print(f"   [WARN] Error testing {col}: {e}")

    # 결과 저장 (Microbiome 시트에 검정에 사용한 변수 목록 포함)
    res_df = pd.DataFrame(results).sort_values(by='P-value')
    if save_path:
        with pd.ExcelWriter(save_path) as writer:
            res_df.round(4).to_excel(writer, sheet_name='Results', index=False)
            pd.DataFrame({'Variable': list(microbiome_vars)}).to_excel(writer, sheet_name='Microbiome', index=False)
        print(f"   [FILE] 통계 검정 결과 저장 완료: {os.path.basename(save_path)}")
        
    print(f"   [OK] {len(microbiome_vars)}개 중 {len(significant_vars)}개 선택됨 (P < {p_threshold})")
    if len(significant_vars) == 0 and len(microbiome_vars) > 0:
        print(f"   [WARN] [참고] 유의 변수 0개 → target 비율 확인: group0(sarcopenia)={len(group0)}명, group1(normal)={len(group1)}명")
    return significant_vars

# ==========================================
# 1. 설정 및 데이터 준비
# ==========================================
current_date = datetime.now().strftime("%Y%m%d")
date_suffix = f"{current_date}_final"
# GitHub 업로드를 위한 상대 경로 적용: 프로젝트 output/ 사용
base_output_dir = _resolve_base_output_dir()  # GitHub 업로드를 위한 상대 경로 적용
print(f"[DIR] 출력 루트(base_output_dir): {base_output_dir}")
# main 분석 완료 후 OR/OR.py · heatmap/spearman_heatmap.py 자동 실행 여부
RUN_OR_AND_SPEARMAN_HEATMAP = True
base_folder_name = f"{current_date}_123_Optimization_Run_DH18,p015,clincalC값"
output_dir = os.path.join(base_output_dir, base_folder_name)

# 중복 폴더 처리: (1), (2)... 붙이기
counter = 1
while os.path.exists(output_dir):
    output_dir = os.path.join(base_output_dir, f"{base_folder_name}_({counter})")
    counter += 1

os.makedirs(output_dir, exist_ok=True)
log_path = os.path.join(output_dir, "analysis_console.log")
start_print_logging(log_path)
print(f"[DIR] 결과 저장 폴더 생성: {output_dir}")
print(f"[LOG] 콘솔 로그 기록: {log_path}")

viz = Visualizer(save_dir=output_dir)

# ----------------------------------------------------------------
# 변수 리스트: src.shared_features 에서 import (외부 프로젝트 참조 제거)
# ----------------------------------------------------------------
# MICROBIOME_VARS / CLINICAL_VARS 는 상단 import 참조

# 데이터 로드 (더미 데이터 경로 설정: 원본 엑셀 로드 제거)
file_path = _resolve_merged_data_file()  # input/Data/Final/dummy_data.xlsx
try:
    df = pd.read_excel(file_path, sheet_name="Merged")
    print(f"[OK] 데이터 로드 성공 (더미 데이터): {file_path}")
except Exception as e:
    print(f"[ERROR] 더미 데이터 로드 실패: {file_path}")
    print(f"   오류: {e}")
    raise SystemExit(1)

# 타겟 생성: hand grip strength <18 kg → sarcopenia (0), ≥18 kg → normal (1)
df['target'] = (df['DH'] >= 18).astype(int)
y = df['target']
print(f"   [Target] sarcopenia(0): {(y==0).sum()}명, normal(1): {(y==1).sum()}명 (DH<18→0, DH≥18→1)")
X = df.drop(columns=['DH', 'target'])

clinic_cols = [c for c in CLINICAL_VARS if c in df.columns]

# [Step 0] 미생물 1차 필터링 (Prevalence)
print("\n--- [Step 0] Rare Microbiome Filtering (Prevalence) ---")
# 0.05 (5%) -> 0.01 (1%)로 완화하여 더 많은 변수를 포함시킴
micro_cols_step1 = filter_rare_microbiome(df, MICROBIOME_VARS, min_prevalence=0.01)

if not micro_cols_step1:
    print("[WARN] [Warning] 모든 미생물 변수가 필터링되었습니다! min_prevalence를 더 낮추거나 데이터를 확인하세요.")
    micro_cols = []
else:
    # [Step 0.5] 통계적 유의성 기반 2차 필터링 (Mann-Whitney U)
    print("\n--- [Step 0.5] Statistical Filtering (Mann-Whitney U) ---")
    # Mann-Whitney Test 엑셀 저장 (04_Excel 폴더에)
    excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(output_dir, "04_Excel")
    if not os.path.exists(excel_dir):
        os.makedirs(excel_dir, exist_ok=True)
    mw_save_path = os.path.join(excel_dir, "MannWhitney_Test_Results.xlsx")
    micro_cols = filter_significant_microbiome(df, micro_cols_step1, target_col='target',
                                               p_threshold=0.15, save_path=mw_save_path)

    if len(micro_cols) == 0:
        print("[ERROR] P-value 조건을 만족하는 변수가 하나도 없습니다. p_threshold를 높여보세요 (예: 0.2).")
        exit() # 더 이상 진행 불가
    else:
        print(f"[OK] 최종 모델에 투입될 미생물 변수 개수: {len(micro_cols)}개 (P < 0.15)")
        
        # GitHub: 배치 실행을 위해 AUTO_CONFIRM 기본값으로 자동 진행
        if AUTO_CONFIRM:
            print("> AUTO_CONFIRM=1 — 분석을 계속 진행합니다.")
        else:
            user_input = input("> 분석을 계속 진행하시겠습니까? (y/n): ").strip().lower()
            if user_input != 'y':
                print("[STOP] 사용자에 의해 분석이 중단되었습니다.")
                exit()


# ==========================================
# [추가] 전처리 확인용 그래프 (Figure_S1)
# ==========================================
# 만약 미생물 변수가 하나라도 남았다면 전처리 효과를 시각화합니다.
if micro_cols:
    print("\n--- [Step 0.5] Preprocessing Check (CLR) ---")
    clr_viz = CLRTransformer()
    X_micro_sample = df[micro_cols]
    X_micro_clr_sample = pd.DataFrame(clr_viz.fit_transform(X_micro_sample), columns=micro_cols)
    viz.plot_clr_effect(X_micro_sample, X_micro_clr_sample)
    
    # CLR 데이터 엑셀 저장 (04_Excel 폴더에)
    print("   > Saving CLR transformation data to Excel...")
    excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(output_dir, "04_Excel")
    if not os.path.exists(excel_dir):
        os.makedirs(excel_dir, exist_ok=True)
    
    clr_excel_path = os.path.join(excel_dir, "Figure_S1_CLR_Distribution.xlsx")
    with pd.ExcelWriter(clr_excel_path) as writer:
        # 원본 데이터 저장 (첫 4개 변수만 - 그래프에 표시된 변수들)
        X_micro_sample_display = X_micro_sample.iloc[:, :4].copy()
        X_micro_sample_display.round(6).to_excel(writer, sheet_name='Original_Data', index=False)
        
        # CLR 변환 데이터 저장 (첫 4개 변수만)
        X_micro_clr_sample_display = X_micro_clr_sample.iloc[:, :4].copy()
        X_micro_clr_sample_display.round(6).to_excel(writer, sheet_name='CLR_Transformed', index=False)
        
        # 전체 원본 데이터 저장
        X_micro_sample.round(6).to_excel(writer, sheet_name='All_Original_Data', index=False)
        
        # 전체 CLR 변환 데이터 저장
        X_micro_clr_sample.round(6).to_excel(writer, sheet_name='All_CLR_Transformed', index=False)
        
        # 변수 정보 저장
        variable_info = pd.DataFrame({
            'Variable_Index': range(len(micro_cols)),
            'Variable_Name': micro_cols,
            'Displayed_in_Graph': ['Yes' if i < 4 else 'No' for i in range(len(micro_cols))]
        })
        variable_info.to_excel(writer, sheet_name='Variable_Info', index=False)
    
    print(f"   [OK] CLR 데이터 저장 완료: {os.path.basename(clr_excel_path)}")
    print(f"      - Original_Data: 그래프에 표시된 첫 4개 변수 (원본)")
    print(f"      - CLR_Transformed: 그래프에 표시된 첫 4개 변수 (변환 후)")
    print(f"      - All_Original_Data: 전체 {len(micro_cols)}개 변수 (원본)")
    print(f"      - All_CLR_Transformed: 전체 {len(micro_cols)}개 변수 (변환 후)")
    print(f"      - Variable_Info: 변수 목록 및 그래프 표시 여부")


# ==============================================================================
# * [MAIN ANALYSIS] 전체 장내미생물 분석 파이프라인 실행
# ==============================================================================
# ==============================================================================
# * [MAIN ANALYSIS] 전체 장내미생물 분석 파이프라인 실행
# ==============================================================================
print("\n" + "="*60)
print("[RUN] [MAIN ANALYSIS] 전체 장내미생물 분석 시작")
print("="*60)

# 전체 미생물 변수로 분석 실행 (상위 폴더 하위에 01_Full_Microbiome으로 저장)
full_results = run_full_analysis_pipeline(
    df=df,
    y=y,
    micro_cols_to_use=micro_cols,
    clinic_cols=clinic_cols,
    output_dir_suffix="",
    analysis_name="Full_Microbiome",
    parent_output_dir=output_dir
)

# 결과 저장 (기존 코드와의 호환성을 위해)
best_c = full_results['best_c']
best_c_clinical = full_results['best_c_clinical']
excel_files_from_pipeline = full_results.get('excel_files', [])
# Visualizer는 상위 폴더(output_dir)를 base_dir로 사용하여 01_Preprocessing, 02_FeatureSelection 등에 저장
viz = Visualizer(save_dir=output_dir)

# Step 3–4는 run_full_analysis_pipeline에서 1회만 수행 (OOF 단일 루프, Table2·ROC_data 저장)
res_df = full_results.get('results', pd.DataFrame())
if res_df is None:
    res_df = pd.DataFrame()
fold_df = full_results.get('fold_scores', pd.DataFrame())
if fold_df is None:
    fold_df = pd.DataFrame()
best_models_predictions = full_results.get('best_models_predictions') or {}
best_models_names = full_results.get('best_models_names') or {}
all_models_predictions_by_set = full_results.get('all_models_predictions_by_set') or {}
best_auc_per_set = full_results.get('best_auc_per_set') or {}
step3_cv_meta = full_results.get('step3_cv_meta') or {}
excel_dir = os.path.join(full_results.get('output_dir', output_dir), '04_Excel')
os.makedirs(excel_dir, exist_ok=True)
auc_for_legend = {}
if not res_df.empty and best_models_predictions:
    for set_name in best_models_predictions.keys():
        model_name = best_models_names.get(set_name)
        if model_name is None:
            continue
        row = res_df[(res_df['Set'] == set_name) & (res_df['Model'] == model_name)]
        if not row.empty:
            auc_for_legend[set_name] = float(row.iloc[0]['AUROC (Mean)'])
if not auc_for_legend and best_auc_per_set:
    auc_for_legend = dict(best_auc_per_set)

# 엑셀 파일들을 상위 폴더(output_dir)로도 복사
if excel_files_from_pipeline:
    print(f"\n--- Copying Excel files to parent directory ---")
    for excel_file in excel_files_from_pipeline:
        if os.path.exists(excel_file):
            filename = os.path.basename(excel_file)
            parent_path = os.path.join(output_dir, filename)
            shutil.copy2(excel_file, parent_path)
            print(f"   [FILE] Copied: {filename}")

print(f"\n[OK] [MAIN ANALYSIS] 완료!")
print(f"   - Best C (Microbiome): {best_c}")
print(f"   - Best C (Clinical): {best_c_clinical}")
print(f"   - Output Directory: {output_dir}")

# ==============================================================================
# * [Step 1] Set B (Microbiome) 최적화: Data Leakage 완벽 차단
# ==============================================================================
# [참고] 위에서 이미 전체 분석이 완료되었지만, 기존 코드와의 호환성을 위해 유지
print("\n--- [Step 1] Microbiome Optimization (Finding Best C) ---")
print(" > Pipeline 내부에서 전처리(CLR)를 수행하여 Data Leakage를 방지합니다.")

# 탐색할 C 값 후보
c_values = [0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 3.0, 5.0, 10.0]
lasso_path_results = []

# 검증용 CV (5-Fold)
cv_opt = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# Set B 최적화를 위해 '미생물 데이터'만 추출 (전처리 되지 않은 Raw 데이터)
X_micro_raw = df[micro_cols]

# [참고] 이미 위에서 전체 분석이 완료되었지만, 기존 코드와의 호환성을 위해 유지
for c_val in c_values:
    # -------------------------------------------------------
    #  Leakage 방지 핵심: Pipeline 구성
    # -------------------------------------------------------
    # 전처리(CLR)와 학습(LASSO)을 하나의 파이프라인으로 묶습니다.
    # 이렇게 하면 CV가 돌 때, 'Training Fold'에서만 CLR 파라미터(기하평균)를 구하고
    # 'Test Fold'에 적용하므로 누수가 발생하지 않습니다.
    
    # 여기서는 변수 선택이 목적이므로 분류기 자체를 L1 LogisticRegression으로 씁니다.
    pipeline = Pipeline([
        ('preprocessor', CLRTransformer()), 
        ('classifier', LogisticRegression(
            penalty='l1', solver='liblinear', C=c_val, 
            random_state=42, class_weight='balanced', max_iter=5000
        ))
    ])
    
    # 1. 성능(AUC) 평가
    scores = cross_val_score(pipeline, X_micro_raw, y, cv=cv_opt, scoring='roc_auc')
    mean_auc = scores.mean()
    
    # 2. 선택된 변수 개수 확인
    # (참고: 변수 개수 카운팅을 위해 전체 데이터로 fit. 이는 평가 점수(AUC)에는 영향 없음)
    pipeline.fit(X_micro_raw, y)
    coefs = pipeline.named_steps['classifier'].coef_.flatten()
    n_features = np.sum(coefs != 0)
    
    lasso_path_results.append({
        'C_value': c_val,
        'Num_Features': n_features,
        'AUROC': mean_auc
    })
    print(f"   C={c_val:<5} -> Features={n_features:<3} | Test AUC={mean_auc:.3f}")

# 결과 시각화 및 최적값 선정
lasso_path_df = pd.DataFrame(lasso_path_results)
viz.plot_lasso_path(lasso_path_df)

# Best C 선택: AUC가 가장 높은 것 선택 (예전 방식 그대로)
best_row = lasso_path_df.loc[lasso_path_df['AUROC'].idxmax()]
best_c = best_row['C_value']

print(f"\n[OK] [Optimization Complete] Best C (Microbiome) = {best_c}")
print(f"   (이 C값을 사용하여 Set B와 Set C의 Feature Selection을 수행합니다.)")

# ==============================================================================
# * [Step 1.5] Set A (Clinical) 최적화: Clinical 변수에 적합한 C 찾기
# ==============================================================================
best_c_clinical = best_c  # 기본값은 미생물 Best C
if clinic_cols:
    print("\n--- [Step 1.5] Clinical Optimization (Finding Best C for Set A) ---")
    X_clinic_raw = df[clinic_cols]
    lasso_path_results_clinical = []
    
    for c_val in c_values:
        pipeline_clinical = Pipeline([
            ('preprocessor', RobustScaler()), 
            ('classifier', LogisticRegression(
                penalty='l1', solver='liblinear', C=c_val, 
                random_state=42, class_weight='balanced', max_iter=5000
            ))
        ])
        
        # 성능 평가
        scores_clinical = cross_val_score(pipeline_clinical, X_clinic_raw, y, cv=cv_opt, scoring='roc_auc')
        mean_auc_clinical = scores_clinical.mean()
        
        # 변수 개수 확인
        pipeline_clinical.fit(X_clinic_raw, y)
        coefs_clinical = pipeline_clinical.named_steps['classifier'].coef_.flatten()
        n_features_clinical = np.sum(coefs_clinical != 0)
        
        lasso_path_results_clinical.append({
            'C_value': c_val,
            'Num_Features': n_features_clinical,
            'AUROC': mean_auc_clinical
        })
        print(f"   C={c_val:<5} -> Features={n_features_clinical:<3} | Test AUC={mean_auc_clinical:.3f}")
    
    # Clinical 변수에 대한 Best C 선택
    lasso_path_df_clinical = pd.DataFrame(lasso_path_results_clinical)
    viz.plot_lasso_path(lasso_path_df_clinical, filename_suffix="Clinical")  # Clinical 변수에 대한 그래프 생성
    
    # Num_Features > 0인 C 중에서 최고 AUC 선택
    valid_clinical = lasso_path_df_clinical[lasso_path_df_clinical['Num_Features'] > 0]
    if len(valid_clinical) > 0:
        best_row_clinical = valid_clinical.loc[valid_clinical['AUROC'].idxmax()]
        best_c_clinical = best_row_clinical['C_value']
        print(f"\n[OK] [Clinical Optimization Complete] Best C (Clinical) = {best_c_clinical}")
        print(f"   - Selected Features: {int(best_row_clinical['Num_Features'])}")
        print(f"   - Test AUC: {best_row_clinical['AUROC']:.3f}")
        print(f"   (이 C값을 사용하여 Set A의 Feature Selection을 수행합니다.)")
    else:
        # 모든 C에서 변수가 선택되지 않으면 가장 큰 C 사용
        best_c_clinical = 10.0
        print(f"\n[WARN] [Clinical Optimization] 모든 C에서 변수가 선택되지 않아 C=10.0을 사용합니다.")
        print(f"   (이 C값을 사용하여 Set A의 Feature Selection을 수행합니다.)")
else:
    print("\n--- [Step 1.5] Clinical Optimization 건너뜀 (임상 변수 없음) ---")

# threshold: 예전 코드와 동일하게 'mean' 사용
# 단, Best C에서 변수가 선택되지 않을 경우에만 낮은 threshold 사용
threshold_val = 'mean'  # 예전 코드와 동일

# Best C에서 변수가 선택되는지 확인
pipeline_check = Pipeline([
    ('preprocessor', CLRTransformer()), 
    ('classifier', LogisticRegression(
        penalty='l1', solver='liblinear', C=best_c, 
        random_state=42, class_weight='balanced', max_iter=5000
    ))
])
pipeline_check.fit(X_micro_raw, y)
coefs_check = pipeline_check.named_steps['classifier'].coef_.flatten()
n_features_check = np.sum(coefs_check != 0)

# 변수가 선택되지 않으면 낮은 threshold 사용 (DH 23에서도 작동하도록)
if n_features_check == 0:
    print(f"   [WARN] Best C({best_c})에서 변수가 선택되지 않아 threshold를 1e-5로 조정합니다.")
    threshold_val = 1e-5
    
    # threshold 조정 후에도 변수가 선택되는지 재확인
    selector_test = get_lasso_selector(C=best_c, threshold=threshold_val)
    model_test = selector_test.estimator
    model_test.fit(X_micro_raw, y)
    coefs_test = model_test.coef_.flatten()
    n_features_test = np.sum(coefs_test != 0)
    
    # 여전히 변수가 선택되지 않으면 더 큰 C 값 사용
    if n_features_test == 0:
        print(f"   [WARN] threshold 조정 후에도 변수가 선택되지 않아 더 큰 C 값을 찾습니다.")
        # Features > 0인 C 값 중 가장 작은 것 사용
        valid_c = lasso_path_df[lasso_path_df['Num_Features'] > 0]
        if len(valid_c) > 0:
            best_c = valid_c.loc[valid_c['C_value'].idxmin(), 'C_value']
            threshold_val = 'mean'  # 더 큰 C이므로 'mean' 사용
            print(f"   [OK] C={best_c}로 변경합니다.")
        else:
            # 모든 C에서 변수가 선택되지 않으면 가장 큰 C 사용
            best_c = 10.0
            threshold_val = 1e-5
            print(f"   [WARN] 모든 C에서 변수가 선택되지 않아 C=10.0, threshold=1e-5를 사용합니다.")

# ==============================================================================
# * [Step 2] 시각화용: 전체 데이터 변수 중요도 (Feature Importance)
# ==============================================================================
print("\n--- [Step 2] Visualization of Selected Features (Set B vs Set C) ---")

# ---------------------------------------------------------
# 0. Overall (Integrated: Clinical + Microbiome) - Figure1_LASSO_Features.png
# ---------------------------------------------------------
# [복구] 사용자의 요청: 전체 데이터를 한번에 사용한 결과도 저장
print(" > Generating LASSO plot for Overall (Integrated)...")
scaler = RobustScaler() 
X_clinic_scaled = scaler.fit_transform(df[clinic_cols])
clr = CLRTransformer()
X_micro_clr = clr.fit_transform(df[micro_cols])

X_combined_viz = pd.concat([
    pd.DataFrame(X_clinic_scaled, columns=clinic_cols),
    pd.DataFrame(X_micro_clr, columns=micro_cols)
], axis=1)

selector = get_lasso_selector(C=best_c, threshold=threshold_val)
model_viz = selector.estimator
model_viz.fit(X_combined_viz, y)

# 기존 파일명으로 저장 (Figure1_LASSO_Features.png)
viz.plot_lasso_coefs(model_viz, X_combined_viz.columns, top_n=None, filename_suffix="")


# ---------------------------------------------------------
# 1. Set A (Clinical Only)
# ---------------------------------------------------------
lasso_df_a = pd.DataFrame()
if clinic_cols:
    print(" > Generating LASSO plot for Set A (Clinical)...")
    X_set_a = pd.DataFrame(X_clinic_scaled, columns=clinic_cols)
    
    # Set A에서 변수가 선택되는지 확인 (Clinical 변수에 최적화된 C 사용)
    selector_a = get_lasso_selector(C=best_c_clinical, threshold=threshold_val)
    model_a = selector_a.estimator
    model_a.fit(X_set_a, y)
    
    # 변수가 선택되지 않으면 threshold 조정 후에도 안 되면 C 값 증가
    coefs_a_check = model_a.coef_.flatten()
    n_features_a_check = np.sum(coefs_a_check != 0)
    threshold_a_step2 = threshold_val
    c_a_step2 = best_c_clinical
    
    if n_features_a_check == 0:
        print(f"   [WARN] Set A에서 변수가 선택되지 않아 threshold를 1e-5로 조정합니다.")
        threshold_a_step2 = 1e-5
        selector_a = get_lasso_selector(C=best_c_clinical, threshold=threshold_a_step2)
        model_a = selector_a.estimator
        model_a.fit(X_set_a, y)
        coefs_a_check = model_a.coef_.flatten()
        n_features_a_check = np.sum(coefs_a_check != 0)
        
        # threshold 조정 후에도 변수가 선택되지 않으면 C 값을 증가시킴
        if n_features_a_check == 0:
            print(f"   [WARN] threshold 조정 후에도 변수가 선택되지 않아 C 값을 증가시킵니다.")
            c_values_a = [0.5, 1.0, 3.0, 5.0, 10.0]
            for c_a in c_values_a:
                selector_a_test = get_lasso_selector(C=c_a, threshold='mean')
                model_a_test = selector_a_test.estimator
                model_a_test.fit(X_set_a, y)
                coefs_a_test = model_a_test.coef_.flatten()
                n_features_a_test = np.sum(coefs_a_test != 0)
                if n_features_a_test > 0:
                    c_a_step2 = c_a
                    threshold_a_step2 = 'mean'
                    selector_a = selector_a_test
                    model_a = model_a_test
                    print(f"   [OK] C={c_a_step2}에서 {n_features_a_test}개 변수 선택됨")
                    break
    
    viz.plot_lasso_coefs(model_a, X_set_a.columns, top_n=None, filename_suffix="SetA")
    
    if hasattr(model_a, 'coef_'):
        coefs_a = model_a.coef_.flatten()
        lasso_df_a = pd.DataFrame({
            'Feature': X_set_a.columns,
            'Coefficient': coefs_a,
            'Abs_Coefficient': np.abs(coefs_a)
        })
        lasso_df_a = lasso_df_a[lasso_df_a['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)
        if len(lasso_df_a) > 0:
            print(f"   [OK] Set A에서 {len(lasso_df_a)}개 변수 선택됨")
else:
    print(" [WARN] 임상 변수(clinic_cols)가 없어 Set A LASSO를 건너뜁니다.")


# ---------------------------------------------------------
# 2. Set B (Microbiome Only)
# ---------------------------------------------------------
# ---------------------------------------------------------
# 2. Set B (Microbiome Only)
# ---------------------------------------------------------
print(" > Generating LASSO plot for Set B (Microbiome)...")
# 위에서 변환한 X_micro_clr 재사용 가능하지만, 명시적으로 다시 구성
X_set_b = pd.DataFrame(X_micro_clr, columns=micro_cols)

selector_b = get_lasso_selector(C=best_c, threshold=threshold_val)
model_b = selector_b.estimator
model_b.fit(X_set_b, y)

# 시각화 (Set B) -> Figure1_LASSO_Features_SetB.png
viz.plot_lasso_coefs(model_b, X_set_b.columns, top_n=None, filename_suffix="SetB")

# 계수 추출 (Set B)
lasso_df_b = pd.DataFrame()
if hasattr(model_b, 'coef_'):
    coefs_b = model_b.coef_.flatten()
    lasso_df_b = pd.DataFrame({
        'Feature': X_set_b.columns,
        'Coefficient': coefs_b,
        'Abs_Coefficient': np.abs(coefs_b)
    })
    lasso_df_b = lasso_df_b[lasso_df_b['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)

# ---------------------------------------------------------
# 3. Set C (Integrated: Clinical + Microbiome)
# ---------------------------------------------------------
print(" > Generating LASSO plot for Set C (Integrated)...")
# X_combined_viz와 동일하지만, 명시적으로 구성
X_set_c = pd.concat([
    pd.DataFrame(X_clinic_scaled, columns=clinic_cols),
    pd.DataFrame(X_micro_clr, columns=micro_cols)
], axis=1)

# Figure1 Set C: best_c 기준 LASSO (Step 3는 별도로 max(C) 사용; SHAP은 Figure1 변수 목록에 맞춤)
selector_c = get_lasso_selector(C=best_c, threshold=threshold_val)
model_c = selector_c.estimator
model_c.fit(X_set_c, y)

# 시각화 (Set C) -> Figure1_LASSO_Features_SetC.png
viz.plot_lasso_coefs(model_c, X_set_c.columns, top_n=None, filename_suffix="SetC")

# 계수 추출 (Set C)
lasso_df_c = pd.DataFrame()
if hasattr(model_c, 'coef_'):
    coefs_c = model_c.coef_.flatten()
    lasso_df_c = pd.DataFrame({
        'Feature': X_set_c.columns,
        'Coefficient': coefs_c,
        'Abs_Coefficient': np.abs(coefs_c)
    })
    lasso_df_c = lasso_df_c[lasso_df_c['Coefficient'] != 0].sort_values(by='Abs_Coefficient', ascending=False)


# ---------------------------------------------------------
# 4. 엑셀 저장 (04_Excel 폴더에, figure 이름으로)
# ---------------------------------------------------------
# 각 Set별로 별도 엑셀 파일 생성
excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(output_dir, "04_Excel")
if not os.path.exists(excel_dir):
    os.makedirs(excel_dir, exist_ok=True)

# SetA 엑셀 저장 (SetA 시트에 사용 변수 목록 포함)
if not lasso_df_a.empty:
    lasso_excel_a = os.path.join(excel_dir, "Figure1_LASSO_Features_SetA.xlsx")
    with pd.ExcelWriter(lasso_excel_a) as writer:
        lasso_df_a_rounded = lasso_df_a.copy()
        numeric_cols = lasso_df_a_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_a_rounded[numeric_cols] = lasso_df_a_rounded[numeric_cols].round(4)
        lasso_df_a_rounded.to_excel(writer, sheet_name='SetA_Clinical', index=False)
        pd.DataFrame({'Variable': lasso_df_a['Feature'].tolist()}).to_excel(writer, sheet_name='SetA', index=False)
    print(f"  [Output] SetA LASSO 엑셀 저장 완료: {os.path.basename(lasso_excel_a)}")
    # 그래프 이미지 삽입
    add_lasso_features_image_to_excel(lasso_excel_a, "SetA")

# SetB 엑셀 저장 (SetB 시트에 사용 변수 목록 포함)
if not lasso_df_b.empty:
    lasso_excel_b = os.path.join(excel_dir, "Figure1_LASSO_Features_SetB.xlsx")
    with pd.ExcelWriter(lasso_excel_b) as writer:
        lasso_df_b_rounded = lasso_df_b.copy()
        numeric_cols = lasso_df_b_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_b_rounded[numeric_cols] = lasso_df_b_rounded[numeric_cols].round(4)
        lasso_df_b_rounded.to_excel(writer, sheet_name='SetB_Microbiome', index=False)
        pd.DataFrame({'Variable': lasso_df_b['Feature'].tolist()}).to_excel(writer, sheet_name='SetB', index=False)
    print(f"  [Output] SetB LASSO 엑셀 저장 완료: {os.path.basename(lasso_excel_b)}")
    # 그래프 이미지 삽입
    add_lasso_features_image_to_excel(lasso_excel_b, "SetB")

# SetC 엑셀 저장 (SetC 시트에 통합 변수 목록 포함)
if not lasso_df_c.empty:
    lasso_excel_c = os.path.join(excel_dir, "Figure1_LASSO_Features_SetC.xlsx")
    with pd.ExcelWriter(lasso_excel_c) as writer:
        lasso_df_c_rounded = lasso_df_c.copy()
        numeric_cols = lasso_df_c_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_c_rounded[numeric_cols] = lasso_df_c_rounded[numeric_cols].round(4)
        lasso_df_c_rounded.to_excel(writer, sheet_name='SetC_Integrated_All', index=False)
        pd.DataFrame({'Variable': lasso_df_c['Feature'].tolist()}).to_excel(writer, sheet_name='SetC', index=False)
        
        if clinic_cols:
            c_clinical = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(clinic_cols)]
            if not c_clinical.empty:
                c_clinical.to_excel(writer, sheet_name='SetC_Clinical', index=False)
        
        c_micro = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(micro_cols)]
        if not c_micro.empty:
            c_micro.to_excel(writer, sheet_name='SetC_Microbiome', index=False)
    print(f"  [Output] SetC LASSO 엑셀 저장 완료: {os.path.basename(lasso_excel_c)}")
    # 그래프 이미지 삽입 (SetC_Integrated_All 시트 기준)
    add_lasso_features_image_to_excel(lasso_excel_c, "SetC")

# 기존 통합 엑셀 파일 생성 (하위 호환성)
lasso_excel_filename = f"LASSO_Selected_Features_Coefficients_{date_suffix}.xlsx"
lasso_save_path = os.path.join(excel_dir, lasso_excel_filename)

with pd.ExcelWriter(lasso_save_path) as writer:
    if not lasso_df_a.empty:
        # 모든 숫자 컬럼에 round(4) 적용
        lasso_df_a_rounded = lasso_df_a.copy()
        numeric_cols = lasso_df_a_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_a_rounded[numeric_cols] = lasso_df_a_rounded[numeric_cols].round(4)
        lasso_df_a_rounded.to_excel(writer, sheet_name='SetA_Clinical', index=False)
    
    # Set B 결과
    if not lasso_df_b.empty:
        lasso_df_b_rounded = lasso_df_b.copy()
        numeric_cols = lasso_df_b_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_b_rounded[numeric_cols] = lasso_df_b_rounded[numeric_cols].round(4)
        lasso_df_b_rounded.to_excel(writer, sheet_name='SetB_Microbiome', index=False)
    
    # Set C 결과 (전체)
    if not lasso_df_c.empty:
        lasso_df_c_rounded = lasso_df_c.copy()
        numeric_cols = lasso_df_c_rounded.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            lasso_df_c_rounded[numeric_cols] = lasso_df_c_rounded[numeric_cols].round(4)
        lasso_df_c_rounded.to_excel(writer, sheet_name='SetC_Integrated_All', index=False)
        
        # Set C (Clinical Only)
        c_clinical = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(clinic_cols)]
        if not c_clinical.empty:
            c_clinical.to_excel(writer, sheet_name='SetC_Clinical', index=False)
            
        # Set C (Microbiome Only)
        c_micro = lasso_df_c_rounded[lasso_df_c_rounded['Feature'].isin(micro_cols)]
        if not c_micro.empty:
            c_micro.to_excel(writer, sheet_name='SetC_Microbiome', index=False)

print(f"  [Output] LASSO 중요 변수 계수 엑셀 저장 완료: {lasso_excel_filename}")


# ==============================================================================
# [Step 3–4] run_full_analysis_pipeline()에서 이미 수행 (중복 실행 없음)
#   - 5-fold OOF 단일 루프, Table2, ROC Figure, ROC_data/*.pkl·json
# ==============================================================================
print("\n--- [Step 3–4] (pipeline 완료) Table2·ROC·재현 데이터는 run_full_analysis_pipeline 결과 사용 ---")

# Venn·LASSO 비교 등 후속 Step용 전처리기
preprocessors = {
    "Set_A (Clinical)": ColumnTransformer([
        ('num', RobustScaler(), clinic_cols)
    ]),
    "Set_B (Microbiome)": ColumnTransformer([
        ('micro', CLRTransformer(), micro_cols)
    ]),
    "Set_C (Integrated)": ColumnTransformer([
        ('num', RobustScaler(), clinic_cols),
        ('micro', CLRTransformer(), micro_cols)
    ])
}

# ==========================================
# [Step 5] Statistical Significance Test (P-value) - Slope Chart 그리기 전에 먼저 계산
#   사용 검정: Paired t-test (ttest_rel), alternative='less' → 왼쪽 Set이 C보다 유의미하게 낮은지 (즉 C가 더 좋은지)
# ==========================================
print("\n--- [Step 5] Calculating P-value (Set A vs Set C, Set B vs Set C) ---")

target_models = res_df['Model'].unique() if not res_df.empty else []
p_value_results = []   # Set A vs Set C
p_value_results_BvC = []  # Set B vs Set C

# fold_df는 Step 4에서 이미 생성됨
for model_name in target_models:
    # Set A의 5개 점수 가져오기
    scores_A = fold_df[(fold_df['Set'] == 'Set_A (Clinical)') & 
                       (fold_df['Model'] == model_name)]['AUROC'].values
    # Set C의 5개 점수 가져오기
    scores_C = fold_df[(fold_df['Set'] == 'Set_C (Integrated)') & 
                       (fold_df['Model'] == model_name)]['AUROC'].values
    # Set B의 5개 점수 가져오기
    scores_B = fold_df[(fold_df['Set'] == 'Set_B (Microbiome)') & 
                       (fold_df['Model'] == model_name)]['AUROC'].values

    # Set A vs Set C: 대응표본 t-검정 (Paired t-test), alternative='less' → A < C 인지 검정
    if len(scores_A) == len(scores_C) and len(scores_A) > 0:
        t_stat, p_val = stats.ttest_rel(scores_A, scores_C, alternative='less')
        p_value_results.append({
            'Model': model_name,
            'Mean_AUC_A': scores_A.mean(),
            'Mean_AUC_C': scores_C.mean(),
            'P-value': p_val,
            'Significant': 'Yes' if p_val < 0.05 else 'No'
        })

    # Set B vs Set C: 대응표본 t-검정 (Paired t-test), alternative='less' → B < C 인지 검정
    if len(scores_B) == len(scores_C) and len(scores_B) > 0:
        t_stat_bc, p_val_bc = stats.ttest_rel(scores_B, scores_C, alternative='less')
        p_value_results_BvC.append({
            'Model': model_name,
            'Mean_AUC_B': scores_B.mean(),
            'Mean_AUC_C': scores_C.mean(),
            'P-value': p_val_bc,
            'Significant': 'Yes' if p_val_bc < 0.05 else 'No'
        })

# 결과 출력 및 저장 (한 엑셀 파일에 시트 2개)
p_val_df = pd.DataFrame(p_value_results) if p_value_results else pd.DataFrame()
p_val_df_BvC = pd.DataFrame(p_value_results_BvC) if p_value_results_BvC else pd.DataFrame()

p_val_excel_path = os.path.join(excel_dir, "Statistical_Significance_P_values.xlsx")
with pd.ExcelWriter(p_val_excel_path, engine='openpyxl') as writer:
    if not p_val_df.empty:
        p_val_df.round(4).to_excel(writer, sheet_name='Set A vs Set C', index=False)
        print("\n[Set A vs Set C] P-value (Paired t-test, alternative='less'):")
        print(p_val_df)
    if not p_val_df_BvC.empty:
        p_val_df_BvC.round(4).to_excel(writer, sheet_name='Set B vs Set C', index=False)
        print("\n[Set B vs Set C] P-value (Paired t-test, alternative='less'):")
        print(p_val_df_BvC)
if not p_val_df.empty or not p_val_df_BvC.empty:
    print("\n[OK] P-value 계산 완료! 'Statistical_Significance_P_values.xlsx' (시트: Set A vs Set C, Set B vs Set C)")

# Charts: slope/bar/ROC/DCA/CM/PCA는 pipeline에서 이미 생성. 여기서는 Set B vs C slope만 추가.
if not res_df.empty and not p_val_df_BvC.empty:
    viz.plot_slope_chart(
        res_df,
        p_value_df=p_val_df_BvC,
        col_left='Mean_AUC_B',
        col_right='Mean_AUC_C',
        left_label='Set B',
        right_label='Set C',
        title='Performance Change from Set B to Set C',
        filename_suffix='_SetB_vs_SetC',
    )

if best_models_predictions:
    probs_dict = {name: preds for name, preds in best_models_predictions.items()}
    if probs_dict:
        _excel_dir = viz._get_excel_dir() if hasattr(viz, '_get_excel_dir') else os.path.join(output_dir, "04_Excel")
        os.makedirs(_excel_dir, exist_ok=True)
        # 캘리브레이션 결과(빈별 통계 등) 저장
        calib_excel_path = os.path.join(_excel_dir, "Calibration_Data.xlsx")
        viz.plot_calibration(y, probs_dict, n_bins=10, save_excel_path=calib_excel_path, filename_suffix="Step5.5")
        # 캘리브레이션 입력 데이터 저장 (test.py에서 불러서 plot_calibration 재실행 가능)
        calib_input_path = os.path.join(_excel_dir, "Predictions_For_Calibration.xlsx")
        _calib_df = pd.DataFrame({"y_true": np.array(y).astype(float)})
        for _name, _preds in probs_dict.items():
            _col_name = _name.replace("Set_", "Set ") if _name.startswith("Set_") else _name
            _calib_df[_col_name] = np.array(_preds).astype(float)
        _calib_df.to_excel(calib_input_path, index=False)
        print(f"[OK] 캘리브레이션 입력 데이터 저장: {os.path.basename(calib_input_path)}")

    # NRI: 필요 입력 = y_true, 기준모델 확률(y_pred_ref), 신규모델 확률(y_pred_new), cutoff(기본 0.5)
    # - plot_nri_summary: NRI_Comparison.xlsx (Comparison, Cutoff, Total_NRI, NRI_Event, NRI_Nonevent)
    # - plot_nri_scatter: y_true, Set B 확률, Set C 확률 → Predictions_For_NRI_Scatter.xlsx 로 저장
    nri_results = []
    if 'Set_B (Microbiome)' in best_models_predictions and 'Set_C (Integrated)' in best_models_predictions:
        total_nri, nri_event, nri_nonevent = calculate_nri(
            y_true=y,
            y_pred_ref=best_models_predictions['Set_B (Microbiome)'],
            y_pred_new=best_models_predictions['Set_C (Integrated)'],
            cutoff=0.5
        )
        nri_results.append({
            'Comparison': 'Set B vs Set C',
            'Cutoff': 0.5,
            'Total_NRI': total_nri,
            'NRI_Event': nri_event,
            'NRI_Nonevent': nri_nonevent
        })

    if 'Set_A (Clinical)' in best_models_predictions and 'Set_C (Integrated)' in best_models_predictions:
        total_nri_ac, nri_event_ac, nri_nonevent_ac = calculate_nri(
            y_true=y,
            y_pred_ref=best_models_predictions['Set_A (Clinical)'],
            y_pred_new=best_models_predictions['Set_C (Integrated)'],
            cutoff=0.5
        )
        nri_results.append({
            'Comparison': 'Set A vs Set C',
            'Cutoff': 0.5,
            'Total_NRI': total_nri_ac,
            'NRI_Event': nri_event_ac,
            'NRI_Nonevent': nri_nonevent_ac
        })
    
    if nri_results:
        nri_df = pd.DataFrame(nri_results)
        nri_path = os.path.join(excel_dir, "NRI_Comparison.xlsx")
        nri_df.round(4).to_excel(nri_path, index=False)
        print(f"[OK] NRI 결과 저장 완료: {os.path.basename(nri_path)}")
        viz.plot_nri_summary(nri_df, filename_suffix="Step5.5")
        if 'Set_B (Microbiome)' in best_models_predictions and 'Set_C (Integrated)' in best_models_predictions:
            viz.plot_nri_scatter(y, best_models_predictions['Set_B (Microbiome)'],
                                 best_models_predictions['Set_C (Integrated)'], cutoff=0.5,
                                 filename_suffix="Step5.5")
            # NRI 산점도 입력 데이터 저장 (test.py에서 불러서 plot_nri_scatter 재실행 가능)
            nri_scatter_path = os.path.join(excel_dir, "Predictions_For_NRI_Scatter.xlsx")
            _nri_scatter_df = pd.DataFrame({
                "y_true": np.array(y).astype(float),
                "Set B (Microbiome)": np.array(best_models_predictions['Set_B (Microbiome)']).astype(float),
                "Set C (Integrated)": np.array(best_models_predictions['Set_C (Integrated)']).astype(float),
            })
            _nri_scatter_df.to_excel(nri_scatter_path, index=False)
            print(f"[OK] NRI 산점도 입력 데이터 저장: {os.path.basename(nri_scatter_path)}")

    # IDI: 필요 입력 = y_true, y_pred_ref, y_pred_new (NRI와 동일 → Predictions_For_NRI_Scatter.xlsx 재사용 가능)
    # 결과: IDI_Comparison.xlsx (Comparison, IDI, Relative_IDI)
    idi_results = []
    if 'Set_B (Microbiome)' in best_models_predictions and 'Set_C (Integrated)' in best_models_predictions:
        idi_bc, ridi_bc = calculate_idi(y, best_models_predictions['Set_B (Microbiome)'], best_models_predictions['Set_C (Integrated)'])
        idi_results.append({'Comparison': 'Set B vs Set C', 'IDI': idi_bc, 'Relative_IDI': ridi_bc})
    if 'Set_A (Clinical)' in best_models_predictions and 'Set_C (Integrated)' in best_models_predictions:
        idi_ac, ridi_ac = calculate_idi(y, best_models_predictions['Set_A (Clinical)'], best_models_predictions['Set_C (Integrated)'])
        idi_results.append({'Comparison': 'Set A vs Set C', 'IDI': idi_ac, 'Relative_IDI': ridi_ac})
    if idi_results:
        idi_df = pd.DataFrame(idi_results)
        idi_path = os.path.join(excel_dir, "IDI_Comparison.xlsx")
        idi_df.round(6).to_excel(idi_path, index=False)
        print(f"[OK] IDI 결과 저장 완료: {os.path.basename(idi_path)}")
        viz.plot_idi_summary(idi_df, filename_suffix="Step5.5")

    radar_metrics = {}
    if 'Set_A (Clinical)' in best_models_predictions:
        radar_metrics['Set A (Clinical)'] = get_radar_metrics(y, best_models_predictions['Set_A (Clinical)'])
    if 'Set_B (Microbiome)' in best_models_predictions:
        radar_metrics['Set B (Microbiome)'] = get_radar_metrics(y, best_models_predictions['Set_B (Microbiome)'])
    if 'Set_C (Integrated)' in best_models_predictions:
        radar_metrics['Set C (Integrated)'] = get_radar_metrics(y, best_models_predictions['Set_C (Integrated)'])
    if radar_metrics:
        viz.plot_radar(radar_metrics, title="Holistic Model Performance Radar")
else:
    print("[WARN] [Warning] 예측값이 없어 ROC/DCA를 생성할 수 없습니다.")

# [추가] 벤 다이어그램 그리기 (MWU vs LASSO 비교)
# Mann-Whitney U Test로 선별된 미생물(Step 0.5)과 최종 LASSO 모델이 선택한 미생물의 관계를 보여줍니다.

print("\n--- [Step 4.5] Venn Diagram (MWU vs LASSO) ---")

# 1. MWU로 선택된 변수 (Step 0.5 결과)
set_mwu = set(micro_cols)
print(f"   > MWU Selected (Step 0.5): {len(set_mwu)} features")

# 1-1. LASSO Set A (Clinical Only)
set_lasso_a = set()
if "Set_A (Clinical)" in preprocessors and clinic_cols:
    print(f"   > Extracting LASSO selected features for Set_A...")
    threshold_a_venn = threshold_val
    pipeline = Pipeline([
        ('preprocessor', preprocessors["Set_A (Clinical)"]),
        ('selector', get_lasso_selector(C=best_c_clinical, threshold=threshold_a_venn))
    ])
    try:
        pipeline.fit(X, y)
        selector = pipeline.named_steps['selector']
        model = selector.estimator_
        if hasattr(model, 'coef_'):
            coefs = model.coef_.flatten()
            mask = coefs != 0
            selected_names = np.array(clinic_cols)[mask]
            set_lasso_a = set(selected_names)
            
            # Set A에서 변수가 선택되지 않으면 threshold 조정 후에도 안 되면 C 값 증가
            if len(set_lasso_a) == 0:
                print(f"     [WARN] Set A에서 변수가 선택되지 않아 threshold를 1e-5로 조정합니다.")
                threshold_a_venn = 1e-5
                pipeline = Pipeline([
                    ('preprocessor', preprocessors["Set_A (Clinical)"]),
                    ('selector', get_lasso_selector(C=best_c_clinical, threshold=threshold_a_venn))
                ])
                pipeline.fit(X, y)
                selector = pipeline.named_steps['selector']
                model = selector.estimator_
                coefs = model.coef_.flatten()
                mask = coefs != 0
                selected_names = np.array(clinic_cols)[mask]
                set_lasso_a = set(selected_names)
                
                # threshold 조정 후에도 변수가 선택되지 않으면 C 값을 증가시킴
                if len(set_lasso_a) == 0:
                    print(f"     [WARN] threshold 조정 후에도 변수가 선택되지 않아 C 값을 증가시킵니다.")
                    # Clinical 변수에 적합한 C 값 찾기 (더 큰 C 값 시도)
                    c_values_a = [0.5, 1.0, 3.0, 5.0, 10.0]
                    for c_a in c_values_a:
                        pipeline_a = Pipeline([
                            ('preprocessor', preprocessors["Set_A (Clinical)"]),
                            ('selector', get_lasso_selector(C=c_a, threshold='mean'))
                        ])
                        pipeline_a.fit(X, y)
                        selector_a = pipeline_a.named_steps['selector']
                        model_a = selector_a.estimator_
                        coefs_a = model_a.coef_.flatten()
                        mask_a = coefs_a != 0
                        selected_names_a = np.array(clinic_cols)[mask_a]
                        if len(selected_names_a) > 0:
                            set_lasso_a = set(selected_names_a)
                            print(f"     [OK] C={c_a}에서 {len(set_lasso_a)}개 변수 선택됨")
                            break
            
            print(f"     Set A Selected: {len(set_lasso_a)} features")
    except Exception as e:
        print(f"     [ERROR] Error (Set A): {e}")

# 2. LASSO로 선택된 변수 추출 (Set B: Microbiome Only)
set_lasso_b = set()
if "Set_B (Microbiome)" in preprocessors:
    print(f"   > Extracting LASSO selected features for Set_B...")
    pipeline = Pipeline([
        ('preprocessor', preprocessors["Set_B (Microbiome)"]),
        ('selector', get_lasso_selector(C=best_c, threshold=threshold_val))
    ])
    try:
        pipeline.fit(X, y)
        selector = pipeline.named_steps['selector']
        model = selector.estimator_
        if hasattr(model, 'coef_'):
            coefs = model.coef_.flatten()
            mask = coefs != 0
            selected_names = np.array(micro_cols)[mask]
            set_lasso_b = set(selected_names)
            print(f"     Set B Selected: {len(set_lasso_b)} features")
    except Exception as e:
        print(f"     [ERROR] Error (Set B): {e}")

# 3. LASSO로 선택된 변수 추출 (Set C: Integrated -> Clinical/Microbiome 구분)
set_lasso_c_micro = set()
set_lasso_c_clinic = set()
if "Set_C (Integrated)" in preprocessors:
    print(f"   > Extracting LASSO selected features for Set_C...")
    # Set C는 Clinical + Microbiome 통합이므로 두 C 값 중 더 큰 값 사용
    best_c_integrated = max(best_c_clinical, best_c)
    pipeline = Pipeline([
        ('preprocessor', preprocessors["Set_C (Integrated)"]),
        ('selector', get_lasso_selector(C=best_c_integrated, threshold=threshold_val))
    ])
    try:
        pipeline.fit(X, y)
        selector = pipeline.named_steps['selector']
        model = selector.estimator_
        if hasattr(model, 'coef_'):
            coefs = model.coef_.flatten()
            mask = coefs != 0
            # Set C의 변수 순서는 Clinical + Microbiome 임
            all_features = clinic_cols + micro_cols
            selected_all = np.array(all_features)[mask]
            
            # 임상 / 미생물 변수 분리
            set_lasso_c_clinic = set(selected_all) & set(clinic_cols)
            set_lasso_c_micro = set(selected_all) & set(micro_cols)
            print(f"     Set C Selected (Clinical): {len(set_lasso_c_clinic)} features")
            print(f"     Set C Selected (Microbiome): {len(set_lasso_c_micro)} features")
    except Exception as e:
        print(f"     [ERROR] Error (Set C): {e}")

# 4. 벤 다이어그램 및 교집합 시각화/저장
overlap_sheets = {}

if set_mwu:
    viz.plot_venn_diagram(list(set_mwu), list(set_lasso_b), list(set_lasso_c_micro),
                          set_labels=('MWU', 'LASSO (Set B)', 'LASSO (Set C Microbiome)'),
                          filename_suffix="MWU_vs_LASSO")
    overlap_all = set_mwu & set_lasso_b & set_lasso_c_micro
    print(f"   Overlap (All 3): {len(overlap_all)} features")
    overlap_sheets['Common_All_3'] = pd.DataFrame({'Common_All': list(overlap_all)})
    overlap_sheets['MWU_and_SetB'] = pd.DataFrame({'MWU_and_SetB': list(set_mwu & set_lasso_b)})
    overlap_sheets['MWU_and_SetC (Micro)'] = pd.DataFrame({'MWU_and_SetC': list(set_mwu & set_lasso_c_micro)})
    overlap_sheets['SetB_and_SetC (Micro)'] = pd.DataFrame({'SetB_and_SetC': list(set_lasso_b & set_lasso_c_micro)})
else:
    print("   [WARN] MWU 선택 변수가 없어 벤 다이어그램을 그릴 수 없습니다.")

# Set A vs Set C (Clinical)
overlap_ac = set_lasso_a & set_lasso_c_clinic if set_lasso_a and set_lasso_c_clinic else set()
if set_lasso_a and set_lasso_c_clinic:
    viz.plot_venn_diagram(list(set_lasso_a), list(set_lasso_c_clinic), None,
                          set_labels=('LASSO Set A (Clinical)', 'LASSO Set C (Clinical)'),
                          filename_suffix="SetA_vs_SetC")
    print(f"   Overlap (Set A & Set C Clinical): {len(overlap_ac)} features")
else:
    print("   [WARN] Set A 또는 Set C (Clinical) 선택 변수가 없어 교집합을 생성할 수 없습니다.")

# Set B vs Set C (Microbiome)
overlap_bc = set_lasso_b & set_lasso_c_micro if set_lasso_b and set_lasso_c_micro else set()
if set_lasso_b and set_lasso_c_micro:
    viz.plot_venn_diagram(list(set_lasso_b), list(set_lasso_c_micro), None,
                          set_labels=('LASSO Set B (Microbiome)', 'LASSO Set C (Microbiome)'),
                          filename_suffix="SetB_vs_SetC")
    print(f"   Overlap (Set B & Set C Microbiome): {len(overlap_bc)} features")
    if len(overlap_bc) > 0:
        print(f"\n   [CHART] 교집합 장내미생물 변수: {len(overlap_bc)}개")
        print(f"   [CHART] 전체 미생물 변수: {len(micro_cols)}개")
        print(f"   ℹ  교집합 변수로 별도 분석은 수행하지 않습니다.")
    else:
        print("   [WARN] 교집합 변수가 없습니다.")
else:
    print("   [WARN] Set B 또는 Set C (Microbiome) 선택 변수가 없어 교집합을 생성할 수 없습니다.")

if overlap_ac:
    overlap_sheets['SetA_and_SetC (Clinical)'] = pd.DataFrame({'SetA_and_SetC': list(overlap_ac)})
if overlap_bc:
    overlap_sheets['SetB_and_SetC (Micro)'] = pd.DataFrame({'SetB_and_SetC': list(overlap_bc)})

# 별도 시트: MWU, SetA, SetB, SetC(통합), All_Used_Variables (test.py에서 이 엑셀만으로 Venn 그리기 가능)
overlap_sheets['MWU'] = pd.DataFrame({'MWU': list(set_mwu) if set_mwu else []})
overlap_sheets['SetA'] = pd.DataFrame({'SetA': list(set_lasso_a) if set_lasso_a else []})
overlap_sheets['SetB'] = pd.DataFrame({'SetB': list(set_lasso_b) if set_lasso_b else []})
set_c_all_list = sorted((set_lasso_c_clinic or set()) | (set_lasso_c_micro or set()))
overlap_sheets['SetC'] = pd.DataFrame({'SetC': set_c_all_list})
all_used_list = sorted((set_mwu or set()) | (set_lasso_a or set()) | (set_lasso_b or set())
                    | (set_lasso_c_clinic or set()) | (set_lasso_c_micro or set()))
overlap_sheets['All_Used_Variables'] = pd.DataFrame({'All_Used_Variables': all_used_list})

# 엑셀 저장 (04_Excel)
os.makedirs(excel_dir, exist_ok=True)
overlap_save_path = os.path.join(excel_dir, "Figure_Venn_Diagram_MWU_vs_LASSO.xlsx")
with pd.ExcelWriter(overlap_save_path) as writer:
    for sheet_name, df_sheet in overlap_sheets.items():
        safe_sheet_name = sheet_name if len(sheet_name) <= 31 else sheet_name[:31]
        numeric_cols = df_sheet.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 0:
            df_sheet = df_sheet.copy()
            df_sheet[numeric_cols] = df_sheet[numeric_cols].round(4)
        df_sheet.to_excel(writer, sheet_name=safe_sheet_name, index=False)
print(f"   [FILE] 벤 다이어그램 엑셀 저장 완료: {os.path.basename(overlap_save_path)}")
print(f"      - 시트: MWU, SetA, SetB, SetC, All_Used_Variables + 교집합 시트")





# ==========================================
# [Step 5.5] Bootstrap 검정 (중첩 모델 비교) — 검정·저장·시각화는 visualization.run_bootstrap_comparison 에서 수행
# ==========================================
if ENABLE_BOOTSTRAP:
    print("\n--- [Step 5.5] Bootstrap Test (Nested Model Comparison) ---")
    print(" > Paired Bootstrap을 사용하여 모델 간 AUC 차이를 검정합니다.")
    viz.run_bootstrap_comparison(
        y_true=y,
        predictions_dict=best_models_predictions,
        excel_save_dir=excel_dir,
        filename_suffix="Step5.5",
    )
else:
    print("\n--- [Step 5.5] Bootstrap Test ---")
    print(" > ENABLE_BOOTSTRAP=False 이므로 Bootstrap 검정을 건너뜁니다.")

if RUN_OR_AND_SPEARMAN_HEATMAP:
    print("\n--- [보조] OR 분석 · Spearman DH 히트맵 (OR/OR.py, heatmap/spearman_heatmap.py) ---")
    run_or_and_spearman_heatmap_scripts(file_path)

try:
    from src.debug_roc_trace import write_trace_bundle

    _p = write_trace_bundle(
        output_dir,
        "main_p",
        merged_path=file_path,
        df=df,
        y=y,
        micro_cols=micro_cols,
        clinic_cols=clinic_cols,
        full_results=full_results,
        best_c=best_c,
        best_c_clinical=best_c_clinical,
        res_df=res_df,
        fold_df=fold_df,
        best_models_predictions=best_models_predictions,
        best_models_names=best_models_names,
        auc_for_legend=globals().get("auc_for_legend"),
    )
    print(f"  [debug_roc_trace] 저장: {_p}")
except Exception as _e_roc_dbg_w:
    print(f"  [debug_roc_trace] write_trace_bundle: {_e_roc_dbg_w}")

print(f"\n[DONE] 분석 완료! 결과 경로: {output_dir}")