
# Import common libraries and functions
import builtins
import atexit
import pandas as pd
import numpy as np
import os
import re
import warnings
import statsmodels.formula.api as smf
import sys
import shap
import imblearn
import matplotlib.pyplot as plt

from joblib import Parallel, delayed
from collections import Counter
from openpyxl.styles import PatternFill
from datetime import datetime
from statsmodels.stats.multitest import multipletests
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler  # [REVISION] scaler
from sklearn.linear_model import LogisticRegression
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score, GridSearchCV, LeaveOneGroupOut
from sklearn.metrics import (
    roc_auc_score, roc_curve, auc, 
    recall_score, precision_score, accuracy_score, confusion_matrix,
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.base import clone

# Import personalized functions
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
from src.visualization_p import Visualizer, calculate_idi, get_radar_metrics
from src.excel_charts import add_lasso_features_image_to_excel, add_slope_chart_image_to_excel
from src.save_figure2_roc_rebuild import save_figure2_roc_rebuild_excel
from src.stable_pca import (
    SET_C_NAME, PCA_INPUT_FILENAME, PCA_RESULT_FILENAME,
    summarize_lasso_frequency, build_stable_pca_input, save_stable_pca_input, run_pca_from_input_excel,
)
from sta_bootstrap import bootstrap_auc_test
from sta_NRI import calculate_nri

# 저장소 루트(=이 파일 위치)를 기준으로 src / sta_* 를 로드
_this_dir = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = _this_dir
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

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

# Bootstrap 실행 ON/OFF (True: 실행, False: 건너뜁)
ENABLE_BOOTSTRAP = True

# Options for Set C LMM Screening:
# "reuse_set_b" : (Recommended) Bypasses LMM and just reuses the microbiome features that survived Set B.
# "screen_microbiome_only" : Runs LMM again on Set C, but only screens the microbiome variables.
# "screen_all" : Runs LMM on EVERYTHING in Set C (Clinical + Microbiome) at the same time.
SET_C_LMM_STRATEGY = "reuse_set_b"

# Step 3: True면 분류기 하이퍼파라미터를 Smart Conservative 그리드로 GridSearchCV (roc_auc) 후 동일 CV로 다지표 보고
# False면 기존처럼 src.models.get_ml_models() 고정 하이퍼파라미터만 사용
USE_SMART_CONSERVATIVE_GRIDSEARCH = True

# SHAP(Set C)만: sklearn predict_proba 열 인덱스.
# 데이터 정의는 그대로 y=0 근감소증, y=1 정상.
# 0 → P(y=0) 근감소증 쪽 기여(기존), 1 → P(y=1) 정상 쪽 기여(가로 오른쪽=정상 가능성↑로 읽기 쉬움)
SHAP_EXPLAIN_CLASS_INDEX = 0

def clean_feature_names(cols):
    """Removes [], (), <, > to prevent XGBoost JSON parsing errors."""
    return [re.sub(r'[\[\]()<>]', '', str(c)) for c in cols]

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
                    n_jobs=1,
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
        print(f"     - Gap      : {gap:.3f} {'(⚠️ 과적합 주의)' if gap > 0.15 else '(안정적)'}")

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


# [REVISION] SHAP: Set C 모든 모델용 보조 함수
def _shap_values_class0(fitted_model, X_explain):
    """모델 종류에 맞는 explainer로 SHAP을 계산해 class 0 (Sarcopenia) 기준 2D 배열로 돌려준다."""
    clf_name = type(fitted_model).__name__
    if clf_name in ['RandomForestClassifier', 'GradientBoostingClassifier', 'LGBMClassifier', 'XGBClassifier']:
        explainer = shap.TreeExplainer(fitted_model)
        shap_raw = explainer.shap_values(X_explain)
    elif clf_name == 'LogisticRegression':
        explainer = shap.LinearExplainer(fitted_model, X_explain)
        shap_raw = explainer.shap_values(X_explain)
    else:
        bg_data = shap.sample(X_explain, min(50, len(X_explain)), random_state=42)
        explainer = shap.KernelExplainer(fitted_model.predict_proba, bg_data)
        shap_raw = explainer.shap_values(X_explain, nsamples=100)
    # list / 3D 출력은 class 0을 고르고, 단일 출력(2D)은 class 1 기준이므로 부호를 뒤집는다.
    is_single_output = not isinstance(shap_raw, list) and np.ndim(shap_raw) == 2
    values = _extract_shap_2d(shap_raw, class_index=0)
    if is_single_output:
        values = -values
    return values, type(explainer).__name__


def _save_shap_excel(excel_path, shap_values, X_explain, sample_ids, info):
    """Figure_plotting.py가 읽는 형식(Info, SHAP_Values, Feature_Values, Mean_Abs_SHAP)으로 저장한다."""
    idx = pd.Index(np.asarray(sample_ids), name='SampleID')
    mean_df = pd.DataFrame({
        'Feature': X_explain.columns,
        'Mean_Abs_SHAP': np.abs(shap_values).mean(axis=0),
        'Mean_SHAP': shap_values.mean(axis=0),
    }).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
    mean_df.insert(0, 'Rank', np.arange(1, len(mean_df) + 1))
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        pd.DataFrame([info]).to_excel(writer, sheet_name='Info', index=False)
        pd.DataFrame(shap_values, columns=X_explain.columns, index=idx).to_excel(writer, sheet_name='SHAP_Values', index=True)
        pd.DataFrame(X_explain.values, columns=X_explain.columns, index=idx).to_excel(writer, sheet_name='Feature_Values', index=True)
        mean_df.to_excel(writer, sheet_name='Mean_Abs_SHAP', index=False)
    return excel_path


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
                print(f"   ⚠️ CM fold skip ({model_label}, fold {fold_no}): {e_fold}")

    # 2) Set C + ML 전 모델: 5-fold CM + SHAP 집계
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
                        print(f"   ⚠️ Set C CM fold skip ({model_label}, fold {fold_no}): {e_cm}")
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
                    print(f"   ⚠️ SHAP fold skip ({model_label}, fold {fold_no}): {e_shap}")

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
        print(f"✅ CM 집계 저장 완료: {pred_xlsx_path} (CM_By_Fold, CM_Mean_5Fold)")
        viz.plot_mean_confusion_matrix_from_excel(pred_xlsx_path, sheet_name="CM_Mean_5Fold", use_smote=False)

    # 2) SHAP 집계 엑셀(모델별) + SHAP 시각화
    for model_label, item in shap_store.items():
        if not item["X"] or not item["S_DF"]:
            continue
        try:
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
                    print(f"   ⚠️ SHAP Set C: Figure1 LASSO 변수와 열 이름이 맞지 않아 필터를 건너뜁니다.")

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
            print(f"✅ SHAP 집계 저장 완료: {shap_excel}")
        except Exception as e:
            print(f"   ⚠️ SHAP 집계 저장 실패 ({model_label}): {e}")

def _run_setc_selector_pca(df, y, preprocessors, best_c, best_c_clinical, threshold_val, excel_dir, viz=None):
    """
    Set C(Integrated)에서 전처리 + LASSO selector 이후 feature 공간으로 PCA 수행.
    """
    set_c_name = "Set_C (Integrated)"
    if set_c_name not in preprocessors:
        print("   ⚠️ Set C preprocessor가 없어 PCA를 건너뜁니다.")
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
            print("   ⚠️ Set C selector 이후 변수 0개로 PCA를 건너뜁니다.")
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
            print("   ⚠️ PCA 최소 차원(2) 미만으로 PCA를 건너뜁니다.")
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
        print(f"✅ Set C selector 후 PCA 저장 완료: {pca_excel}")

        if viz is not None:
            try:
                viz.plot_pca_comparison_from_excel(pca_excel, file_suffix="setc_after_selector")
                viz.plot_scree_from_excel(pca_excel, file_suffix="setc_after_selector")
                viz.plot_loadings_from_excel(pca_excel, file_suffix="setc_after_selector")
            except Exception as e_viz:
                print(f"   ⚠️ Set C PCA 시각화 실패: {e_viz}")
    except Exception as e:
        print(f"   ⚠️ Set C selector 후 PCA 실패: {e}")


def _derive_ai_project_base_from_data_xlsx(data_xlsx_path):
    p = os.path.normpath(data_xlsx_path)
    parent = p
    for _ in range(4):
        parent = os.path.dirname(parent)
    return parent if parent else None


def _merged_data_candidate_paths():
    # GitHub/로컬 공통: 환경변수 우선, 그다음 저장소 상대경로
    return [
        os.path.normpath(os.path.join(_REPO_ROOT, "data", "data.xlsx")),
    ]


def _first_existing_merged_data_path():
    env_path = os.environ.get("MERGED_DATA_XLSX", "").strip()
    if env_path:
        env_path = os.path.normpath(env_path)
        if os.path.isfile(env_path):
            return env_path
    for p in _merged_data_candidate_paths():
        if os.path.isfile(p):
            return os.path.normpath(p)
    return None


def _resolve_merged_data_file():
    existing = _first_existing_merged_data_path()
    if existing:
        return existing

    env_path = os.environ.get("MERGED_DATA_XLSX", "").strip()
    if env_path:
        env_path = os.path.normpath(env_path)
        print(f"   ⚠️ MERGED_DATA_XLSX 지정 경로를 찾지 못했습니다: {env_path}")

    return os.path.normpath(_merged_data_candidate_paths()[0])


def _base_output_candidate_dirs():
    return [
        os.path.normpath(os.path.join(_REPO_ROOT, "output")),
    ]


def _resolve_base_output_dir(existing_merged_xlsx=None):
    env_out = os.environ.get("BASE_OUTPUT_DIR", "").strip()
    if env_out:
        return os.path.normpath(env_out)

    if existing_merged_xlsx and os.path.isfile(existing_merged_xlsx):
        ai_base = _derive_ai_project_base_from_data_xlsx(existing_merged_xlsx)
        if ai_base:
            return os.path.normpath(os.path.join(ai_base, "output"))

    for p in _base_output_candidate_dirs():
        if os.path.isdir(p):
            return os.path.normpath(p)
    for p in _base_output_candidate_dirs():
        parent = os.path.dirname(p)
        if os.path.isdir(parent):
            return os.path.normpath(p)
    return os.path.normpath(_base_output_candidate_dirs()[0])



def _lasso_half_consensus(selected_features_log, set_name):
    """Set의 LASSO 선택 목록에서 전체 fold의 50% 이상인 변수. 빈 fold도 분모에 포함한다."""
    folds = list(selected_features_log.get(set_name, []))
    n_folds = len(folds)
    counts = Counter(feat for fold_feats in folds for feat in fold_feats)
    threshold = int(np.ceil(n_folds * 0.50)) if n_folds else 0
    features = [feat for feat, count in counts.most_common() if threshold > 0 and count >= threshold]
    return features, counts, n_folds


def _scaled_matrix_like_shap(X, microbiome_vars, clinical_vars):
    """SHAP consensus와 동일: 미생물 prevalence 1% → CLR → StandardScaler, 임상 StandardScaler."""
    X_scaled = X.copy()
    micro_cols = filter_rare_microbiome(X_scaled, microbiome_vars, min_prevalence=0.01)
    if micro_cols:
        micro_df = pd.DataFrame(
            StandardScaler().fit_transform(CLRTransformer().fit_transform(X_scaled[micro_cols])),
            columns=micro_cols,
            index=X_scaled.index,
        )
        X_scaled = X_scaled.drop(columns=[c for c in microbiome_vars if c in X_scaled.columns])
        X_scaled = pd.concat([X_scaled, micro_df], axis=1)
    clinic_cols = [c for c in clinical_vars if c in X_scaled.columns]
    if clinic_cols:
        X_scaled[clinic_cols] = StandardScaler().fit_transform(X_scaled[clinic_cols])
    return X_scaled


def _mean_abs_shap_lookup(excel_dir, filename_prefixes):
    """이미 저장된 SHAP 엑셀의 Mean_Abs_SHAP. 같은 변수가 여러 모델에 있으면 평균."""
    accumulated = {}
    if not excel_dir or not os.path.isdir(excel_dir):
        return {}
    for name in os.listdir(excel_dir):
        if not name.endswith('.xlsx') or not any(name.startswith(prefix) for prefix in filename_prefixes):
            continue
        try:
            mean_df = pd.read_excel(os.path.join(excel_dir, name), sheet_name='Mean_Abs_SHAP')
        except Exception:
            continue
        if 'Feature' not in mean_df.columns or 'Mean_Abs_SHAP' not in mean_df.columns:
            continue
        for feat, value in zip(mean_df['Feature'], mean_df['Mean_Abs_SHAP']):
            if pd.isna(value):
                continue
            accumulated.setdefault(str(feat), []).append(float(value))
    return {feat: float(np.mean(values)) for feat, values in accumulated.items()}


def _participant_bootstrap_draws(participant_ids, n_boot, seed):
    ids = np.asarray(participant_ids).astype(str)
    unique_ids = np.unique(ids)
    id_to_idx = {pid: np.flatnonzero(ids == pid) for pid in unique_ids}
    rng = np.random.RandomState(seed)
    draws = []
    for _ in range(n_boot):
        picked = rng.choice(unique_ids, size=len(unique_ids), replace=True)
        draws.append(np.concatenate([id_to_idx[pid] for pid in picked]))
    return draws


def _spearman_rho(x, y):
    from scipy.stats import spearmanr
    res = spearmanr(x, y)
    return float(np.asarray(res.statistic if hasattr(res, 'statistic') else res[0]).flat[0])


def _candidate_gee_or(event, x, groups):
    """event=1이 possible sarcopenia. 1 SD당 OR. 수렴하지 않으면 NaN."""
    import statsmodels.api as sm
    frame = pd.DataFrame({
        'event': np.asarray(event, dtype=float),
        'x': np.asarray(x, dtype=float),
        'g': np.asarray(groups).astype(str),
    })
    frame = frame.replace([np.inf, -np.inf], np.nan).dropna()
    if frame['x'].nunique() < 2 or frame['event'].nunique() < 2:
        raise RuntimeError("GEE에 필요한 변동이 없습니다.")
    exog = sm.add_constant(frame[['x']], has_constant='add')
    result = sm.GEE(
        frame['event'], exog, groups=frame['g'],
        family=sm.families.Binomial(),
        cov_struct=sm.cov_struct.Exchangeable(),
    ).fit(maxiter=200)
    if not bool(getattr(result, 'converged', True)):
        raise RuntimeError("GEE가 수렴하지 않았습니다.")
    coef = float(result.params['x'])
    ci = result.conf_int().loc['x']
    lo = float(ci.iloc[0] if hasattr(ci, 'iloc') else ci[0])
    hi = float(ci.iloc[1] if hasattr(ci, 'iloc') else ci[1])
    return np.exp(coef), np.exp(lo), np.exp(hi), float(result.pvalues['x'])


def _candidate_spearman(x, dh, draws):
    pair = pd.DataFrame({'x': np.asarray(x, dtype=float), 'dh': np.asarray(dh, dtype=float)}).dropna()
    if len(pair) < 3 or pair['x'].nunique() < 2 or pair['dh'].nunique() < 2:
        return np.nan, np.nan, np.nan, np.nan
    # draws는 원본 행 위치다. 결측 행은 각 반복에서 뺀다.
    x_all = np.asarray(x, dtype=float)
    dh_all = np.asarray(dh, dtype=float)
    rho = _spearman_rho(x_all[np.isfinite(x_all) & np.isfinite(dh_all)], dh_all[np.isfinite(x_all) & np.isfinite(dh_all)])
    boot = []
    for idx in draws:
        xx = x_all[idx]
        yy = dh_all[idx]
        ok = np.isfinite(xx) & np.isfinite(yy)
        xx, yy = xx[ok], yy[ok]
        if len(xx) < 3 or np.unique(xx).size < 2 or np.unique(yy).size < 2:
            continue
        value = _spearman_rho(xx, yy)
        if np.isfinite(value):
            boot.append(value)
    if not boot or not np.isfinite(rho):
        return rho, np.nan, np.nan, np.nan
    boot = np.asarray(boot, dtype=float)
    prop_le = float(np.mean(boot <= 0))
    prop_ge = float(np.mean(boot >= 0))
    p_value = float(min(1.0, 2.0 * min(prop_le, prop_ge)))
    return rho, float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), p_value


def _bh_fdr(p_values):
    """유한한 p값만 Benjamini-Hochberg. 나머지는 NaN."""
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full(p_values.shape, np.nan)
    valid = np.isfinite(p_values)
    if valid.sum() == 0:
        return adjusted
    _, fdr, _, _ = multipletests(p_values[valid], method='fdr_bh')
    adjusted[valid] = fdr
    return adjusted


def save_candidate_biomarker_univariable(X, y, dh, groups, selected_features_log, microbiome_vars, clinical_vars, excel_dir):
    """[REVISION] candidate biomarker: Set B·Set C LASSO 50% 변수의 단변량 GEE OR과 Spearman."""
    print("\n--- Candidate biomarker univariable analysis (Set B, Set C) ---")
    X_scaled = _scaled_matrix_like_shap(X, microbiome_vars, clinical_vars)
    event = (np.asarray(y) == 0).astype(int)
    dh_values = np.asarray(dh, dtype=float)
    group_values = np.asarray(groups).astype(str)
    draws = _participant_bootstrap_draws(group_values, n_boot=2000, seed=42)
    print(f"   Spearman participant bootstrap: 2000 draws, {len(np.unique(group_values))} participants, seed 42")
    print("   GEE outcome: possible sarcopenia = 1, normal = 0. OR is per 1 SD.")

    set_specs = [
        ('Set_B (Microbiome)', 'Set_B', ('SHAP_Values_Set_B_',)),
        ('Set_C (Integrated)', 'Set_C', ('SHAP_Values_SetC_AllModels_', 'SHAP_Values_Set_C_')),
    ]
    out_path = os.path.join(excel_dir, 'Candidate_Biomarker_Univariable.xlsx')
    with pd.ExcelWriter(out_path, engine='openpyxl') as writer:
        for set_name, sheet_name, shap_prefixes in set_specs:
            features, counts, n_folds = _lasso_half_consensus(selected_features_log, set_name)
            shap_map = _mean_abs_shap_lookup(excel_dir, shap_prefixes)
            rows = []
            print(f"   {set_name}: {len(features)} features in >=50% of {n_folds} folds")
            for feat in features:
                frequency = (counts[feat] / n_folds) if n_folds else np.nan
                mean_abs = shap_map.get(str(feat), np.nan)
                if feat not in X_scaled.columns:
                    print(f"   ⚠️ {feat}: 전처리 행렬에 없어 OR·Spearman을 건너뜁니다.")
                    or_hat = or_lo = or_hi = or_p = rho = rho_lo = rho_hi = rho_p = np.nan
                else:
                    x_values = X_scaled[feat].to_numpy(dtype=float)
                    try:
                        or_hat, or_lo, or_hi, or_p = _candidate_gee_or(event, x_values, group_values)
                    except Exception as exc:
                        print(f"   ⚠️ GEE failed ({set_name}, {feat}): {exc}")
                        or_hat = or_lo = or_hi = or_p = np.nan
                    try:
                        rho, rho_lo, rho_hi, rho_p = _candidate_spearman(x_values, dh_values, draws)
                    except Exception as exc:
                        print(f"   ⚠️ Spearman failed ({set_name}, {feat}): {exc}")
                        rho = rho_lo = rho_hi = rho_p = np.nan
                rows.append({
                    'Feature': feat,
                    'LASSO_Selection_Frequency': frequency,
                    'Mean_abs_SHAP': mean_abs,
                    'OR': or_hat,
                    'OR_CI_Lower': or_lo,
                    'OR_CI_Upper': or_hi,
                    'OR_P': or_p,
                    'Spearman_rho': rho,
                    'rho_CI_Lower': rho_lo,
                    'rho_CI_Upper': rho_hi,
                    'rho_P': rho_p,
                })
            result = pd.DataFrame(rows)
            if result.empty:
                result = pd.DataFrame(columns=[
                    'Feature', 'LASSO_Selection_Frequency', 'Mean_abs_SHAP',
                    'OR', 'OR_CI_Lower', 'OR_CI_Upper', 'OR_P', 'OR_FDR',
                    'Spearman_rho', 'rho_CI_Lower', 'rho_CI_Upper', 'rho_P', 'rho_FDR',
                ])
            else:
                result['OR_FDR'] = _bh_fdr(result['OR_P'])
                result['rho_FDR'] = _bh_fdr(result['rho_P'])
                result = result[[
                    'Feature', 'LASSO_Selection_Frequency', 'Mean_abs_SHAP',
                    'OR', 'OR_CI_Lower', 'OR_CI_Upper', 'OR_P', 'OR_FDR',
                    'Spearman_rho', 'rho_CI_Lower', 'rho_CI_Upper', 'rho_P', 'rho_FDR',
                ]]
            result.to_excel(writer, sheet_name=sheet_name, index=False)
    print(f"[Output] Candidate biomarker univariable results saved: {out_path}")
    return out_path


# ----------------------------------------------------------------
# 0 Taxon filtering (only prevalence)
# ----------------------------------------------------------------
def filter_rare_microbiome(df, microbiome_vars, min_prevalence=0.01):
    """희소 미생물 제거 (통계적 노이즈 제거)"""
    valid_vars = [col for col in microbiome_vars if col in df.columns]
    micro_df = df[valid_vars]
    
    if micro_df.empty: return []

    prevalence = (micro_df > 0).mean()
    keep_vars = prevalence[prevalence >= min_prevalence].index.tolist()
    
    return keep_vars


# ----------------------------------------------------------------
# 0.5 LMM + FDR - q < 0.05 (statistical taxon screening)
# ----------------------------------------------------------------
def _screen_features_lmm(X_train, y_train, meta_train, feature_list, fdr_threshold=0.05, fallback_p=0.05, fold_no=None, set_name=None):
    raw_p_values_adj = []
    raw_p_values_unadj = []
    successfully_tested_features = []
    test_details = []
    
    lmm_data = X_train[feature_list].copy()
    lmm_data['Target'] = y_train.values
    lmm_data['Participant_ID'] = meta_train['Participant_ID'].values
    lmm_data['Treatment_group'] = meta_train['Treatment_group'].values
    lmm_data['Visit'] = meta_train['Visit'].values
    
    for col in feature_list:
        temp_df = lmm_data[[col, 'Target', 'Participant_ID', 'Treatment_group', 'Visit']].rename(columns={col: 'Feature'})

        ## First do the unadjusted model (no adjustement for the covariates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md_unadj = smf.mixedlm("Feature ~ Target", temp_df, groups=temp_df["Participant_ID"])
            mdf_unadj = md_unadj.fit(disp=False)
        
        p_val_unadj = mdf_unadj.pvalues['Target']
        coef_unadj = mdf_unadj.params['Target']
        ci_unadj = mdf_unadj.conf_int().loc['Target']
        ci_lower_unadj, ci_upper_unadj = ci_unadj[0], ci_unadj[1]

        if pd.isna(p_val_unadj):
            p_val_unadj = 1.0
            coef_unadj = 0.0
            ci_lower_unadj, ci_upper_unadj = np.nan, np.nan

        ## Second do the unadjusted model (no adjustement for the covariates)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            md_adj = smf.mixedlm("Feature ~ Target + C(Treatment_group) + C(Visit)", temp_df, groups=temp_df["Participant_ID"])
            mdf_adj = md_adj.fit(disp=False)
        
        p_val_adj = mdf_adj.pvalues['Target']
        coef_adj = mdf_adj.params['Target']
        ci_adj = mdf_adj.conf_int().loc['Target']
        ci_lower_adj, ci_upper_adj = ci_adj[0], ci_adj[1]

        if pd.isna(p_val_adj):
            print(f"      [Warning] LMM convergence failed for feature '{col}' in {set_name} (Fold {fold_no}). Assigning p=1.0")
            p_val_adj = 1.0
            coef_adj = 0.0
            ci_lower_adj, ci_upper_adj = np.nan, np.nan

        raw_p_values_adj.append(p_val_adj)
        raw_p_values_unadj.append(p_val_unadj)
        successfully_tested_features.append(col)

        test_details.append({
            'Feature': col,
            'Coef_Unadj': coef_unadj,
            'CI_Lower_Unadj': ci_lower_unadj,
            'CI_Upper_Unadj': ci_upper_unadj,
            'P_Value_Unadj': p_val_unadj,
            'Coef_Adj': coef_adj,
            'CI_Lower_Adj': ci_lower_adj,
            'CI_Upper_Adj': ci_upper_adj,
            'P_Value_Adj': p_val_adj,
        })
                
    if not raw_p_values_adj:
        return [], pd.DataFrame(), {}
        
    # --- FDR CORRECTION ON BOTH MODELS ---
    reject_unadj, pvals_corrected_unadj, _, _ = multipletests(raw_p_values_unadj, alpha=fdr_threshold, method='fdr_bh')
    reject_adj, pvals_corrected_adj, _, _ = multipletests(raw_p_values_adj, alpha=fdr_threshold, method='fdr_bh')
    
    for i in range(len(test_details)):
        test_details[i]['P_Value_FDR_Unadj'] = pvals_corrected_unadj[i]
        test_details[i]['Significant_FDR_Unadj'] = reject_unadj[i]
        test_details[i]['P_Value_FDR_Adj'] = pvals_corrected_adj[i]
        test_details[i]['Significant_FDR_Adj'] = reject_adj[i]
        
    significant_features = [feat for feat, is_rejected in zip(successfully_tested_features, reject_adj) if is_rejected]
    
    test_details_sorted = sorted(test_details, key=lambda x: x['P_Value_Adj'])
    fallback_used = False
    
    # LOGIC 1 & 2: If ANY feature survives FDR, use it. Otherwise (0 features), fallback to p < 0.01.
    if len(significant_features) == 0:
        fallback_used = True
        significant_features = [d['Feature'] for d in test_details_sorted if d['P_Value_Adj'] < fallback_p]
        print(f"     ⚠️ {set_name}: Adjusted FDR yielded 0 features. Falling back to raw p < {fallback_p} (Kept {len(significant_features)} features).")

    for detail in test_details_sorted:
        detail['Significant_Fallback_Raw_Adj'] = detail['P_Value_Adj'] < fallback_p
        detail['Final_Selected'] = detail['Feature'] in significant_features

    df_results = pd.DataFrame(test_details_sorted)
        
    meta_info = {
        'Fold': fold_no,
        'Set': set_name,
        'FDR_Threshold': fdr_threshold,
        'Features_Tested': len(successfully_tested_features),
        'Features_Passed_FDR_Unadj': sum(reject_unadj),
        'Features_Passed_FDR_Adj': sum(reject_adj),
        'Fallback_Used': fallback_used,
        'Final_Selected_Count': len(significant_features)
    }
    
    return significant_features, df_results, meta_info


# ==========================================
# Export Fold Assignments w/ Colors
# ==========================================
def log_fold_assignments_to_excel(df, cv_outer, groups, output_dir):
    """
    (Snapshot Version) Logs only 5 folds from the first execution seed.
    """
    excel_dir = os.path.join(output_dir, '04_Excel')
    os.makedirs(excel_dir, exist_ok=True)
    file_path = os.path.join(excel_dir, "CV_Fold_Assignments_Snapshot.xlsx")
    
    train_fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")
    test_fill = PatternFill(start_color="FCE4D6", end_color="FCE4D6", fill_type="solid")
    
    with pd.ExcelWriter(file_path, engine='openpyxl') as writer:
        for fold_no, (train_idx, test_idx) in enumerate(cv_outer.split(df, df['target'], groups), start=1):
            fold_df = df[['SampleID', 'Participant_ID', 'target']].copy()
            fold_df['Fold_Role'] = ""
            fold_df.iloc[train_idx, fold_df.columns.get_loc('Fold_Role')] = "Train"
            fold_df.iloc[test_idx, fold_df.columns.get_loc('Fold_Role')] = "Test"
            fold_df = fold_df.sort_values(by=['Participant_ID', 'SampleID'])
            
            sheet_name = f"Fold_{fold_no}"
            fold_df.to_excel(writer, sheet_name=sheet_name, index=False)
            workbook = writer.book
            worksheet = workbook[sheet_name]
            role_col_idx = 4 
            for row in range(2, worksheet.max_row + 1):
                role_val = worksheet.cell(row=row, column=role_col_idx).value
                fill_to_use = train_fill if role_val == "Train" else test_fill
                for col in range(1, worksheet.max_column + 1):
                    worksheet.cell(row=row, column=col).fill = fill_to_use
                    
    print(f"✅ Saved snapshot Fold Assignments to: {os.path.basename(file_path)}")

# --- NEW: Logs all 500 Folds into a wide matrix ---
def log_all_500_fold_assignments(X, y, groups, seeds, n_splits, output_dir):
    """
    Saves a wide-format matrix showing exactly which participant
    landed in Train vs Test for all 500 folds (100 repeats x 5 splits).
    """
    excel_dir = os.path.join(output_dir, '04_Excel')
    os.makedirs(excel_dir, exist_ok=True)
    file_path = os.path.join(excel_dir, "CV_Fold_Assignments_All500.xlsx")
    
    unique_subjects = np.unique(groups)
    fold_history = {subject: {} for subject in unique_subjects}
    
    for repeat_idx, seed in enumerate(seeds):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold_idx, (train_idx, test_idx) in enumerate(cv.split(X, y, groups)):
            col_name = f"R{repeat_idx + 1}_Fold{fold_idx + 1}"
            
            # Use iloc directly on groups (which is a pandas Series)
            train_subjects = np.unique(groups.iloc[train_idx])
            test_subjects = np.unique(groups.iloc[test_idx])
            
            for subj in train_subjects:
                fold_history[subj][col_name] = "Train"
            for subj in test_subjects:
                fold_history[subj][col_name] = "Test"
                
    df_assignments = pd.DataFrame.from_dict(fold_history, orient='index')
    df_assignments.index.name = 'Participant_ID'
    df_assignments.reset_index(inplace=True)
    
    df_assignments.to_excel(file_path, index=False)
    print(f"✅ Saved all 500 fold assignments successfully to: {os.path.basename(file_path)}")


def _tune_lasso_and_rank_features(X_train, y_train, groups_train, c_values, cv_inner, set_name, fold_no):
    lasso_path_results = []
    best_c = c_values[0]
    best_auc = -1
    best_coefs = None
    
    print(f"      [2] LASSO Tuning for {set_name} (Fold {fold_no}):")
    
    for c_val in c_values:
        clf_lasso = LogisticRegression(
            penalty='l1', solver='liblinear', C=c_val, 
            class_weight='balanced', max_iter=5000
        )
        
        scores = cross_val_score(
            clf_lasso, X_train, y_train, groups=groups_train, 
            cv=cv_inner, scoring='roc_auc'
        )
        mean_auc = np.mean(scores)
        
        clf_lasso.fit(X_train, y_train)
        coefs = clf_lasso.coef_.flatten()
        n_features = np.sum(coefs != 0)
        
        lasso_path_results.append({
            'C_value': c_val,
            'Num_Features': n_features,
            'AUROC': mean_auc
        })
        
        print(f"         C={c_val:<5} -> Features={n_features:<3} | Inner Val AUC={mean_auc:.3f}")
        
        if mean_auc > best_auc:
            best_auc = mean_auc
            best_c = c_val
            best_coefs = coefs

    # --- FIX: Safely handle folds where LASSO drops all features or fails to converge ---
    if best_coefs is None:
        feature_coef_pairs = []
    else:
        feature_coef_pairs = [(feat, coef) for feat, coef in zip(X_train.columns, best_coefs) if coef != 0]
    feature_coef_pairs = sorted(feature_coef_pairs, key=lambda x: abs(x[1]), reverse=True)
    ranked_features = [x[0] for x in feature_coef_pairs]
    
    return ranked_features, feature_coef_pairs, best_c


def bootstrap_nri_ci(y_true, prob_base, prob_new, cutoff, n_bootstraps=2000, groups=None, seed=42):  # [REVISION] cluster bootstrap
    """Calculates 95% Confidence Intervals for NRI via bootstrapping."""
    rng = np.random.RandomState(seed)  # [REVISION] cluster bootstrap
    indices = np.arange(len(y_true))
    
    y_true_np = np.asarray(y_true)
    prob_base_np = np.asarray(prob_base)
    prob_new_np = np.asarray(prob_new)
    
    t_nri_list, e_nri_list, ne_nri_list = [], [], []
    
    for _ in range(n_bootstraps):
        # [REVISION] cluster bootstrap
        if groups is None:
            boot_idx = rng.randint(0, len(indices), len(indices))
        else:
            g = np.asarray(groups)
            uniq = np.unique(g)
            picked = uniq[rng.randint(0, len(uniq), len(uniq))]
            boot_idx = np.concatenate([np.where(g == p)[0] for p in picked])
        
        # Skip if bootstrap sample accidentally lacks one of the classes
        if len(np.unique(y_true_np[boot_idx])) < 2:
            continue
            
        t_nri, e_nri, ne_nri = calculate_nri(
            y_true_np[boot_idx], 
            prob_base_np[boot_idx], 
            prob_new_np[boot_idx], 
            cutoff=cutoff
        )
        t_nri_list.append(t_nri)
        e_nri_list.append(e_nri)
        ne_nri_list.append(ne_nri)
        
    return {
        'Total_NRI_CI': (np.percentile(t_nri_list, 2.5), np.percentile(t_nri_list, 97.5)),
        'Event_NRI_CI': (np.percentile(e_nri_list, 2.5), np.percentile(e_nri_list, 97.5)),
        'Non_Event_NRI_CI': (np.percentile(ne_nri_list, 2.5), np.percentile(ne_nri_list, 97.5))
    }

def _run_single_repeat(repeat_idx, current_seed, X, y, groups, meta_df, MICROBIOME_VARS, clinic_cols, sets_config, SET_C_LMM_STRATEGY, viz, enable_downsampling=False, run_mode="5FOLDCV"):
    local_oof_records = []
    local_fold_metrics_rows = []
    local_screening_stats_log = {s: {} for s in sets_config}
    local_screening_meta_log = {s: [] for s in sets_config}
    local_lasso_stats_log = {s: {} for s in sets_config}
    local_selected_features_log = {s: [] for s in sets_config}
    local_recap_log = {s: {} for s in sets_config}

    original_indices = np.arange(len(y))
    models_dict = get_ml_models(current_seed)

    ## Add the LOPOCV + the 5-fold CV (repeated 100)
    if run_mode == "LOPOCV":
        cv_outer = LeaveOneGroupOut()
        if repeat_idx == 0:
            print(f"   [LOPOCV Mode] Executing Leave-One-Participant-Out CV ({len(groups.unique())} folds)")
    else:
        cv_outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=current_seed)
        if repeat_idx == 0:
            print(f"   [5FOLDCV Mode] Executing StratifiedGroupKFold (5 folds × repeats, seed={current_seed})")

    for fold_no, (train_idx, test_idx) in enumerate(cv_outer.split(X, y, groups)):
        global_fold_no = (repeat_idx * 5) + fold_no + 1
        global_test_idx = original_indices[test_idx]

        # Split the data FIRST
        X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
        y_train, y_test = y.iloc[train_idx].copy(), y.iloc[test_idx].copy()
        groups_train = groups.iloc[train_idx].copy()
        meta_train = meta_df.iloc[train_idx].copy()
        
        micro_cols_step1 = filter_rare_microbiome(X_train, MICROBIOME_VARS, min_prevalence=0.01)
        X_train_micro = X_train[micro_cols_step1]
        X_test_micro = X_test[micro_cols_step1]

        clr = CLRTransformer()
        X_train_micro_clr = pd.DataFrame(clr.fit_transform(X_train_micro), columns=micro_cols_step1, index=X_train_micro.index)
        X_test_micro_clr = pd.DataFrame(clr.transform(X_test_micro), columns=micro_cols_step1, index=X_test_micro.index)
        # [REVISION] scaler: CLR 후 표준화 (train fold에서만 fit)
        micro_scaler = StandardScaler()
        X_train_micro_clr = pd.DataFrame(micro_scaler.fit_transform(X_train_micro_clr), columns=micro_cols_step1, index=X_train_micro.index)
        X_test_micro_clr = pd.DataFrame(micro_scaler.transform(X_test_micro_clr), columns=micro_cols_step1, index=X_test_micro.index)

        scaler = StandardScaler()   # [REVISION] scaler: 임상도 z-score 표준화
        X_train_clinic_scale = pd.DataFrame(scaler.fit_transform(X_train[clinic_cols]), columns=clinic_cols, index=X_train.index)
        X_test_clinic_scale = pd.DataFrame(scaler.transform(X_test[clinic_cols]), columns=clinic_cols, index=X_test.index)

        X_train_sets = {
            'Set_A (Clinical)': X_train_clinic_scale,
            'Set_B (Microbiome)': X_train_micro_clr,
            'Set_C (Integrated)': pd.concat([X_train_clinic_scale, X_train_micro_clr], axis=1)
        }
        X_test_sets = {
            'Set_A (Clinical)': X_test_clinic_scale,
            'Set_B (Microbiome)': X_test_micro_clr,
            'Set_C (Integrated)': pd.concat([X_test_clinic_scale, X_test_micro_clr], axis=1)
        }

        fold_set_b_micro_features = []
        best_c_clinical = None

        for set_name in sets_config:
            X_tr_set = X_train_sets[set_name].copy()
            X_te_set = X_test_sets[set_name].copy()

            ## LMM screening
            if set_name == 'Set_A (Clinical)':
                final_cols = X_tr_set.columns.tolist()
            
            elif set_name == 'Set_B (Microbiome)':
                micro_cols, df_stats, meta_info = _screen_features_lmm(
                    X_tr_set, y_train, meta_train, X_tr_set.columns.tolist(),
                    fdr_threshold=0.05, fallback_p=0.05, fold_no=global_fold_no, set_name=set_name
                )
                if not df_stats.empty:
                    local_screening_stats_log[set_name][f"Fold_{global_fold_no}"] = df_stats
                    local_screening_meta_log[set_name].append(meta_info)
                fold_set_b_micro_features = micro_cols.copy()
                final_cols = micro_cols
            
            elif set_name == 'Set_C (Integrated)':
                if SET_C_LMM_STRATEGY == "reuse_set_b":
                    cols_to_keep = [c for c in X_tr_set.columns if c not in MICROBIOME_VARS]
                    final_cols = cols_to_keep + fold_set_b_micro_features
                
                elif SET_C_LMM_STRATEGY == "screen_microbiome_only":
                    cols_to_screen = [c for c in X_tr_set.columns if c in MICROBIOME_VARS]
                    cols_to_keep = [c for c in X_tr_set.columns if c not in MICROBIOME_VARS]
                    micro_cols, df_stats, meta_info = _screen_features_lmm(
                        X_tr_set, y_train, meta_train, cols_to_screen,
                        fdr_threshold=0.05, fallback_p=0.05, fold_no=global_fold_no, set_name=set_name
                    )
                    if not df_stats.empty:
                        local_screening_stats_log[set_name][f"Fold_{global_fold_no}"] = df_stats
                        local_screening_meta_log[set_name].append(meta_info)
                    final_cols = cols_to_keep + micro_cols
                
                elif SET_C_LMM_STRATEGY == "screen_all":
                    final_cols, df_stats, meta_info = _screen_features_lmm(
                        X_tr_set, y_train, meta_train, X_tr_set.columns.tolist(),
                        fdr_threshold=0.05, fallback_p=0.05, fold_no=global_fold_no, set_name=set_name
                    )
                    if not df_stats.empty:
                        local_screening_stats_log[set_name][f"Fold_{global_fold_no}"] = df_stats
                        local_screening_meta_log[set_name].append(meta_info)

            X_tr_set = X_tr_set[final_cols]
            X_te_set = X_te_set[final_cols]       

            ## LASSO tuning
            cv_inner = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=current_seed)
            c_values = [0.01, 0.05, 0.07, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 5.0, 10]
            # [REVISION] Set C: C 후보를 Set A의 best C 이상으로 제한하던 3줄 삭제 (전체 c_values로 튜닝)

            ranked_features, feature_coef_pairs, best_c = _tune_lasso_and_rank_features(
                X_tr_set, y_train, groups_train, c_values, cv_inner, set_name, global_fold_no
            )

            if set_name == 'Set_A (Clinical)':
                best_c_clinical = best_c

            if not ranked_features:
                # [REVISION] LASSO 0개: 이전 단계 변수를 다시 넣지 않음. 이 fold는 변수 없이(훈련 fold의 class 0 비율) 예측
                print(f"      ⚠️ LASSO eliminated all features. Fitting intercept-only model (no features) for this fold.")
            
            local_recap_log[set_name][f"Fold_{global_fold_no}"] = {'best_c': best_c, 'features': ranked_features}

            lasso_df = pd.DataFrame(feature_coef_pairs, columns=['Feature', 'LASSO_Coefficient'])
            lasso_df['Absolute_Magnitude'] = lasso_df['LASSO_Coefficient'].abs()
            lasso_df['Rank'] = range(1, len(lasso_df) + 1)
            
            local_lasso_stats_log[set_name][f"Fold_{global_fold_no}"] = lasso_df
            local_selected_features_log[set_name].append(ranked_features)

            subset_dict = {}
            subset_dict['All'] = ranked_features
            # [REVISION] reduced model: Set B·Set C만, 그 fold LASSO |계수| 순위의 앞에서 5개 간격으로 학습
            if set_name in ('Set_B (Microbiome)', 'Set_C (Integrated)'):
                for k in range(5, len(ranked_features), 5):
                    subset_dict[f'Top_{k}'] = ranked_features[:k]
                reduced_names = [name for name in subset_dict if name != 'All']
                if reduced_names:
                    print(f"      [Reduced] {set_name}: {', '.join(reduced_names)}")
            
            for subset_name, current_features in subset_dict.items():
                X_tr_sub = X_tr_set[current_features]
                X_te_sub = X_te_set[current_features]

                # [REVISION] LASSO 0개: sklearn은 특성 0개로 fit할 수 없으므로, 훈련 fold의 P(class 0)을 상수로 예측
                if len(current_features) == 0:
                    p0 = float(np.mean(np.asarray(y_train) == 0))
                    y_prob_null = np.full(len(y_test), p0)
                    try:
                        fold_auc_null = roc_auc_score(y_test == 0, y_prob_null)
                    except Exception:
                        fold_auc_null = np.nan
                    for model_name in models_dict.keys():
                        local_oof_records.append({
                            'Set': set_name, 'Subset': subset_name, 'Model': model_name,
                            'Test_Indices': global_test_idx, 'Probs': y_prob_null
                        })
                        local_fold_metrics_rows.append({
                            'Repeat': repeat_idx + 1, 'Fold': global_fold_no, 'Set': set_name,
                            'Subset': subset_name, 'Model': model_name, 'Test_AUC': fold_auc_null
                        })
                    continue

                ## Apply downsampling before ML estimator fit
                if enable_downsampling:
                    rus = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=1, random_state=current_seed)
                    X_tr_fit, y_tr_fit = rus.fit_resample(X_tr_sub, y_train)
                    # Re-align groups_train with the surviving indices
                    groups_tr_fit = groups_train.loc[X_tr_fit.index]
                else:
                    X_tr_fit, y_tr_fit = X_tr_sub.copy(), y_train.copy()
                    groups_tr_fit = groups_train.copy()

                # 3. Leakage Check (Silenced for success to prevent 500 console prints)
                train_ids = set(groups_tr_fit)
                test_ids = set(groups.iloc[test_idx])
                overlapping_ids = train_ids.intersection(test_ids)
                if overlapping_ids:
                    print(f"⚠️ Warning: Data leakage detected in Fold {global_fold_no}! {len(overlapping_ids)} participants overlap.")

                for model_name, base_model in models_dict.items():
                    # 1. Load GridSearch Config
                    cfg = get_gridsearch_config_for_model(model_name, random_state=current_seed)
                    
                    if USE_SMART_CONSERVATIVE_GRIDSEARCH and cfg is not None:
                        # Define an inner CV for hyperparameter tuning
                        cv_inner_gs = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=current_seed)
                        
                        clf = GridSearchCV(
                            estimator=cfg["base"],
                            param_grid=cfg["param_grid"],
                            cv=cv_inner_gs,
                            scoring="roc_auc",
                            n_jobs=1,  # ⚠️ CRITICAL: Must be 1 (explained below)
                            refit=True
                        )
                    else:
                        clf = clone(base_model)
                    
                    # 2. Configure Fit Parameters (Sample Weights)
                    fit_kwargs = {}
                    if not enable_downsampling:
                        if model_name in ["GradientBoosting", "XGBoost"]:
                            # Calculate sample weights for non-downsampled trees
                            classes = np.unique(y_train)
                            w_array = compute_class_weight('balanced', classes=classes, y=y_train)
                            weight_dict = dict(zip(classes, w_array))
                            fit_kwargs['sample_weight'] = np.array([weight_dict[y_val] for y_val in y_train])

                    # 3. Fit the model (or grid search)
                    try:
                        if isinstance(clf, GridSearchCV):
                            clf.fit(X_tr_fit, y_tr_fit, groups=groups_tr_fit, **fit_kwargs)
                        else:
                            clf.fit(X_tr_fit, y_tr_fit, groups=groups_tr_fit, **fit_kwargs)
                    except Exception as e:
                        print(f"      ⚠️ Fit failed for {model_name} in {set_name}: {e}")
                        continue
                    
                    # 4. Extract the best model if GridSearch was used
                    best_clf = clf.best_estimator_ if hasattr(clf, 'best_estimator_') else clf
                    
                    # 5. Predict and Record
                    y_prob = best_clf.predict_proba(X_te_sub)[:, 0] 
                    fold_auc = roc_auc_score(y_test == 0, y_prob)
                    
                    local_oof_records.append({
                        'Set': set_name, 'Subset': subset_name, 'Model': model_name,
                        'Test_Indices': global_test_idx, 'Probs': y_prob
                    })
                    local_fold_metrics_rows.append({
                        'Repeat': repeat_idx + 1, 'Fold': global_fold_no, 'Set': set_name, 
                        'Subset': subset_name, 'Model': model_name, 'Test_AUC': fold_auc
                    })


    return {
        'oof_records': local_oof_records, 'fold_metrics_rows': local_fold_metrics_rows,
        'screening_stats_log': local_screening_stats_log, 'screening_meta_log': local_screening_meta_log,
        'lasso_stats_log': local_lasso_stats_log, 'selected_features_log': local_selected_features_log,
        'recap_log': local_recap_log
    }


def sort_key(x):
    if x == 'All': return 9999
    return int(x.split('_')[1])


# ==========================================
# 1. 설정 및 데이터 준비
# ==========================================
current_date = datetime.now().strftime("%Y%m%d")
date_suffix = f"{current_date}_final"
base_output_dir = _resolve_base_output_dir(_first_existing_merged_data_path())
print(f"📁 출력 루트(base_output_dir): {base_output_dir}")
base_folder_name = f"{current_date}_run"
output_dir = os.path.join(base_output_dir, base_folder_name)

counter = 1
while os.path.exists(output_dir):
    output_dir = os.path.join(base_output_dir, f"{base_folder_name}_({counter})")
    counter += 1

os.makedirs(output_dir, exist_ok=True)
log_path = os.path.join(output_dir, "analysis_console.log")
start_print_logging(log_path)
print(f"📂 결과 저장 폴더 생성: {output_dir}")
print(f"📜 콘솔 로그 기록: {log_path}")

viz = Visualizer(save_dir=output_dir)

MICROBIOME_VARS = [
    'Taxon_1', 'Taxon_2', 'Taxon_3', 'Taxon_4', 'Taxon_5',
]
CLINICAL_VARS = [
    'Clin_1', 'Clin_2', 'Clin_3', 'Clin_4', 'Clin_5',
]

file_path = _resolve_merged_data_file()
try:
    if os.path.exists(file_path):
        df = pd.read_excel(file_path, sheet_name="sheet1")
        print(f"✅ 데이터 로드 성공 (실제 데이터): {file_path}")
    else:
        raise FileNotFoundError("File not found")
except FileNotFoundError:
    print(f"⚠️ 파일 없음: {file_path}")
    user_input = input("👉 파일이 없습니다. 더미 데이터로 계속 진행하시겠습니까? (y/n): ").strip().lower()
    if user_input != 'y':
        print("🚫 사용자에 의해 분석이 중단되었습니다.")
        exit()
    print("   더미 데이터 생성 중...")
    np.random.seed(42)
    cols = MICROBIOME_VARS[:50] + CLINICAL_VARS
    df = pd.DataFrame(np.random.rand(150, len(cols)), columns=cols)
    df['DH'] = np.random.randint(5, 25, 150)
    df['SampleID'] = [f"Sample_{i}_{i}" for i in range(150)]
except Exception as e:
    print(f"❌ 데이터 로드 중 오류 발생: {e}")
    user_input = input("👉 오류가 발생했습니다. 더미 데이터로 계속 진행하시겠습니까? (y/n): ").strip().lower()
    if user_input != 'y':
        print("🚫 사용자에 의해 분석이 중단되었습니다.")
        exit()
    print("   더미 데이터 생성 중...")
    np.random.seed(42)
    cols = MICROBIOME_VARS[:50] + CLINICAL_VARS
    df = pd.DataFrame(np.random.rand(150, len(cols)), columns=cols)
    df['DH'] = np.random.randint(5, 25, 150)
    df['SampleID'] = [f"Sample_{i}_{i}" for i in range(150)]

# [REVISION] taxa: 문 수준 제외 + 종이 1개뿐인 속 제거 (종만 유지)
def filter_taxa_levels(mv):
    phylum  = [v for v in mv if v.count('.') == 1]
    genus   = [v for v in mv if v.count('.') == 2 and '_' not in v.split('.')[-1]]
    species = [v for v in mv if v not in phylum and v not in genus]
    single_species_genus = [g for g in genus
                            if sum(s.startswith(g + '_') for s in species) == 1]
    drop = set(phylum) | set(single_species_genus)
    keep = [v for v in mv if v not in drop]
    print(f"   [Taxa filter] phylum {len(phylum)} 제외, "
          f"종 1개뿐인 genus {len(single_species_genus)} 제외 "
          f"-> {len(mv)} -> {len(keep)} "
          f"(genus {len(genus) - len(single_species_genus)}, species {len(species)})")
    return keep, sorted(drop)

MICROBIOME_VARS, DROPPED_TAXA = filter_taxa_levels(MICROBIOME_VARS)  # [REVISION] taxa
df = df.drop(columns=[c for c in DROPPED_TAXA if c in df.columns])  # [REVISION] taxa: 이후 단계에서 실수로 쓰이지 않도록 제거

print(f"\n{'='*60}")
print(f"🚀 [MAIN ANALYSIS] CV Pipeline Started")
print(f"{'='*60}")

df['target'] = (df['DH'] >= 18).astype(int)
y = df['target']

df.columns = clean_feature_names(df.columns)
MICROBIOME_VARS = clean_feature_names(MICROBIOME_VARS)
CLINICAL_VARS = clean_feature_names(CLINICAL_VARS)

df['Treatment_group'] = df['SampleID'].apply(lambda x: str(x).split('_')[0])
df['Participant_ID'] = df['SampleID'].apply(lambda x: str(x).split('_')[1])
df['Visit'] = df['SampleID'].apply(lambda x: str(x).split('_')[2])
groups = df['Participant_ID']

print(f"Number of unique IDs: {len(groups.unique())}")

print(f"   [Target] sarcopenia(0): {(y==0).sum()} samples, normal(1): {(y==1).sum()} samples (DH<18→0, DH≥18→1)")

meta_df = df[['Participant_ID', 'Treatment_group', 'Visit']].copy()

X = df.drop(columns=['DH', 'target', 'SampleID', 'Participant_ID'])
clinic_cols = [c for c in CLINICAL_VARS if c in df.columns]


if __name__ == '__main__':
    ## (1) Initializing the variables
    RUN_MODE = 'LOPOCV' # IT should be (1) "LOPOCV" for leave one out group or (2) "5FOLDCV", for 5-fold CV repeated 100 times

    N_REPEATS = 100 if RUN_MODE == "5FOLDCV" else 1
    MASTER_SEED = 1906    #1906 
    ENABLE_DOWNSAMPLING = False

    rng = np.random.RandomState(MASTER_SEED)
    SEEDS = rng.randint(0, 10000000, size=N_REPEATS)
    sets_config = ['Set_A (Clinical)', 'Set_B (Microbiome)', 'Set_C (Integrated)']

    # --- CHANGED: Now logs the massive 500-fold matrix ---
    if RUN_MODE == "5FOLDCV":
        log_all_500_fold_assignments(X, y, groups, SEEDS, n_splits=5, output_dir=output_dir)
    elif RUN_MODE == "LOPOCV":
        print("   [Log] Skipping 500-fold assignment matrix (LOPOCV mode active).")

    oof_records = [] 
    fold_metrics_rows = []
    screening_stats_log = {s: {} for s in sets_config}
    screening_meta_log = {s: [] for s in sets_config}
    lasso_stats_log = {s: {} for s in sets_config}
    selected_features_log = {s: [] for s in sets_config} 
    recap_log = {s: {} for s in sets_config}
    global_fold_no = N_REPEATS * 5

    total_cores = os.cpu_count()
    used_cores = 9
    
    print(f"\n🚀 Launching {N_REPEATS} Repeats in Parallel...")
    print(f"   [CPU Allocation] Using {used_cores} out of {total_cores} available cores to prevent system freeze.")
    if ENABLE_DOWNSAMPLING:
        print(f"   [Data Strategy] Balanced Downsampling is ENABLED.")
    
    results = Parallel(n_jobs=used_cores)(
        delayed(_run_single_repeat)(
            repeat_idx, current_seed, X, y, groups, meta_df, MICROBIOME_VARS, clinic_cols, sets_config, 
            SET_C_LMM_STRATEGY, viz, ENABLE_DOWNSAMPLING, RUN_MODE
        ) for repeat_idx, current_seed in enumerate(SEEDS)
    )

    for res in results:
        oof_records.extend(res['oof_records'])
        fold_metrics_rows.extend(res['fold_metrics_rows'])
        
        for s in sets_config:
            screening_stats_log[s].update(res['screening_stats_log'][s])
            screening_meta_log[s].extend(res['screening_meta_log'][s])
            lasso_stats_log[s].update(res['lasso_stats_log'][s])
            selected_features_log[s].extend(res['selected_features_log'][s])
            recap_log[s].update(res['recap_log'][s])

    print(f"\n✅ CV Loop Complete. All parallel processes successfully merged.")

    # ==========================================
    # GLOBAL SUMMARY DASHBOARD (Across All Repeats)
    # ==========================================
    print(f"\n{'*'*60}")
    print(f"📊 GLOBAL SUMMARY: ACROSS ALL {N_REPEATS} REPEATS ({global_fold_no} FOLDS)")
    print(f"{'*'*60}")
    
    print("   ➤ LASSO Feature Counts (Average across all folds):")
    for s in sets_config:
        counts = [len(data['features']) for data in recap_log[s].values()]
        if counts:
            print(f"      - {s:<20}: Avg {np.mean(counts):.1f} features (Range: {np.min(counts)} to {np.max(counts)})")
        
    print("\n   ➤ Best Models (Average Test AUC on 'All' Features across all folds):")
    df_global = pd.DataFrame(fold_metrics_rows)
    if not df_global.empty:
        df_all = df_global[df_global['Subset'] == 'All']
        avg_aucs = df_all.groupby(['Set', 'Model'])['Test_AUC'].mean().reset_index()
        
        for s in sets_config:
            set_data = avg_aucs[avg_aucs['Set'] == s]
            if not set_data.empty:
                best_set = set_data.loc[set_data['Test_AUC'].idxmax()]
                print(f"      - Best in {s:<20}: {best_set['Model']:<20} (AUC: {best_set['Test_AUC']:.3f})")
        
        best_overall = avg_aucs.loc[avg_aucs['Test_AUC'].idxmax()]
        print(f"\n      🏆 OVERALL BEST MODEL: {best_overall['Model']} in {best_overall['Set']} (AUC: {best_overall['Test_AUC']:.3f})")
    print(f"{'*'*60}\n")

    print(f"\n{'='*60}")
    print(f"📋 [RECAP] Detailed LASSO Selections & Hyperparameters Across All Folds")
    print(f"{'='*60}")
    for s in sets_config:
        print(f"\n--- {s} ---")
        for f_name in sorted(recap_log[s].keys(), key=lambda x: int(x.split('_')[1])):
            data = recap_log[s][f_name]
            feats = data['features']
            c_val = data['best_c']
            print(f"   {f_name} | Best C: {c_val} | Kept {len(feats)} features")
            print(f"      -> {', '.join(feats)}")

    all_subsets = list(set([r['Subset'] for r in oof_records]))
    all_subsets = sorted(all_subsets, key=sort_key)
    if 'All' in all_subsets:
        all_subsets.remove('All')
        all_subsets.append('All')
    observed_pairs = {(r['Set'], r['Subset']) for r in oof_records}  # [REVISION] reduced model

    models_dict = get_ml_models(random_state=0) #Random state doesn't matter because we use only the names

    oof_sum = {s: {sub: {m: np.zeros(len(y)) for m in models_dict.keys()} for sub in all_subsets} for s in sets_config}
    oof_count = {s: {sub: {m: np.zeros(len(y)) for m in models_dict.keys()} for sub in all_subsets} for s in sets_config}

    for record in oof_records:
        s, sub, m = record['Set'], record['Subset'], record['Model']
        idx, probs = record['Test_Indices'], record['Probs']
        oof_sum[s][sub][m][idx] += probs
        oof_count[s][sub][m][idx] += 1
        
    for s in sets_config:
        for sub in all_subsets:
            if sub == 'All' or (s, sub) not in observed_pairs:  # [REVISION] reduced model: 학습하지 않은 세트에는 Top_k를 만들지 않음
                continue
            for m in models_dict.keys():
                missing_mask = oof_count[s][sub][m] < oof_count[s]['All'][m]
                if np.any(missing_mask):
                    diff_count = oof_count[s]['All'][m][missing_mask] - oof_count[s][sub][m][missing_mask]
                    all_avg_prob = oof_sum[s]['All'][m][missing_mask] / oof_count[s]['All'][m][missing_mask]
                    oof_sum[s][sub][m][missing_mask] += all_avg_prob * diff_count
                    oof_count[s][sub][m][missing_mask] += diff_count
    
    oof_predictions = {s: {sub: {m: np.zeros(len(y)) for m in models_dict.keys()} for sub in all_subsets} for s in sets_config}
    for s in sets_config:
        for sub in all_subsets:
            for m in models_dict.keys():
                safe_count = np.maximum(1, oof_count[s][sub][m])
                oof_predictions[s][sub][m] = oof_sum[s][sub][m] / safe_count
    
    print(f"✅ Dynamic OOF reconstruction (Averaged across {N_REPEATS} repeats) complete. Proceeding to Metric Extraction...")
    
    final_metrics = []
    best_overall_auc = 0
    best_model_config = None

    for s in sets_config:
        for sub in all_subsets:
            if (s, sub) not in observed_pairs:  # [REVISION] reduced model
                continue
            for m in models_dict.keys():
                y_prob = oof_predictions[s][sub][m]
                
                y_true_binary = (y == 0).astype(int)
                
                fpr, tpr, thresholds = roc_curve(y_true_binary, y_prob)
                youden_j = tpr - fpr
                optimal_idx = np.argmax(youden_j)
                optimal_threshold = thresholds[optimal_idx]
                
                auc_score = roc_auc_score(y_true_binary, y_prob)
                
                y_pred_binary = (y_prob >= optimal_threshold).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_true_binary, y_pred_binary).ravel()
                
                sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
                specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
                
                final_metrics.append({
                    'Set': s, 'Subset': sub, 'Model': m,
                    'AUROC': auc_score,
                    'Optimal_Threshold': optimal_threshold,
                    'Sensitivity': sensitivity,
                    'Specificity': specificity,
                    'TP': tp, 'TN': tn, 'FP': fp, 'FN': fn
                })
                
                if sub == 'All' and auc_score > best_overall_auc:  # [REVISION] reduced model: 대표 모델·SHAP은 All 유지
                    best_overall_auc = auc_score
                    best_model_config = (s, sub, m)

    metrics_df = pd.DataFrame(final_metrics)
    # AUROC 열은 fold 평균이 아니라, 환자별 OOF 확률을 모아 한 번에 계산한 값이다.
    # SEM은 fold별 Test_AUC의 표준오차(표본표준편차 / sqrt(n))다.
    fold_auc_df = pd.DataFrame(fold_metrics_rows)
    if not fold_auc_df.empty and 'Test_AUC' in fold_auc_df.columns:
        fold_summary = (
            fold_auc_df.groupby(['Set', 'Subset', 'Model'])['Test_AUC']
            .agg(Fold_N='count', Fold_AUROC_Mean='mean', Fold_AUROC_SD=lambda s: s.std(ddof=1))
            .reset_index()
        )
        fold_summary['Fold_AUROC_SEM'] = fold_summary['Fold_AUROC_SD'] / np.sqrt(fold_summary['Fold_N'])
        metrics_df = metrics_df.merge(fold_summary, on=['Set', 'Subset', 'Model'], how='left')

    # [REVISION] LOPOCV/5FOLDCV 공통: fold SEM 대신 참여자 단위 부트스트랩으로 pooled AUROC의 95% CI를 추가
    # (LOPOCV는 계산 가능한 fold가 적어 불안정하고, 5FOLDCV는 반복 fold가 독립이 아니라 SEM이 과소추정됨)
    if RUN_MODE in ("LOPOCV", "5FOLDCV"):
        N_CI_BOOT = 2000
        y_true_ci = (np.asarray(y) == 0).astype(int)
        pid_arr = np.asarray(groups)
        uniq_pids = np.unique(pid_arr)
        pid_to_idx = {p: np.where(pid_arr == p)[0] for p in uniq_pids}
        ci_rng = np.random.RandomState(MASTER_SEED)
        boot_idx_list = []
        while len(boot_idx_list) < N_CI_BOOT:
            picked = ci_rng.choice(uniq_pids, size=len(uniq_pids), replace=True)
            idx = np.concatenate([pid_to_idx[p] for p in picked])
            if len(np.unique(y_true_ci[idx])) == 2:
                boot_idx_list.append(idx)
        ci_lower, ci_upper = [], []
        for _, r in metrics_df.iterrows():
            y_prob_ci = oof_predictions[r['Set']][r['Subset']][r['Model']]
            boot_aucs = [roc_auc_score(y_true_ci[idx], y_prob_ci[idx]) for idx in boot_idx_list]
            ci_lower.append(np.percentile(boot_aucs, 2.5))
            ci_upper.append(np.percentile(boot_aucs, 97.5))
        metrics_df['AUROC_CI_Lower'] = ci_lower
        metrics_df['AUROC_CI_Upper'] = ci_upper
        metrics_df['AUROC_CI_Bootstrap_N'] = N_CI_BOOT
        print(f"   [{RUN_MODE}] Participant-level bootstrap 95% CI of pooled AUROC added ({N_CI_BOOT} iterations, {len(uniq_pids)} participants).")
    print(f"🏆 Best Overall Model: {best_model_config[2]} in {best_model_config[0]} ({best_model_config[1]}) - AUC: {best_overall_auc:.3f}")

    ## This is the AUROC comparison loop
    print("\n--- Running Bootstrap AUROC Comparisons for ALL Models (2000 Iterations) ---")
    
    all_models_boot_results = []
    
    # We compare the 'All' subset to evaluate the full feature spaces against each other
    subset_to_compare = 'All' 
    
    for m in models_dict.keys():
        print(f"   Bootstrapping pairs for model: {m}...")
        
        # Extract the OOF probabilities for the current model across all 3 sets
        prob_a = oof_predictions['Set_A (Clinical)'][subset_to_compare][m]
        prob_b = oof_predictions['Set_B (Microbiome)'][subset_to_compare][m]
        prob_c = oof_predictions['Set_C (Integrated)'][subset_to_compare][m]
        
        # 1. Set A vs Set B
        boot_a_b = bootstrap_auc_test(y, prob_a, prob_b, n_bootstraps=2000, groups=np.asarray(groups))  # [REVISION] cluster bootstrap
        all_models_boot_results.append({
            'Model': m,
            'Comparison': 'Set A vs Set B',
            'AUC_Diff': boot_a_b['diff'],
            '95%_CI_Lower': boot_a_b['ci_lower'],
            '95%_CI_Upper': boot_a_b['ci_upper'],
            'P_Value': boot_a_b['p_value'],
            'Resampling_Unit': boot_a_b['resampling_unit']  # [REVISION] cluster bootstrap
        })
        
        # 2. Set B vs Set C
        boot_b_c = bootstrap_auc_test(y, prob_b, prob_c, n_bootstraps=2000, groups=np.asarray(groups))  # [REVISION] cluster bootstrap
        all_models_boot_results.append({
            'Model': m,
            'Comparison': 'Set B vs Set C',
            'AUC_Diff': boot_b_c['diff'],
            '95%_CI_Lower': boot_b_c['ci_lower'],
            '95%_CI_Upper': boot_b_c['ci_upper'],
            'P_Value': boot_b_c['p_value'],
            'Resampling_Unit': boot_b_c['resampling_unit']  # [REVISION] cluster bootstrap
        })
        
        # 3. Set A vs Set C
        boot_a_c = bootstrap_auc_test(y, prob_a, prob_c, n_bootstraps=2000, groups=np.asarray(groups))  # [REVISION] cluster bootstrap
        all_models_boot_results.append({
            'Model': m,
            'Comparison': 'Set A vs Set C',
            'AUC_Diff': boot_a_c['diff'],
            '95%_CI_Lower': boot_a_c['ci_lower'],
            '95%_CI_Upper': boot_a_c['ci_upper'],
            'P_Value': boot_a_c['p_value'],
            'Resampling_Unit': boot_a_c['resampling_unit']  # [REVISION] cluster bootstrap
        })
        
    df_all_models_boot = pd.DataFrame(all_models_boot_results)
    print("✅ Systemic AUROC bootstrapping complete for all models.")


    print("\n--- Running Custom Statistical Tests ---")
    try:
        metrics_all = metrics_df[metrics_df['Subset'] == 'All']  # [REVISION] reduced model: NRI·Sheet1은 All
        best_set_a = metrics_all[metrics_all['Set'] == 'Set_A (Clinical)'].sort_values('AUROC', ascending=False).iloc[0]
        best_set_b = metrics_all[metrics_all['Set'] == 'Set_B (Microbiome)'].sort_values('AUROC', ascending=False).iloc[0]
        best_set_c = metrics_all[metrics_all['Set'] == 'Set_C (Integrated)'].sort_values('AUROC', ascending=False).iloc[0]
        
        prob_a = oof_predictions[best_set_a['Set']][best_set_a['Subset']][best_set_a['Model']]
        prob_b = oof_predictions[best_set_b['Set']][best_set_b['Subset']][best_set_b['Model']]
        prob_c = oof_predictions[best_set_c['Set']][best_set_c['Subset']][best_set_c['Model']]
        
        # [REVISION] NRI: A vs C, B vs C, A vs B (cutoff = 새 모델의 Optimal_Threshold)
        best_rows = {'Set A': (best_set_a, prob_a), 'Set B': (best_set_b, prob_b), 'Set C': (best_set_c, prob_c)}
        nri_rows = []
        for base_name, new_name in [('Set A', 'Set C'), ('Set B', 'Set C'), ('Set A', 'Set B')]:
            base_row, prob_base = best_rows[base_name]
            new_row, prob_new = best_rows[new_name]

            boot_results = bootstrap_auc_test(y, prob_base, prob_new, n_bootstraps=2000, groups=np.asarray(groups))  # [REVISION] cluster bootstrap

            opt_thresh_new = new_row['Optimal_Threshold']
            nri_total, nri_ev, nri_nev = calculate_nri(y, prob_base, prob_new, cutoff=opt_thresh_new)

            nri_cis = bootstrap_nri_ci(y, prob_base, prob_new, cutoff=opt_thresh_new, n_bootstraps=2000, groups=np.asarray(groups))  # [REVISION] cluster bootstrap

            nri_rows.append({
                'Comparison': f"{base_name} vs {new_name}",
                'Baseline_Model': f"{base_name} ({base_row['Model']} - {base_row['Subset']})",
                'New_Model': f"{new_name} ({new_row['Model']} - {new_row['Subset']})",
                'AUC_Difference': boot_results['diff'],
                '95%_CI_Lower': boot_results['ci_lower'],
                '95%_CI_Upper': boot_results['ci_upper'],
                'P_Value': boot_results['p_value'],
                'Total_NRI': nri_total,
                'Total_NRI_95CI': f"[{nri_cis['Total_NRI_CI'][0]:.3f}, {nri_cis['Total_NRI_CI'][1]:.3f}]",
                'Event_NRI': nri_ev,
                'Event_NRI_95CI': f"[{nri_cis['Event_NRI_CI'][0]:.3f}, {nri_cis['Event_NRI_CI'][1]:.3f}]",
                'Non-Event_NRI': nri_nev,
                'Non-Event_NRI_95CI': f"[{nri_cis['Non_Event_NRI_CI'][0]:.3f}, {nri_cis['Non_Event_NRI_CI'][1]:.3f}]",
                'NRI_Threshold_Used': opt_thresh_new,
                'Resampling_Unit': boot_results['resampling_unit']  # [REVISION] cluster bootstrap
            })

            print(f"📈 NRI Analysis ({base_name} vs {new_name}): Total NRI = {nri_total:.3f} (Event: {nri_ev:.3f}, Non-Event: {nri_nev:.3f})")

        stat_results = pd.DataFrame(nri_rows)
       
        oof_export_df = pd.DataFrame({
            'True_Label': y,
            'Set A': prob_a,
            'Set B': prob_b,
            'Set C': prob_c
        })

    except Exception as e:
        print(f"⚠️ Could not complete Custom Statistical Tests: {e}")
        stat_results = pd.DataFrame()

    # ==========================================
    # 3. EXCEL EXPORTS (MODIFIED FOR 500-FOLD)
    # ==========================================
    print("\n--- Saving all logs to Excel ---")
    excel_dir = os.path.join(output_dir, "04_Excel")
    os.makedirs(excel_dir, exist_ok=True)

    oof_file_path = os.path.join(excel_dir, "OOF_Probabilities.xlsx")
    # [REVISION] OOF all models: 첫 시트(Sheet1)는 기존 그대로 두고, 전체 모델 OOF를 'All_Models' 시트로 추가
    oof_all_models_df = pd.DataFrame({
        'SampleID': df['SampleID'].values,
        'Participant_ID': np.asarray(groups),
        'True_Label': np.asarray(y),
    })
    for s in sets_config:
        for sub in all_subsets:
            if (s, sub) not in observed_pairs:  # [REVISION] reduced model
                continue
            for m in models_dict.keys():
                col_name = f"{s} | {m}" if sub == 'All' else f"{s} | {sub} | {m}"
                oof_all_models_df[col_name] = oof_predictions[s][sub][m]
    with pd.ExcelWriter(oof_file_path, engine='openpyxl') as writer:
        oof_export_df.to_excel(writer, sheet_name='Sheet1', index=False)
        oof_all_models_df.to_excel(writer, sheet_name='All_Models', index=False)
    print(f"[Output] Exported OOF Probabilities to: {oof_file_path}")

    # 1. Save Average Metrics
    with pd.ExcelWriter(os.path.join(excel_dir, "Final_Model_Metrics_Average.xlsx"), engine='openpyxl') as writer:
        metrics_df.sort_values('AUROC', ascending=False).to_excel(writer, sheet_name='All_Metrics', index=False)

    # 1.5 Save Bootstrap & NRI separately
    if not stat_results.empty or not df_all_models_boot.empty:
        with pd.ExcelWriter(os.path.join(excel_dir, "Bootstrap_NRI_IDI_Comparisons.xlsx"), engine='openpyxl') as writer:
            # Save the NRI and best-model stats we configured earlier
            if not stat_results.empty:
                stat_results.to_excel(writer, sheet_name='Best_Model_NRI', index=False)
            
            # Save the new comprehensive matrix comparing all models across all sets
            if not df_all_models_boot.empty:
                df_all_models_boot.to_excel(writer, sheet_name='All_Models_AUROC_Diff', index=False)

    # 1.6 Save Raw 500-Fold Tracking Data
    df_500_metrics = pd.DataFrame(fold_metrics_rows)
    df_500_metrics.to_excel(os.path.join(excel_dir, "500_Fold_Model_Metrics.xlsx"), index=False)

    # ---------------------------------------------------------
    # 2. Save LMM Screening Results (FLATTENED)
    # ---------------------------------------------------------
    lmm_file_path = os.path.join(excel_dir, "LMM_Stats_All_Sets.xlsx")
    has_lmm_data = any(len(screening_stats_log[s]) > 0 for s in sets_config)
    
    if has_lmm_data:
        with pd.ExcelWriter(lmm_file_path, engine='openpyxl') as writer:
            # Save Meta Data
            all_lmm_meta = [pd.DataFrame(screening_meta_log[s]).assign(Set=s) for s in sets_config if screening_meta_log[s]]
            if all_lmm_meta:
                pd.concat(all_lmm_meta, ignore_index=True).to_excel(writer, sheet_name='Summary', index=False)
            
            # Save Flattened Stats
            all_lmm_stats = []
            for set_name in sets_config:
                for fold_key, df_stat in screening_stats_log[set_name].items():
                    df_temp = df_stat.copy()
                    df_temp.insert(0, 'Fold', fold_key)
                    if 'Set' not in df_temp.columns:
                        df_temp.insert(0, 'Set', set_name)
                    all_lmm_stats.append(df_temp)
            
            if all_lmm_stats:
                pd.concat(all_lmm_stats, ignore_index=True).to_excel(writer, sheet_name='All_Folds_Flattened', index=False)
            else:
                pd.DataFrame(['No Data']).to_excel(writer, sheet_name='No_Data', index=False)

    # ---------------------------------------------------------
    # 3. Save LASSO Results (FLATTENED)
    # ---------------------------------------------------------
    lasso_file_path = os.path.join(excel_dir, "LASSO_Rankings_All_Sets.xlsx")
    with pd.ExcelWriter(lasso_file_path, engine='openpyxl') as writer:
        all_lasso_stats = []
        for set_name in sets_config:
            for fold_key, df_stat in lasso_stats_log[set_name].items():
                df_temp = df_stat.copy()
                df_temp.insert(0, 'Fold', fold_key)
                if 'Set' not in df_temp.columns:
                    df_temp.insert(0, 'Set', set_name)
                all_lasso_stats.append(df_temp)
        
        if all_lasso_stats:
            pd.concat(all_lasso_stats, ignore_index=True).to_excel(writer, sheet_name='All_Folds_Flattened', index=False)
        else:
            pd.DataFrame(['No LASSO Data']).to_excel(writer, sheet_name='No_Data', index=False)

    # ---------------------------------------------------------
    # 3b. Reduced model: Set B·Set C, Top_k별 변수 선택 빈도
    # ---------------------------------------------------------
    # [REVISION] reduced model: Top_k를 학습한 fold에서 Rank<=k 인 변수만 센다.
    reduced_freq_path = os.path.join(excel_dir, "Reduced_Model_Feature_Frequency.xlsx")
    reduced_set_names = ['Set_B (Microbiome)', 'Set_C (Integrated)']
    reduced_sheets = []
    for set_name in reduced_set_names:
        fold_tables = lasso_stats_log.get(set_name, {})
        total_folds = len(fold_tables)
        ks = set()
        for df_stat in fold_tables.values():
            ks.update(range(5, len(df_stat), 5))
        set_tag = 'SetB' if set_name.startswith('Set_B') else 'SetC'
        for k in sorted(ks):
            picked = {}
            topk_folds = 0
            for df_stat in fold_tables.values():
                if len(df_stat) <= k:
                    continue
                topk_folds += 1
                sub = df_stat[df_stat['Rank'] <= k]
                for feat, coef, rank in zip(sub['Feature'], sub['LASSO_Coefficient'], sub['Rank']):
                    slot = picked.setdefault(feat, {'coef': [], 'rank': []})
                    slot['coef'].append(float(coef))
                    slot['rank'].append(float(rank))
            records = []
            for feat, slot in picked.items():
                coefs = np.asarray(slot['coef'], dtype=float)
                records.append({
                    'Set': set_name,
                    'Subset': f'Top_{k}',
                    'Feature': feat,
                    'Selection_Count': int(len(coefs)),
                    'Topk_Folds': int(topk_folds),
                    'Total_Folds': int(total_folds),
                    'Frequency_Pct': float(len(coefs) / topk_folds * 100) if topk_folds else np.nan,
                    'Mean_Rank': float(np.mean(slot['rank'])),
                    'Mean_Coefficient': float(np.mean(coefs)),
                    'Std_Coefficient': float(np.std(coefs, ddof=1)) if len(coefs) > 1 else 0.0,
                    'Mean_Absolute_Coefficient': float(np.mean(np.abs(coefs))),
                })
            freq_df = pd.DataFrame(records)
            if freq_df.empty:
                continue
            freq_df = freq_df.sort_values(
                ['Selection_Count', 'Mean_Absolute_Coefficient'],
                ascending=[False, False],
            ).reset_index(drop=True)
            freq_df.insert(2, 'Frequency_Rank', np.arange(1, len(freq_df) + 1))
            reduced_sheets.append((f'{set_tag}_Top_{k}'[:31], freq_df))

    with pd.ExcelWriter(reduced_freq_path, engine='openpyxl') as writer:
        if reduced_sheets:
            pd.concat([df for _, df in reduced_sheets], ignore_index=True).to_excel(
                writer, sheet_name='All_Reduced', index=False
            )
            for sheet_name, freq_df in reduced_sheets:
                freq_df.to_excel(writer, sheet_name=sheet_name, index=False)
        else:
            pd.DataFrame(['No reduced-model features']).to_excel(writer, sheet_name='No_Data', index=False)
    print(f"[Output] Reduced-model feature frequency saved ({len(reduced_sheets)} Top_k sheets): {reduced_freq_path}")

    # ---------------------------------------------------------
    # 4. Save PCA input: Set C LASSO features selected in >=50% of folds
    # ---------------------------------------------------------
    try:
        set_c_lasso_frames = []
        for fold_key, df_stat in lasso_stats_log[SET_C_NAME].items():
            df_temp = df_stat.copy()
            df_temp.insert(0, 'Fold', fold_key)
            set_c_lasso_frames.append(df_temp)
        set_c_lasso = pd.concat(set_c_lasso_frames, ignore_index=True) if set_c_lasso_frames else pd.DataFrame()
        stability_c = summarize_lasso_frequency(set_c_lasso)

        micro_cols_full = filter_rare_microbiome(X, MICROBIOME_VARS, min_prevalence=0.01)
        selected_pca_df, pca_input_df = build_stable_pca_input(
            X, df['SampleID'], y, df['DH'], clinic_cols, micro_cols_full, stability_c, threshold_pct=50,
        )
        pca_input_path = save_stable_pca_input(
            os.path.join(excel_dir, PCA_INPUT_FILENAME), selected_pca_df, pca_input_df, threshold_pct=50,
        )
        n_missing = int((~selected_pca_df['In_PCA_Input']).sum()) if not selected_pca_df.empty else 0
        print(f"[Output] PCA input saved ({len(selected_pca_df)} Set C features >=50%, {n_missing} not found): {pca_input_path}")
        pca_result_path = run_pca_from_input_excel(pca_input_path, os.path.join(excel_dir, PCA_RESULT_FILENAME))
        if pca_result_path:
            print(f"[Output] PCA results saved: {pca_result_path}")
    except Exception as e:
        print(f"⚠️ Could not save PCA input: {e}")

    print("All metrics, matrices, and statistical logs saved successfully.")

    print("\n" + "="*60)
    print(f"📊 [BIOMARKER STABILITY] LASSO Feature Selection (Out of {global_fold_no} Folds)")
    print("="*60)

    for s in sets_config:
        if s == 'Set_A (Clinical)': continue
        
        all_feats = []
        for fold_feats in selected_features_log[s]:
            all_feats.extend(fold_feats)
            
        feat_counts = Counter(all_feats)
        
        print(f"\n--- {s} Stability (Top 20) ---")
        for feat, count in feat_counts.most_common(20):
            perc = (count / global_fold_no) * 100
            print(f"   {feat:<40} | {count}/{global_fold_no} folds ({perc:.1f}%)")


    print("\n--- SHAP Interpretability Analysis (Consensus Model) ---")
    best_set, best_sub, best_model_name = best_model_config

    # 1. Extract Stable Consensus Features (Selected in >= 50% of folds)
    all_selected_features = []
    for fold_features in selected_features_log[best_set]:
        limit = len(fold_features) if best_sub == 'All' else int(best_sub.split('_')[1])
        all_selected_features.extend(fold_features[:limit])

    feat_counts = Counter(all_selected_features)
    min_fold_threshold = int(np.ceil(len(selected_features_log[best_set]) * 0.50))  # [REVISION] 실제 fold 수의 50% (5FOLDCV: 500, LOPOCV: 참여자 수)
    consensus_features = [feat for feat, count in feat_counts.most_common() if count >= min_fold_threshold]

    if not consensus_features:
        # Fallback to top 15 most frequent features if threshold is too strict
        consensus_features = [feat for feat, _ in feat_counts.most_common(15)]

    if consensus_features:
        print(f"   Building Consensus Model with {len(consensus_features)} stable features for SHAP...")
        X_shap = X.copy()
        
        # Preprocessing: Rare Taxa Filter + CLR
        if 'Microbiome' in best_set or 'Integrated' in best_set:
            micro_cols_step1 = filter_rare_microbiome(X_shap, MICROBIOME_VARS, min_prevalence=0.01)
            clr = CLRTransformer()
            X_shap_micro_clr = pd.DataFrame(
                StandardScaler().fit_transform(clr.fit_transform(X_shap[micro_cols_step1])),  # [REVISION] scaler
                columns=micro_cols_step1, 
                index=X_shap.index
            )
            X_shap = X_shap.drop(columns=[c for c in MICROBIOME_VARS if c in X_shap.columns])
            X_shap = pd.concat([X_shap, X_shap_micro_clr], axis=1)
            
        # Preprocessing: Clinical Scaling
        if 'Clinical' in best_set or 'Integrated' in best_set:
            scaler = StandardScaler()   # [REVISION] scaler: 임상도 z-score 표준화
            clinic_avail = [c for c in CLINICAL_VARS if c in X_shap.columns]
            X_shap[clinic_avail] = scaler.fit_transform(X_shap[clinic_avail])
        
        final_features_list = [f for f in consensus_features if f in X_shap.columns]
        X_explain = X_shap[final_features_list].copy()
        
        final_model = clone(models_dict[best_model_name])
        
        if ENABLE_DOWNSAMPLING:
            rus_shap = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=1, random_state=42)
            X_fit, y_fit = rus_shap.fit_resample(X_explain, y)
            final_model.fit(X_fit, y_fit)
        else:
            classes = np.unique(y)
            w_array = compute_class_weight('balanced', classes=classes, y=y)
            weight_dict = dict(zip(classes, w_array))
            sample_weights = np.array([weight_dict[y_val] for y_val in y])

            if best_model_name in ["GradientBoosting", "XGBoost"]:
                final_model.fit(X_explain, y, sample_weight=sample_weights)
            else:
                final_model.fit(X_explain, y)

        # 2. Robust SHAP Value Extraction (Normalized to Class 0: Sarcopenia)
        try:
            clf_name = type(final_model).__name__
            
            if clf_name in ['RandomForestClassifier', 'GradientBoostingClassifier', 'LGBMClassifier', 'XGBClassifier']:
                explainer = shap.TreeExplainer(final_model)
                shap_raw = explainer.shap_values(X_explain)
            elif clf_name == 'LogisticRegression':
                explainer = shap.LinearExplainer(final_model, X_explain)
                shap_raw = explainer.shap_values(X_explain)
            else:
                bg_data = shap.sample(X_explain, min(50, len(X_explain)), random_state=42)
                explainer = shap.KernelExplainer(final_model.predict_proba, bg_data)
                shap_raw = explainer.shap_values(X_explain, nsamples=100)

            # [REVISION] SHAP: 항상 class 0 (Sarcopenia) 기준
            # list / 3D 출력은 class 0을 고르고, 단일 출력(2D)은 class 1 기준이므로 부호를 뒤집는다.
            shap_is_single_output = not isinstance(shap_raw, list) and np.ndim(shap_raw) == 2
            shap_values = _extract_shap_2d(shap_raw, class_index=0)
            if shap_is_single_output:
                shap_values = -shap_values

            print("✅ SHAP values generated successfully.")

            # [REVISION] SHAP: 그림을 다시 그릴 수 있도록 엑셀 저장
            shap_set_tag = best_set.split(' ')[0]
            shap_excel_path = os.path.join(excel_dir, f"SHAP_Values_{shap_set_tag}_{best_model_name}.xlsx")
            shap_index = pd.Index(df.loc[X_explain.index, 'SampleID'].values, name='SampleID')
            shap_values_df = pd.DataFrame(shap_values, columns=X_explain.columns, index=shap_index)
            feature_values_df = pd.DataFrame(X_explain.values, columns=X_explain.columns, index=shap_index)
            mean_abs_shap_df = pd.DataFrame({
                'Feature': X_explain.columns,
                'Mean_Abs_SHAP': np.abs(shap_values).mean(axis=0),
                'Mean_SHAP': shap_values.mean(axis=0),
            }).sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
            mean_abs_shap_df.insert(0, 'Rank', np.arange(1, len(mean_abs_shap_df) + 1))
            shap_info_df = pd.DataFrame([{
                'Set': best_set,
                'Subset': best_sub,
                'Model': best_model_name,
                'Explainer': type(explainer).__name__,
                'N_Features': X_explain.shape[1],
                'N_Samples': X_explain.shape[0],
                'SHAP_Direction': 'Class 0 (Sarcopenia): positive SHAP = higher sarcopenia risk',
                'Feature_Values': 'Scaled inputs (Clinical: StandardScaler / Microbiome: CLR + StandardScaler, full sample)',
            }])
            with pd.ExcelWriter(shap_excel_path, engine='openpyxl') as writer:
                shap_info_df.to_excel(writer, sheet_name='Info', index=False)
                shap_values_df.to_excel(writer, sheet_name='SHAP_Values', index=True)
                feature_values_df.to_excel(writer, sheet_name='Feature_Values', index=True)
                mean_abs_shap_df.to_excel(writer, sheet_name='Mean_Abs_SHAP', index=False)
            print(f"[Output] SHAP values saved: {shap_excel_path}")

            plt.figure(figsize=(10, 8))
            shap.summary_plot(shap_values, X_explain, show=False)
            plt.title(f"SHAP Summary (Target: Sarcopenia) - {best_model_name} ({best_set})")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, f"SHAP_Summary_{best_model_name}.png"), dpi=300)
            plt.close()
            print(f"✅ SHAP Summary Plot saved to {output_dir}")
            
        except Exception as e:
            print(f"⚠️ SHAP Analysis skipped due to an error: {e}")

    # ---------------------------------------------------------
    # [REVISION] SHAP: Set C 모든 모델의 SHAP 엑셀·그림 저장 (위의 전체 최고 모델 SHAP은 그대로 유지)
    # ---------------------------------------------------------
    print("\n--- SHAP for all Set C models ---")
    set_c_key = 'Set_C (Integrated)'
    c_feat_counts = Counter(f for fold_features in selected_features_log[set_c_key] for f in fold_features)
    c_consensus = [f for f, cnt in c_feat_counts.most_common() if cnt >= int(np.ceil(len(selected_features_log[set_c_key]) * 0.50))]  # [REVISION] 실제 fold 수의 50%
    if not c_consensus:
        c_consensus = [f for f, _ in c_feat_counts.most_common(15)]

    if c_consensus:
        X_c_all = X.copy()
        micro_c = filter_rare_microbiome(X_c_all, MICROBIOME_VARS, min_prevalence=0.01)
        micro_c_df = pd.DataFrame(
            StandardScaler().fit_transform(CLRTransformer().fit_transform(X_c_all[micro_c])),
            columns=micro_c, index=X_c_all.index,
        )
        X_c_all = X_c_all.drop(columns=[c for c in MICROBIOME_VARS if c in X_c_all.columns])
        X_c_all = pd.concat([X_c_all, micro_c_df], axis=1)
        clinic_c = [c for c in CLINICAL_VARS if c in X_c_all.columns]
        X_c_all[clinic_c] = StandardScaler().fit_transform(X_c_all[clinic_c])
        X_c_explain = X_c_all[[f for f in c_consensus if f in X_c_all.columns]].copy()
        c_sample_ids = df.loc[X_c_explain.index, 'SampleID'].values
        print(f"   Set C consensus features (>=50% of folds): {X_c_explain.shape[1]}")

        for m_name in models_dict.keys():
            try:
                model_c = clone(models_dict[m_name])
                if ENABLE_DOWNSAMPLING:
                    rus_c = imblearn.under_sampling.RandomUnderSampler(sampling_strategy=1, random_state=42)
                    X_fit_c, y_fit_c = rus_c.fit_resample(X_c_explain, y)
                    model_c.fit(X_fit_c, y_fit_c)
                else:
                    classes_c = np.unique(y)
                    weight_dict_c = dict(zip(classes_c, compute_class_weight('balanced', classes=classes_c, y=y)))
                    sample_weights_c = np.array([weight_dict_c[y_val] for y_val in y])
                    if m_name in ["GradientBoosting", "XGBoost"]:
                        model_c.fit(X_c_explain, y, sample_weight=sample_weights_c)
                    else:
                        model_c.fit(X_c_explain, y)

                shap_c, explainer_c = _shap_values_class0(model_c, X_c_explain)
                c_auc = metrics_df[(metrics_df['Set'] == set_c_key) & (metrics_df['Subset'] == 'All') & (metrics_df['Model'] == m_name)]['AUROC']
                info_c = {
                    'Set': set_c_key,
                    'Subset': 'All',
                    'Model': m_name,
                    'Pooled_AUROC': float(c_auc.iloc[0]) if not c_auc.empty else np.nan,
                    'Explainer': explainer_c,
                    'N_Features': X_c_explain.shape[1],
                    'N_Samples': X_c_explain.shape[0],
                    'SHAP_Direction': 'Class 0 (Sarcopenia): positive SHAP = higher sarcopenia risk',
                    'Feature_Values': 'Scaled inputs (Clinical: StandardScaler / Microbiome: CLR + StandardScaler, full sample)',
                }
                c_excel_path = _save_shap_excel(
                    os.path.join(excel_dir, f"SHAP_Values_SetC_AllModels_{m_name}.xlsx"),
                    shap_c, X_c_explain, c_sample_ids, info_c,
                )

                plt.figure(figsize=(10, 8))
                shap.summary_plot(shap_c, X_c_explain, show=False)
                plt.title(f"SHAP Summary (Target: Sarcopenia) - {m_name} ({set_c_key})")
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, f"SHAP_Summary_SetC_{m_name}.png"), dpi=300)
                plt.close()
                print(f"   [Output] {m_name}: {c_excel_path}")
            except Exception as e:
                print(f"   ⚠️ Set C SHAP skipped for {m_name}: {e}")

    # [REVISION] candidate biomarker: SHAP consensus 뒤, Set B·Set C LASSO 50% 변수의 단변량 GEE와 Spearman
    try:
        save_candidate_biomarker_univariable(
            X, y, df['DH'], groups, selected_features_log,
            MICROBIOME_VARS, CLINICAL_VARS, excel_dir,
        )
    except Exception as e:
        print(f"⚠️ Candidate biomarker univariable analysis skipped: {e}")