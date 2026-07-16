"""
ROC/AUROC 비교용 진단 JSON. Merged 원본 엑셀은 읽기만 하고 수정하지 않음.

메인 스크립트 맨 끝에서 한 번만:

    from src.debug_roc_trace import write_trace_bundle
    write_trace_bundle(
        output_dir, "main_p_p",
        merged_path=file_path, df=df, y=y, micro_cols=micro_cols, clinic_cols=clinic_cols,
        full_results=full_results, best_c=best_c, best_c_clinical=best_c_clinical,
        res_df=res_df, fold_df=fold_df,
        best_models_predictions=best_models_predictions,
        best_models_names=best_models_names,
        auc_for_legend=globals().get("auc_for_legend"),
    )
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime
from typing import Any, Optional

import numpy as np
import pandas as pd

_state: dict[str, Any] = {"phases": {}}


def reset() -> None:
    global _state
    _state = {"phases": {}}


def _json_safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        if isinstance(v, float) and (np.isnan(v) or np.isinf(v)):
            return None
        return v
    if isinstance(v, np.generic):
        x = v.item()
        if isinstance(x, float) and (np.isnan(x) or np.isinf(x)):
            return None
        return x
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _json_safe(val) for k, val in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json_safe(x) for x in v]
    return str(v)


def df_fingerprint(df: Optional[pd.DataFrame]) -> dict[str, Any]:
    if df is None or df.empty:
        return {"n_rows": 0, "n_cols": 0, "columns_md5": None}
    cols = ",".join(sorted(str(c) for c in df.columns))
    return {
        "n_rows": int(len(df)),
        "n_cols": int(len(df.columns)),
        "columns_md5": hashlib.md5(cols.encode("utf-8")).hexdigest(),
    }


def micro_cols_fingerprint(micro_cols: Optional[list]) -> dict[str, Any]:
    if not micro_cols:
        return {"n": 0, "md5": hashlib.md5(b"").hexdigest(), "first_15": [], "last_15": []}
    names = sorted(str(x) for x in micro_cols)
    return {
        "n": len(names),
        "md5": hashlib.md5(",".join(names).encode("utf-8")).hexdigest(),
        "first_15": names[:15],
        "last_15": names[-15:] if len(names) > 15 else [],
    }


def proba_fingerprint(proba: Any) -> dict[str, Any]:
    a = np.asarray(proba, dtype=np.float64).ravel()
    if not a.size:
        return {"n": 0, "md5": None, "min": None, "max": None, "mean": None}
    b = np.ascontiguousarray(a)
    return {
        "n": int(b.size),
        "min": float(b.min()),
        "max": float(b.max()),
        "mean": float(b.mean()),
        "md5": hashlib.md5(b.tobytes()).hexdigest(),
    }


def summarize_results_df(res_df: Optional[pd.DataFrame], max_rows: int = 200) -> Optional[list]:
    if res_df is None or res_df.empty:
        return None
    keep = [c for c in ("Set", "Model", "AUROC (Mean)", "AUROC (Std)", "AUROC (Train)") if c in res_df.columns]
    sub = res_df[keep].head(max_rows) if keep else res_df.head(min(30, len(res_df)))
    sub = sub.copy()
    num = sub.select_dtypes(include=[np.number])
    if len(num.columns):
        sub[num.columns] = sub[num.columns].round(6)
    return sub.to_dict(orient="records")


def summarize_fold_df(fold_df: Optional[pd.DataFrame], max_rows: int = 400) -> Optional[list]:
    if fold_df is None or fold_df.empty:
        return None
    sub = fold_df.head(max_rows).copy()
    num = sub.select_dtypes(include=[np.number])
    if len(num.columns):
        sub[num.columns] = sub[num.columns].round(6)
    return sub.to_dict(orient="records")


def sklearn_roc_snapshot(y_true: Any, proba_dict: dict) -> dict[str, Any]:
    try:
        from sklearn.metrics import roc_auc_score
    except Exception as e:
        return {"error": str(e)}
    y_arr = np.asarray(y_true).ravel()
    out: dict[str, Any] = {}
    for name, proba in proba_dict.items():
        try:
            p = np.asarray(proba).ravel()
            if p.size != y_arr.size:
                out[str(name)] = {"error": "size_mismatch", "n_y": int(y_arr.size), "n_p": int(p.size)}
                continue
            out[str(name)] = {"roc_auc_score_pos0": float(roc_auc_score(y_arr, p, pos_label=0))}
        except Exception as ex:
            out[str(name)] = {"error": str(ex)}
    return out


def set_phase(phase_name: str, **kwargs: Any) -> None:
    if "phases" not in _state:
        _state["phases"] = {}
    _state["phases"][phase_name] = _json_safe(kwargs)


def write_json(output_dir: str, script_tag: str = "main", extra: Optional[dict] = None) -> str:
    excel_dir = os.path.join(output_dir, "04_Excel")
    os.makedirs(excel_dir, exist_ok=True)
    out_path = os.path.join(excel_dir, f"debug_roc_trace_{script_tag}.json")
    payload: dict[str, Any] = {
        "written_at": datetime.now().isoformat(timespec="seconds"),
        "script_tag": script_tag,
        "phases": _state.get("phases", {}),
    }
    if extra:
        payload["extra"] = _json_safe(extra)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return out_path


def write_trace_bundle(
    output_dir: str,
    script_tag: str,
    *,
    merged_path: Optional[str] = None,
    df: Optional[pd.DataFrame] = None,
    y=None,
    micro_cols=None,
    clinic_cols=None,
    full_results: Optional[dict] = None,
    best_c=None,
    best_c_clinical=None,
    res_df=None,
    fold_df=None,
    best_models_predictions=None,
    best_models_names=None,
    auc_for_legend=None,
) -> str:
    """
    분석 끝에서 한 번 호출: 단계별 스냅샷을 쌓아 04_Excel/debug_roc_trace_{script_tag}.json 저장.
    """
    reset()
    try:
        if micro_cols:
            set_phase(
                "after_micro_cols",
                merged_path=merged_path,
                merged_exists=bool(merged_path and os.path.isfile(merged_path)),
                df=df_fingerprint(df),
                y_dist={str(k): int(v) for k, v in pd.Series(y).value_counts(dropna=False).items()}
                if y is not None
                else None,
                clinic_n=len(clinic_cols) if clinic_cols is not None else None,
                micro_cols=micro_cols_fingerprint(micro_cols),
            )
    except Exception as e:
        set_phase("after_micro_cols", error=str(e))

    try:
        if full_results is not None:
            bc = full_results.get("best_c")
            bcc = full_results.get("best_c_clinical")
            set_phase(
                "embedded_pipeline",
                best_c=float(bc) if bc is not None else None,
                best_c_clinical=float(bcc) if bcc is not None else None,
                pipeline_results=summarize_results_df(full_results.get("results")),
                pipeline_fold_scores=summarize_fold_df(full_results.get("fold_scores")),
            )
    except Exception as e:
        set_phase("embedded_pipeline", error=str(e))

    try:
        set_phase(
            "main_step3",
            best_c=float(best_c) if best_c is not None else None,
            best_c_clinical=float(best_c_clinical) if best_c_clinical is not None else None,
            res_df_main=summarize_results_df(res_df),
            fold_df_main=summarize_fold_df(fold_df),
        )
    except Exception as e:
        set_phase("main_step3", error=str(e))

    try:
        preds = best_models_predictions or {}
        if preds:
            _fp = {str(k): proba_fingerprint(v) for k, v in preds.items()}
            set_phase(
                "best_models_predictions",
                auc_for_legend=auc_for_legend,
                best_models_names=best_models_names,
                proba_fingerprints=_fp,
                sklearn_roc_auc_pos0=sklearn_roc_snapshot(y, preds) if y is not None else None,
            )
    except Exception as e:
        set_phase("best_models_predictions", error=str(e))

    return write_json(output_dir, script_tag=script_tag)
