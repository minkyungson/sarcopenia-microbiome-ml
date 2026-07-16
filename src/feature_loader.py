"""
피처 로더 (GitHub 업로드: 외부 feature_loader_1348 대체).
src/shared_features.py 의 목록을 반환하며, FEATURE_EXCEL_PATH가 있으면 엑셀에서 시도한다.
"""
import os

from src.shared_features import CLINICAL_FEATURES_MANUAL, MICROBIOME_FEATURES_MANUAL


def load_features_from_excel(path=None):
    """
    미생물·임상 피처 목록을 반환한다.

    path가 주어지고 파일이 있으면 엑셀 시트에서 Variable 컬럼을 읽으려 시도하고,
    실패 시 프로젝트 내 기본 목록(shared_features)을 사용한다.
    """
    excel_path = path or os.environ.get("FEATURE_EXCEL_PATH")
    if excel_path and os.path.isfile(excel_path):
        try:
            import pandas as pd

            df = pd.read_excel(excel_path)
            cols = {c.lower().strip(): c for c in df.columns.astype(str)}
            # 흔한 컬럼명 패턴 지원
            micro_col = cols.get("microbiome") or cols.get("microbiome_feature") or cols.get("variable")
            clin_col = cols.get("clinical") or cols.get("clinical_feature")
            if micro_col and clin_col:
                micro = [str(v).strip() for v in df[micro_col].dropna().tolist() if str(v).strip()]
                clin = [str(v).strip() for v in df[clin_col].dropna().tolist() if str(v).strip()]
                if micro and clin:
                    return micro, clin
        except Exception:
            pass

    # GitHub 업로드: 외부 프로젝트 없이 src 기본 목록 사용
    return list(MICROBIOME_FEATURES_MANUAL), list(CLINICAL_FEATURES_MANUAL)
