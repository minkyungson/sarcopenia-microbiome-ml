"""
Set C LASSO 안정 변수(fold 선택 빈도 기준)로 PCA 입력 엑셀과 PCA 결과 엑셀을 만든다.
main_p_revisionver.py는 입력 엑셀을 저장하고, Figure_plotting.py는 그 엑셀로 PCA를 돌려 그림을 그린다.
"""
import os

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import RobustScaler, StandardScaler  # [REVISION] scaler

from src.preprocessing import CLRTransformer

SET_C_NAME = "Set_C (Integrated)"
PCA_INPUT_FILENAME = "PCA_Input_SetC_Stable50.xlsx"
PCA_RESULT_FILENAME = "PCA_SetC_Stable50.xlsx"
PCA_FILE_SUFFIX = "setc_stable50"


def summarize_lasso_frequency(lasso_df):
    """
    LASSO_Rankings 형식(Fold, Feature, LASSO_Coefficient)에서 변수별 선택 빈도를 계산한다.
    Figure 2(Table_LASSO_Stability)와 같은 기준: 선택된 fold 수 / 전체 fold 수.
    """
    if lasso_df is None or lasso_df.empty:
        return pd.DataFrame(columns=['Feature', 'Selection_Count', 'Total_Folds', 'Frequency_Pct', 'Mean_Coefficient'])

    if 'Repeat' in lasso_df.columns and 'Fold' in lasso_df.columns:
        total_folds = len(lasso_df[['Repeat', 'Fold']].drop_duplicates())
    else:
        total_folds = lasso_df['Fold'].nunique()

    counts = lasso_df['Feature'].value_counts()
    mean_coefs = lasso_df.groupby('Feature')['LASSO_Coefficient'].mean()
    return pd.DataFrame({
        'Feature': counts.index,
        'Selection_Count': counts.values,
        'Total_Folds': total_folds,
        'Frequency_Pct': counts.values / total_folds * 100,
        'Mean_Coefficient': mean_coefs.reindex(counts.index).values,
    })


def build_stable_pca_input(X, sample_ids, y, dh, clinic_cols, micro_cols, stability_df, threshold_pct=50):
    """
    선택 빈도 threshold_pct% 이상인 Set C 변수의 환자별 값을 만든다.
    CV와 같은 변환을 전체 표본에 한 번 적용한다: 임상은 StandardScaler,
    미생물은 희소균 필터 후 전체 미생물에 CLR → StandardScaler.
    CLR 값은 함께 들어간 균 전체에 따라 달라지므로, 선택 변수만이 아니라 micro_cols 전체에 적용한 뒤 고른다.
    """
    selected = stability_df[stability_df['Frequency_Pct'] >= threshold_pct].copy()
    selected = selected.sort_values('Frequency_Pct', ascending=False).reset_index(drop=True)

    clinic_cols = [c for c in clinic_cols if c in X.columns]
    micro_cols = [c for c in micro_cols if c in X.columns]

    parts = []
    if clinic_cols:
        clinic_scaled = StandardScaler().fit_transform(X[clinic_cols])  # [REVISION] scaler
        parts.append(pd.DataFrame(clinic_scaled, columns=clinic_cols, index=X.index))
    if micro_cols:
        micro_clr = StandardScaler().fit_transform(CLRTransformer().fit_transform(X[micro_cols]))  # [REVISION] scaler
        parts.append(pd.DataFrame(micro_clr, columns=micro_cols, index=X.index))
    transformed = pd.concat(parts, axis=1) if parts else pd.DataFrame(index=X.index)

    selected['Feature_Type'] = np.where(
        selected['Feature'].isin(clinic_cols), 'Clinical',
        np.where(selected['Feature'].isin(micro_cols), 'Microbiome', 'Not_Found'),
    )
    selected['In_PCA_Input'] = selected['Feature'].isin(transformed.columns)
    use_cols = selected.loc[selected['In_PCA_Input'], 'Feature'].tolist()

    pca_input = transformed[use_cols].copy()
    pca_input.insert(0, 'DH', np.asarray(dh))
    pca_input.insert(0, 'Diagnosis_Code', np.asarray(y))
    pca_input.index = pd.Index(np.asarray(sample_ids), name='SampleID')
    return selected, pca_input


def save_stable_pca_input(excel_path, selected_df, pca_input_df, threshold_pct=50):
    info = pd.DataFrame([{
        'Set': SET_C_NAME,
        'Frequency_Threshold_Pct': threshold_pct,
        'Total_Folds': int(selected_df['Total_Folds'].iloc[0]) if not selected_df.empty else 0,
        'N_Selected': len(selected_df),
        'N_In_PCA_Input': int(selected_df['In_PCA_Input'].sum()) if not selected_df.empty else 0,
        'N_Samples': len(pca_input_df),
        'Preprocessing': 'Clinical: StandardScaler / Microbiome: prevalence filter + CLR + StandardScaler (full sample, once)',  # [REVISION] scaler
    }])
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        info.to_excel(writer, sheet_name='Info', index=False)
        selected_df.to_excel(writer, sheet_name='Selected_Features', index=False)
        pca_input_df.to_excel(writer, sheet_name='PCA_Input', index=True)
    return excel_path


def run_pca_from_input_excel(input_path, output_path, file_suffix=PCA_FILE_SUFFIX):
    """
    PCA 입력 엑셀(PCA_Input 시트)로 PCA를 돌리고, Visualizer가 읽는 형식으로 저장한다.
    시트: Visualization_Info, PCA_Coordinates, Explained_Variance, Loadings.
    """
    pca_input = pd.read_excel(input_path, sheet_name='PCA_Input', index_col=0)
    y_codes = pca_input['Diagnosis_Code'].to_numpy()
    features = pca_input.drop(columns=['Diagnosis_Code', 'DH'], errors='ignore')

    n_components = int(min(20, features.shape[0], features.shape[1]))
    if n_components < 2:
        print(f"   ⚠️ PCA 변수가 {features.shape[1]}개라 PCA를 건너뜁니다.")
        return None

    pca = PCA(n_components=n_components, random_state=42)
    X_pca = pca.fit_transform(features.values)
    clusters = KMeans(n_clusters=max(1, len(np.unique(y_codes))), random_state=42, n_init=10).fit_predict(X_pca[:, :2])

    pc_cols = [f"PC{i+1}" for i in range(n_components)]
    coords = pd.DataFrame(X_pca, columns=pc_cols, index=features.index)
    coords['Cluster'] = clusters + 1
    coords['Cluster_0based'] = clusters
    coords['Diagnosis_Code'] = y_codes
    coords['Diagnosis'] = coords['Diagnosis_Code'].map({0: "DH<18", 1: "DH≥18"})

    exp_var = pd.DataFrame({
        'PC': pc_cols,
        'Explained_Variance_Ratio': pca.explained_variance_ratio_,
        'Cumulative_Explained_Variance': np.cumsum(pca.explained_variance_ratio_),
    })
    loadings = pd.DataFrame(pca.components_.T, index=features.columns, columns=pc_cols)
    loadings.index.name = 'Feature'
    viz_info = pd.DataFrame([{
        'Version_Title': 'Set C LASSO features selected in >=50% of folds',
        'File_Suffix': file_suffix,
    }])

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
        viz_info.to_excel(writer, sheet_name='Visualization_Info', index=False)
        coords.to_excel(writer, sheet_name='PCA_Coordinates', index=True)
        exp_var.to_excel(writer, sheet_name='Explained_Variance', index=False)
        loadings.to_excel(writer, sheet_name='Loadings', index=True)
    return output_path
