import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import os
import sys
import re
from datetime import datetime
import platform

# GitHub 업로드: 외부 "123"/feature_loader_1348 참조 제거, src 내부 모듈 사용
_HEATMAP_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_HEATMAP_DIR)  # GitHub 업로드를 위한 상대 경로 적용
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)  # 현재 저장소만 path에 추가
from src.feature_loader import load_features_from_excel

# GitHub: 대화형 확인 없이 자동 진행 (확인이 필요하면 AUTO_CONFIRM=0)
AUTO_CONFIRM = os.environ.get("AUTO_CONFIRM", "1") != "0"

def _confirm_continue(prompt):
    """배치 실행용 확인. AUTO_CONFIRM이면 True."""
    if AUTO_CONFIRM:
        print(f"{prompt} [AUTO_CONFIRM=1 → y]")
        return True
    while True:
        user_input = input(prompt).strip().lower()
        if user_input in ["y", "yes", "예", "ㅇ"]:
            return True
        if user_input in ["n", "no", "아니오", "ㄴ"]:
            return False
        print(">> 'y' 또는 'n'을 입력해주세요.")

MICROBIOME_FEATURES_MANUAL, CLINICAL_FEATURES_MANUAL = load_features_from_excel(
    path=os.environ.get('FEATURE_EXCEL_PATH')
)


def _sanitize_feature_name(text):
    """feature 이름 비교용 sanitize (공백/괄호류를 '_'로 통일)."""
    return re.sub(r'[\[\]<>\s]+', '_', str(text).strip())


def _build_microbiome_feature_set():
    """원본 + sanitize 형태를 모두 포함한 미생물 feature 집합."""
    raw = set(str(x).strip() for x in MICROBIOME_FEATURES_MANUAL)
    sanitized = set(_sanitize_feature_name(x) for x in MICROBIOME_FEATURES_MANUAL)
    return raw | sanitized


def _is_microbiome_label(text, microbiome_feature_set):
    """축/범례 텍스트가 미생물명인지 판별."""
    label = str(text).strip()
    if not label:
        return False
    if label in microbiome_feature_set:
        return True
    normalized = re.sub(r'[\s\[\]<>]+', '_', label)
    if normalized in microbiome_feature_set:
        return True
    # 미생물 feature 접두 규칙(예: B...., A....)
    return label.startswith("B.") or label.startswith("A.")


def _format_microbiome_display_name(text, microbiome_feature_set):
    """
    컬럼명(A/B.group.Genus_species...)을 표시용 학명(Genus species) 형태로.
    예: B.Grp.Genus_species -> Genus species
    잠정 속 표기 대괄호는 제거: B.Grp.[Genus]_species -> Genus species
    (접두 A/B.{그룹코드}. 를 제거한 뒤 밑줄·점을 공백으로 치환)
    """
    def _squish_display(s):
        s = re.sub(r"[\[\]]", "", s)
        return re.sub(r"\s+", " ", s).strip()

    label = str(text).strip()
    if not label:
        return label
    if not _is_microbiome_label(label, microbiome_feature_set):
        return label
    parts = label.split(".")
    if len(parts) >= 3 and parts[0] in ("A", "B"):
        tail = ".".join(parts[2:])
        s = re.sub(r"[_\.]+", " ", tail)
        return _squish_display(s)
    if len(parts) == 2 and parts[0] in ("A", "B"):
        s = re.sub(r"[_\.]+", " ", parts[1])
        return _squish_display(s)
    return label


def apply_italic_to_microbiome(ax, microbiome_feature_set):
    """축/범례: 미생물만 Genus species + 이탤릭, 그 외 normal (x·y 동일)."""
    for label in ax.get_xticklabels():
        raw = label.get_text()
        if _is_microbiome_label(raw, microbiome_feature_set):
            label.set_text(_format_microbiome_display_name(raw, microbiome_feature_set))
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")
        # 폰트 속성 유지
        label.set_fontsize(20)
        label.set_fontfamily('Times New Roman')
        label.set_rotation(45)
        label.set_ha('right')

    for label in ax.get_yticklabels():
        raw = label.get_text()
        if _is_microbiome_label(raw, microbiome_feature_set):
            label.set_text(_format_microbiome_display_name(raw, microbiome_feature_set))
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")
        # 폰트 속성 유지
        label.set_fontsize(20)
        label.set_fontfamily('Times New Roman')
        label.set_rotation(0)

    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            raw = text.get_text()
            if _is_microbiome_label(raw, microbiome_feature_set):
                text.set_text(_format_microbiome_display_name(raw, microbiome_feature_set))
                text.set_fontstyle("italic")
            else:
                text.set_fontstyle("normal")

# 폰트 설정 (Times New Roman, 크기 20)
if platform.system() == 'Darwin':  # Mac
    plt.rcParams['font.sans-serif'] = ['AppleGothic', 'Arial', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'serif']
    plt.rcParams['font.family'] = 'serif'
elif platform.system() == 'Windows':  # Windows
    plt.rcParams['font.sans-serif'] = ['Malgun Gothic', 'Arial', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'serif']
    plt.rcParams['font.family'] = 'serif'
else:  # Linux
    plt.rcParams['font.sans-serif'] = ['NanumGothic', 'DejaVu Sans', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
    plt.rcParams['font.family'] = 'serif'

plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 24
plt.rcParams['axes.titlesize'] = 24
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 24
plt.rcParams['xtick.labelsize'] = 24
plt.rcParams['ytick.labelsize'] = 24
plt.rcParams['legend.fontsize'] = 24
plt.rcParams['figure.titlesize'] = 24
plt.rcParams['figure.titleweight'] = 'bold'

# ==========================================
# 1. 파일 경로 설정 (GitHub 업로드를 위한 상대 경로 적용)
# ==========================================
_base = os.environ.get('AI_PROJECT_BASE') or _REPO_ROOT  # 외부 절대경로 제거, 저장소 루트 사용
# 더미 데이터 경로 설정: 원본 엑셀 대신 dummy_data.xlsx
input_path = os.path.join(_base, 'input', 'Data', 'Final', 'dummy_data.xlsx')
base_output_dir = os.path.join(_base, 'output')

today_str = datetime.now().strftime("%Y%m%d")

# 기본 폴더명
folder_name = f"{today_str}_Heatmap"
output_dir = os.path.join(base_output_dir, folder_name)

# 폴더 중복 시 (1), (2)... 붙여서 새로운 경로 생성
counter = 1
while os.path.exists(output_dir):
    folder_name = f"{today_str}_Heatmap({counter})"
    output_dir = os.path.join(base_output_dir, folder_name)
    counter += 1

os.makedirs(output_dir, exist_ok=True)
print(f"[DIR] 폴더 생성: {output_dir}")

def calculate_spearman_correlation(df, feature_cols, target_cols):
    """
    Spearman 상관계수와 P-value를 계산하는 함수
    """
    corr_matrix = pd.DataFrame(index=feature_cols, columns=target_cols)
    pval_matrix = pd.DataFrame(index=feature_cols, columns=target_cols)
    annot_matrix = pd.DataFrame(index=feature_cols, columns=target_cols)

    for r in feature_cols:
        for c in target_cols:
            # 결측치 제거 후 계산
            temp_df = df[[r, c]].dropna()
            if len(temp_df) < 2:
                rho, p = 0.0, 1.0
            else:
                res = stats.spearmanr(temp_df[r], temp_df[c])
                # scipy가 배열을 반환할 수 있으므로 스칼라로 변환
                rho = float(np.asarray(res.statistic if hasattr(res, 'statistic') else res[0]).flat[0])
                p = float(np.asarray(res.pvalue if hasattr(res, 'pvalue') else res[1]).flat[0])
            
            corr_matrix.loc[r, c] = rho
            pval_matrix.loc[r, c] = p
            
            # (주석용) 기본 표기는 rho 값만 유지
            annot_matrix.loc[r, c] = f"{rho:.2f}"

    return corr_matrix.astype(float), pval_matrix.astype(float), annot_matrix

def draw_correlation_heatmap(data, row_vars, col_vars, save_dir, filename="Correlation_Heatmap.png"):
    """
    [기능]
    주어진 데이터에서 행 변수(row_vars)와 열 변수(col_vars) 간의
    Spearman 상관관계를 분석하고 히트맵을 그려 저장합니다.
    """
    
    microbiome_feature_set = _build_microbiome_feature_set()

    # 1. 존재하는 컬럼만 필터링 (에러 방지)
    valid_row = [c for c in row_vars if c in data.columns]
    valid_col = [c for c in col_vars if c in data.columns]
    
    if not valid_row or not valid_col:
        print("[ERROR] 유효한 컬럼이 없습니다. 컬럼명을 확인하세요.")
        print(f"   Row vars: {row_vars}, Valid: {valid_row}")
        print(f"   Col vars: {col_vars[:5]}..., Valid: {valid_col[:5]}...")
        return

    print(f"   [CHART] Drawing Correlation Heatmap ({len(valid_row)} Row vars x {len(valid_col)} Col vars)...")

    # 2. 상관계수 및 P-value 계산
    corr_df, pval_df, _ = calculate_spearman_correlation(data, valid_row, valid_col)
    
    # 2-1. DataFrame의 index와 columns를 짧은 이름으로 변환 (visualization_p.py 방식)
    display_to_orig_row = {}
    display_to_orig_col = {}
    
    for orig_name in corr_df.index:
        display_name = _format_microbiome_display_name(orig_name, microbiome_feature_set)
        display_to_orig_row[display_name] = orig_name
    
    for orig_name in corr_df.columns:
        display_name = _format_microbiome_display_name(orig_name, microbiome_feature_set)
        display_to_orig_col[display_name] = orig_name
    
    # DataFrame의 index와 columns를 변환된 이름으로 변경
    corr_df.index = list(display_to_orig_row.keys())
    corr_df.columns = list(display_to_orig_col.keys())
    pval_df.index = list(display_to_orig_row.keys())
    pval_df.columns = list(display_to_orig_col.keys())

    # 3. 그림 그리기 — 열이 많으면 크기·DPI를 낮춰 메모리 부족 방지 (GitHub 더미 데이터 대응)
    n_rows, n_cols = len(valid_row), len(valid_col)
    cell_width = 1.0 if n_cols <= 40 else max(0.15, 40.0 / n_cols)
    cell_height = 1.0
    fig_width = min(40.0, max(10.0, n_cols * cell_width))
    fig_height = max(4.0, n_rows * cell_height)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    save_dpi = 1200 if n_cols <= 80 else (300 if n_cols <= 200 else 150)

    # 열 개수에 따라 주석 폰트 크기 조절 (박스 안에 들어가게)
    n_cells = n_rows * n_cols
    annot_size = max(8, min(20, 22 - n_cols // 8))
    annot_kws = {'size': annot_size, 'weight': 'bold', 'family': 'serif'}

    sns.heatmap(
        corr_df,
        annot=False,
        fmt="",
        cmap='coolwarm',
        center=0,
        vmin=-1.0, vmax=1.0,
        linewidths=0.5,
        linecolor='gray',
        cbar_kws={"shrink": 0.8, "label": "Spearman Rho"},
        ax=ax,
        square=False
    )
    
    # colorbar 라벨과 tick 폰트를 Times New Roman으로 설정
    cbar = ax.collections[0].colorbar
    cbar.set_label("Spearman Rho", fontfamily='Times New Roman', fontsize=20, fontweight='bold')
    for label in cbar.ax.get_yticklabels():
        label.set_fontfamily('Times New Roman')
        label.set_fontsize(20)
    
    # 셀 내부 텍스트 수동 배치:
    # - 숫자는 모든 셀에서 동일 y 위치(행 기준) 정렬
    # - 유의성 별표는 숫자 바로 아래 고정 위치에 표시
    def _star_from_p(p):
        if p < 0.001:
            return "***"
        if p < 0.01:
            return "**"
        if p < 0.05:
            return "*"
        return ""
    
    num_y_offset = 0.50
    star_y_offset = 0.58
    for i, r in enumerate(corr_df.index):
        for j, c in enumerate(corr_df.columns):
            rho = float(corr_df.loc[r, c])
            p = float(pval_df.loc[r, c])
            star = _star_from_p(p)
            ax.text(
                j + 0.5, i + num_y_offset, f"{rho:.2f}",
                ha='center', va='center',
                fontsize=annot_size, fontweight='bold', fontfamily='Times New Roman', color='black'
            )
            if star:
                ax.text(
                    j + 0.5, i + star_y_offset, star,
                    ha='center', va='center',
                    fontsize=max(8, int(annot_size * 0.9)), fontweight='bold', fontfamily='Times New Roman', color='black'
                )

    # ax.set_title('Spearman Correlation Heatmap',
    #             fontsize=20, fontfamily='serif', pad=10, fontweight='bold')
    ax.set_xlabel('')
    ax.set_ylabel('')
    
    # tick labels에 이탤릭 스타일 적용 (이름은 이미 변환되어 있음)
    # 표시 이름 -> 원본 이름으로 매핑해서 microbiome 여부 확인
    for label in ax.get_xticklabels():
        display_text = label.get_text()
        orig_name = display_to_orig_col.get(display_text, display_text)
        if _is_microbiome_label(orig_name, microbiome_feature_set):
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")
        label.set_fontsize(20)
        label.set_fontfamily('Times New Roman')
        label.set_rotation(45)
        label.set_ha('right')
    
    for label in ax.get_yticklabels():
        display_text = label.get_text()
        orig_name = display_to_orig_row.get(display_text, display_text)
        if _is_microbiome_label(orig_name, microbiome_feature_set):
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")
        label.set_fontsize(20)
        label.set_fontfamily('Times New Roman')
        label.set_rotation(0)
    
    plt.tight_layout()

    # 4. 저장 (열이 매우 많으면 고DPI에서 MemoryError 날 수 있음)
    save_path = os.path.join(save_dir, filename)
    try:
        plt.savefig(save_path, dpi=save_dpi, bbox_inches='tight')
        print(f"      [OK] Heatmap Saved: {save_path} (dpi={save_dpi})")
    except MemoryError:
        # GitHub 업로드: 대규모 히트맵 실패 시 저DPI로 재시도
        print("      [WARN] MemoryError at high DPI — retrying with dpi=72")
        try:
            plt.savefig(save_path, dpi=72, bbox_inches='tight')
            print(f"      [OK] Heatmap Saved (low DPI): {save_path}")
        except MemoryError:
            print("      [WARN] Heatmap image skipped (MemoryError). Excel stats will still be saved.")
    finally:
        plt.close()

    # 5. 엑셀로 상세 결과 저장
    results_list = []
    for r in corr_df.index:
        for c in corr_df.columns:
            rho = corr_df.loc[r, c]
            p_val = pval_df.loc[r, c]
            
            # 별표
            sig = ""
            if p_val < 0.001: sig = "***"
            elif p_val < 0.01: sig = "**"
            elif p_val < 0.05: sig = "*"
            
            results_list.append({
                'Variable_1': r,
                'Variable_2': c,
                'Spearman_Rho': round(rho, 3),
                'P-value': round(p_val, 4),
                'Significance': sig
            })
            
    if results_list:
        res_df = pd.DataFrame(results_list)
        # P-value 낮은 순(유의한 순)으로 정렬
        res_df = res_df.sort_values(by='P-value')
        
        # 엑셀 파일명 설정
        if filename == "DH_Correlation_Heatmap.png":
            excel_filename = "DH_Correlation_Results.xlsx"
        else:
            excel_filename = filename.replace('.png', '_Results.xlsx')
            if not excel_filename.endswith('.xlsx'):
                excel_filename += '.xlsx'
            
        excel_save_path = os.path.join(save_dir, excel_filename)
        res_df.to_excel(excel_save_path, index=False)
        print(f"      [OK] Excel Saved: {excel_save_path}")

# =====================================================
# 메인 실행 코드
# =====================================================
if __name__ == "__main__":
    
    # 1. 데이터 로드
    if not os.path.exists(input_path):
        print(f"오류: 파일을 찾을 수 없습니다.\n경로: {input_path}")
    else:
        print(">> 데이터 로딩 중...")
        _merged_sheet = os.environ.get("MERGED_DATA_SHEET")
        df = pd.read_excel(input_path, sheet_name=_merged_sheet if _merged_sheet else 0)
        
        # 컬럼명 앞뒤 공백 제거
        df.columns = df.columns.str.strip()
        print(f">> 로드 완료: 총 {len(df)}명 데이터")

        # 1-1. DH 값을 연속형으로 사용
        if 'DH' in df.columns:
            print(">> [설정] DH 값을 연속형 변수로 사용하여 상관분석을 진행합니다.")
        else:
            print("!! [경고] 'DH' 컬럼이 없습니다.")

        # 2. 변수 리스트 설정 (Set C LASSO 엑셀에서 로드)
        microbiome_vars = MICROBIOME_FEATURES_MANUAL.copy()
        
        # DH와의 상관관계를 보기 위해 DH를 임상변수 목록에 추가
        clinical_vars = CLINICAL_FEATURES_MANUAL + ["DH"] 

        # 3. 변수명 매칭 (공백 무시)
        col_map = {col.replace(" ", ""): col for col in df.columns}
        
        valid_microbiome = []
        missing_microbiome = []
        for var in microbiome_vars:
            clean_var = var.replace(" ", "")
            if clean_var in col_map:
                valid_microbiome.append(col_map[clean_var])
            else:
                missing_microbiome.append(var)
                print(f"   [누락됨] 미생물 '{var}'를 찾을 수 없습니다.")

        valid_clinical = []
        missing_clinical = []
        for var in clinical_vars:
            clean_var = var.replace(" ", "")
            if clean_var in col_map:
                valid_clinical.append(col_map[clean_var])
            else:
                missing_clinical.append(var)
                print(f"   [누락됨] 임상변수 '{var}'를 찾을 수 없습니다.")
        
        # 누락된 변수가 있는지 확인
        if missing_microbiome or missing_clinical:
            print("\n" + "!"*60)
            print("[경고] 다음 변수들을 찾을 수 없습니다:")
            if missing_microbiome:
                print("\n[미생물 변수 누락]:")
                for m in missing_microbiome:
                    print(f" - {m}")
            if missing_clinical:
                print("\n[임상 변수 누락]:")
                for c in missing_clinical:
                    print(f" - {c}")
            print("!"*60 + "\n")
            
            # GitHub: 배치 실행을 위해 AUTO_CONFIRM 기본값으로 자동 진행
            if not _confirm_continue(">> 누락된 변수가 있어도 계속 진행하시겠습니까? (y/n): "):
                print(">> 분석을 중단합니다.")
                exit(0)
            print(">> 계속 진행합니다...\n")
        else:
            print(">> 모든 변수가 성공적으로 매칭되었습니다!")

        # 4. 히트맵 그리기: Variable 1 = DH(행), Variable 2 = 나머지 변수(열)
        other_clinical = [c for c in valid_clinical if c != 'DH']
        row_vars = ['DH']                              # Variable 1 = DH (행, 1개)
        col_vars = valid_microbiome + other_clinical   # Variable 2 = 나머지 변수 (열)
        
        if row_vars and col_vars:
            print(f">> [설정] 행(Variable 1): DH / 열(Variable 2): 총 {len(col_vars)}개 변수")
            draw_correlation_heatmap(df, row_vars, col_vars, output_dir, filename="DH_Correlation_Heatmap.png")
        else:
            print("분석할 유효한 변수가 없습니다.")