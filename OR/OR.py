import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import zscore
import os
import sys
import re
from datetime import datetime
import warnings
import matplotlib.pyplot as plt
import platform

# GitHub 업로드: 외부 "123"/feature_loader_1348 참조 제거, src 내부 모듈 사용
_OR_DIR = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.dirname(_OR_DIR)  # GitHub 업로드를 위한 상대 경로 적용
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
    """123/main_p 시각화와 동일 판별: 수동 목록 + B./A. 접두."""
    label = str(text).strip()
    if not label:
        return False
    if label in microbiome_feature_set or _sanitize_feature_name(label) in microbiome_feature_set:
        return True
    return label.startswith("B.") or label.startswith("A.")


def _format_microbiome_display_name(text):
    """
    B.Group.Genus_species → Genus species (visualization_p와 동일).
    A/B.{그룹}. 이후 전체 꼬리에서 _·. → 공백.
    """
    label = str(text).strip()
    if not label:
        return label
    parts = label.split(".")
    if len(parts) >= 3 and parts[0] in ("A", "B"):
        tail = ".".join(parts[2:])
        s = re.sub(r"[_\.]+", " ", tail)
        return re.sub(r"\s+", " ", s).strip()
    if len(parts) == 2 and parts[0] in ("A", "B"):
        s = re.sub(r"[_\.]+", " ", parts[1])
        return re.sub(r"\s+", " ", s).strip()
    return label


def _format_plot_feature_label(raw, microbiome_feature_set):
    """그래프 표시용 라벨: 미생물만 학명 축약."""
    s = str(raw).strip() if raw is not None else ""
    if not s:
        return s
    if _is_microbiome_label(s, microbiome_feature_set):
        return _format_microbiome_display_name(s)
    return s


def apply_italic_to_microbiome(ax, microbiome_feature_set):
    """축/범례: 미생물은 학명 표기 + 이탤릭, 그 외는 normal (히트맵 등 공용)."""
    for label in ax.get_xticklabels():
        raw = label.get_text()
        if _is_microbiome_label(raw, microbiome_feature_set):
            label.set_text(_format_microbiome_display_name(raw))
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")

    for label in ax.get_yticklabels():
        raw = label.get_text()
        if _is_microbiome_label(raw, microbiome_feature_set):
            label.set_text(_format_microbiome_display_name(raw))
            label.set_fontstyle("italic")
        else:
            label.set_fontstyle("normal")

    legend = ax.get_legend()
    if legend:
        for text in legend.get_texts():
            raw = text.get_text()
            if _is_microbiome_label(raw, microbiome_feature_set):
                text.set_text(_format_microbiome_display_name(raw))
                text.set_fontstyle("italic")
            else:
                text.set_fontstyle("normal")

# ==========================================
# 1. 파일 경로 설정 (GitHub 업로드를 위한 상대 경로 적용)
# ==========================================
_base = os.environ.get('AI_PROJECT_BASE') or _REPO_ROOT  # 외부 절대경로 제거, 저장소 루트 사용
# 더미 데이터 경로 설정: 원본 엑셀 대신 dummy_data.xlsx
input_path = os.path.join(_base, 'input', 'Data', 'Final', 'dummy_data.xlsx')
base_output_dir = os.path.join(_base, 'output')
today_str = datetime.now().strftime("%Y%m%d")

# 기본 폴더명
folder_name = f"{today_str}_OR"
output_dir = os.path.join(base_output_dir, folder_name)

# 폴더 중복 시 (1), (2)... 붙여서 새로운 경로 생성
counter = 1
while os.path.exists(output_dir):
    folder_name = f"{today_str}_OR({counter})"
    output_dir = os.path.join(base_output_dir, folder_name)
    counter += 1

os.makedirs(output_dir, exist_ok=True)
print(f"[DIR] 폴더 생성: {output_dir}")

output_path = os.path.join(output_dir, 'Sarcopenia_Risk_Analysis_Result.xlsx')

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
# 2. 데이터 불러오기
# ==========================================
if not os.path.exists(input_path):
    print(f"오류: 파일을 찾을 수 없습니다.\n경로: {input_path}")
else:
    microbiome_feature_set = _build_microbiome_feature_set()
    print(">> 데이터 로딩 중...")
    _merged_sheet = os.environ.get("MERGED_DATA_SHEET")
    df = pd.read_excel(input_path, sheet_name=_merged_sheet if _merged_sheet else 0)
    
    # 컬럼명 앞뒤 공백 제거 (에러 방지)
    df.columns = df.columns.str.strip()
    print(f">> 로드 완료: 총 {len(df)}명 데이터")

    # ==========================================
    # 3. 변수 리스트 설정 (Set C LASSO 엑셀에서 로드)
    # ==========================================
    microbiome_vars = list(MICROBIOME_FEATURES_MANUAL)
    clinical_vars = list(CLINICAL_FEATURES_MANUAL) 

    # ==========================================
    # 4. 전처리
    # ==========================================
    
    # (1) 이진 outcome — 123/main_p.py 와 동일: DH<18 → 0(근감소), DH≥18 → 1(정상)
    if 'DH' in df.columns:
        df['target'] = (df['DH'] >= 18).astype(int)
        n0 = (df['target'] == 0).sum()
        n1 = (df['target'] == 1).sum()
        print(f">> [Target] 근감소 DH<18 (0): {n0}명, 정상 DH≥18 (1): {n1}명 (main_p.py와 동일 인코딩)")
    else:
        print("!! 오류: 'DH' 컬럼이 없습니다.")

    # (2) 변수명 매칭 (공백 무시하고 찾기)
    # 엑셀의 모든 컬럼명을 { "공백제거된이름": "원본이름" } 형태로 매핑
    col_map = {col.replace(" ", ""): col for col in df.columns}
    
    valid_microbiome = []
    missing_microbiome = []

    print("\n>> 변수명 자동 매칭 시작 (공백 무시)...")
    for var in microbiome_vars:
        # 코드에 적힌 변수명에서 공백 제거
        clean_var = var.replace(" ", "")
        
        if clean_var in col_map:
            # 매칭되는 엑셀의 실제 컬럼명을 가져옴
            real_col_name = col_map[clean_var]
            valid_microbiome.append(real_col_name)
            # 이름이 다를 경우에만 로그 출력
            if var != real_col_name:
                print(f"   [매칭됨] '{var}' -> 엑셀컬럼: '{real_col_name}'")
        else:
            missing_microbiome.append(var)
            
    # 임상변수도 동일하게 처리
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

    # ==========================================
    # 4-1. 전처리 옵션 설정 (Z-score 사용 여부)
    # ==========================================
    USE_Z_SCORE = True  # True: Z-score 변환 수행, False: 원본 데이터 사용

    # (3) Z-score 변환 및 분석할 컬럼 리스트 생성
    analyze_cols = []

    # 미생물 변수 처리
    for col in valid_microbiome:
        if USE_Z_SCORE:
            # Z-score 변환
            z_col_name = col  # 변수명 뒤에 _z 안 붙임 (원본 이름 유지)
            df[z_col_name] = zscore(df[col].fillna(0))
            analyze_cols.append(z_col_name)
        else:
            analyze_cols.append(col) # 원본 사용
        
    # 임상지표 -> 그대로 추가
    for col in valid_clinical:
        analyze_cols.append(col)

    if USE_Z_SCORE:
        print(">> [설정] Z-score 변환: ON")
    else:
        print(">> [설정] Z-score 변환: OFF (원본 데이터 사용)")

    # ==========================================
    # 5. 로지스틱 회귀분석 수행
    # ==========================================
    print(">> 분석 시작 (잠시만 기다려주세요)...")
    results_list = []
    
    # 경고 필터링 설정 (수렴 실패와 오버플로우 경고는 무시하되, 결과는 검증)
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*overflow.*')
    warnings.filterwarnings('ignore', category=RuntimeWarning, message='.*exp.*')

    for var in analyze_cols:
        try:
            X = df[[var]]
            y = df['target']
            X = sm.add_constant(X) # 상수항
            
            # 모델 학습 (수렴 실패 경고는 무시하되 결과 확인)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore', category=RuntimeWarning)
                model = sm.Logit(y, X).fit(disp=0, method='lbfgs', maxiter=1000)
            
            # 수렴 상태 확인
            converged = model.mle_retvals.get('converged', True) if hasattr(model, 'mle_retvals') else True
            
            # 계수 추출 및 안전한 OR 계산
            coef = model.params[var]
            conf_int = model.conf_int().loc[var]
            
            # 오버플로우 방지를 위한 안전한 exp 계산
            def safe_exp(x):
                """오버플로우를 방지하는 안전한 exp 계산"""
                try:
                    # 매우 큰 값은 제한
                    x_clipped = np.clip(x, -700, 700)  # exp(700)은 약 1e304
                    result = np.exp(x_clipped)
                    if np.isinf(result) or result > 1e10:
                        return np.inf
                    return result
                except:
                    return np.nan
            
            or_value = safe_exp(coef)
            ci_lower = safe_exp(conf_int[0])
            ci_upper = safe_exp(conf_int[1])
            
            # 결과값 추출
            res_data = {
                'Variable': var,
                'OR (Odds Ratio)': round(or_value, 3) if not (np.isinf(or_value) or np.isnan(or_value)) else 'Inf' if np.isinf(or_value) else 'NaN',
                'CI_Lower (95%)': round(ci_lower, 3) if not (np.isinf(ci_lower) or np.isnan(ci_lower)) else 'Inf' if np.isinf(ci_lower) else 'NaN',
                'CI_Upper (95%)': round(ci_upper, 3) if not (np.isinf(ci_upper) or np.isnan(ci_upper)) else 'Inf' if np.isinf(ci_upper) else 'NaN',
                'P-value': round(model.pvalues[var], 4),
                'Converged': 'Yes' if converged else 'No'
            }
            
            # 유의성(Significance) 표시 추가 (논문 작성 편의용)
            if res_data['P-value'] < 0.05:
                res_data['Significance'] = '*'
            else:
                res_data['Significance'] = ''
                
            results_list.append(res_data)
            
        except Exception as e:
            print(f"[실패] {var}: {e}")
            # 에러가 나더라도 엑셀에 기록 (실패 사유 포함)
            results_list.append({
                'Variable': var,
                'OR (Odds Ratio)': 'Error',
                'CI_Lower (95%)': '-',
                'CI_Upper (95%)': '-',
                'P-value': 999, # 정렬 시 뒤로 가도록
                'Significance': f"Error: {str(e)}"
            })

    # ==========================================
    # 6. 전체 모델 통계 계산은 Forest Plot 생성 시점에 수행
    # (p < 0.05인 변수들만 사용)
    # ==========================================
    model_pvalue = None
    pseudo_r2 = None

    # ==========================================
    # 7. 엑셀로 저장
    # ==========================================
    if results_list:
        final_df = pd.DataFrame(results_list)
        
        # P-value 낮은 순으로 정렬
        final_df = final_df.sort_values(by='P-value')
        
        # 화면 출력
        print("\n" + "="*60)
        print(" [ 분석 결과 미리보기 (상위 5개) ]")
        print(final_df.head())
        print("="*60)
        
        # 엑셀 저장 실행
        try:
            final_df.to_excel(output_path, index=False)
            print(f"\n[성공] 파일이 저장되었습니다!")
            print(f"저장 위치: {output_path}")
        except PermissionError:
            print(f"\n[실패] 엑셀 파일이 열려있어서 저장할 수 없습니다. 파일을 닫고 다시 실행해주세요.")
        
        # ==========================================
        # 8. Forest Plot 생성
        # ==========================================
        print("\n>> Forest Plot 생성 중...")
        
        # 숫자로 변환 가능한 데이터만 필터링
        plot_df = final_df.copy()
        plot_df = plot_df[plot_df['OR (Odds Ratio)'] != 'Error']
        plot_df = plot_df[plot_df['OR (Odds Ratio)'] != 'Inf']
        plot_df = plot_df[plot_df['OR (Odds Ratio)'] != 'NaN']
        plot_df = plot_df[plot_df['CI_Lower (95%)'] != '-']
        plot_df = plot_df[plot_df['CI_Lower (95%)'] != 'Inf']
        plot_df = plot_df[plot_df['CI_Lower (95%)'] != 'NaN']
        plot_df = plot_df[plot_df['CI_Upper (95%)'] != '-']
        plot_df = plot_df[plot_df['CI_Upper (95%)'] != 'Inf']
        plot_df = plot_df[plot_df['CI_Upper (95%)'] != 'NaN']
        
        # 숫자로 변환
        plot_df['OR_num'] = pd.to_numeric(plot_df['OR (Odds Ratio)'], errors='coerce')
        plot_df['CI_Lower_num'] = pd.to_numeric(plot_df['CI_Lower (95%)'], errors='coerce')
        plot_df['CI_Upper_num'] = pd.to_numeric(plot_df['CI_Upper (95%)'], errors='coerce')
        
        # 유효한 데이터만 선택
        plot_df = plot_df.dropna(subset=['OR_num', 'CI_Lower_num', 'CI_Upper_num'])
        
        # P-value < 0.05인 변수만 필터링
        plot_df = plot_df[plot_df['P-value'] < 0.05]
        
        if len(plot_df) > 0:
            print(f"   [CHART] P-value < 0.05인 변수: {len(plot_df)}개")
            
            # ==========================================
            # 다변량 모델 통계 계산 (p < 0.05인 변수들만 사용)
            # ==========================================
            print("\n>> 다변량 모델 통계 계산 중 (p < 0.05인 변수들만 사용)...")
            try:
                # p < 0.05인 변수들의 이름 추출
                significant_vars = plot_df['Variable'].tolist()
                
                # 해당 변수들이 analyze_cols에 있는지 확인하고 사용
                vars_to_use = [var for var in significant_vars if var in analyze_cols]
                
                if len(vars_to_use) > 0:
                    X_all = df[vars_to_use].fillna(0)
                    y_all = df['target']
                    X_all = sm.add_constant(X_all)
                    
                    with warnings.catch_warnings():
                        warnings.filterwarnings('ignore', category=RuntimeWarning)
                        model_all = sm.Logit(y_all, X_all).fit(disp=0, method='lbfgs', maxiter=1000)
                    
                    # 전체 모델 p-value (Likelihood Ratio Test)
                    model_pvalue = model_all.llr_pvalue
                    pseudo_r2 = model_all.prsquared
                    
                    print(f"   다변량 모델 p-value: {model_pvalue:.4f}")
                    print(f"   Pseudo R²: {pseudo_r2:.4f}")
                    print(f"   사용된 변수 수: {len(vars_to_use)}개")
                else:
                    print("   [WARN] 유효한 변수가 없어 다변량 모델을 계산할 수 없습니다.")
            except Exception as e:
                print(f"   [WARN] 다변량 모델 통계 계산 실패: {e}")
                print("   Forest Plot만 생성합니다.")
            
            # OR 값이 너무 큰 경우 클리핑 (시각화를 위해)
            # CI_Upper가 너무 크면 시각화에 방해가 되므로 적절히 제한
            max_ci_upper = plot_df['CI_Upper_num'].max()
            min_ci_lower = plot_df['CI_Lower_num'].min()
            
            # OR 값이 너무 큰 경우 (예: > 50) 클리핑하여 표시
            plot_df_display = plot_df.copy()
            clip_threshold = 50  # 50 이상은 클리핑
            plot_df_display.loc[plot_df_display['CI_Upper_num'] > clip_threshold, 'CI_Upper_num'] = clip_threshold
            plot_df_display.loc[plot_df_display['OR_num'] > clip_threshold, 'OR_num'] = clip_threshold
            
            # X축 범위 설정 (log scale을 위해 적절한 범위)
            max_or = min(max_ci_upper, clip_threshold) * 2.0
            min_or = max(min_ci_lower * 0.5, 0.01)  # 최소값도 적절히 설정
            # CI 라벨이 그래프 밖으로 잘리지 않도록 우측 내부 고정 위치 사용
            ci_label_x = max_or / 1.05
            
            # 효과크기(|log(OR)|) 기준 정렬 (논문형: 효과가 큰 변수 상단)
            plot_df = plot_df.assign(
                AbsLogOR=np.abs(np.log(plot_df['OR_num'].clip(lower=1e-6)))
            ).sort_values(by='AbsLogOR', ascending=False)
            plot_df_display = plot_df_display.loc[plot_df.index]
            
            # 그림 크기 설정 (변수 개수에 따라 조정)
            n_vars = len(plot_df)
            fig_width = 14
            fig_height = max(fig_width * 0.7, n_vars * 0.7)
            
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            
            # Y축 위치 (간격을 조금 넓혀 가독성 향상)
            y_spacing = 1.5
            y_positions = np.arange(len(plot_df)) * y_spacing
            
            # 점 크기(유의성) 스케일링
            pvals = plot_df['P-value'].fillna(1.0).clip(lower=1e-6).values
            neglogp = -np.log10(pvals)
            max_neglogp = max(neglogp.max(), 1.0)
            
            # 각 변수에 대해 Forest Plot 그리기
            for i, (idx, row) in enumerate(plot_df_display.iterrows()):
                or_val = row['OR_num']
                ci_lower = row['CI_Lower_num']
                ci_upper = row['CI_Upper_num']
                y = y_positions[i]
                
                # 원본 데이터에서 클리핑 여부 확인
                original_ci_upper = plot_df.loc[idx, 'CI_Upper_num']
                is_clipped = original_ci_upper > clip_threshold
                
                # OR 방향에 따른 색상 (위험/보호)
                point_color = '#d62728' if or_val >= 1 else '#1f77b4'
                # p-value 기반 점 크기
                p_val = row['P-value'] if pd.notna(row['P-value']) else 1.0
                p_val = max(p_val, 1e-6)
                size_scale = (-np.log10(p_val)) / max_neglogp
                point_size = 80 + 160 * size_scale
                
                # 수평선 (95% CI) - 회색
                # 클리핑된 경우 다른 스타일로 표시
                if is_clipped:
                    # 클리핑된 경우: 점선으로 표시하고 화살표 추가
                    ax.plot([ci_lower, ci_upper], [y, y], 
                           color='gray', linewidth=2, alpha=0.7, linestyle='--')
                    # 화살표로 클리핑됨을 표시
                    ax.annotate('', xy=(ci_upper, y), xytext=(ci_upper-0.5, y),
                               arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
                    ax.text(ci_label_x, y, f'>{clip_threshold}',
                           fontsize=14, color='red', va='center', ha='right', fontfamily='serif')
                else:
                    ax.plot([ci_lower, ci_upper], [y, y], 
                           color='gray', linewidth=2, alpha=0.7)
                
                # CI 범위 라벨 (우측에 표시)
                ci_label = f"{ci_lower:.2f}-{ci_upper:.2f}"
                ax.text(ci_label_x, y, ci_label, fontsize=14, color='dimgray',
                       va='center', ha='right', fontfamily='serif')
                
                # OR 점 (방향 색상 + 유의성 크기)
                ax.scatter([or_val], [y], 
                          color=point_color, s=point_size, zorder=3, 
                          edgecolors='black', linewidths=0.8)
            
            # OR=1 수직 점선 추가
            ax.axvline(x=1, color='#333333', linestyle='--', linewidth=2.0, alpha=0.8, label='OR = 1')
            
            # Y축 레이블 (변수명 — main_p와 동일 학명 표기 + 미생물만 이탤릭)
            ax.set_yticks(y_positions)
            _raw_vars = plot_df["Variable"].values
            _y_labels = [_format_plot_feature_label(v, microbiome_feature_set) for v in _raw_vars]
            ax.set_yticklabels(_y_labels, fontsize=20, fontfamily="serif")
            for _lbl, _raw in zip(ax.get_yticklabels(), _raw_vars):
                _lbl.set_fontstyle(
                    "italic" if _is_microbiome_label(str(_raw), microbiome_feature_set) else "normal"
                )
            
            # X축 설정 (실제 log scale 적용)
            ax.set_xscale('log')  # 실제 log scale 적용
            ax.set_xlabel('Odds ratio (log scale)', fontsize=20, fontfamily='serif')
            ax.set_ylabel('')
            ax.set_xlim([min_or, max_or])
            
            # X축 눈금 설정 (원하는 값들로 수동 지정)
            from matplotlib.ticker import FixedLocator, FuncFormatter
            
            # 표시할 눈금 값들 (범위 내에 있는 것만)
            tick_values = [0.1, 0.5, 1, 5, 10, 20, 30, 50]
            tick_values = [v for v in tick_values if min_or <= v <= max_or]
            
            # 눈금 위치 설정
            ax.xaxis.set_major_locator(FixedLocator(tick_values))
            
            # 눈금 레이블 포맷터 (과학적 표기법 없이 표시)
            def format_func(value, pos=None):
                if value < 1:
                    return f'{value:.1f}'
                elif value == int(value):
                    return f'{int(value)}'
                else:
                    return f'{value:.1f}'
            
            ax.xaxis.set_major_formatter(FuncFormatter(format_func))
            ax.tick_params(axis='x', labelsize=20)
            
            # 보조 눈금 (선택적)
            from matplotlib.ticker import LogLocator
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(0.1, 1, 0.1), numticks=100))
            ax.tick_params(axis='x', which='minor', length=3, color='gray')
            ax.tick_params(axis='x', which='major', length=5)
            
            # 제목
            # Logit(y=1): y=1 = DH≥18(정상). OR>1 → 해당 변수↑ 시 정상(DH≥18) 오즈↑ (근감소 위험 해석 시 부호 참고)
            # ax.set_title('Logistic OR',
            #             fontsize=20, fontfamily='serif', pad=15, fontweight='bold')
            
            # 그리드 제거
            ax.grid(False)
            ax.set_axisbelow(True)
            
            plt.tight_layout()
            
            # 저장
            forest_plot_path = os.path.join(output_dir, 'Forest_Plot_Sarcopenia_Risk.png')
            plt.savefig(forest_plot_path, dpi=1200, bbox_inches='tight')
            plt.close()
            
            print(f"   [OK] Forest Plot 저장 완료: {forest_plot_path}")
        else:
            print("   [WARN] Forest Plot을 그릴 유효한 데이터가 없습니다.")
    else:
        print("\n[경고] 분석된 변수가 없습니다. 컬럼명을 확인해주세요.")