"""
엑셀 파일에 차트를 생성하는 유틸리티 모듈
"""
import os
import tempfile
try:
    from openpyxl import load_workbook
    from openpyxl.chart import LineChart, BarChart, Reference
    from openpyxl.chart.axis import DateAxis
    from openpyxl.drawing.image import Image
    import openpyxl
    import openpyxl.utils
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    print("[WARN] openpyxl이 설치되지 않아 엑셀 차트 생성 기능을 사용할 수 없습니다.")
    print("   설치: pip install openpyxl")


def add_lasso_path_chart(excel_path, chart_title="LASSO Hyperparameter Optimization"):
    """LASSO Path Optimization 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 차트 생성
        chart = LineChart()
        chart.title = chart_title
        chart.style = 10
        chart.y_axis.title = 'Test AUC (5-Fold CV)'
        chart.x_axis.title = 'Number of Selected Features'
        
        # 데이터 참조
        data = Reference(ws, min_col=2, min_row=1, max_col=3, max_row=max_row)
        chart.add_data(data, titles_from_data=True)
        
        # X축 카테고리 설정
        cats = Reference(ws, min_col=2, min_row=2, max_row=max_row)
        chart.set_categories(cats)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_lasso_features_chart(excel_path, sheet_name, chart_title="LASSO Selected Features"):
    """LASSO Selected Features 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        if sheet_name not in wb.sheetnames:
            return False
        ws = wb[sheet_name]
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 상위 20개만 차트로 표시
        chart_rows = min(20, max_row - 1)
        
        # 차트 생성
        chart = BarChart()
        chart.type = "bar"
        chart.style = 10
        chart.title = chart_title
        chart.y_axis.title = 'Feature'
        chart.x_axis.title = 'Coefficient Value'
        
        # 데이터 참조 (상위 20개)
        data = Reference(ws, min_col=2, min_row=1, max_col=2, max_row=chart_rows + 1)
        chart.add_data(data, titles_from_data=True)
        
        # Y축 카테고리 설정 (Feature 이름)
        cats = Reference(ws, min_col=1, min_row=2, max_row=chart_rows + 1)
        chart.set_categories(cats)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_slope_chart(excel_path, chart_title="Performance Improvement"):
    """
    Slope Chart 엑셀 파일에 차트 추가
    엑셀의 차트 기능을 사용하여 Slope Chart를 생성합니다.
    """
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        import pandas as pd
        
        # 엑셀 파일 읽기
        df = pd.read_excel(excel_path, sheet_name=0)
        
        # 컬럼명 찾기
        model_col = None
        set_a_col = None
        set_c_col = None
        
        # 인덱스가 모델 이름인 경우
        if df.index.name or (df.index.dtype == 'object' and len(df) > 0):
            df = df.reset_index()
            model_col = df.columns[0]
        
        # Set A 컬럼 찾기
        for col in df.columns:
            col_lower = str(col).lower()
            if 'set' in col_lower and ('a' in col_lower or 'clinical' in col_lower):
                set_a_col = col
                break
        
        # Set C 컬럼 찾기
        for col in df.columns:
            col_lower = str(col).lower()
            if 'set' in col_lower and ('c' in col_lower or 'integrated' in col_lower):
                set_c_col = col
                break
        
        if model_col is None or set_a_col is None or set_c_col is None:
            print(f"  [WARN] 필요한 컬럼을 찾을 수 없습니다. 사용 가능한 컬럼: {list(df.columns)}")
            return False
        
        # 엑셀 파일 열기
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터를 Slope Chart 형태로 재구성
        # 새로운 시트에 차트용 데이터 작성 (또는 기존 시트 옆에)
        chart_data_start_col = ws.max_column + 2  # 기존 데이터와 간격 두기
        
        # X축 카테고리 (Set A, Set C)
        ws.cell(row=1, column=chart_data_start_col, value="X_Position")
        ws.cell(row=2, column=chart_data_start_col, value=0)  # Set A
        ws.cell(row=3, column=chart_data_start_col, value=1)  # Set C
        
        # 각 모델마다 시리즈 추가
        models = df[model_col].values
        set_a_scores = df[set_a_col].values
        set_c_scores = df[set_c_col].values
        
        for i, model in enumerate(models):
            col_idx = chart_data_start_col + i + 1
            # 모델 이름을 헤더에
            ws.cell(row=1, column=col_idx, value=str(model))
            # Set A 점수
            ws.cell(row=2, column=col_idx, value=float(set_a_scores[i]))
            # Set C 점수
            ws.cell(row=3, column=col_idx, value=float(set_c_scores[i]))
        
        # 차트 생성
        chart = LineChart()
        chart.title = chart_title
        chart.style = 10
        chart.y_axis.title = 'AUROC Score'
        chart.x_axis.title = None
        
        # X축 카테고리 설정 (Set A, Set C)
        cats = Reference(ws, min_col=chart_data_start_col, min_row=2, max_row=3)
        chart.set_categories(cats)
        
        # 각 모델마다 시리즈 추가
        for i in range(len(models)):
            col_idx = chart_data_start_col + i + 1
            data = Reference(ws, min_col=col_idx, min_row=1, max_row=3)
            chart.add_data(data, titles_from_data=True)
        
        # 마커 스타일 설정 (점 표시)
        try:
            from openpyxl.chart.marker import DataPointMarker
            for series in chart.series:
                series.marker = DataPointMarker()
                series.marker.symbol = "circle"
                series.marker.size = 8
                if hasattr(series, 'graphicalProperties'):
                    series.graphicalProperties.line.width = 20000  # 선 두께
        except Exception:
            # 마커 설정 실패해도 계속 진행
            pass
        
        # X축 눈금 설정 (0과 1만 표시)
        chart.x_axis.majorTickMark = "cross"
        chart.x_axis.minorTickMark = None
        
        # 차트를 시트에 추가 (기존 데이터 옆에)
        chart_cell = f"{openpyxl.utils.get_column_letter(chart_data_start_col)}{ws.max_row + 3}"
        ws.add_chart(chart, chart_cell)
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        import traceback
        traceback.print_exc()
        return False


def add_performance_boxplot_chart(excel_path, chart_title="Model Performance Distribution"):
    """Performance Boxplot 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 차트 생성
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = chart_title
        chart.y_axis.title = 'AUROC'
        
        # 데이터 참조
        data = Reference(ws, min_col=3, min_row=1, max_col=3, max_row=max_row)
        chart.add_data(data, titles_from_data=True)
        
        # X축 카테고리 설정
        cats = Reference(ws, min_col=1, min_row=2, max_row=max_row)
        chart.set_categories(cats)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_performance_table_chart(excel_path, chart_title="Model Performance Comparison"):
    """Performance Table 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 차트 생성
        chart = BarChart()
        chart.type = "col"
        chart.style = 10
        chart.title = chart_title
        chart.y_axis.title = 'Mean AUROC'
        
        # 데이터 참조
        data = Reference(ws, min_col=3, min_row=1, max_col=3, max_row=max_row)
        chart.add_data(data, titles_from_data=True)
        
        # X축 카테고리 설정
        cats = Reference(ws, min_col=1, min_row=2, max_row=max_row)
        chart.set_categories(cats)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_roc_curves_chart(excel_path, chart_title="ROC Curves Comparison"):
    """ROC Curves 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 차트 생성
        chart = LineChart()
        chart.title = chart_title
        chart.style = 10
        chart.y_axis.title = 'True Positive Rate (TPR)'
        chart.x_axis.title = 'False Positive Rate (FPR)'
        
        # Set별로 데이터 시리즈 추가
        sets = ws[1]  # 첫 번째 행에서 Set 이름 가져오기
        first_series = True
        
        for col_idx in range(2, ws.max_column + 1):
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            if col_letter == 'FPR':
                continue  # FPR은 X축이므로 스킵
            
            # 데이터 참조
            data = Reference(ws, min_col=col_idx, min_row=1, max_row=max_row)
            
            if first_series:
                chart.add_data(data, titles_from_data=True)
                # X축 카테고리 설정 (FPR)
                fpr_col = None
                for c in range(1, ws.max_column + 1):
                    if ws.cell(row=1, column=c).value == 'FPR':
                        fpr_col = c
                        break
                if fpr_col:
                    cats = Reference(ws, min_col=fpr_col, min_row=2, max_row=max_row)
                    chart.set_categories(cats)
                first_series = False
            else:
                chart.add_data(data, titles_from_data=True)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_dca_chart(excel_path, chart_title="Decision Curve Analysis (DCA)"):
    """DCA 엑셀 파일에 차트 추가"""
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        wb = load_workbook(excel_path)
        ws = wb.active
        
        # 데이터 범위 확인
        max_row = ws.max_row
        if max_row < 2:
            return False
        
        # 차트 생성
        chart = LineChart()
        chart.title = chart_title
        chart.style = 10
        chart.y_axis.title = 'Net Benefit'
        chart.x_axis.title = 'Threshold Probability'
        
        # Set별로 데이터 시리즈 추가
        first_series = True
        
        for col_idx in range(2, ws.max_column + 1):
            col_letter = ws.cell(row=1, column=col_idx).column_letter
            if col_letter == 'Threshold':
                continue  # Threshold는 X축이므로 스킵
            
            # 데이터 참조
            data = Reference(ws, min_col=col_idx, min_row=1, max_row=max_row)
            
            if first_series:
                chart.add_data(data, titles_from_data=True)
                # X축 카테고리 설정 (Threshold)
                threshold_col = None
                for c in range(1, ws.max_column + 1):
                    if ws.cell(row=1, column=c).value == 'Threshold':
                        threshold_col = c
                        break
                if threshold_col:
                    cats = Reference(ws, min_col=threshold_col, min_row=2, max_row=max_row)
                    chart.set_categories(cats)
                first_series = False
            else:
                chart.add_data(data, titles_from_data=True)
        
        # 차트를 시트에 추가
        ws.add_chart(chart, f"E{max_row + 3}")
        
        wb.save(excel_path)
        return True
    except Exception as e:
        print(f"  [WARN] 차트 생성 실패 ({excel_path}): {e}")
        return False


def add_lasso_features_image_to_excel(excel_path, set_name="SetA"):
    """
    LASSO Features 엑셀 파일에 그래프 이미지를 삽입하는 함수
    
    Args:
        excel_path: 엑셀 파일 경로
        set_name: Set 이름 (SetA, SetB, SetC)
    
    Returns:
        bool: 성공 여부
    """
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')  # GUI 백엔드 없이 사용
        import matplotlib.pyplot as plt
        import platform
        
        # 폰트 설정 (Times New Roman)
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
        plt.rcParams['font.size'] = 12
        
        # 엑셀 파일 읽기
        if not os.path.exists(excel_path):
            print(f"  [WARN] 파일을 찾을 수 없습니다: {excel_path}")
            return False
        
        # 첫 번째 시트 읽기
        df = pd.read_excel(excel_path, sheet_name=0)
        
        # 필요한 컬럼 확인
        if 'Feature' not in df.columns or 'Coefficient' not in df.columns:
            print(f"  [WARN] 필요한 컬럼(Feature, Coefficient)이 없습니다: {excel_path}")
            return False
        
        # 데이터 정렬 (절대값 기준)
        df = df.copy()
        df['Abs_Coefficient'] = df['Coefficient'].abs()
        df = df.sort_values('Abs_Coefficient', ascending=True)
        
        # 그래프 생성
        fig, ax = plt.subplots(figsize=(8, max(6, len(df) * 0.3)))
        
        # 색상 설정: 양수는 Salmon, 음수는 Turquoise
        colors = ['#FA8072' if x > 0 else '#40E0D0' for x in df['Coefficient']]
        
        # 가로 막대 그래프
        y_pos = range(len(df))
        ax.barh(y_pos, df['Coefficient'], color=colors)
        
        # Y축 레이블 (Feature 이름)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df['Feature'], fontsize=12)
        
        # X=0 지점에 검은색 점선
        ax.axvline(0, color='black', linestyle='--', linewidth=0.8)
        
        # 제목 및 레이블
        ax.set_title(f'LASSO Selected Features {set_name}', fontsize=12, fontfamily='serif')
        ax.set_xlabel('Coefficient Value (Standardized)', fontsize=12, fontfamily='serif')
        
        # 레이아웃 조정
        plt.tight_layout()
        
        # 임시 이미지 파일로 저장
        temp_img_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_img_path = tmp.name
            plt.savefig(temp_img_path, dpi=300, bbox_inches='tight', format='png')
            plt.close()
            
            # 엑셀 파일에 이미지 삽입
            wb = load_workbook(excel_path)
            ws = wb.active
            
            # 이미지 삽입 위치 (E2 셀)
            img = Image(temp_img_path)
            img.width = 800  # 픽셀 단위 (약 8.5인치)
            img.height = int(img.height * (800 / img.width))  # 비율 유지
            
            ws.add_image(img, 'E2')
            
            # 열 너비 조정 (이미지가 잘리지 않도록)
            ws.column_dimensions['E'].width = 100  # 충분한 너비
            
            wb.save(excel_path)
            
            # 임시 파일 삭제
            if temp_img_path and os.path.exists(temp_img_path):
                os.remove(temp_img_path)
            
            print(f"  [OK] 그래프 이미지 삽입 완료: {os.path.basename(excel_path)}")
            return True
            
        except Exception as e:
            if temp_img_path and os.path.exists(temp_img_path):
                os.remove(temp_img_path)
            raise e
            
    except Exception as e:
        print(f"  [WARN] 그래프 이미지 삽입 실패 ({excel_path}): {e}")
        return False


def add_slope_chart_image_to_excel(excel_path, 
                                    model_col='Model', 
                                    set_a_col='Set A', 
                                    set_c_col='Set C'):
    """
    Slope Chart 엑셀 파일에 그래프 이미지를 삽입하는 함수
    
    Args:
        excel_path: 엑셀 파일 경로
        model_col: 모델 이름 컬럼명 (기본값: 'Model')
        set_a_col: Set A AUROC 점수 컬럼명 (기본값: 'Set A')
        set_c_col: Set C AUROC 점수 컬럼명 (기본값: 'Set C')
    
    Returns:
        bool: 성공 여부
    """
    if not OPENPYXL_AVAILABLE:
        return False
    
    try:
        import pandas as pd
        import matplotlib
        matplotlib.use('Agg')  # GUI 백엔드 없이 사용
        import matplotlib.pyplot as plt
        import platform
        import numpy as np
        
        # 폰트 설정 (Times New Roman)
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
        plt.rcParams['font.size'] = 12
        
        # 엑셀 파일 읽기
        if not os.path.exists(excel_path):
            print(f"  [WARN] 파일을 찾을 수 없습니다: {excel_path}")
            return False
        
        # 첫 번째 시트 읽기
        df = pd.read_excel(excel_path, sheet_name=0)
        
        # 컬럼명 매핑 (다양한 컬럼명 지원)
        actual_model_col = None
        actual_set_a_col = None
        actual_set_c_col = None
        
        # 모델 컬럼 찾기
        for col in df.columns:
            col_lower = str(col).lower()
            if 'model' in col_lower or df.index.name and 'model' in str(df.index.name).lower():
                if df.index.name and 'model' in str(df.index.name).lower():
                    # 인덱스가 모델 이름인 경우
                    df = df.reset_index()
                    actual_model_col = df.columns[0]
                else:
                    actual_model_col = col
                break
        
        # Set A 컬럼 찾기
        for col in df.columns:
            col_lower = str(col).lower()
            if 'set' in col_lower and ('a' in col_lower or 'clinical' in col_lower):
                actual_set_a_col = col
                break
        
        # Set C 컬럼 찾기
        for col in df.columns:
            col_lower = str(col).lower()
            if 'set' in col_lower and ('c' in col_lower or 'integrated' in col_lower):
                actual_set_c_col = col
                break
        
        # 컬럼을 찾지 못한 경우 기본값 사용
        if actual_model_col is None:
            # 인덱스가 모델 이름인 경우
            if df.index.name:
                df = df.reset_index()
                actual_model_col = df.columns[0]
            else:
                actual_model_col = model_col
        
        if actual_set_a_col is None:
            # 가능한 컬럼명 시도
            possible_names = ['Set_A_Clinical', 'Set A', 'Set_A', 'Set A (Clinical)']
            for name in possible_names:
                if name in df.columns:
                    actual_set_a_col = name
                    break
        
        if actual_set_c_col is None:
            # 가능한 컬럼명 시도
            possible_names = ['Set_C_Integrated', 'Set C', 'Set_C', 'Set C (Integrated)']
            for name in possible_names:
                if name in df.columns:
                    actual_set_c_col = name
                    break
        
        # 필요한 컬럼 확인
        if actual_model_col not in df.columns and actual_model_col != df.index.name:
            print(f"  [WARN] 모델 컬럼을 찾을 수 없습니다. 사용 가능한 컬럼: {list(df.columns)}")
            return False
        
        if actual_set_a_col not in df.columns:
            print(f"  [WARN] Set A 컬럼을 찾을 수 없습니다. 사용 가능한 컬럼: {list(df.columns)}")
            return False
        
        if actual_set_c_col not in df.columns:
            print(f"  [WARN] Set C 컬럼을 찾을 수 없습니다. 사용 가능한 컬럼: {list(df.columns)}")
            return False
        
        # 데이터 준비
        if actual_model_col in df.columns:
            models = df[actual_model_col].values
        else:
            models = df.index.values
        
        set_a_scores = df[actual_set_a_col].values
        set_c_scores = df[actual_set_c_col].values
        
        # 그래프 생성
        fig, ax = plt.subplots(figsize=(8, 6))
        
        # 파스텔 톤 색상 팔레트 (tab10 또는 Set2)
        import matplotlib.cm as cm
        n_models = len(models)
        colors = plt.cm.tab10(np.linspace(0, 1, n_models))
        
        # 각 모델마다 선과 점 그리기
        for i, model in enumerate(models):
            x_values = [0, 1]
            y_values = [set_a_scores[i], set_c_scores[i]]
            
            # 선 그리기
            ax.plot(x_values, y_values, marker='o', markersize=8, 
                   color=colors[i], linewidth=2, label=str(model))
            
            # 왼쪽 점 (Set A) - 점수만 표시
            ax.text(-0.05, y_values[0], f"{y_values[0]:.3f}", 
                   fontsize=11, verticalalignment='center', 
                   ha='right', color=colors[i], fontweight='bold')
            
            # 오른쪽 점 (Set C) - 모델 이름과 점수 두 줄로 표시
            ax.text(1.05, y_values[1], f"{str(model)}\n({y_values[1]:.3f})", 
                   fontsize=11, verticalalignment='center', 
                   ha='left', color=colors[i], fontweight='bold')
        
        # 축 설정
        ax.set_xticks([0, 1])
        ax.set_xticklabels(['Set A (Clinical)', 'Set C (Integrated)'], 
                          fontsize=12, fontweight='bold')
        ax.tick_params(axis='x', pad=10)
        ax.set_ylabel('AUROC Score', fontsize=12)
        ax.set_title('Performance Improvement', fontsize=12, fontweight='bold')
        ax.set_xlim(-0.2, 1.4)
        
        # Y축 범위 설정 (데이터의 최소/최대값보다 여유 있게)
        y_min = min(set_a_scores.min(), set_c_scores.min())
        y_max = max(set_a_scores.max(), set_c_scores.max())
        y_range = y_max - y_min
        ax.set_ylim(y_min - y_range * 0.1, y_max + y_range * 0.1)
        
        # 세로 그리드만 추가
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        ax.set_axisbelow(True)
        
        # 레이아웃 조정
        plt.tight_layout()
        
        # 임시 이미지 파일로 저장
        temp_img_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as tmp:
                temp_img_path = tmp.name
            plt.savefig(temp_img_path, dpi=300, bbox_inches='tight', format='png')
            plt.close()
            
            # 엑셀 파일에 이미지 삽입
            wb = load_workbook(excel_path)
            ws = wb.active
            
            # 이미지 삽입 위치 (G2 셀)
            img = Image(temp_img_path)
            img.width = 800  # 픽셀 단위
            img.height = int(img.height * (800 / img.width))  # 비율 유지
            
            ws.add_image(img, 'G2')
            
            # 열 너비 조정 (이미지가 잘리지 않도록)
            ws.column_dimensions['G'].width = 100  # 충분한 너비
            
            wb.save(excel_path)
            
            # 임시 파일 삭제
            if temp_img_path and os.path.exists(temp_img_path):
                os.remove(temp_img_path)
            
            print(f"  [OK] Slope Chart 이미지 삽입 완료: {os.path.basename(excel_path)}")
            return True
            
        except Exception as e:
            if temp_img_path and os.path.exists(temp_img_path):
                os.remove(temp_img_path)
            raise e
            
    except Exception as e:
        print(f"  [WARN] Slope Chart 이미지 삽입 실패 ({excel_path}): {e}")
        import traceback
        traceback.print_exc()
        return False
