# src

`main_p.py`가 불러 쓰는 분석 모듈입니다.

| 파일 | 역할 |
|------|------|
| `preprocessing.py` | 미생물 조성 자료를 CLR로 변환 |
| `feature_selection.py` | LASSO로 변수 선택 |
| `models.py` | 분류 모델 |
| `model_search.py` | 모델 하이퍼파라미터 탐색 |
| `roc_metrics.py` | 5-fold 성능표 함수가 있으나 `main_p.py`는 호출하지 않음. 실제 5-fold는 `main_p.py`의 `StratifiedGroupKFold`. `visualization_p.py`가 이 파일을 불러옴 |
| `visualization_p.py` | `main_p.py`가 저장하는 혼동행렬, SHAP, PCA |
| `stable_pca.py` | PCA 입력 엑셀과 좌표·loading 엑셀 |
| `sta_bootstrap.py` | AUC 부트스트랩 |
| `sta_NRI.py` | NRI 계산 |
