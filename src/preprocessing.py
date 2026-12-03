import numpy as np
import pandas as pd
from scipy.stats import gmean
from sklearn.base import BaseEstimator, TransformerMixin

class CLRTransformer(BaseEstimator, TransformerMixin):
    """
    Compositional Data(마이크로바이옴)를 위한 CLR(Centered Log-Ratio) 변환기
    Scikit-learn Pipeline과 호환되도록 설계됨. (Leakage-free version)
    """
    def fit(self, X, y=None):
        # 데이터프레임이 들어오면 numpy array로 변환
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.array(X, dtype=np.float64)
        
        # 0값 처리 (Pseudo-count): 훈련(Train) 데이터에서만 계산하여 기억(fit)
        if np.any(X > 0):
            min_pos_val = np.min(X[X > 0])
            if min_pos_val < 1e-9:
                min_pos_val = 1e-9
            self.pseudo_count_ = min_pos_val / 2
        else:
            self.pseudo_count_ = 1e-6

        return self

    def transform(self, X):
        # 데이터프레임이 들어오면 numpy array로 변환
        if isinstance(X, pd.DataFrame):
            X = X.values
        X = np.array(X, dtype=np.float64)
        X_trans = X.copy()
        
        # 훈련 데이터에서 학습된 pseudo_count_를 사용 (안전 장치 포함)
        pseudo_count = getattr(self, 'pseudo_count_', 1e-6)
        
        X_trans = X_trans + pseudo_count
        
        # 기하평균(Geometric Mean) 계산
        # axis=1 (샘플별 기하평균)
        gm = gmean(X_trans, axis=1).reshape(-1, 1)
        
        # 기하평균이 0이거나 무한대인 경우 방어
        gm[gm == 0] = 1e-9
        gm[np.isinf(gm)] = 1e9

        # CLR 변환: log(x / geometric_mean)
        ratio = X_trans / gm
        
        # 비율 값 Clipping (너무 크거나 작은 값 제한)
        ratio = np.clip(ratio, 1e-10, 1e10)
        result = np.log(ratio)
        
        # 최종 결과에서 NaN이나 Inf 제거 (0으로 대체)
        result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
        
        return result