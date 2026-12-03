from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import LogisticRegression

def get_lasso_selector(C=0.5, threshold='mean', random_state=42):
    """
    LASSO(L1 Regularization) 기반의 변수 선택기를 반환함.
    
    Parameters:
    - C: 규제 강도의 역수 (작을수록 규제가 강함 -> 더 적은 변수 선택)
    - threshold: 선택 기준 ('mean', 'median', 또는 '1e-5' 등)
      -> LASSO는 계수를 0으로 만드므로, 보통 1e-5(0이 아닌 것)를 쓰기도 하지만,
         확실하게 중요한 것만 남기려면 'mean'도 좋습니다.
    """
    lasso = LogisticRegression(
        penalty='l1', 
        solver='liblinear', 
        C=C,  # 외부에서 조절 가능하도록 변경
        random_state=random_state,
        class_weight='balanced',
        max_iter=10000 # 수렴 경고 방지를 위해 반복 횟수 대폭 증가
    )
    
    return SelectFromModel(estimator=lasso, threshold=threshold)
