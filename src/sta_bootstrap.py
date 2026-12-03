import numpy as np
from sklearn.metrics import roc_curve, auc
from tqdm import tqdm  # 진행상황 바 표시 (pip install tqdm)

# [REVISION] cluster bootstrap
def _draw_bootstrap_indices(rng, n_samples, groups=None):
    """groups가 없으면 관측 단위(기존 방식), 있으면 참여자 단위로 복원추출."""
    if groups is None:
        return rng.randint(0, n_samples, n_samples)
    groups = np.asarray(groups)
    unique_ids = np.unique(groups)
    picked = unique_ids[rng.randint(0, len(unique_ids), len(unique_ids))]
    return np.concatenate([np.where(groups == g)[0] for g in picked])

def bootstrap_auc_test(y_true, y_pred_1, y_pred_2, n_bootstraps=2000, seed=42, groups=None):  # [REVISION] cluster bootstrap
    """
    두 모델의 AUC 차이를 Paired Bootstrap으로 검정하는 함수
    
    Args:
        y_true (array): 실제 라벨 (0 or 1)
        y_pred_1 (array): 모델 1의 예측 확률 (예: Set B)
        y_pred_2 (array): 모델 2의 예측 확률 (예: Set C)
        n_bootstraps (int): 부트스트랩 반복 횟수 (보통 2000번 권장)
        seed (int): 난수 고정 시드
        
    Returns:
        dict: 원본 AUC, 차이, 95% 신뢰구간, P-value 등이 담긴 딕셔너리
    """
    
    rng = np.random.RandomState(seed)
    y_true = np.array(y_true)
    y_pred_1 = np.array(y_pred_1)
    y_pred_2 = np.array(y_pred_2)
    
    # 1. 원본 데이터에서의 AUC 계산 (1348 기준: pos_label=0 sarcopenia)
    fpr1_orig, tpr1_orig, _ = roc_curve(y_true, y_pred_1, pos_label=0)
    fpr2_orig, tpr2_orig, _ = roc_curve(y_true, y_pred_2, pos_label=0)
    auc1_orig = auc(fpr1_orig, tpr1_orig)
    auc2_orig = auc(fpr2_orig, tpr2_orig)
    diff_orig = auc1_orig - auc2_orig
    
    bootstrapped_diffs = []
    n_samples = len(y_true)
    
    unit = "participant-level" if groups is not None else "observation-level"  # [REVISION] cluster bootstrap
    print(f"\n[Statistics] Running {n_bootstraps} bootstraps comparison ({unit})...")  # [REVISION] cluster bootstrap
    
    # 2. 부트스트랩핑 (복원 추출)
    for _ in tqdm(range(n_bootstraps), desc="Bootstrapping"):
        # 인덱스를 랜덤하게 복원 추출 (Paired sampling)
        indices = _draw_bootstrap_indices(rng, n_samples, groups)  # [REVISION] cluster bootstrap
        
        # 예외 처리: 만약 뽑힌 샘플에 클래스가 하나밖에 없으면(모두 0 or 모두 1) 스킵
        if len(np.unique(y_true[indices])) < 2:
            continue
            
        fpr1, tpr1, _ = roc_curve(y_true[indices], y_pred_1[indices], pos_label=0)
        fpr2, tpr2, _ = roc_curve(y_true[indices], y_pred_2[indices], pos_label=0)
        score1 = auc(fpr1, tpr1)
        score2 = auc(fpr2, tpr2)
        
        bootstrapped_diffs.append(score1 - score2)
        
    bootstrapped_diffs = np.array(bootstrapped_diffs)
    
    # 3. 통계량 계산
    # 95% 신뢰구간 (2.5th ~ 97.5th percentile)
    ci_lower = np.percentile(bootstrapped_diffs, 2.5)
    ci_upper = np.percentile(bootstrapped_diffs, 97.5)
    
    # P-value 계산 (Two-tailed)
    # 귀무가설: 차이 = 0 / 0이 분포의 중심에서 얼마나 멀리 있는가?
    # 0보다 작은 비율과 큰 비율 중 더 작은 쪽 * 2
    prop_smaller = np.mean(bootstrapped_diffs <= 0)
    prop_larger = np.mean(bootstrapped_diffs >= 0)
    p_value = min(1.0, 2 * min(prop_smaller, prop_larger))  # [REVISION] cluster bootstrap
    
    # 결과 출력
    print(f"\n{'='*60}")
    print(f"📊 Bootstrap 검정 결과")
    print(f"{'='*60}")
    print(f"  모델 1 AUC: {auc1_orig:.4f}")
    print(f"  모델 2 AUC: {auc2_orig:.4f}")
    print(f"  차이 (1-2): {diff_orig:.4f}")
    print(f"  95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"  P-value: {p_value:.4f} {'✅ 유의미' if p_value < 0.05 else '❌ 비유의미'}")
    print(f"{'='*60}\n")
    
    return {
        "auc_1": auc1_orig,
        "auc_2": auc2_orig,
        "diff": diff_orig,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "p_value": p_value,
        "n_bootstraps": len(bootstrapped_diffs), # 유효했던 부트스트랩 횟수
        "resampling_unit": unit  # [REVISION] cluster bootstrap
    }