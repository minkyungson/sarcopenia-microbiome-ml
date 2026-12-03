import numpy as np

def calculate_nri(y_true, y_pred_ref, y_pred_new, cutoff=0.5):
    """
    Net Reclassification Improvement (NRI) 계산 함수
    (Category-based NRI: 특정 Cut-off 기준)
    
    Args:
        y_true: 실제 라벨 (0, 1)
        y_pred_ref: 기준 모델 확률 (Set B - Microbiome)
        y_pred_new: 새로운 모델 확률 (Set C - Integrated)
        cutoff: 환자와 정상을 나누는 확률 기준 (기본 0.5)
    
    Returns:
        total_nri: 전체 NRI 점수 (양수면 개선됨)
        nri_event: 환자군(Event)에서의 개선 점수
        nri_nonevent: 정상군(Nonevent)에서의 개선 점수
    """
    # 입력 데이터를 Numpy 배열로 변환
    y_true = np.array(y_true)
    y_pred_ref = np.array(y_pred_ref)
    y_pred_new = np.array(y_pred_new)
    
    # 1. 컷오프 기준으로 0(정상)과 1(환자)로 변환
    # 확률 >= cutoff 이면 1, 아니면 0
    pred_ref_cls = (y_pred_ref >= cutoff).astype(int)
    pred_new_cls = (y_pred_new >= cutoff).astype(int)
    
    # 2. 실제 환자(Event)와 실제 정상(Nonevent) 인덱스 분리 (1348 기준: 0=sarcopenia, 1=normal)
    event_idx = np.where(y_true == 0)[0]
    nonevent_idx = np.where(y_true == 1)[0]
    
    # 분모가 0이 되는 것을 방지 (안전장치)
    n_event = len(event_idx) if len(event_idx) > 0 else 1
    n_nonevent = len(nonevent_idx) if len(nonevent_idx) > 0 else 1
    
    # ---------------------------------------------------------
    # 3. 환자 그룹(Event)에서의 점수 계산
    # 목표: 확률이 올라가서 0 -> 1이 되어야 함 (Up is Good)
    # ---------------------------------------------------------
    # Up: 기존(0) -> 신규(1) [성공: 놓쳤던 환자를 찾음]
    up_event = np.sum((pred_ref_cls[event_idx] == 0) & (pred_new_cls[event_idx] == 1))
    
    # Down: 기존(1) -> 신규(0) [실패: 찾았던 환자를 놓침]
    down_event = np.sum((pred_ref_cls[event_idx] == 1) & (pred_new_cls[event_idx] == 0))
    
    nri_event = (up_event - down_event) / n_event
    
    # ---------------------------------------------------------
    # 4. 정상 그룹(Nonevent)에서의 점수 계산
    # 목표: 확률이 내려가서 1 -> 0이 되어야 함 (Down is Good)
    # ---------------------------------------------------------
    # Down: 기존(1) -> 신규(0) [성공: 환자인 줄 알았는데 정상으로 바로잡음]
    down_nonevent = np.sum((pred_ref_cls[nonevent_idx] == 1) & (pred_new_cls[nonevent_idx] == 0))
    
    # Up: 기존(0) -> 신규(1) [실패: 멀쩡한 사람을 환자로 오진]
    up_nonevent = np.sum((pred_ref_cls[nonevent_idx] == 0) & (pred_new_cls[nonevent_idx] == 1))
    
    nri_nonevent = (down_nonevent - up_nonevent) / n_nonevent
    
    # 5. 최종 합산
    total_nri = nri_event + nri_nonevent
    
    return total_nri, nri_event, nri_nonevent