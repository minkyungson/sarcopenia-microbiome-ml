"""
Smart Conservative 분류기 하이퍼파라미터 탐색 공간 (GridSearchCV용).

- Pipeline 스텝 이름은 main_p와 동일하게 classifier 이므로, 모든 그리드 키는 classifier__ 로 시작해야 함.
- LASSO(selector)는 그리드에 포함하지 않음 (별도 best_c / threshold).
"""
from __future__ import annotations

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier

P = "classifier__"


def _prefix_grid(grid):
    """dict 또는 dict 리스트에 classifier__ 접두사 부여."""
    if isinstance(grid, dict):
        return {f"{P}{k}": v for k, v in grid.items()}
    return [{f"{P}{k}": v for k, v in d.items()} for d in grid]


def get_gridsearch_config_for_model(model_name: str):
    """
    해당 model_name에 대한 (base_estimator, param_grid) 또는 None.
    None이면 main_p에서 고정 get_ml_models() 인스턴스를 그대로 사용.
    """
    configs = {
        "LogisticRegression": {
            "base": LogisticRegression(
                random_state=42,
                class_weight="balanced",
                solver="liblinear",
                max_iter=5000,
                penalty="l2",
                C=1.0,
            ),
            "param_grid": _prefix_grid(
                [
                    {"penalty": ["l2"], "C": [0.001, 0.01, 0.1, 0.5, 1.0]},
                ]
            ),
        },
        "SVM": {
            "base": SVC(
                probability=True,
                random_state=42,
                class_weight="balanced",
            ),
            "param_grid": _prefix_grid(
                [
                    {"kernel": ["linear"], "C": [0.001, 0.01, 0.1, 0.5, 1.0]},
                    {"kernel": ["rbf"], "C": [0.001, 0.01, 0.1, 0.5, 1.0], "gamma": ["scale", "auto"]},
                ]
            ),
        },
        "RandomForest": {
            "base": RandomForestClassifier(
                random_state=42,
                class_weight="balanced",
            ),
            "param_grid": _prefix_grid(
                {
                    "n_estimators": [50, 100],
                    "max_depth": [2, 3, 4, 5],
                    "min_samples_leaf": [5, 10],
                }
            ),
        },
        "XGBoost": {
            "base": XGBClassifier(
                random_state=42,
                eval_metric="logloss",
                tree_method="auto",
                use_label_encoder=False,
                scale_pos_weight=2.1,
            ),
            "param_grid": _prefix_grid(
                {
                    "n_estimators": [50, 100],
                    "max_depth": [2, 3, 4, 5],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "min_child_weight": [5, 10],
                    "subsample": [0.6, 0.8],
                }
            ),
        },
        "GradientBoosting": {
            "base": GradientBoostingClassifier(random_state=42),
            "param_grid": _prefix_grid(
                {
                    "n_estimators": [50, 100],
                    "max_depth": [2, 3, 4, 5],
                    "learning_rate": [0.01, 0.05, 0.1],
                    "min_samples_leaf": [5, 10],
                    "subsample": [0.6, 0.8],
                }
            ),
        },
        "DecisionTree": {
            "base": DecisionTreeClassifier(random_state=42, class_weight="balanced"),
            "param_grid": _prefix_grid(
                {
                    "max_depth": [2, 3, 4, 5],
                    "min_samples_leaf": [5, 10],
                }
            ),
        },
        "KNN": {
            "base": KNeighborsClassifier(),
            "param_grid": _prefix_grid(
                {
                    "n_neighbors": [9, 11, 15],
                    "weights": ["uniform"],
                }
            ),
        },
    }
    return configs.get(model_name)


def list_gridsearch_model_names():
    """GridSearch 설정이 있는 모델 이름."""
    return [
        "LogisticRegression",
        "SVM",
        "RandomForest",
        "XGBoost",
        "GradientBoosting",
        "DecisionTree",
        "KNN",
    ]
