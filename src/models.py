from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

def get_ml_models(random_state=42):
    """
    7종 분류기 (LASSO는 main 쪽과 별개).

    - LogisticRegression: C=0.1 전후 — 0.01은 과도하게 눌릴 수 있음.
    - XGBoost: depth·min_child_weight·reg 동시 극단 시 상수 예측(AUC 0.5) 위험 → 완만한 중간값.
    """
    models = {
        "LogisticRegression": LogisticRegression(
            C=0.1,
            penalty="l2",
            solver="liblinear",
            random_state=random_state,
            max_iter=5000,
            class_weight="balanced",
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            max_depth=1,
            min_samples_leaf=20,
            min_samples_split=40,
            max_features="sqrt",
            random_state=random_state,
            class_weight="balanced",
        ),
        "SVM": SVC(
            C=0.1,
            kernel="rbf",
            gamma="scale",
            probability=True,
            random_state=random_state,
            class_weight="balanced",
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=1,
            min_samples_leaf=20,
            min_samples_split=40,
            random_state=random_state,
            class_weight="balanced",
        ),
        "GradientBoosting": GradientBoostingClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=1,
            min_samples_leaf=20,
            subsample=0.7,
            random_state=random_state,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.08,
            min_child_weight=3,
            reg_alpha=0.1,
            reg_lambda=0.5,
            subsample=0.85,
            colsample_bytree=0.85,
            eval_metric="logloss",
            use_label_encoder=False,
            random_state=random_state,
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=21,
            weights="uniform",
        ),
        "MLP_NeuralNet": MLPClassifier(
            hidden_layer_sizes=(32,),
            alpha=1,
            learning_rate_init=0.001,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.2,
            random_state=random_state,
        ),
    }

    return models
