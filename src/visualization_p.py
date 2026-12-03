import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import FixedLocator, FixedFormatter
from matplotlib.patches import Ellipse
from matplotlib.lines import Line2D
import seaborn as sns
import shap
import pandas as pd
import numpy as np
import os
import platform
import re
import matplotlib.colors as mcolors

from pathlib import Path
from math import pi
from sklearn.metrics import roc_curve, auc, brier_score_loss, roc_auc_score, confusion_matrix, accuracy_score
from sklearn.calibration import calibration_curve

from src.roc_metrics import resolve_legend_auroc_mean

# 그래프 스타일 설정 (모든 피규어에 seaborn white 적용)
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_style("white")

# 논문용 통일된 스타일 설정 (단일 컬럼 기준)
FIG_WIDTH = 3.5  # 인치
FIG_HEIGHT = 5  # 인치
# bar/boxplot/slope/DCA/ROC 통합 시 동일 크기 (DPI 1600, 고정 비율)
FIG_UNIFIED_WIDTH = 3.5
FIG_UNIFIED_HEIGHT = 2.8
# Bar chart 전용 캔버스: 10.74cm x 7.41cm (1 inch = 2.54 cm)
FIG_BAR_WIDTH_CM, FIG_BAR_HEIGHT_CM = 10.74, 7.41
FIG_BAR_WIDTH_IN = FIG_BAR_WIDTH_CM / 2.54
FIG_BAR_HEIGHT_IN = FIG_BAR_HEIGHT_CM / 2.54
# ROC 전용 캔버스: 추가 확대 (범례 겹침 완화)
FIG_ROC_WIDTH_CM, FIG_ROC_HEIGHT_CM = 14.00, 9.50
FIG_ROC_WIDTH_IN = FIG_ROC_WIDTH_CM / 2.54
FIG_ROC_HEIGHT_IN = FIG_ROC_HEIGHT_CM / 2.54
# DCA 전용: 가로·세로 확대 (1.0 = ROC와 동일)
DCA_WIDTH_RATIO = 1.25   # 가로: 1.25 = 25% 넓게
DCA_HEIGHT_RATIO = 1.15  # 세로: 1.15 = 15% 높게
FIG_DCA_WIDTH_IN = FIG_BAR_WIDTH_IN * DCA_WIDTH_RATIO
FIG_DCA_HEIGHT_IN = FIG_BAR_HEIGHT_IN * DCA_HEIGHT_RATIO
# 6개 통일 그래프(ROC x2, DCA, Boxplot, Slope, Bar) 공통 axes 레이아웃 (그래프 영역 비율 통일)
AXES_LEFT, AXES_BOTTOM, AXES_WIDTH, AXES_HEIGHT = 0.10, 0.18, 0.68, 0.72
SUBPLOTS_TOP, SUBPLOTS_LEFT, SUBPLOTS_RIGHT, SUBPLOTS_BOTTOM = 0.90, 0.10, 0.78, 0.18
UNIFIED_DPI = 1600
TITLE_FONTSIZE = 24
LABEL_FONTSIZE = 24
TEXT_FONTSIZE = 24
TICK_FONTSIZE = 24 ## 20 - 18
TITLE_FONTWEIGHT = 'bold'


# matplotlib 전역 설정
plt.rcParams['font.size'] = TEXT_FONTSIZE
plt.rcParams['axes.titlesize'] = TITLE_FONTSIZE
plt.rcParams['axes.titleweight'] = TITLE_FONTWEIGHT
plt.rcParams['axes.labelsize'] = LABEL_FONTSIZE
plt.rcParams['xtick.labelsize'] = TICK_FONTSIZE
plt.rcParams['ytick.labelsize'] = TICK_FONTSIZE
plt.rcParams['legend.fontsize'] = TEXT_FONTSIZE
plt.rcParams['figure.titleweight'] = TITLE_FONTWEIGHT

# 폰트 설정: 영어는 Times New Roman, 한글은 시스템 기본 폰트
# 한글 폰트는 fallback으로 설정하고, 기본 폰트는 Times New Roman 사용
if platform.system() == 'Darwin': # Mac 환경
    plt.rcParams['font.sans-serif'] = ['AppleGothic', 'Arial', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'serif']
    # 영어 텍스트는 Times New Roman 사용
    plt.rcParams['font.family'] = 'serif'
elif platform.system() == 'Windows': # Windows 환경
    plt.rcParams['font.sans-serif'] = ['Malgun Gothic', 'Arial', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'Times', 'serif']
    # 영어 텍스트는 Times New Roman 사용
    plt.rcParams['font.family'] = 'serif'
else: # Linux 등
    plt.rcParams['font.sans-serif'] = ['NanumGothic', 'DejaVu Sans', 'sans-serif']
    plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif', 'serif']
    # 영어 텍스트는 Times New Roman 사용
    plt.rcParams['font.family'] = 'serif'

plt.rcParams['axes.unicode_minus'] = False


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
    y_true = np.array(y_true)
    y_pred_ref = np.array(y_pred_ref)
    y_pred_new = np.array(y_pred_new)

    # y_pred_* 는 P(sarcopenia=0). cutoff 이상이면 class 0(sarcopenia)로 분류
    pred_ref_cls = np.where(y_pred_ref >= cutoff, 0, 1)
    pred_new_cls = np.where(y_pred_new >= cutoff, 0, 1)

    # 1348 기준: 0=sarcopenia(event), 1=normal
    event_idx = np.where(y_true == 0)[0]
    nonevent_idx = np.where(y_true == 1)[0]
    n_event = len(event_idx) if len(event_idx) > 0 else 1
    n_nonevent = len(nonevent_idx) if len(nonevent_idx) > 0 else 1

    # event(0)에서 개선: normal(1) -> sarcopenia(0)
    up_event = np.sum((pred_ref_cls[event_idx] == 1) & (pred_new_cls[event_idx] == 0))
    down_event = np.sum((pred_ref_cls[event_idx] == 0) & (pred_new_cls[event_idx] == 1))
    nri_event = (up_event - down_event) / n_event

    # nonevent(1)에서 개선: sarcopenia(0) -> normal(1)
    up_nonevent = np.sum((pred_ref_cls[nonevent_idx] == 0) & (pred_new_cls[nonevent_idx] == 1))
    down_nonevent = np.sum((pred_ref_cls[nonevent_idx] == 1) & (pred_new_cls[nonevent_idx] == 0))
    nri_nonevent = (up_nonevent - down_nonevent) / n_nonevent

    total_nri = nri_event + nri_nonevent
    return total_nri, nri_event, nri_nonevent


def calculate_idi(y_true, y_pred_ref, y_pred_new):
    """
    Integrated Discrimination Improvement (IDI) 계산 함수.
    신규 모델이 기준 모델보다 사건/비사건 확률을 얼마나 더 잘 구분하는지 나타냄.

    Args:
        y_true: 실제 라벨 (0, 1)
        y_pred_ref: 기준 모델 확률
        y_pred_new: 신규 모델 확률

    Returns:
        idi: IDI (양수면 신규 모델이 더 나은 판별력)
        relative_idi: 상대 IDI = IDI / (기준 모델의 판별력), 분모 0이면 np.nan
    """
    y_true = np.array(y_true)
    y_pred_ref = np.array(y_pred_ref)
    y_pred_new = np.array(y_pred_new)
    # 1348 기준: 0=sarcopenia(event), 1=normal
    event_idx = np.where(y_true == 0)[0]
    nonevent_idx = np.where(y_true == 1)[0]
    if len(event_idx) == 0 or len(nonevent_idx) == 0:
        return np.nan, np.nan
    mean_ref_event = np.mean(y_pred_ref[event_idx])
    mean_ref_nonevent = np.mean(y_pred_ref[nonevent_idx])
    mean_new_event = np.mean(y_pred_new[event_idx])
    mean_new_nonevent = np.mean(y_pred_new[nonevent_idx])
    discrimination_ref = mean_ref_event - mean_ref_nonevent
    discrimination_new = mean_new_event - mean_new_nonevent
    idi = discrimination_new - discrimination_ref
    relative_idi = idi / discrimination_ref if abs(discrimination_ref) > 1e-10 else np.nan
    return float(idi), float(relative_idi)


def get_radar_metrics(y_true, y_prob, cutoff=0.5, pos_label=0):
    """
    Radar Chart에 필요한 5가지 지표를 계산 (0~1, 클수록 좋음).
    pos_label=0 (sarcopenia, hand grip <18 kg) = event class.
    Returns: [AUC, Sensitivity, Specificity, Accuracy, 1 - Brier]
    """
    y_true = np.array(y_true)
    y_prob = np.array(y_prob)
    # y_prob = P(sarcopenia=0), cutoff 이상이면 class 0(sarcopenia) 예측
    y_pred = np.where(y_prob >= cutoff, 0, 1)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    # pos_label=0: TP=(true 0, pred 0), FN=(true 0, pred 1), FP=(true 1, pred 0), TN=(true 1, pred 1)
    tp = int(cm[0, 0])
    fn = int(cm[0, 1])
    fp = int(cm[1, 0])
    tn = int(cm[1, 1])
    fpr, tpr, _ = roc_curve(y_true, y_prob, pos_label=pos_label)
    auc_val = auc(fpr, tpr)
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    accuracy = accuracy_score(y_true, y_pred)
    brier = brier_score_loss(y_true, y_prob, pos_label=pos_label)
    calibration_score = 1.0 - brier
    return [auc_val, sensitivity, specificity, accuracy, calibration_score]


class Visualizer:
    def __init__(self, save_dir="results", date_suffix=""):
        self.base_dir = save_dir
        self.date_suffix = date_suffix
    
    def _is_microbiome_label(self, text):
        """축/범례 텍스트가 미생물명인지 판별. B. 또는 A.로 시작하면 미생물명."""
        label = str(text).strip()
        if not label:
            return False
        return label.startswith("B.") or label.startswith("A.")

    def _format_microbiome_display_name(self, text):
        """
        컬럼명(A/B.분류태그.Genus_species...)을 표시용 학명(Genus species) 형태로.
        예: Taxon_1 -> Taxon 1
        잠정 속 표기 대괄호는 제거: B.Bai.[Clostridium]_leptum -> Clostridium leptum
        (접두 A/B.{그룹코드}. 를 제거한 뒤 밑줄·점을 공백으로 치환)
        """
        def _squish_display(s):
            s = re.sub(r"[\[\]]", "", s)
            return re.sub(r"\s+", " ", s).strip()

        label = str(text).strip()
        if not label:
            return label
        if not self._is_microbiome_label(label):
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

    def format_plot_feature_label(self, raw):
        """그래프 축·제목용: 미생물이면 짧은 학명, 아니면 원문."""
        s = str(raw).strip() if raw is not None else ""
        if not s:
            return s
        if self._is_microbiome_label(s):
            return self._format_microbiome_display_name(s)
        return s

    def apply_italic_to_microbiome(self, ax=None):
        """축/범례에서 미생물 라벨만 짧은 학명으로 바꾼 뒤 이탤릭체 적용."""
        if ax is None:
            ax = plt.gca()
        for label in ax.get_xticklabels():
            raw = label.get_text()
            if self._is_microbiome_label(raw):
                label.set_text(self._format_microbiome_display_name(raw))
                label.set_fontstyle("italic")
        for label in ax.get_yticklabels():
            raw = label.get_text()
            if self._is_microbiome_label(raw):
                label.set_text(self._format_microbiome_display_name(raw))
                label.set_fontstyle("italic")
        legend = ax.get_legend()
        if legend:
            for text in legend.get_texts():
                raw = text.get_text()
                if self._is_microbiome_label(raw):
                    text.set_text(self._format_microbiome_display_name(raw))
                    text.set_fontstyle("italic")
    
    def apply_italic_to_microbiome_all_axes(self, fig=None):
        """현재 figure의 모든 axis에 미생물 이탤릭 적용."""
        fig = fig or plt.gcf()
        for ax in fig.axes:
            self.apply_italic_to_microbiome(ax)

    # =========================================================
    # PCA 시각화 (1348 이식)
    # =========================================================
    def draw_confidence_ellipse(self, ax, points, color, alpha=0.2, n_std=2):
        """PCA scatter plot에 신뢰 타원 그리기."""
        if len(points) < 3:
            return
        try:
            mean = np.mean(points, axis=0)
            cov = np.cov(points.T)
            eigenvals, eigenvecs = np.linalg.eigh(cov)
            order = eigenvals.argsort()[::-1]
            eigenvals = eigenvals[order]
            eigenvecs = eigenvecs[:, order]
            angle = np.degrees(np.arctan2(*eigenvecs[:, 0][::-1]))
            width, height = 2 * n_std * np.sqrt(eigenvals)
            ell = Ellipse(
                xy=mean,
                width=width,
                height=height,
                angle=angle,
                edgecolor=color,
                fc=color,
                alpha=alpha,
                lw=2,
            )
            ax.add_patch(ell)
        except Exception:
            pass

    def plot_pca_comparison(self, X_pca, y, clusters, version_title="", file_suffix=""):
        """
        PCA Comparison Plot: 진단별 vs 클러스터별.
        """
        _ = version_title
        suffix = f"_{file_suffix}" if file_suffix else ""
        save_dir = self._check_dir("03_ModelPerformance")

        fig_h_inches = 14
        save_height_px = 1600
        fig, axes = plt.subplots(1, 2, figsize=(24, fig_h_inches))
        unique_groups = sorted(np.unique(y))
        colors = sns.color_palette("viridis", n_colors=len(unique_groups))

        # 왼쪽: 진단별 PCA
        for i, group in enumerate(unique_groups):
            mask = (y == group)
            points = X_pca[mask, :2]
            label_text = 'Sarcopenia (DH<18)' if group == 0 else 'Normal (DH≥18)'
            marker = '^' if group == 0 else 'o'
            axes[0].scatter(
                points[:, 0], points[:, 1],
                c=[colors[i]], marker=marker, label=label_text,
                s=70, alpha=0.8, edgecolors='w'
            )
            if len(points) > 2:
                self.draw_confidence_ellipse(axes[0], points, color=colors[i])

        # axes[0].set_title("PCA Projection by Diagnosis", fontsize=20, fontweight='bold', pad=11, y=1.02)
        axes[0].set_xlabel("PC1", fontsize=20)
        axes[0].set_ylabel("PC2", fontsize=20)
        axes[0].tick_params(axis='both', labelsize=20)
        axes[0].legend(fontsize=16, loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True)

        # 오른쪽: K-Means 클러스터별 PCA
        cluster_colors = sns.color_palette("husl", len(unique_groups))
        for i in range(len(unique_groups)):
            for group in unique_groups:
                mask_c = (clusters == i) & (y == group)
                if mask_c.sum() == 0:
                    continue
                marker = '^' if group == 0 else 'o'
                axes[1].scatter(
                    X_pca[mask_c, 0], X_pca[mask_c, 1],
                    c=[cluster_colors[i]], marker=marker,
                    s=80, alpha=0.8, edgecolors='w'
                )
            mask_cluster = (clusters == i)
            if mask_cluster.sum() > 2:
                self.draw_confidence_ellipse(axes[1], X_pca[mask_cluster, :2], color=cluster_colors[i])

        # axes[1].set_title("PCA Projection by K-Means Clusters", fontsize=20, fontweight='bold', pad=11, y=1.02)
        axes[1].set_xlabel("PC1", fontsize=20)
        axes[1].set_ylabel("PC2", fontsize=20)
        axes[1].tick_params(axis='both', labelsize=20)

        legend_elements = [
            Line2D([0], [0], marker='^', color='w', markerfacecolor='k', markersize=6, linestyle='None', label='Sarcopenia (DH<18)'),
            Line2D([0], [0], marker='o', color='w', markerfacecolor='k', markersize=6, linestyle='None', label='Normal (DH≥18)'),
        ]
        for i in range(len(unique_groups)):
            mask_cluster = (clusters == i)
            n_sarcopenia = np.sum((mask_cluster) & (y == 0))
            n_normal = np.sum((mask_cluster) & (y == 1))
            legend_elements.append(
                Line2D([0], [0], marker='s', color='w', markerfacecolor=cluster_colors[i],
                       markersize=7, linestyle='None', label=f'Cluster {i+1} (▲={n_sarcopenia}, ●={n_normal})')
            )
        axes[1].legend(handles=legend_elements, loc='upper left', bbox_to_anchor=(1.02, 1), fontsize=16, frameon=True)

        for ax in axes:
            ax.grid(False, axis='y')
            ax.grid(False, axis='x')
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(True)
            ax.spines['left'].set_color('black')
            ax.spines['bottom'].set_color('black')
            ax.set_aspect('equal')

        x_min = min(axes[0].get_xlim()[0], axes[1].get_xlim()[0])
        x_max = max(axes[0].get_xlim()[1], axes[1].get_xlim()[1])
        y_min = min(axes[0].get_ylim()[0], axes[1].get_ylim()[0])
        y_max = max(axes[0].get_ylim()[1], axes[1].get_ylim()[1])
        for ax in axes:
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            self.apply_italic_to_microbiome(ax)

        plt.tight_layout(rect=[0, 0, 0.82, 1])
        file_name = self._get_filename(f"PCA_Comparison_Plot{suffix}.png")
        save_path = os.path.join(save_dir, file_name)
        dpi_save = max(1, int(round(save_height_px / fig_h_inches)))
        plt.savefig(save_path, dpi=dpi_save, bbox_inches='tight')
        plt.savefig(save_path.replace('.png', '.svg'), format='svg', bbox_inches='tight')
        plt.close()
        print(f"  [Output] PCA Comparison Plot 저장: {save_path}")

    def plot_loadings(self, pca_components, feature_names, file_suffix=""):
        """
        PCA Loadings Plot for PC1.
        """
        suffix = f"_{file_suffix}" if file_suffix else ""
        save_dir = self._check_dir("03_ModelPerformance")

        loadings = pd.DataFrame(
            pca_components.T,
            index=feature_names,
            columns=[f'PC{i+1}' for i in range(pca_components.shape[0])]
        )
        top = loadings.reindex(loadings['PC1'].abs().sort_values(ascending=False).index).head(10)
        top_plot = top.iloc[::-1]

        plt.figure(figsize=(10, 8))
        pc1_vals = top_plot['PC1'].values
        max_abs = np.abs(pc1_vals).max() or 1.0
        norm = mcolors.Normalize(vmin=-max_abs, vmax=max_abs)
        cmap_loadings = mcolors.LinearSegmentedColormap.from_list(
            'pc1_loadings', ['#687DCF', '#FFFFFF', '#C15D53'], N=256
        )
        colors = [cmap_loadings(norm(v)) for v in pc1_vals]
        plt.barh(range(len(top_plot)), top_plot['PC1'], color=colors)
        
        # 균주 이름을 짧은 학명으로 변환
        display_labels = [self.format_plot_feature_label(str(name)) for name in top_plot.index]
        plt.yticks(range(len(top_plot)), display_labels, fontsize=18)
        
        # 이탤릭체 적용
        ax = plt.gca()
        for label, raw_name in zip(ax.get_yticklabels(), top_plot.index):
            if self._is_microbiome_label(str(raw_name)):
                label.set_fontstyle("italic")
        
        plt.axvline(x=0, color='black', linestyle='--', linewidth=0.8)

        if file_suffix == "micro":
            title_suffix = " (Microbiome)"
        elif file_suffix == "clin_micro":
            title_suffix = " (Clinical & Microbiome)"
        else:
            title_suffix = ""
        # plt.title(f'Top 10 PC1 Loadings{title_suffix}', fontsize=16, fontfamily='serif')
        plt.xticks(fontsize=18)
        plt.xlabel("PC1 Loading", fontsize=18)
        ax.grid(True, axis='y')
        ax.grid(False, axis='x')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        plt.tight_layout()

        file_name = self._get_filename(f"PCA_Loadings_PC1{suffix}.png")
        save_path = os.path.join(save_dir, file_name)
        plt.savefig(save_path, dpi=300)
        plt.savefig(save_path.replace('.png', '.svg'), format='svg')
        plt.close()
        print(f"  [Output] PCA Loadings 저장: {save_path}")

    def plot_scree(self, explained_variance_ratio, file_suffix=""):
        """PCA Scree Plot 저장."""
        suffix = f"_{file_suffix}" if file_suffix else ""
        save_dir = self._check_dir("03_ModelPerformance")

        plt.figure(figsize=(8, 5))
        x = np.arange(1, len(explained_variance_ratio) + 1)
        plt.bar(x, explained_variance_ratio, alpha=0.5)
        plt.step(x, np.cumsum(explained_variance_ratio), where='mid')
        plt.xlabel("Principal Component", fontsize=12, fontfamily='serif')
        plt.ylabel("Variance Ratio", fontsize=12, fontfamily='serif')
        plt.title("PCA Scree Plot", fontsize=12, fontfamily='serif')
        plt.xticks(fontsize=12)
        plt.yticks(fontsize=12)
        plt.tight_layout()

        file_name = self._get_filename(f"PCA_Scree_Plot{suffix}.png")
        save_path = os.path.join(save_dir, file_name)
        plt.savefig(save_path, dpi=300)
        plt.savefig(save_path.replace('.png', '.svg'), format='svg')
        plt.close()
        print(f"  [Output] PCA Scree 저장: {save_path}")

    def plot_pca_comparison_from_excel(self, excel_path, file_suffix=None):
        """
        PCA_Cluster_Composition*.xlsx에서 PCA_Coordinates 읽어 plot_pca_comparison 호출.
        """
        pca_coords = pd.read_excel(excel_path, sheet_name='PCA_Coordinates', index_col=0)
        sheet_names = pd.ExcelFile(excel_path).sheet_names
        if 'Visualization_Info' in sheet_names:
            viz_info = pd.read_excel(excel_path, sheet_name='Visualization_Info')
            version_title = str(viz_info['Version_Title'].iloc[0]) if 'Version_Title' in viz_info.columns else ''
            suf = str(viz_info['File_Suffix'].iloc[0]) if 'File_Suffix' in viz_info.columns else (file_suffix or '')
        else:
            version_title = ''
            suf = file_suffix or ''
        X_pca = pca_coords[['PC1', 'PC2']].values
        y = pca_coords['Diagnosis_Code'].values
        clusters = pca_coords['Cluster_0based'].values if 'Cluster_0based' in pca_coords.columns else (pca_coords['Cluster'].values - 1)
        self.plot_pca_comparison(X_pca, y, clusters, version_title=version_title, file_suffix=suf)

    def plot_scree_from_excel(self, excel_path, file_suffix=None):
        """Explained_Variance 시트에서 읽어 plot_scree 호출."""
        ev = pd.read_excel(excel_path, sheet_name='Explained_Variance')
        ratio = ev['Explained_Variance_Ratio'].values
        suf = file_suffix
        if suf is None and 'Visualization_Info' in pd.ExcelFile(excel_path).sheet_names:
            viz = pd.read_excel(excel_path, sheet_name='Visualization_Info')
            suf = str(viz['File_Suffix'].iloc[0]) if 'File_Suffix' in viz.columns else ''
        self.plot_scree(ratio, file_suffix=suf or '')

    def plot_loadings_from_excel(self, excel_path, file_suffix=None):
        """Loadings 시트에서 읽어 plot_loadings 호출 (components = Loadings.T)."""
        loadings = pd.read_excel(excel_path, sheet_name='Loadings', index_col=0)
        feature_names = loadings.index.tolist()
        pca_components = loadings.T.values
        suf = file_suffix
        if suf is None and 'Visualization_Info' in pd.ExcelFile(excel_path).sheet_names:
            viz = pd.read_excel(excel_path, sheet_name='Visualization_Info')
            suf = str(viz['File_Suffix'].iloc[0]) if 'File_Suffix' in viz.columns else ''
        self.plot_loadings(pca_components, feature_names, file_suffix=suf or '')
    
    def _format_set_name(self, set_name):
        """Set 이름을 "Set A", "Set B", "Set C" 형식으로 통일"""
        if not set_name:
            return set_name
        set_name_upper = str(set_name).upper()
        if 'SET_A' in set_name_upper or 'CLINICAL' in set_name_upper:
            return 'Set A'
        elif 'SET_B' in set_name_upper or 'MICROBIOME' in set_name_upper:
            return 'Set B'
        elif 'SET_C' in set_name_upper or 'INTEGRATED' in set_name_upper:
            return 'Set C'
        return set_name

    def _cm_title_model_only(self, full_label):
        """예: 'Set C (Integrated) | KNN' → 제목에는 'KNN'만 표시."""
        s = str(full_label).strip()
        if "|" in s:
            return s.split("|", 1)[-1].strip()
        return s
        
    def _get_filename(self, base_name):
        if self.date_suffix:
            name, ext = os.path.splitext(base_name)
            return f"{name}_{self.date_suffix}{ext}"
        return base_name

    def _check_dir(self, sub_folder):
        """폴더가 없으면 생성하는 내부 함수"""
        # 폴더 이름을 그대로 사용 (01_Preprocessing, 02_FeatureSelection 등)
        path = os.path.join(self.base_dir, sub_folder)
        if not os.path.exists(path):
            os.makedirs(path)
        return path
    
    def _get_excel_dir(self):
        """엑셀 파일 저장용 폴더 반환"""
        return self._check_dir("04_Excel")

    def _save_figure(self, save_path, filename, dpi=1800, fixed_size=False, fig_width=None, fig_height=None, bbox_tight=False, bbox_extra_artists=None):
        """
        PNG와 SVG를 동시에 저장하는 헬퍼 함수

        Args:
            save_path: 저장할 디렉토리 경로
            filename: 파일명 (확장자 포함, 예: "Figure1.png")
            dpi: PNG 저장 시 DPI (기본값: 300)
            fixed_size: True면 figure 크기를 고정 후 저장
            fig_width, fig_height: fixed_size일 때 사용할 인치 (None이면 FIG_WIDTH, FIG_HEIGHT)
            bbox_tight: True면 bbox_inches='tight'로 저장 (하단/좌측 라벨 잘림 방지)
            bbox_extra_artists: bbox_inches='tight'일 때 함께 포함할 아티스트(예: 범례) 리스트
        """
        fig = plt.gcf()
        self.apply_italic_to_microbiome_all_axes(fig)
        if fixed_size:
            w = fig_width if fig_width is not None else FIG_WIDTH
            h = fig_height if fig_height is not None else FIG_HEIGHT
            fig.set_size_inches(w, h)
            fig.canvas.draw()
            fig.set_size_inches(w, h)  # tight_layout 등 이후에도 저장 픽셀 = w*dpi x h*dpi 유지
        bbox = 'tight' if bbox_tight else (None if fixed_size else 'tight')
        pad = 0.08 if bbox_tight else (0.0 if fixed_size else 0.1)
        extra = list(bbox_extra_artists) if bbox_extra_artists else []
        if bbox_tight and getattr(fig, '_suptitle', None) is not None:
            extra.append(fig._suptitle)
        png_path = os.path.join(save_path, filename)
        plt.savefig(png_path, dpi=dpi, bbox_inches=bbox, pad_inches=pad, bbox_extra_artists=extra)
        svg_filename = filename.replace('.png', '.svg')
        svg_path = os.path.join(save_path, svg_filename)
        plt.savefig(svg_path, format='svg', bbox_inches=bbox, pad_inches=pad, bbox_extra_artists=extra)
        return png_path, svg_path

    # --- [Step 1] 전처리 확인 ---
    def plot_clr_effect(self, df_original, df_clr, filename_suffix=""):
        import math
        from matplotlib.ticker import FuncFormatter
        save_path = self._check_dir("01_Preprocessing")

        # 전체 이름이 있는 균주(A.Eur.Methanobrevibacter 형식)를 우선 선택
        full_name_cols = [col for col in df_original.columns if str(col).count('.') >= 2]
        short_name_cols = [col for col in df_original.columns if str(col).count('.') < 2]
        
        # 전체 이름 4개를 우선적으로 선택, 부족하면 짧은 이름으로 채움
        target_cols = (full_name_cols[:4] + short_name_cols)[:4]
        
        df_original = df_original.copy()
        df_clr = df_clr.copy()
        for col in target_cols:
            df_original[col] = pd.to_numeric(df_original[col], errors='coerce')
            df_clr[col] = pd.to_numeric(df_clr[col], errors='coerce')

        fig, axes = plt.subplots(2, 4, figsize=(FIG_WIDTH * 5.2, FIG_HEIGHT * 2))

        for i, col in enumerate(target_cols):
            col_pretty = self.format_plot_feature_label(str(col))
            col_display = col_pretty if len(col_pretty) <= 30 else col_pretty[:27] + "..."
            _fs = "italic" if self._is_microbiome_label(str(col)) else "normal"

            # Row 0: Original Data
            sns.histplot(df_original[col], ax=axes[0, i], kde=True, color='#5B9BD5')
            axes[0, i].set_title(col_display, fontsize=TEXT_FONTSIZE, pad=20, fontstyle=_fs)
            axes[0, i].set_xlabel("Relative Abundance", fontsize=20, labelpad=10)
            axes[0, i].set_ylabel("Frequency" if i == 0 else "", fontsize=20, labelpad=10)
            axes[0, i].grid(False)

            # Row 1: CLR Data
            sns.histplot(df_clr[col], ax=axes[1, i], kde=True, color='#e74c3c')
            axes[1, i].set_title(col_display, fontsize=TEXT_FONTSIZE, pad=20, fontstyle=_fs)
            axes[1, i].set_xlabel("Relative Abundance", fontsize=20, labelpad=10)
            axes[1, i].set_ylabel("Frequency" if i == 0 else "", fontsize=20, labelpad=10)
            axes[1, i].grid(False)

        def _get_clean_step(y_max):
            if y_max <= 0: return 10
            raw_step = y_max / 3.0
            mag = 10 ** math.floor(math.log10(raw_step))
            rel_step = raw_step / mag
            nice_bases = [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 7.5, 8.0, 9.0, 10.0]
            for base in nice_bases:
                if rel_step <= base:
                    step = base * mag
                    return int(math.ceil(step)) if step >= 1 else step
            return int(10 * mag)

        # Helper function for X-axis (finds beautiful decimal steps like 0.02, 0.05, 2.5, etc.)
        def _get_clean_step_x(x_min, x_max):
            raw_range = x_max - x_min
            if raw_range <= 0: return 1.0
            raw_step = raw_range / 3.0
            mag = 10 ** math.floor(math.log10(raw_step))
            rel_step = raw_step / mag
            nice_bases = [1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
            for base in nice_bases:
                if rel_step <= base:
                    return base * mag
            return 10.0 * mag

        for ax in axes.flat:
            # --- Y-Axis Logic ---
            ax.set_ylim(bottom=0)
            _, y_max = ax.get_ylim()
            step_y = _get_clean_step(y_max)
            y_max_nice = step_y * 3
            ax.set_ylim(0, y_max_nice)
            ax.set_yticks([0, step_y, step_y * 2, y_max_nice])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{int(val)}"))

            # --- X-Axis Logic: STRICTLY 4 TICKS WITH CLEAN DECIMALS ---
            x_min, x_max = ax.get_xlim()
            
            step_x = _get_clean_step_x(x_min, x_max)
            
            # If data is close to 0 (like Original abundance), force start at 0
            if x_min >= 0 and x_min < step_x:
                clean_min = 0.0
            else:
                clean_min = math.floor(x_min / step_x) * step_x
                
            # Ensure the 3 steps fully cover the data max
            if clean_min + 3 * step_x < x_max:
                step_x = _get_clean_step_x(x_min, x_max + (x_max - x_min)*0.1)
                if x_min >= 0 and x_min < step_x:
                    clean_min = 0.0
                else:
                    clean_min = math.floor(x_min / step_x) * step_x
                    
            ticks_x = [clean_min, clean_min + step_x, clean_min + step_x * 2, clean_min + step_x * 3]
            
            ax.set_xlim(ticks_x[0], ticks_x[-1])
            ax.set_xticks(ticks_x)
            
            # Rounding to 5 decimal places prevents floating point glitches (like 0.02000000001) 
            # while 'g' automatically drops trailing zeros (so 0.02000 becomes 0.02).
            ax.xaxis.set_major_formatter(FuncFormatter(lambda val, pos: f"{round(val, 5):g}"))

            # --- RESTORE TICKS ON BOTH AXES ---
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(True)
            ax.spines['bottom'].set_visible(True)

            ax.tick_params(
                axis='both',
                which='major',
                direction='out',
                length=6,
                width=1.2,
                colors='black',
                bottom=True,
                left=True,
                labelsize=20
            )

        _title_top_margin, _title_gap = 0.16, 0.06
        _plot_top = 1.0 - _title_top_margin
        plt.subplots_adjust(wspace=0.2, hspace=0.5)
        plt.tight_layout(rect=[0, 0, 1, _plot_top], pad=1)
        fig.align_ylabels(axes[:, 0])
        suptitle_obj = fig.suptitle("CLR Transformation Effect on Feature Distributions",
                                    fontsize=36, fontweight=TITLE_FONTWEIGHT, y=_plot_top + _title_gap)

        base = "Figure_S1_CLR_Distribution"
        if filename_suffix: base = f"{base}_{filename_suffix}"
        
        self._save_figure(save_path, self._get_filename(f"{base}.png"), dpi=1200, bbox_tight=True, bbox_extra_artists=[suptitle_obj])
        plt.close()
        print(f"  [Output] CLR 변환 확인 그래프 저장 완료 (PNG + SVG)")
        
    def plot_clr_effect_from_excel(self, excel_path, sheet_original='Original_Data', sheet_clr='CLR_Transformed'):
        """엑셀 파일에서 Original/CLR 시트를 읽어 plot_clr_effect를 한 번에 실행합니다."""
        df_original = pd.read_excel(excel_path, sheet_name=sheet_original)
        df_clr = pd.read_excel(excel_path, sheet_name=sheet_clr)
        self.plot_clr_effect(df_original, df_clr)

    # --- [Step 2] 변수 선택 결과 (Figure 1) ---
    # Set A/B/C별 스타일 (변수 개수 차이로 폰트·간격을 다르게 적용)
    _LASSO_STYLE = {
        'SetA': {'tick_fontsize': 20, 'label_fontsize': 22, 'title_fontsize': 24, 'bar_spacing': 1.5, 'height_per_bar': 0.45, 'left_margin': 0.32, 'bar_height_ratio': 0.65},
        'SetB': {'tick_fontsize': 20, 'label_fontsize': 22, 'title_fontsize': 24, 'bar_spacing': 4.0, 'height_per_bar': 0.38, 'left_margin': 0.35, 'bar_height_ratio': 0.65},
        'SetC': {'tick_fontsize': 20, 'label_fontsize': 22, 'title_fontsize': 24, 'bar_spacing': 4.0, 'height_per_bar': 0.38, 'left_margin': 0.35, 'bar_height_ratio': 0.65},
    }
    def plot_lasso_coefs(self, lasso_model=None, feature_names=None, top_n=50, filename_suffix="", dpi=2000, coefs_array=None,
                         fixed_figsize=None, fixed_margins_in=None):
        # [REVISION] fixed_figsize=(w, h) 인치, fixed_margins_in=(left, right, bottom, top) 인치: Set끼리 그림·축 크기를 같게 저장
        save_path = self._check_dir("02_FeatureSelection")
        
        # 1. 계수 추출: 단일 ML 모델, dummy 모델, 또는 직접 전달받은 배열 모두 지원
        if coefs_array is not None:
            coefs = np.array(coefs_array).flatten()
        elif lasso_model is not None and hasattr(lasso_model, 'coef_'):
            coefs = lasso_model.coef_.flatten()
        else:
            print(f"  [Warning] LASSO 모델이나 계수 배열이 없습니다 ({filename_suffix}).")
            return
        
        if feature_names is None or len(feature_names) != len(coefs):
            print(f"  [Error] 변수명 리스트가 없거나 계수 개수와 일치하지 않습니다 ({filename_suffix}).")
            return
            
        # 2. 0이 아닌 것만 추출
        mask = coefs != 0
        active_coefs = coefs[mask]
        active_names = np.array(feature_names)[mask]
        
        if len(active_coefs) == 0:
            print(f"  [Warning] LASSO 선택 변수가 없습니다 ({filename_suffix}).")
            return

        # 3. 중요도(절대값) 순 정렬
        idx = np.argsort(np.abs(active_coefs))
        sorted_coefs = active_coefs[idx]
        sorted_names = active_names[idx]
        
        # 기본값: top 50 표시
        if top_n is not None and len(sorted_coefs) > top_n:
            sorted_coefs = sorted_coefs[-top_n:]
            sorted_names = sorted_names[-top_n:]
            
        # 4. Set 구분 후 해당 스타일 적용 (클래스 딕셔너리 부재 시를 대비한 안전 폴백)
        suffix_upper = (filename_suffix or "").upper()
        
        default_style = {
            'tick_fontsize': 10, 'label_fontsize': 12, 'title_fontsize': 14,
            'bar_spacing': 1.0, 'height_per_bar': 0.3, 'left_margin': 0.3, 'bar_height_ratio': 0.6
        }
        
        if hasattr(self, '_LASSO_STYLE') and isinstance(self._LASSO_STYLE, dict):
            if "SETA" in suffix_upper or "SET_A" in suffix_upper or "CLINICAL" in suffix_upper:
                style = self._LASSO_STYLE.get('SetA', default_style)
            elif "SETB" in suffix_upper or "SET_B" in suffix_upper or "MICROBIOME" in suffix_upper:
                style = self._LASSO_STYLE.get('SetB', default_style)
            elif "SETC" in suffix_upper or "SET_C" in suffix_upper or "INTEGRATED" in suffix_upper:
                style = self._LASSO_STYLE.get('SetC', default_style)
            else:
                style = self._LASSO_STYLE.get('SetB', default_style)
        else:
            style = default_style

        tick_fs = style.get('tick_fontsize', 10)
        label_fs = style.get('label_fontsize', 12)
        title_fs = style.get('title_fontsize', 14)
        bar_spacing = style.get('bar_spacing', 1.0)
        height_per_bar = style.get('height_per_bar', 0.3)
        left_margin = style.get('left_margin', 0.3)
        bar_height_ratio = style.get('bar_height_ratio', 0.6)

        # 변수 개수에 따라 높이 자동 확장 (NameError 방지)
        base_fig_height = getattr(self, 'FIG_HEIGHT', 8)
        base_fig_width = getattr(self, 'FIG_WIDTH', 10)
        fig_height = max(base_fig_height, len(sorted_coefs) * height_per_bar)
        fig_width = max(base_fig_width, fig_height / 0.7)
        if fixed_figsize:  # [REVISION]
            fig_width, fig_height = fixed_figsize

        # 큰 figure에서 고DPI 시 메모리 부족 방지
        max_pixels = 8000
        dpi_capped = min(dpi, max_pixels / max(fig_width, fig_height))

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # [REVISION] LASSO 색: SHAP과 통일. label 1 = normal이므로 계수 < 0 = sarcopenia 쪽(빨강), > 0 = normal 쪽(파랑)
        colors = ['#4A90D9' if x > 0 else '#FF6B6B' for x in sorted_coefs]
        y_positions = np.arange(len(sorted_coefs)) * bar_spacing
        bar_height = bar_spacing * bar_height_ratio

        ax.barh(y_positions, sorted_coefs, height=bar_height, color=colors)

        # y축: 표시용 학명은 명시적으로 설정 (안전성 강화)
        if hasattr(self, 'format_plot_feature_label'):
            display_y = [self.format_plot_feature_label(str(n)) for n in sorted_names]
        else:
            display_y = [str(n) for n in sorted_names]
            
        ax.set_yticks(y_positions)
        ax.set_yticklabels(display_y, fontsize=tick_fs)
        ax.tick_params(axis='y', labelsize=tick_fs, length=6, width=1.5, direction='out', labelcolor='black')

        # x축 설정
        ax.tick_params(axis='x', labelsize=tick_fs, width=2.0, length=7)
        ax.axvline(x=0, color='black', linestyle='--', linewidth=1.5)

        ax.grid(True, axis='y', linestyle='--', linewidth=0.8, color='lightgray', alpha=0.8)
        ax.grid(False, axis='x')

        # 제목 및 축 레이블 (통합 파이프라인 대응)
        title = "LASSO-Selected Features"
        if "Stable" in suffix_upper:
            title = "Stable LASSO Consensus Features (500-Fold)"
            
        ax.set_title(title, fontsize=title_fs, fontweight='bold', pad=20)
        ax.title.set_visible(False)
        ax.set_xlabel("Mean Coefficient Value (Standardized)", fontsize=label_fs, labelpad=15)

        if fixed_figsize and fixed_margins_in:  # [REVISION] 여백 고정 (tight_layout 대신)
            ml, mr, mb, mt = fixed_margins_in
            fig.subplots_adjust(left=ml / fig_width, right=1 - mr / fig_width, bottom=mb / fig_height, top=1 - mt / fig_height)
        else:
            plt.subplots_adjust(left=left_margin)
            plt.tight_layout()
        ax.margins(y=0.02)

        # 이탤릭 재적용
        if hasattr(self, '_is_microbiome_label'):
            for tick_lbl, raw in zip(ax.get_yticklabels(), sorted_names):
                tick_lbl.set_fontstyle("italic" if self._is_microbiome_label(str(raw)) else "normal")

        # spines 설정
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_visible(True)
            ax.spines[spine_name].set_linewidth(1.0)
            ax.spines[spine_name].set_color('black')

        # 파일명 저장
        name_template = "Figure1_LASSO_Features"
        base_name = f"{name_template}_{filename_suffix}.png" if filename_suffix else f"{name_template}.png"
        
        if hasattr(self, '_get_filename'):
            filename = self._get_filename(base_name)
        else:
            filename = base_name

        if hasattr(self, '_save_figure'):
            if fixed_figsize and fixed_margins_in:  # [REVISION] 크기 그대로 저장
                self._save_figure(save_path, filename, dpi=dpi_capped, fixed_size=True,
                                  fig_width=fig_width, fig_height=fig_height)
            else:
                self._save_figure(save_path, filename, dpi=dpi_capped)
        else:
            fig.savefig(os.path.join(save_path, filename), dpi=dpi_capped, bbox_inches='tight')
            
        plt.close()
        print(f"  [Output] LASSO 그래프 저장 완료: {filename} (PNG + SVG)")

    def plot_lasso_coefficient_value(self, model_a=None, feature_names_a=None, model_b=None, feature_names_b=None, model_c=None, feature_names_c=None, top_n=None):
        """
        Set A, Set B, Set C LASSO 계수 시각화.
        main.py의 단일 CV 모델 호출 및 500-fold 병합 시각화 스크립트 대응.
        """
        if model_a is not None and feature_names_a is not None:
            self.plot_lasso_coefs(lasso_model=model_a, feature_names=feature_names_a, top_n=top_n, filename_suffix="SetA")
        if model_b is not None and feature_names_b is not None:
            self.plot_lasso_coefs(lasso_model=model_b, feature_names=feature_names_b, top_n=top_n, filename_suffix="SetB")
        if model_c is not None and feature_names_c is not None:
            self.plot_lasso_coefs(lasso_model=model_c, feature_names=feature_names_c, top_n=top_n, filename_suffix="SetC")

    # --- [Step 3] ROC Curve (Figure 2) ---
    def plot_roc_curves(self, best_models_predictions, y_true, best_auc_per_set=None, best_models_names=None,
                        predictions_all_models_by_set=None, filename=None, filename_meanset=None,
                        plot_best=True, plot_mean_by_set=True, plot_bymodel_5fold=True,
                        bymodel_filename_suffix=None):
        """
        best_models_predictions: { set_name: y_proba } (Set당 1개, 예: best model)
        predictions_all_models_by_set: None 또는 { set_name: [y_proba1, y_proba2, ...] } → Set별 모든 모델 평균 ROC 두 번째 figure
        filename: 첫 번째 ROC 그래프 파일명 (기본: "Figure2_ROC_Curves.png")
        filename_meanset: 두 번째 ROC 그래프 파일명 (기본: "Figure2_ROC_Curves_MeanBySet.png")
        plot_best / plot_mean_by_set / plot_bymodel_5fold: 각 Figure 저장 여부(test.py에서 ①②③ 분리 호출용).
        bymodel_filename_suffix: ③번(Set별 모델 5-fold) PNG/SVG 파일명에 붙일 접미사(예: RUN_TAG). None이면 생략.
        """
        def _set_color(set_name):
            set_name_upper = str(set_name).upper()
            if 'SET A' in set_name_upper or 'SET_A' in set_name_upper or 'CLINICAL' in set_name_upper:
                return '#6BAED6'
            elif 'SET B' in set_name_upper or 'SET_B' in set_name_upper or 'MICROBIOME' in set_name_upper:
                return '#74C476'
            elif 'SET C' in set_name_upper or 'SET_C' in set_name_upper or 'INTEGRATED' in set_name_upper:
                return '#FB6A4A'
            return 'gray'

        save_path = self._check_dir("03_ModelPerformance")
        roc_fig_width_in = FIG_ROC_WIDTH_IN
        roc_fig_height_in = FIG_ROC_HEIGHT_IN
        colors = {'Set_A': '#6BAED6', 'Set_B': '#74C476', 'Set_C': '#FB6A4A'}

        if plot_best:
            fig, ax = plt.subplots(figsize=(roc_fig_width_in, roc_fig_height_in))
            fig.subplots_adjust(top=0.90, left=0.10, right=0.84, bottom=0.16)
            ax.set_position([0.10, 0.16, 0.72, 0.72])
            ax.yaxis.get_label().set_clip_on(False)
            ax.xaxis.get_label().set_clip_on(False)

            for set_name, y_proba in best_models_predictions.items():
                # y_proba는 class 0(sarcopenia) 확률이므로 ROC positive label=0 사용
                fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=0)

                if best_auc_per_set and set_name in best_auc_per_set:
                    roc_auc = best_auc_per_set[set_name]
                else:
                    roc_auc = auc(fpr, tpr)

                model_name = ""
                if best_models_names and set_name in best_models_names:
                    model_name = best_models_names[set_name]

                color = _set_color(set_name)
                formatted_set_name = self._format_set_name(set_name)
                if model_name:
                    label = f'{formatted_set_name} ({model_name}, AUC = {roc_auc:.3f})'
                else:
                    label = f'{formatted_set_name} (AUC = {roc_auc:.3f})'

                ax.plot(fpr, tpr, lw=1.5, label=label, color=color)

            # Diagonal reference line
            ax.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')

            # --- NEW: Box dashed lines extending to (1,1) ---
            ax.plot([0, 1], [1, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Horizontal
            ax.plot([1, 1], [0, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Vertical

            # --- EXTENDED LIMITS TO PREVENT CLIPPING ---
            ax.set_xlim([0.0, 1.05])
            ax.set_ylim([0.0, 1.05])

            # Start ticks at 0.2 to explicitly remove the '0' tick mark
            _tick_vals = [0.2, 0.4, 0.6, 0.8, 1.0]
            ax.set_xticks(_tick_vals)
            ax.set_yticks(_tick_vals)

            ax.set_xlabel('False Positive Rate', fontsize=10)
            ax.set_ylabel('True Positive Rate', fontsize=11)
            ax.tick_params(axis='both', labelsize=10, direction='out', length=6, width=0.8, bottom=True, left=True)

            # Manually place the '0' text at the origin corner
            ax.text(0, 0, '0', transform=ax.transData, fontsize=10, ha='right', va='top', clip_on=False)

            # --- LEGEND REDUCED AND MOVED LEFT ---
            ax.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), frameon=True, fontsize=8)

            ax.grid(False)

            # --- REMOVE TOP AND RIGHT SPINES ---
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            for spine_name in ['left', 'bottom']:
                ax.spines[spine_name].set_visible(True)
                ax.spines[spine_name].set_linewidth(0.8)
                ax.spines[spine_name].set_color('black')

            png_filename = self._get_filename(filename if filename else "Figure2_ROC_Curves.png")
            self._save_figure(
                save_path,
                png_filename,
                dpi=UNIFIED_DPI,
                fixed_size=True,
                fig_width=roc_fig_width_in,
                fig_height=roc_fig_height_in,
                bbox_tight=True,
            )
            plt.close()
            print(f"  [Output] Figure 2 (ROC) 저장 완료 (PNG + SVG)")

        # ---------------------------------------------------------
        # 두 번째 figure: Set별 모든 모델의 평균 ROC
        # (list 원소가 dict면 y_proba를 추출해 사용)
        # ---------------------------------------------------------
        if predictions_all_models_by_set and len(predictions_all_models_by_set) > 0:
            fpr_grid = np.linspace(0, 1, 101)
            if plot_mean_by_set:
                fig2, ax2 = plt.subplots(figsize=(roc_fig_width_in, roc_fig_height_in))
                fig2.subplots_adjust(top=0.90, left=0.10, right=0.84, bottom=0.16)
                ax2.set_position([0.10, 0.16, 0.72, 0.72])
                ax2.yaxis.get_label().set_clip_on(False)
                ax2.xaxis.get_label().set_clip_on(False)

                for set_name, list_items in predictions_all_models_by_set.items():
                    if not list_items:
                        continue
                    # 하위 호환: [y_proba,...] 또는 [{'Model','y_proba',...}, ...]
                    if isinstance(list_items[0], dict):
                        list_y_proba = [d.get('y_proba') for d in list_items if d.get('y_proba') is not None]
                    else:
                        list_y_proba = list_items
                    if not list_y_proba:
                        continue
                    tpr_list = []
                    for y_proba in list_y_proba:
                        # y_proba는 class 0(sarcopenia) 확률이므로 ROC positive label=0 사용
                        fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=0)
                        tpr_interp = np.interp(fpr_grid, fpr, tpr)
                        tpr_list.append(tpr_interp)
                    tpr_mean = np.mean(tpr_list, axis=0)
                    tpr_mean[0], tpr_mean[-1] = 0.0, 1.0
                    roc_auc_mean = auc(fpr_grid, tpr_mean)
                    formatted = self._format_set_name(set_name)
                    ax2.plot(fpr_grid, tpr_mean, lw=1.5, label=f'{formatted}', color=_set_color(set_name))

                # Diagonal reference line
                ax2.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')

                # --- NEW: Box dashed lines extending to (1,1) ---
                ax2.plot([0, 1], [1, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Horizontal
                ax2.plot([1, 1], [0, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Vertical

                # --- EXTENDED LIMITS TO PREVENT CLIPPING ---
                ax2.set_xlim([0.0, 1.05])
                ax2.set_ylim([0.0, 1.05])

                # Start ticks at 0.2 to explicitly remove the '0' tick mark
                _tick_vals = [0.2, 0.4, 0.6, 0.8, 1.0]
                ax2.set_xticks(_tick_vals)
                ax2.set_yticks(_tick_vals)

                ax2.set_xlabel('False Positive Rate', fontsize=10)
                ax2.set_ylabel('True Positive Rate', fontsize=11)
                ax2.tick_params(axis='both', labelsize=10, direction='out', length=6, width=0.8, bottom=True, left=True)

                # Manually place the '0' text at the origin corner
                ax2.text(0, 0, '0', transform=ax2.transData, fontsize=10, ha='right', va='top', clip_on=False)

                fig2.suptitle("ROC Curves by Set (Mean across Models)", fontsize=12, fontweight=TITLE_FONTWEIGHT, x=0.46, y=0.95, ha='center')

                # --- LEGEND REDUCED AND MOVED LEFT ---
                ax2.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), frameon=True, fontsize=8, framealpha=0.9)

                ax2.grid(False)

                # --- REMOVE TOP AND RIGHT SPINES ---
                ax2.spines['top'].set_visible(False)
                ax2.spines['right'].set_visible(False)
                for spine_name in ['left', 'bottom']:
                    ax2.spines[spine_name].set_visible(True)
                    ax2.spines[spine_name].set_linewidth(0.8)
                    ax2.spines[spine_name].set_color('black')

                png_filename2 = self._get_filename(filename_meanset if filename_meanset else "Figure2_ROC_Curves_MeanBySet.png")
                self._save_figure(
                    save_path,
                    png_filename2,
                    dpi=UNIFIED_DPI,
                    fixed_size=True,
                    fig_width=roc_fig_width_in,
                    fig_height=roc_fig_height_in,
                    bbox_tight=True,
                )
                plt.close()
                print(f"  [Output] Figure 2 (ROC Mean by Set) 저장 완료 (PNG + SVG)")

            # ---------------------------------------------------------
            # 세 번째 figure들: Set별 모델별 5-fold mean ROC
            # 입력 원소가 dict(Model/fold/y_true/y_proba)일 때만 생성
            # ---------------------------------------------------------
            if plot_bymodel_5fold:
                try:
                    for set_name, list_items in predictions_all_models_by_set.items():
                        if not list_items or not isinstance(list_items[0], dict):
                            continue
                        model_to_items = {}
                        for item in list_items:
                            m = item.get('Model')
                            p = item.get('y_proba')
                            f = item.get('fold')
                            yt = item.get('y_true')
                            if m is None or p is None:
                                continue
                            model_to_items.setdefault(m, []).append({
                                'y_proba': p,
                                'fold': f,
                                'y_true': yt,
                                'AUROC_Mean': item.get('AUROC_Mean'),
                            })
                        if not model_to_items:
                            continue

                        # 가로를 30% 늘려서 범례가 선과 겹치지 않게 함
                        fig3, ax3 = plt.subplots(figsize=(roc_fig_width_in * 1.3, roc_fig_height_in))
                        fig3.subplots_adjust(top=0.90, left=0.10, right=0.84, bottom=0.16)
                        ax3.set_position([0.10, 0.16, 0.62, 0.72])
                        ax3.yaxis.get_label().set_clip_on(False)
                        ax3.xaxis.get_label().set_clip_on(False)

                        drew_any_model = False
                        for model_name, items in model_to_items.items():
                            # fold 기준으로 평균 ROC 계산 (fold 배열/스칼라 모두 지원)
                            tpr_folds = []
                            for it in items:
                                p_all = np.asarray(it.get('y_proba')).ravel()
                                if p_all.size == 0:
                                    continue
                                y_all = np.asarray(it.get('y_true')).ravel() if it.get('y_true') is not None else np.asarray(y_true).ravel()
                                if y_all.size != p_all.size:
                                    y_all = np.asarray(y_true).ravel()
                                    if y_all.size != p_all.size:
                                        continue

                                fold_info = it.get('fold')
                                # fold 정보가 샘플별 배열이면 fold별로 분리
                                if isinstance(fold_info, (list, tuple, np.ndarray, pd.Series)):
                                    f_arr = np.asarray(fold_info).ravel()
                                    if f_arr.size == p_all.size:
                                        for fid in np.unique(f_arr):
                                            mask = (f_arr == fid)
                                            y_fold = y_all[mask]
                                            p_fold = p_all[mask]
                                            if y_fold.size == 0 or len(np.unique(y_fold)) < 2:
                                                continue
                                            fpr, tpr, _ = roc_curve(y_fold, p_fold, pos_label=0)
                                            tpr_interp = np.interp(fpr_grid, fpr, tpr)
                                            tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                                            tpr_folds.append(tpr_interp)
                                    else:
                                        # 길이 불일치 시 전체 샘플로 fallback
                                        if len(np.unique(y_all)) >= 2:
                                            fpr, tpr, _ = roc_curve(y_all, p_all, pos_label=0)
                                            tpr_interp = np.interp(fpr_grid, fpr, tpr)
                                            tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                                            tpr_folds.append(tpr_interp)
                                else:
                                    # fold 정보가 없거나 스칼라면 전체 샘플로 처리
                                    if len(np.unique(y_all)) >= 2:
                                        fpr, tpr, _ = roc_curve(y_all, p_all, pos_label=0)
                                        tpr_interp = np.interp(fpr_grid, fpr, tpr)
                                        tpr_interp[0], tpr_interp[-1] = 0.0, 1.0
                                        tpr_folds.append(tpr_interp)

                            if not tpr_folds:
                                continue
                            tpr_mean = np.mean(np.vstack(tpr_folds), axis=0)
                            auc_legend = resolve_legend_auroc_mean(items, y_true, pos_label=0)
                            ax3.plot(
                                fpr_grid,
                                tpr_mean,
                                lw=1.5,
                                label=f"{model_name} (AUC = {auc_legend:.3f})",
                            )
                            drew_any_model = True

                        if not drew_any_model:
                            plt.close(fig3)
                            continue

                        ax3.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')

                        # --- Box dashed lines extending to (1,1) ---
                        ax3.plot([0, 1], [1, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Horizontal
                        ax3.plot([1, 1], [0, 1], color='black', lw=1, linestyle='--', alpha=0.7)  # Vertical

                        ax3.set_xlim([0.0, 1.05])
                        ax3.set_ylim([0.0, 1.05])
                        _tick_vals = [0.2, 0.4, 0.6, 0.8, 1.0]
                        ax3.set_xticks(_tick_vals)
                        ax3.set_yticks(_tick_vals)
                        ax3.set_xlabel('False Positive Rate', fontsize=10)
                        ax3.set_ylabel('True Positive Rate', fontsize=11)
                        ax3.tick_params(axis='both', labelsize=10, direction='out', length=6, width=0.8, bottom=True, left=True)
                        ax3.text(0, 0, '0', transform=ax3.transData, fontsize=10, ha='right', va='top', clip_on=False)
                        # fig3.suptitle(..., self._format_set_name(set_name), ...)
                        ax3.legend(
                            loc='lower right',
                            bbox_to_anchor=(0.95, 0.02),
                            frameon=True,
                            fontsize=6,
                            framealpha=0.9,
                            handlelength=1.2,
                            labelspacing=0.3,
                            borderpad=0.35,
                        )
                        ax3.grid(False)
                        ax3.spines['top'].set_visible(False)
                        ax3.spines['right'].set_visible(False)
                        for spine_name in ['left', 'bottom']:
                            ax3.spines[spine_name].set_visible(True)
                            ax3.spines[spine_name].set_linewidth(0.8)
                            ax3.spines[spine_name].set_color('black')
                        safe_set = str(set_name).replace(" ", "_").replace("(", "").replace(")", "").replace("/", "_")
                        _bymodel_base = f"Figure2_ROC_Curves_ByModel_5FoldMean_{safe_set}"
                        _tag = str(bymodel_filename_suffix).strip() if bymodel_filename_suffix is not None else ""
                        if _tag:
                            _bymodel_base = f"{_bymodel_base}_{_tag}"
                        filename_model = self._get_filename(f"{_bymodel_base}.png")
                        self._save_figure(
                            save_path,
                            filename_model,
                            dpi=UNIFIED_DPI,
                            fixed_size=True,
                            fig_width=roc_fig_width_in,
                            fig_height=roc_fig_height_in,
                            bbox_tight=True,
                        )
                        plt.close()
                        print(f"  [Output] Figure 2 (ROC ByModel 5-fold Mean) 저장 완료: {safe_set}")
                except Exception as e:
                    print(f"  ⚠️ 모델별 5-fold mean ROC 생성 실패: {e}")

    def plot_roc_curves_from_excel(self, excel_path, roc_data_dir=None, sheet_name=0, 
                                    filename_bestmodel=None, filename_meanset=None):
        """
        엑셀 파일(Figure2_ROC_Curves_Data.xlsx)에서 ROC 데이터를 읽어 1,2번 ROC 그래프 생성.
        
        Args:
            excel_path: Figure2_ROC_Curves_Data.xlsx 경로
            roc_data_dir: .npy 파일 폴더 (2번 ROC용, None이면 2번 ROC 생성 안 함)
            sheet_name: 엑셀 시트 (기본값 0)
            filename_bestmodel: 1번 ROC 파일명 (None이면 기본값)
            filename_meanset: 2번 ROC 파일명 (None이면 기본값)
        """
        if not os.path.isfile(excel_path):
            print(f"  ⚠️ ROC 엑셀 파일 없음: {excel_path}")
            return
        
        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            print(f"  [ROC] 엑셀 로드 완료: {os.path.basename(excel_path)}")
        except Exception as e:
            print(f"  ⚠️ ROC 엑셀 읽기 실패: {e}")
            return
        
        # 1번 ROC: Best model ROC (엑셀의 FPR, TPR 직접 사용)
        required_cols = {'Set', 'Model', 'FPR', 'TPR', 'AUC'}
        if not required_cols.issubset(df.columns):
            print(f"  ⚠️ 필수 컬럼 누락: {required_cols - set(df.columns)}")
            return
        
        # Set별로 그룹화
        save_path = self._check_dir("03_ModelPerformance")
        roc_fig_width_in = FIG_ROC_WIDTH_IN
        roc_fig_height_in = FIG_ROC_HEIGHT_IN
        fig, ax = plt.subplots(figsize=(roc_fig_width_in, roc_fig_height_in))
        fig.subplots_adjust(top=0.90, left=0.10, right=0.84, bottom=0.16)
        ax.set_position([0.10, 0.16, 0.72, 0.72])
        ax.yaxis.get_label().set_clip_on(False)
        ax.xaxis.get_label().set_clip_on(False)
        
        colors = {'Set_A (Clinical)': '#6BAED6', 'Set_B (Microbiome)': '#74C476', 'Set_C (Integrated)': '#FB6A4A'}
        
        for set_name in df['Set'].unique():
            set_df = df[df['Set'] == set_name]
            if set_df.empty:
                continue
            
            fpr = set_df['FPR'].values
            tpr = set_df['TPR'].values
            auc_val = set_df['AUC'].iloc[0]
            model_name = set_df['Model'].iloc[0] if 'Model' in set_df.columns else ""
            
            color = colors.get(set_name, 'gray')
            formatted_set_name = self._format_set_name(set_name)
            
            if model_name:
                label = f'{formatted_set_name} ({model_name}, AUC = {auc_val:.3f})'
            else:
                label = f'{formatted_set_name} (AUC = {auc_val:.3f})'
            
            ax.plot(fpr, tpr, lw=1.5, label=label, color=color)
        
        ax.plot([0, 1], [0, 1], 'k--', lw=0.8, label='_nolegend_')
        ax.set_xlim([0, 1.0])
        ax.set_ylim([0, 1.0])
        
        # 축 눈금 설정: 0 제외하고 0.2부터 시작
        _tick_vals = [0.2, 0.4, 0.6, 0.8, 1.0]
        ax.set_xticks(_tick_vals)
        ax.set_yticks(_tick_vals)
        
        ax.set_xlabel('True Positive Rate', fontsize=11, labelpad=8)
        ax.set_ylabel('False Positive Rate', fontsize=11, labelpad=8)
        ax.tick_params(axis='both', labelsize=10, length=0, width=0)
        
        # 원점에 '0' 텍스트: 살짝 왼쪽 아래로
        ax.text(-0.018, -0.01, '0', transform=ax.get_xaxis_transform(), fontsize=10, ha='center', va='top', clip_on=False)
        ax.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), frameon=True, fontsize=8, framealpha=0.9)
        ax.grid(False)
        
        # 테두리 설정: 아래/왼쪽은 실선, 위/오른쪽은 점선
        ax.spines['top'].set_visible(True)
        ax.spines['top'].set_linestyle((0, (5, 4)))
        ax.spines['top'].set_linewidth(0.8)
        ax.spines['top'].set_color('black')
        
        ax.spines['right'].set_visible(True)
        ax.spines['right'].set_linestyle((0, (5, 4)))
        ax.spines['right'].set_linewidth(0.8)
        ax.spines['right'].set_color('black')
        
        ax.spines['left'].set_visible(True)
        ax.spines['left'].set_linestyle('-')
        ax.spines['left'].set_linewidth(0.8)
        ax.spines['left'].set_color('black')
        
        ax.spines['bottom'].set_visible(True)
        ax.spines['bottom'].set_linestyle('-')
        ax.spines['bottom'].set_linewidth(0.8)
        ax.spines['bottom'].set_color('black')
        
        png_filename = self._get_filename(filename_bestmodel if filename_bestmodel else "Figure2_ROC_Curves.png")
        self._save_figure(save_path, png_filename, dpi=UNIFIED_DPI, fixed_size=True,
                         fig_width=roc_fig_width_in, fig_height=roc_fig_height_in, bbox_tight=True)
        plt.close()
        print(f"  ✅ [1번 ROC] Best Model ROC 생성 완료: {png_filename}")
        
        # 2번 ROC: Set별 평균 ROC (.npy 파일 사용)
        if roc_data_dir and os.path.isdir(roc_data_dir):
            y_true_path = os.path.join(roc_data_dir, 'y_true.npy')
            if not os.path.isfile(y_true_path):
                print("  ⚠️ [2번 ROC] y_true.npy 없음, 건너뜀")
                return
            
            y_true = np.load(y_true_path)
            proba_all_files = {
                'Set_A (Clinical)': os.path.join(roc_data_dir, 'proba_Set_A_all.npy'),
                'Set_B (Microbiome)': os.path.join(roc_data_dir, 'proba_Set_B_all.npy'),
                'Set_C (Integrated)': os.path.join(roc_data_dir, 'proba_Set_C_all.npy'),
            }
            
            predictions_all_models_by_set = {}
            for set_name, path in proba_all_files.items():
                if os.path.isfile(path):
                    arr = np.load(path)
                    if arr.ndim == 2 and arr.shape[0] > 0:
                        predictions_all_models_by_set[set_name] = [arr[i] for i in range(arr.shape[0])]
            
            if not predictions_all_models_by_set:
                print("  ⚠️ [2번 ROC] proba_Set_*_all.npy 파일 없음, 건너뜀")
                return
            
            # 2번 ROC 그리기
            fpr_grid = np.linspace(0, 1, 101)
            fig2, ax2 = plt.subplots(figsize=(roc_fig_width_in, roc_fig_height_in))
            fig2.subplots_adjust(top=0.90, left=0.10, right=0.84, bottom=0.16)
            ax2.set_position([0.10, 0.16, 0.72, 0.72])
            ax2.yaxis.get_label().set_clip_on(False)
            ax2.xaxis.get_label().set_clip_on(False)
            
            for set_name, list_y_proba in predictions_all_models_by_set.items():
                if not list_y_proba:
                    continue
                tpr_list = []
                for y_proba in list_y_proba:
                    fpr, tpr, _ = roc_curve(y_true, y_proba, pos_label=0)
                    tpr_interp = np.interp(fpr_grid, fpr, tpr)
                    tpr_list.append(tpr_interp)
                tpr_mean = np.mean(tpr_list, axis=0)
                tpr_mean[0], tpr_mean[-1] = 0.0, 1.0
                roc_auc = auc(fpr_grid, tpr_mean)
                
                color = colors.get(set_name, 'gray')
                formatted_set_name = self._format_set_name(set_name)
                label = f'{formatted_set_name} (Mean AUC = {roc_auc:.3f})'
                ax2.plot(fpr_grid, tpr_mean, lw=1.5, label=label, color=color)
            
            ax2.plot([0, 1], [0, 1], 'k--', lw=0.8, label='_nolegend_')
            ax2.set_xlim([0, 1.0])
            ax2.set_ylim([0, 1.0])
            
            # 축 눈금 설정: 0 제외하고 0.2부터 시작
            _tick_vals = [0.2, 0.4, 0.6, 0.8, 1.0]
            ax2.set_xticks(_tick_vals)
            ax2.set_yticks(_tick_vals)
            
            ax2.set_xlabel('True Positive Rate', fontsize=11, labelpad=8)
            ax2.set_ylabel('False Positive Rate', fontsize=11, labelpad=8)
            ax2.tick_params(axis='both', labelsize=10, length=0, width=0)
            
            # 원점에 '0' 텍스트: 꼭짓점 시작점에서 살짝 아래
            ax2.text(0, -0.04, '0', transform=ax2.get_xaxis_transform(), fontsize=10, ha='center', va='top', clip_on=False)
            
            # fig2.suptitle("ROC Curves by Set (Mean across Models)", fontsize=12, fontweight=TITLE_FONTWEIGHT, x=0.46, y=0.95, ha='center')
            ax2.legend(loc='lower right', bbox_to_anchor=(0.95, 0.05), frameon=True, fontsize=8, framealpha=0.9)
            ax2.grid(False)
            
            # 테두리 설정: 아래/왼쪽은 실선, 위/오른쪽은 점선
            ax2.spines['top'].set_visible(True)
            ax2.spines['top'].set_linestyle((0, (5, 4)))
            ax2.spines['top'].set_linewidth(0.8)
            ax2.spines['top'].set_color('black')
            
            ax2.spines['right'].set_visible(True)
            ax2.spines['right'].set_linestyle((0, (5, 4)))
            ax2.spines['right'].set_linewidth(0.8)
            ax2.spines['right'].set_color('black')
            
            ax2.spines['left'].set_visible(True)
            ax2.spines['left'].set_linestyle('-')
            ax2.spines['left'].set_linewidth(0.8)
            ax2.spines['left'].set_color('black')
            
            ax2.spines['bottom'].set_visible(True)
            ax2.spines['bottom'].set_linestyle('-')
            ax2.spines['bottom'].set_linewidth(0.8)
            ax2.spines['bottom'].set_color('black')
            
            png_filename2 = self._get_filename(filename_meanset if filename_meanset else "Figure2_ROC_Curves_MeanBySet.png")
            self._save_figure(save_path, png_filename2, dpi=UNIFIED_DPI, fixed_size=True,
                             fig_width=roc_fig_width_in, fig_height=roc_fig_height_in, bbox_tight=True)
            plt.close()
            print(f"  ✅ [2번 ROC] Set별 평균 ROC 생성 완료: {png_filename2}")

    def plot_roc_curves_from_dir(self, roc_data_dir, best_models_names=None):
        """
        roc_data_dir에서 y_true.npy, proba_Set_*.npy, proba_Set_*_all.npy 를 로드해
        plot_roc_curves를 호출 (test.py 등에서 경로만 넘겨서 ROC 그리기).
        
        Args:
            roc_data_dir: npy 파일이 있는 디렉토리 경로
            best_models_names: 각 세트의 best model 이름 dict (예: {'Set_A (Clinical)': 'RandomForest'})
        """
        y_true_path = os.path.join(roc_data_dir, 'y_true.npy')
        if not os.path.isfile(y_true_path):
            print("  [ROC 건너뜀] y_true.npy 없음. ROC 그리려면 폴더에 y_true.npy, proba_Set_*.npy를 두세요.")
            return
        y_true = np.load(y_true_path)
        proba_files = {
            'Set_A (Clinical)': os.path.join(roc_data_dir, 'proba_Set_A.npy'),
            'Set_B (Microbiome)': os.path.join(roc_data_dir, 'proba_Set_B.npy'),
            'Set_C (Integrated)': os.path.join(roc_data_dir, 'proba_Set_C.npy'),
        }
        best_models_predictions = {}
        for set_name, path in proba_files.items():
            if os.path.isfile(path):
                best_models_predictions[set_name] = np.load(path)
        if not best_models_predictions or len(y_true) == 0:
            print("  [ROC 건너뜀] proba_Set_A.npy 등 예측 npy가 없거나 y_true 길이가 0입니다.")
            return
        proba_all_files = {
            'Set_A (Clinical)': os.path.join(roc_data_dir, 'proba_Set_A_all.npy'),
            'Set_B (Microbiome)': os.path.join(roc_data_dir, 'proba_Set_B_all.npy'),
            'Set_C (Integrated)': os.path.join(roc_data_dir, 'proba_Set_C_all.npy'),
        }
        predictions_all_models_by_set = None
        for set_name, path in proba_all_files.items():
            if os.path.isfile(path):
                arr = np.load(path)
                if arr.ndim == 2 and arr.shape[0] > 0:
                    if predictions_all_models_by_set is None:
                        predictions_all_models_by_set = {}
                    predictions_all_models_by_set[set_name] = [arr[i] for i in range(arr.shape[0])]
        if not predictions_all_models_by_set:
            print("  [안내] 평균 ROC 미생성: proba_Set_A_all.npy, proba_Set_B_all.npy, proba_Set_C_all.npy 가 없습니다. main.py 실행 시 output_dir/ROC_data 에 저장되므로, 해당 파일들을 이 폴더에 복사하거나 ROC_DATA_DIR을 그 경로로 지정하세요.")
        self.plot_roc_curves(
            best_models_predictions, 
            y_true, 
            best_models_names=best_models_names,
            predictions_all_models_by_set=predictions_all_models_by_set
        )

    def plot_confusion_matrices(self, predictions_data, y_test, model_names, use_smote=False, class_names=None):
        """
        모델별 confusion matrix를 이미지로 저장.
        predictions_data: {model: {'y_test','y_pred', ...}}
        """
        _ = y_test  # 인터페이스 호환용(기존 1348 시그니처 유지)
        save_path = self._check_dir("03_ModelPerformance")
        suffix = "_SMOTE" if use_smote else "_Original"
        if class_names is None:
            class_names = ["Sarcopenia", "Normal"]

        for model_name in model_names:
            pred_data = predictions_data.get(model_name)
            if not pred_data:
                continue
            try:
                cm = confusion_matrix(pred_data["y_test"], pred_data["y_pred"])
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(
                    cm,
                    annot=True,
                    fmt="d",
                    cmap="Blues",
                    ax=ax,
                    annot_kws={"size": 36, "weight": "bold"},
                    xticklabels=class_names,
                    yticklabels=class_names,
                    cbar=False,
                )
                ax.set_title(self._cm_title_model_only(model_name), fontsize=40, fontweight="bold", pad=20)
                ax.set_xlabel("Predicted", fontsize=34, labelpad=16)
                ax.set_ylabel("True", fontsize=34, labelpad=16)
                ax.tick_params(axis="x", labelsize=28, rotation=0)
                ax.tick_params(axis="y", labelsize=28, rotation=90)

                safe_model_name = re.sub(r"[^\w\-.() ]+", "_", str(model_name)).strip().replace(" ", "_")
                out_png = os.path.join(save_path, self._get_filename(f"ML_CM_{safe_model_name}{suffix}.png"))
                fig.savefig(out_png, dpi=1200, bbox_inches="tight")
                fig.savefig(out_png.replace(".png", ".svg"), format="svg", bbox_inches="tight")
                plt.close(fig)
                print(f"  [Output] Confusion Matrix 저장: {out_png}")
            except Exception as e:
                print(f"  ⚠️ Confusion Matrix 생성 실패 ({model_name}): {e}")
                if "fig" in locals():
                    plt.close(fig)

    def plot_confusion_matrices_from_excel(self, excel_path, use_smote=False):
        """ML_Predictions*.xlsx를 읽어 confusion matrix 이미지를 생성."""
        try:
            xl = pd.ExcelFile(excel_path)
            model_names = pd.read_excel(excel_path, sheet_name="Model_Names")["Model_Name"].tolist()
            predictions_data = {}
            for name in model_names:
                if name not in xl.sheet_names:
                    continue
                df = pd.read_excel(excel_path, sheet_name=name)
                predictions_data[name] = {
                    "y_test": df["y_test"].values,
                    "y_pred": df["y_pred"].values,
                    "y_prob_class0": df["y_prob_class0"].values if "y_prob_class0" in df.columns else None,
                    "y_prob_class1": df["y_prob_class1"].values if "y_prob_class1" in df.columns else None,
                }
            if not predictions_data:
                print("  ⚠️ No prediction sheets found in Excel.")
                return
            y_test = next(iter(predictions_data.values()))["y_test"]
            self.plot_confusion_matrices(predictions_data, y_test, model_names, use_smote=use_smote)
        except Exception as e:
            print(f"  ⚠️ Confusion Matrix Excel 로드 실패: {e}")

    def plot_shap_summary_from_excel(self, excel_path, model_name, use_smote=False, filename=None):
        """
        SHAP 엑셀(ML_SHAP_Data*.xlsx)에서 X/SHAP을 읽어 summary plot 저장.
        """
        suffix = "_SMOTE" if use_smote else "_Original"
        save_path = self._check_dir("03_ModelPerformance")
        try:
            xl = pd.ExcelFile(excel_path)
            if "X_All_Folds" in xl.sheet_names:
                x_df = pd.read_excel(excel_path, sheet_name="X_All_Folds", index_col=0)
            elif "X_Test" in xl.sheet_names:
                x_df = pd.read_excel(excel_path, sheet_name="X_Test", index_col=0)
            else:
                raise ValueError("Excel sheet 'X_All_Folds' or 'X_Test' not found.")

            sheet_name = model_name if str(model_name).startswith("SHAP_") else f"SHAP_{model_name}"
            sheet_name = sheet_name[:31]
            shap_df = pd.read_excel(excel_path, sheet_name=sheet_name, index_col=0)
            shap_values = shap_df.values

            # X 데이터프레임의 컬럼명을 미리 포맷팅
            x_df_display = x_df.copy()
            display_to_orig = {}  # 표시 이름 -> 원본 이름 매핑
            for orig_col in x_df.columns:
                display_col = self.format_plot_feature_label(str(orig_col))
                display_to_orig[display_col] = orig_col
            x_df_display.columns = list(display_to_orig.keys())

            plt.figure(figsize=(14, 9.8))
            shap.summary_plot(shap_values, x_df_display, show=False)
            ax = plt.gca()
            
            # Italic 스타일 적용 (표시 이름으로 원본 이름 찾아서 확인)
            for label in ax.get_yticklabels():
                display_text = label.get_text()
                orig_name = display_to_orig.get(display_text, display_text)
                if self._is_microbiome_label(str(orig_name)):
                    label.set_fontstyle("italic")
            
            ax.tick_params(axis="y", labelsize=16)
            ax.tick_params(axis="x", labelsize=12)
            plt.xlabel("SHAP value (impact on model output)", fontsize=14)
            
            # 제목에는 모델 이름만 표시 (Set_C (Integrated) _ 제거)
            display_model_name = str(model_name).replace("SHAP_", "", 1)
            if " _ " in display_model_name:
                display_model_name = display_model_name.split(" _ ")[-1].strip()
            
            ax.set_title(
                display_model_name,
                fontsize=20,
                fontweight="bold",
                pad=25,
            )
            
            # 기본 레이아웃으로 원복
            plt.tight_layout()

            png_name = filename if filename else f"SHAP_Summary_{model_name}{suffix}.png"
            if not str(png_name).lower().endswith(".png"):
                png_name = f"{png_name}.png"
            out_png = os.path.join(save_path, self._get_filename(png_name))
            plt.savefig(out_png, dpi=1200, bbox_inches=None)
            plt.savefig(out_png.replace(".png", ".svg"), format="svg", bbox_inches=None)
            plt.close()
            print(f"  [Output] SHAP Summary 저장: {out_png}")
        except Exception as e:
            print(f"  ⚠️ SHAP summary from Excel failed: {e}")
            plt.close()

    def plot_mean_confusion_matrix_from_excel(
        self,
        excel_path,
        sheet_name="CM_Mean_5Fold",
        use_smote=False,
        class_names=None,
        filename_template=None,
    ):
        """
        CM_Mean_5Fold 시트를 읽어 모델별 평균 confusion matrix를 저장.
        """
        suffix = "_SMOTE" if use_smote else "_Original"
        save_path = self._check_dir("03_ModelPerformance")
        if class_names is None:
            class_names = ["Sarcopenia", "Normal"]
        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name, index_col=0)
            cm_columns = ["TN", "FP", "FN", "TP"]
            if all(col in df.columns for col in cm_columns):
                df = df[cm_columns]

            for model_name in df.index:
                cm_values = df.loc[model_name].values[:4].reshape(2, 2)
                fig, ax = plt.subplots(figsize=(12, 10))
                sns.heatmap(
                    cm_values,
                    annot=True,
                    fmt=".0f",
                    cmap="Blues",
                    ax=ax,
                    annot_kws={"size": 40, "weight": "bold"},
                    xticklabels=class_names,
                    yticklabels=class_names,
                    cbar=False,
                )
                ax.set_title(self._cm_title_model_only(model_name), fontsize=44, fontweight="bold", pad=25)
                ax.set_xlabel("Predicted", fontsize=40, labelpad=20)
                ax.set_ylabel("True", fontsize=40, labelpad=20)
                ax.tick_params(axis="x", labelsize=32, rotation=0)
                ax.tick_params(axis="y", labelsize=32, rotation=90)
                self.apply_italic_to_microbiome(ax)
                fig.tight_layout()

                safe_model_name = re.sub(r"[^\w\-.() ]+", "_", str(model_name)).strip().replace(" ", "_")
                if filename_template:
                    out_name = filename_template.replace("{model}", safe_model_name)
                else:
                    out_name = f"ML_CM_Mean5Fold_{safe_model_name}{suffix}.png"
                out_png = os.path.join(save_path, self._get_filename(out_name))
                # 2x2 CM은 dpi 1200이면 가로·세로 수만 픽셀 단위로 RAM 폭증 → Windows bad allocation 방지
                fig.savefig(out_png, dpi=300)
                fig.savefig(out_png.replace(".png", ".svg"), format="svg")
                plt.close(fig)
                print(f"  [Output] Mean Confusion Matrix 저장: {out_png}")
        except Exception as e:
            print(f"  ⚠️ Mean Confusion Matrix 생성 실패: {e}")
            if "fig" in locals():
                plt.close(fig)

    # --- [Step 4] DCA (Figure 3) ---
    def _dca_net_benefit(self, y_true, y_prob, thresholds):
        """DCA Net Benefit 계산. 반환: DataFrame with columns Threshold, Net_Benefit."""
        n = len(y_true)
        net_benefits = []
        for thresh in thresholds:
            # 0=sarcopenia(event), 1=normal. y_prob=P(sarcopenia=0), cutoff 이상이면 class 0 예측
            y_pred = np.where(y_prob >= thresh, 0, 1)
            tp = np.sum((y_true == 0) & (y_pred == 0))
            fp = np.sum((y_true == 1) & (y_pred == 0))
            if thresh >= 1.0:
                nb = 0.0
            else:
                nb = (tp / n) - (fp / n) * (thresh / (1 - thresh))
            net_benefits.append(nb)
        return pd.DataFrame({'Threshold': thresholds, 'Net_Benefit': net_benefits})

    def plot_dca(self, best_models_predictions, y_true, save_excel_path=None):
        """
        예측 확률으로 DCA 곡선을 계산해 Figure 3을 그리고, optionally 엑셀 저장.
        best_models_predictions: { set_name: y_proba }
        save_excel_path: None이면 엑셀 미저장. 경로 지정 시 04_Excel/Figure3_DCA.xlsx 등으로 저장.
        """
        if not best_models_predictions or len(y_true) == 0:
            print("  [DCA 건너뜀] 예측 또는 y_true 없음.")
            return
        thresholds = np.linspace(0, 0.99, 100)
        y_true = np.asarray(y_true)
        rows = []
        for set_name, y_proba in best_models_predictions.items():
            df_s = self._dca_net_benefit(y_true, np.asarray(y_proba), thresholds)
            df_s['Set'] = set_name
            rows.append(df_s)
        # Treat All: 모두 양성
        y_all = np.ones_like(y_true, dtype=float)
        df_all = self._dca_net_benefit(y_true, y_all, thresholds)
        df_all['Set'] = 'Treat All'
        rows.append(df_all)
        # Treat None: NB = 0
        df_none = pd.DataFrame({'Threshold': thresholds, 'Net_Benefit': 0.0, 'Set': 'Treat None'})
        rows.append(df_none)
        dca_df = pd.concat(rows, ignore_index=True)
        dca_df = dca_df[['Set', 'Threshold', 'Net_Benefit']]
        if save_excel_path:
            try:
                os.makedirs(os.path.dirname(save_excel_path), exist_ok=True)
                dca_df.round(6).to_excel(save_excel_path, index=False)
                print(f"  [Output] DCA 엑셀 저장: {save_excel_path}")
            except Exception as e:
                print(f"  ⚠️ DCA 엑셀 저장 실패: {e}")
        self._draw_dca_plot(dca_df)

    def _draw_dca_plot(self, df, col_set='Set', col_thresh='Threshold', col_nb='Net_Benefit', filename=None):
        """DCA DataFrame(Set, Threshold, Net_Benefit)으로 Figure 3 DCA 그래프를 그려 저장."""
        save_path = self._check_dir("03_ModelPerformance")
        fig, ax = plt.subplots(figsize=(FIG_DCA_WIDTH_IN, FIG_DCA_HEIGHT_IN))
        fig.subplots_adjust(top=0.88, left=0.12, right=0.78, bottom=0.20)
        ax.set_position([0.12, 0.20, 0.64, 0.66])
        ax.yaxis.get_label().set_clip_on(False)
        ax.xaxis.get_label().set_clip_on(False)

        def _set_color(set_name):
            set_name_upper = str(set_name).upper()
            if 'TREAT ALL' in set_name_upper:
                return 'gray'
            if 'TREAT NONE' in set_name_upper:
                return 'black'
            if 'SET A' in set_name_upper or 'SET_A' in set_name_upper or 'CLINICAL' in set_name_upper:
                return '#6BAED6'
            if 'SET B' in set_name_upper or 'SET_B' in set_name_upper or 'MICROBIOME' in set_name_upper:
                return '#74C476'
            if 'SET C' in set_name_upper or 'SET_C' in set_name_upper or 'INTEGRATED' in set_name_upper:
                return '#FB6A4A'
            return 'gray'

        def _ls(set_name):
            set_name_upper = str(set_name).upper()
            if 'TREAT ALL' in set_name_upper:
                return ':'
            if 'TREAT NONE' in set_name_upper:
                return '-'
            return '-'

        for set_name, grp in df.groupby(col_set):
            grp = grp.sort_values(col_thresh)
            x = grp[col_thresh].values
            y = grp[col_nb].values
            if len(x) == 0:
                continue
            color = _set_color(set_name)
            ls = _ls(set_name)
            label = set_name if ('Treat' in str(set_name)) else self._format_set_name(set_name)
            ax.plot(x, y, lw=1, label=label, color=color, linestyle=ls)

        ax.set_xlim([0, 0.9])
        ax.set_ylim([-0.3, 0.5])
        ax.set_yticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5])  # [REVISION] -0.3 라벨 제외
        ax.set_xlabel('Threshold Probability', fontsize=10, labelpad=3)
        ax.set_ylabel('Net Benefit', fontsize=10, labelpad=3)
        ax.tick_params(axis='x', labelsize=10)
        ax.tick_params(axis='y', labelsize=10)
        # fig.suptitle("Decision Curve Analysis by Set", fontsize=12, fontweight=TITLE_FONTWEIGHT, x=0.40, y=0.93, ha='center')
        ax.legend(loc='upper right', frameon=True, fontsize=7)
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_linewidth(0.8)
        
        if filename is None:
            filename = "Figure3_DCA.png"
        filename = self._get_filename(filename)
        self._save_figure(save_path, filename, dpi=UNIFIED_DPI, fixed_size=True, fig_width=FIG_DCA_WIDTH_IN, fig_height=FIG_DCA_HEIGHT_IN, bbox_tight=True)
        plt.close()
        print(f"  [Output] Figure 3 (DCA) 저장 완료 (PNG + SVG)")

    def plot_dca_from_excel(self, excel_path, sheet_name=0, filename=None):
        """
        엑셀에서 DCA 데이터를 읽어 Figure 3 DCA 그래프를 그림.
        엑셀 형식: Long format(세로) 또는 Wide format(가로) 모두 지원.
        filename: 저장할 파일명 (None이면 기본값 사용)
        """
        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            print(f"  [DCA] 엑셀 로드 완료: {os.path.basename(excel_path)}")
            print(f"  [DCA] 데이터 shape: {df.shape}")
            print(f"  [DCA] 컬럼: {list(df.columns)}")
        except Exception as e:
            print(f"  ⚠️ [DCA] 엑셀 읽기 실패: {excel_path} — {e}")
            return
        
        # Wide format 감지: Set, Set.1, Set.2 등 중복 컬럼명
        cols_list = list(df.columns)
        has_duplicates = any('.' in str(c) and str(c).split('.')[0] in ['Set', 'Threshold', 'Net_Benefit', 'Net Benefit'] 
                             for c in cols_list)
        
        if has_duplicates:
            print(f"  [DCA] Wide format 감지 → Long format으로 변환")
            # Wide format → Long format 변환
            dfs = []
            col_groups = []
            i = 0
            while i < len(cols_list):
                c = str(cols_list[i])
                # Set, Threshold, Net_Benefit 또는 Net Benefit 패턴 찾기
                if 'set' in c.lower():
                    # 다음 2개 컬럼이 Threshold, Net_Benefit인지 확인
                    if i+2 < len(cols_list):
                        c_thresh = str(cols_list[i+1])
                        c_nb = str(cols_list[i+2])
                        if 'thresh' in c_thresh.lower() and ('benefit' in c_nb.lower() or 'net' in c_nb.lower()):
                            col_groups.append((c, c_thresh, c_nb))
                            i += 3
                            continue
                i += 1
            
            if col_groups:
                for set_col, thresh_col, nb_col in col_groups:
                    temp_df = df[[set_col, thresh_col, nb_col]].dropna().copy()
                    temp_df.columns = ['Set', 'Threshold', 'Net_Benefit']
                    dfs.append(temp_df)
                df = pd.concat(dfs, ignore_index=True)
                print(f"  [DCA] 변환 후 shape: {df.shape}, {len(col_groups)}개 Set 그룹 발견")
            else:
                print(f"  ⚠️ [DCA] Wide format이지만 컬럼 패턴을 인식할 수 없습니다.")
                return
            
            col_set, col_thresh, col_nb = 'Set', 'Threshold', 'Net_Benefit'
        else:
            # Long format: 기존 로직
            col_set = None
            col_thresh = None
            col_nb = None
            for c in df.columns:
                c_lower = str(c).strip().lower().replace(' ', '_').replace('-', '_')
                if 'set' in c_lower:
                    col_set = c
                if 'thresh' in c_lower or c_lower == 'threshold':
                    col_thresh = c
                if 'net' in c_lower and 'benefit' in c_lower:
                    col_nb = c
                if col_nb is None and 'benefit' in c_lower:
                    col_nb = c
            if col_set is None:
                col_set = df.columns[0]
            numeric_cols = [c for c in df.columns if c != col_set and pd.api.types.is_numeric_dtype(df[c])]
            if col_thresh is None or col_nb is None:
                if len(numeric_cols) >= 2:
                    in_01 = [df[c].dropna().between(0, 1).mean() for c in numeric_cols]
                    if in_01[0] >= 0.9 and in_01[1] < 0.9:
                        col_thresh, col_nb = numeric_cols[0], numeric_cols[1]
                    elif in_01[1] >= 0.9 and in_01[0] < 0.9:
                        col_thresh, col_nb = numeric_cols[1], numeric_cols[0]
                    else:
                        col_thresh, col_nb = numeric_cols[0], numeric_cols[1]
                elif len(numeric_cols) == 1:
                    col_thresh = col_nb = numeric_cols[0]
                else:
                    col_thresh = col_nb = None
            if col_thresh is None or col_nb is None:
                print("  ⚠️ [DCA] 엑셀에 Set, Threshold, Net Benefit 열을 찾을 수 없습니다. 열명을 확인하세요.")
                return
            
            print(f"  [DCA] 인식된 컬럼: Set='{col_set}', Threshold='{col_thresh}', Net_Benefit='{col_nb}'")
            df = df[[col_set, col_thresh, col_nb]].dropna()
        
        df[col_thresh] = pd.to_numeric(df[col_thresh], errors='coerce')
        df[col_nb] = pd.to_numeric(df[col_nb], errors='coerce')
        df = df.dropna(subset=[col_thresh, col_nb])
        
        print(f"  [DCA] 최종 데이터 shape: {df.shape}")
        if not df.empty:
            unique_sets = df[col_set].unique()
            print(f"  [DCA] 발견된 Set들: {list(unique_sets)}")
            for s in unique_sets:
                count = len(df[df[col_set] == s])
                print(f"        - {s}: {count}개 데이터 포인트")
        
        self._draw_dca_plot(df, col_set=col_set, col_thresh=col_thresh, col_nb=col_nb, filename=filename)

    def plot_performance_boxplots(self, fold_results_df, filename=None):
        """
        [Output] 모델별 성능 분포 Box Plot + Dot Plot (Figure 3A 스타일)
        Models on the x-axis, grouped by Set (hue).
        fold_results_df: ['Set', 'Model', 'AUROC' or 'Test_AUC']
        """
        save_path = self._check_dir("03_ModelPerformance")
        
        # 화면에서 바로 크게 보이도록 캔버스·글자·선·점을 함께 키운다.
        box_fig_width_in = 20
        box_fig_height_in = 11
        fig, ax = plt.subplots(figsize=(box_fig_width_in, box_fig_height_in))
        
        fold_df_copy = fold_results_df.copy()
        
        # 1. Map the new Excel column 'Test_AUC' to 'AUROC' dynamically
        if 'Test_AUC' in fold_df_copy.columns:
            fold_df_copy.rename(columns={'Test_AUC': 'AUROC'}, inplace=True)
            
        if 'AUROC' not in fold_df_copy.columns:
            print("   [plot_performance_boxplots] Error: 'AUROC' column missing from data.")
            plt.close(fig)
            return

        # 2. Format Set names
        if hasattr(self, '_format_set_name'):
            try:
                fold_df_copy['Set'] = fold_df_copy['Set'].apply(self._format_set_name)
            except Exception:
                pass
                
        fold_df_copy['Set'] = fold_df_copy['Set'].replace({
            'Set_A (Clinical)': 'Set A',
            'Set_B (Microbiome)': 'Set B',
            'Set_C (Integrated)': 'Set C',
            'Set_A': 'Set A', 'Set_B': 'Set B', 'Set_C': 'Set C',
            'Set A': 'Set A', 'Set B': 'Set B', 'Set C': 'Set C',
        })
        
        # 3. Define Valid Sets for the Legend (Hue)
        set_order_full = ['Set A', 'Set B', 'Set C']
        valid_sets = [
            s for s in set_order_full
            if s in fold_df_copy['Set'].values
            and fold_df_copy.loc[fold_df_copy['Set'] == s, 'AUROC'].notna().any()
        ]
        
        # 4. Define Models for the X-Axis
        model_order = sorted(fold_df_copy['Model'].dropna().unique().tolist())
        model_to_pos = {m: i * 3 for i, m in enumerate(model_order)}
        fold_df_copy['Model_pos'] = fold_df_copy['Model'].map(model_to_pos)
        
        # Drop NaNs to prevent plotting errors
        fold_df_copy = fold_df_copy.dropna(subset=['Model_pos', 'AUROC'])
        
        if not model_order:
            plt.close(fig)
            print("   [plot_performance_boxplots] No valid AUROC data to plot.")
            return

        # 5. Draw the Boxplot
        # Use a distinctive color palette for Sets
        set_palette = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
            
        try:
            # For newer Seaborn versions (0.13+)
            sns.boxplot(data=fold_df_copy, x='Model_pos', y='AUROC', hue='Set', hue_order=valid_sets, ax=ax,
                       palette=set_palette, showfliers=False, width=0.92, gap=0.06,
                       boxprops=dict(edgecolor='#222222', linewidth=2.8),
                       medianprops=dict(color='#222222', linewidth=3.2),
                       whiskerprops=dict(linewidth=2.4),
                       capprops=dict(linewidth=2.4),
                       native_scale=True)
            positions = sorted(model_to_pos.values())
            ax.set_xticks(positions)
            ax.set_xticklabels([k for k, v in sorted(model_to_pos.items(), key=lambda t: t[1])], rotation=15)
            ax.set_xlim(min(positions) - 2.0, max(positions) + 2.0)
            point_palette = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
            # 같은 AUROC는 한 점에 겹치므로, 박스 너비 안에 가로로 펼친다.
            native_width = float(np.min(np.diff(positions))) if len(positions) > 1 else 1.0
            group_width = 0.92 * native_width
            n_hue = max(len(valid_sets), 1)
            each_width = group_width / n_hue
            hue_offsets = np.linspace(0, group_width - each_width, n_hue)
            hue_offsets = hue_offsets - hue_offsets.mean()
            inner = each_width * (1 - 0.06) * 0.82
            for hue_i, set_name in enumerate(valid_sets):
                sub = fold_df_copy[fold_df_copy['Set'] == set_name]
                for model, g in sub.groupby('Model', sort=False):
                    center = model_to_pos[model] + hue_offsets[hue_i]
                    ys = np.sort(g['AUROC'].to_numpy())
                    n = len(ys)
                    xs = np.array([center]) if n <= 1 else np.linspace(center - inner / 2, center + inner / 2, n)
                    ax.scatter(
                        xs, ys, s=160, color=point_palette.get(set_name, '#333333'),
                        edgecolors='white', linewidths=0.8, zorder=4, clip_on=False,
                    )
        except TypeError:
            # Fallback for Seaborn < 0.13
            sns.boxplot(data=fold_df_copy, x='Model', y='AUROC', hue='Set', hue_order=valid_sets, ax=ax,
                       order=model_order, palette=set_palette, showfliers=False, width=0.5,
                       boxprops=dict(edgecolor='#444444', linewidth=0.8),
                       medianprops=dict(color='#444444', linewidth=1.2))
            ax.set_xticks(range(len(model_order)))
            ax.set_xticklabels(model_order, rotation=15)
            ax.set_xlim(-0.5, len(model_order) - 0.5)
        
        # 6. Legend adjustments (Grouped by Set)
        handles, labels = ax.get_legend_handles_labels()
        n_sets = len(valid_sets)
        leg = ax.legend(handles[:n_sets], labels[:n_sets], title="Feature Set",
                        bbox_to_anchor=(0.99, 0.82), loc='upper right', bbox_transform=fig.transFigure,
                        frameon=True, borderaxespad=0., fontsize=28, handlelength=2.2, handletextpad=0.7,
                        ncol=1)
        leg.get_title().set_fontsize(30)
        
        # 7. Axes and Text styling
        ax.tick_params(axis='x', labelsize=26)
        ax.tick_params(axis='y', labelsize=26)
        
        title_fw = getattr(self, 'TITLE_FONTWEIGHT', 'bold')
        fig.suptitle("Cross-Validated AUROC Distribution by Model", fontsize=34, fontweight=title_fw, x=0.40, y=0.98, ha='center')
        ax.set_xlabel("", fontsize=22)
        ax.set_ylabel("AUROC", fontsize=30, labelpad=16)
        ax.yaxis.get_label().set_clip_on(False)
        
        # 0과 1에 붙은 박스·점이 축 테두리에 잘리지 않도록 여백을 둔다.
        ax.set_ylim(-0.06, 1.06)
        ax.set_yticks([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.grid(False, axis='y')
        ax.set_axisbelow(True)
        ax.grid(False, axis='x')
        
        # Spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        ax.spines['left'].set_color('black')
        ax.spines['bottom'].set_color('black')
        
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_linewidth(2.2)
            
        # Adjust margins
        subplots_bottom = getattr(self, 'SUBPLOTS_BOTTOM', 0.20)
        axes_bottom = getattr(self, 'AXES_BOTTOM', 0.20)
        
        fig.subplots_adjust(top=0.90, left=0.10, right=0.78, bottom=subplots_bottom)
        ax.set_position([0.10, 0.16, 0.68, 0.74]) 

        # 9. Save (Pathlib & Byte Stream Fix for Windows Errno 22)
        base_name = filename if filename else "Figure3A_Performance_Boxplot.png"
        png_name = self._get_filename(base_name) if hasattr(self, '_get_filename') else base_name
        png_name = "".join(c for c in png_name if c not in '<>:"/\\|?*\n\r').strip()
        
        # Resolve path safely and ensure the directory exists
        safe_dir = Path(save_path).resolve()
        safe_dir.mkdir(parents=True, exist_ok=True)
        final_path = safe_dir / png_name
        
        dpi_val = 200
        
        # Pass an open file object to savefig to bypass PIL string-parsing errors
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=dpi_val, bbox_extra_artists=[leg], bbox_inches='tight')
            
        plt.close(fig)
        print(f"  [Output] 성능 분포 박스 플롯 저장 완료: {final_path.name}")

    def plot_pooled_auroc_bars(self, metrics_df, filename="Figure3A_Performance_Boxplot.png"):
        """Final_Model_Metrics_Average.xlsx의 모델×Set AUROC 막대그래프."""
        save_path = self._check_dir("03_ModelPerformance")
        df = metrics_df.copy()
        if 'AUROC' not in df.columns or 'Model' not in df.columns or 'Set' not in df.columns:
            print("   [plot_pooled_auroc_bars] Error: Set, Model, AUROC columns are required.")
            return

        if hasattr(self, '_format_set_name'):
            df['Set'] = df['Set'].apply(self._format_set_name)
        df['Set'] = df['Set'].replace({
            'Set_A (Clinical)': 'Set A', 'Set_B (Microbiome)': 'Set B', 'Set_C (Integrated)': 'Set C',
            'Set_A': 'Set A', 'Set_B': 'Set B', 'Set_C': 'Set C',
        })
        df['AUROC'] = pd.to_numeric(df['AUROC'], errors='coerce')
        df = df.dropna(subset=['Set', 'Model', 'AUROC'])

        set_order = [s for s in ['Set A', 'Set B', 'Set C'] if s in set(df['Set'])]
        model_order = sorted(df['Model'].unique().tolist())
        if not set_order or not model_order:
            print("   [plot_pooled_auroc_bars] No AUROC rows to plot.")
            return

        sem_col = 'Fold_AUROC_SEM'
        has_sem = sem_col in df.columns
        if has_sem:
            df[sem_col] = pd.to_numeric(df[sem_col], errors='coerce')
        # LOPOCV 결과에만 존재하는 열. 있으면 SEM 대신 부트스트랩 95% CI를 그린다.
        ci_lo_col, ci_hi_col = 'AUROC_CI_Lower', 'AUROC_CI_Upper'
        has_ci = ci_lo_col in df.columns and ci_hi_col in df.columns
        if has_ci:
            df[ci_lo_col] = pd.to_numeric(df[ci_lo_col], errors='coerce')
            df[ci_hi_col] = pd.to_numeric(df[ci_hi_col], errors='coerce')
            has_ci = df[[ci_lo_col, ci_hi_col]].notna().any().all()

        set_palette = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
        fig, ax = plt.subplots(figsize=(18, 8.5))
        sns.barplot(
            data=df, x='Model', y='AUROC', hue='Set',
            order=model_order, hue_order=set_order, palette=set_palette,
            ax=ax, edgecolor='#222222', linewidth=1.0, errorbar=None,
        )
        lookup = df.set_index(['Set', 'Model'])
        for set_name, container in zip(set_order, ax.containers):
            for model_name, bar in zip(model_order, container):
                if (set_name, model_name) not in lookup.index:
                    continue
                row = lookup.loc[(set_name, model_name)]
                auc = float(row['AUROC'])
                sem = float(row[sem_col]) if has_sem and pd.notna(row[sem_col]) else None
                x = bar.get_x() + bar.get_width() / 2
                if has_ci and pd.notna(row[ci_lo_col]) and pd.notna(row[ci_hi_col]):
                    lo, hi = float(row[ci_lo_col]), float(row[ci_hi_col])
                    yerr = [[max(auc - lo, 0)], [max(hi - auc, 0)]]
                    ax.errorbar(x, auc, yerr=yerr, fmt='none', ecolor='#222222', elinewidth=1.2, capsize=4, zorder=3)
                elif sem is not None:
                    ax.errorbar(x, auc, yerr=sem, fmt='none', ecolor='#222222', elinewidth=1.2, capsize=4, zorder=3)
                # [REVISION] Figure 3A: 막대 위 AUROC 숫자 레이블 제거

        ax.set_ylim(0, 1.0)
        ax.set_ylabel('AUROC', fontsize=16)
        ax.set_xlabel('')
        ax.tick_params(axis='x', labelsize=13, rotation=0)
        ax.tick_params(axis='y', labelsize=13)
        ax.grid(False)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        leg = ax.legend(title='Feature Set', frameon=True, fontsize=13, title_fontsize=14,
                        loc='center left', bbox_to_anchor=(1.01, 0.5), borderaxespad=0)
        if has_ci:
            title = 'Pooled AUROC by Model (error bar: participant-level bootstrap 95% CI)'
        elif has_sem:
            title = 'Pooled AUROC by Model (error bar: ± fold SEM)'
        else:
            title = 'Pooled AUROC by Model'
        fig.suptitle(title, fontsize=18, fontweight='bold')
        fig.tight_layout()

        base_name = filename if filename else "Figure3A_Performance_Boxplot.png"
        png_name = self._get_filename(base_name) if hasattr(self, '_get_filename') else base_name
        png_name = "".join(c for c in png_name if c not in '<>:"/\\|?*\n\r').strip()
        safe_dir = Path(save_path).resolve()
        safe_dir.mkdir(parents=True, exist_ok=True)
        final_path = safe_dir / png_name
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=200, bbox_extra_artists=[leg], bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] pooled AUROC bar chart saved: {final_path.name}")

    def plot_slope_chart(self, results_df, p_value_df=None, col_left='Mean_AUC_A', col_right='Mean_AUC_C',
                         left_label='Set A', right_label='Set C', title=None, filename_suffix=''):
        """
        [Output] Set 간 성능 변화 Slope Chart (Set A→C 또는 Set B→C)
        엑셀 형식: Model | col_left | col_right | P-value
        """
        save_path = self._check_dir("03_ModelPerformance")
        col_left_norm = str(col_left).strip().lower().replace(' ', '_')
        col_right_norm = str(col_right).strip().lower().replace(' ', '_')

        def _has_slope_columns(tbl):
            if tbl is None or tbl.empty:
                return False
            cols = [str(c).strip().lower().replace(' ', '_') for c in tbl.columns]
            return 'model' in cols and col_left_norm in cols and col_right_norm in cols

        if _has_slope_columns(p_value_df):
            df = p_value_df.copy()
        else:
            df = results_df.copy()

        col_model = next((c for c in df.columns if str(c).strip().lower() == 'model'), None)
        col_a = next((c for c in df.columns if str(c).strip().lower().replace(' ', '_') == col_left_norm), None)
        col_c = next((c for c in df.columns if str(c).strip().lower().replace(' ', '_') == col_right_norm), None)
        col_p = next((c for c in df.columns if str(c).strip().lower().replace('-', '_') == 'p_value' or str(c).strip().lower() == 'p-value'), None)
        
        if col_model is None or col_a is None or col_c is None:
            raise ValueError(
                f"Slope chart는 Model | {col_left} | {col_right} | P-value 형식이 필요합니다. "
                f"현재 컬럼: {list(df.columns)}"
            )
            
        if col_model != 'Model': df = df.rename(columns={col_model: 'Model'})
        if col_a != col_left: df = df.rename(columns={col_a: col_left})
        if col_c != col_right: df = df.rename(columns={col_c: col_right})
        if col_p and col_p != 'P-value': df = df.rename(columns={col_p: 'P-value'})

        use_p_from_df = 'P-value' in df.columns
        p_value_from_sheet = None
        if use_p_from_df:
            p_value_from_sheet = df[['Model', 'P-value']].copy()
            p_value_from_sheet['P-value'] = pd.to_numeric(p_value_from_sheet['P-value'], errors='coerce')
            
        df = df[['Model', col_left, col_right]].dropna()
        df[col_left] = pd.to_numeric(df[col_left], errors='coerce')
        df[col_right] = pd.to_numeric(df[col_right], errors='coerce')
        df = df.dropna(subset=[col_left, col_right])
        
        df_long = df.melt(id_vars=['Model'], value_vars=[col_left, col_right], var_name='Set', value_name='AUROC')
        pivot_df = df_long.pivot(index='Model', columns='Set', values='AUROC')
        set_a_col = col_left
        set_c_col = col_right

        if set_a_col and set_c_col:
            data_to_plot = pivot_df[[set_a_col, set_c_col]]
            
            fig, ax = plt.subplots(figsize=(FIG_BAR_WIDTH_IN, FIG_BAR_HEIGHT_IN))
            fig.subplots_adjust(top=0.92, left=0.12, right=0.78, bottom=0.18)
            ax.set_position([0.17, 0.12, 0.58, 0.70])
            
            # y축 범위: 확보된 눈금(0.4~0.8)이 잘리지 않도록 여유 있게 설정
            y_min_data = data_to_plot.min().min()
            y_max_data = data_to_plot.max().max()
            ax.set_ylim(min(0.55, y_min_data - 0.05), max(0.85, y_max_data + 0.05))
            
            data_sorted = data_to_plot.sort_values(by=set_c_col)
            
            import matplotlib.colors as mcolors
            set3_palette = sns.color_palette("Set3", 12)
            set3_colors = [mcolors.to_hex(color) for color in set3_palette]
            
            all_models = sorted(df['Model'].unique())
            model_color_map = {model: set3_colors[i % len(set3_colors)] for i, model in enumerate(all_models)}
            
            p_value_map = {}
            if use_p_from_df and p_value_from_sheet is not None:
                for _, row in p_value_from_sheet.iterrows():
                    if pd.notna(row['P-value']): p_value_map[row['Model']] = row['P-value']
            elif p_value_df is not None:
                col_p_df = next((c for c in p_value_df.columns if str(c).strip().lower().replace('-', '_') == 'p_value' or str(c).strip().lower() == 'p-value'), None)
                col_m_df = next((c for c in p_value_df.columns if str(c).strip().lower() == 'model'), None)
                if col_m_df is not None and col_p_df is not None:
                    for _, row in p_value_df.iterrows():
                        if pd.notna(row[col_p_df]): p_value_map[row[col_m_df]] = row[col_p_df]
            
            def get_significance_star(p_val):
                if p_val is None or pd.isna(p_val): return ""
                if p_val < 0.001: return "***"
                elif p_val < 0.01: return "**"
                elif p_val < 0.05: return "*"
                return ""
            
            # -----------------------------------------------------------------
            # Plot the lines and add significance stars directly to the legend
            # -----------------------------------------------------------------
            seen_coords = {}
            dash_cycle = ['--', ':', '-.']
            for idx, model in enumerate(data_sorted.index):
                y_values = np.asarray(data_sorted.loc[model].values, dtype=float)
                x_values = [0, 1]
                color = model_color_map.get(model, set3_colors[0])
                
                # Fetch p-value and determine star
                p_val = p_value_map.get(model, None)
                star = get_significance_star(p_val)
                
                # Append star to the model name for the legend
                model_label = f"{model} {star}" if star else model

                # 평균이 같은 모델은 y를 움직이지 않고, 나중에 그린 선만 점선·빈 원으로 겹쳐 보이게 한다.
                coord_key = tuple(np.round(y_values, 6))
                overlap_rank = seen_coords.get(coord_key, 0)
                seen_coords[coord_key] = overlap_rank + 1
                if overlap_rank == 0:
                    ax.plot(x_values, y_values, marker='o', color=color, linewidth=2,
                            linestyle='-', label=model_label, zorder=3)
                else:
                    ax.plot(
                        x_values, y_values, marker='o', color=color, linewidth=2,
                        linestyle=dash_cycle[(overlap_rank - 1) % len(dash_cycle)],
                        markerfacecolor='none', markeredgecolor=color, markeredgewidth=1.6,
                        markersize=9, label=model_label, zorder=3 + overlap_rank,
                    )

            ax.set_xticks([0, 1])
            ax.set_xticklabels([left_label, right_label], fontsize=10, fontweight='bold')
            ax.tick_params(axis='x', pad=10)
            
            chart_title = title if title else f"Performance Change from {left_label} to {right_label}"
            _slope_sup = fig.suptitle(chart_title, fontsize=12, fontweight=TITLE_FONTWEIGHT, color='black', y=0.98, x=0.50, ha='center')
            _slope_sup.set_visible(False)
            
            ax.set_xlabel("", fontsize=10)
            ax.set_ylabel('AUROC Score', fontsize=10)
            ax.set_xlim(-0.2, 1.35)
            ax.set_yticklabels([])  # Hide default y-ticks
            
            # 테두리 지우고 Set A, Set C 세로선만 표시 (두께 1.0)
            for spine in ('top', 'right', 'left', 'bottom'):
                ax.spines[spine].set_visible(False)
            ax.axvline(0, color='black', linewidth=1.0, zorder=0)
            ax.axvline(1, color='black', linewidth=1.0, zorder=0)
        
            # -----------------------------------------------------------------
            # 양쪽 세로선(Bar)에 0.4 ~ 0.8 수동 눈금(Tick)과 텍스트 추가 (두께 1.0)
            # -----------------------------------------------------------------
            tick_values = [0.6, 0.7, 0.8]
            tick_len = 0.02  # 눈금 선의 가로 길이
            
            for tv in tick_values:
                # 왼쪽 선 (Set A) 눈금
                ax.hlines(tv, xmin=-tick_len, xmax=0, color='black', linewidth=1.0, zorder=1)
                ax.text(-tick_len - 0.02, tv, f"{tv:.1f}", va='center', ha='right', fontsize=9)
                
                # 오른쪽 선 (Set C) 눈금
                ax.hlines(tv, xmin=1, xmax=1+tick_len, color='black', linewidth=1.0, zorder=1)
                ax.text(1 + tick_len + 0.02, tv, f"{tv:.1f}", va='center', ha='left', fontsize=9)
            # -----------------------------------------------------------------
            
            # 범례
            leg = ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5), ncol=1,
                           fontsize=7, frameon=True)
            
            base_name = "Figure4_Slope_Chart.png" if not filename_suffix else f"Figure4_Slope_Chart{filename_suffix}.png"
            filename = self._get_filename(base_name)
            
            self._save_figure(save_path, filename, dpi=UNIFIED_DPI, fixed_size=True,
                             fig_width=FIG_BAR_WIDTH_IN, fig_height=FIG_BAR_HEIGHT_IN,
                             bbox_tight=True, bbox_extra_artists=[leg])
            plt.close()
            print(f"  [Output] Slope Chart 저장 완료 (PNG + SVG)")
            
        else:
            print("  ⚠️ Slope Chart 생성 실패: Set_A 또는 Set_C 데이터를 찾을 수 없습니다.")

    def plot_slope_comparisons(self, panels, filename="Figure4_Slope_Chart_Comparisons.png", model_abbrev=None):
        # [REVISION] model_abbrev={모델: 약어}: 패널 오른쪽 이름은 약어, 범례는 "약어 = 모델"
        """Set 비교 slope chart 여러 개를 NRI처럼 한 그림에 나란히 그린다.
        panels: [{'df', 'col_left', 'col_right', 'left_label', 'right_label', 'title'}, ...]
        """
        import os
        save_path = self._check_dir("03_ModelPerformance")
        panels = [p for p in panels if p.get('df') is not None and not p['df'].empty]
        if not panels:
            print("  [Warning] No slope rows to plot.")
            return

        prepared = []
        all_models = []
        y_vals = []
        for p in panels:
            df = p['df'].copy()
            left, right = p['col_left'], p['col_right']
            df[left] = pd.to_numeric(df[left], errors='coerce')
            df[right] = pd.to_numeric(df[right], errors='coerce')
            df = df.dropna(subset=['Model', left, right])
            if df.empty:
                continue
            pmap = {}
            if 'P-value' in df.columns:
                for _, row in df.iterrows():
                    if pd.notna(row['P-value']):
                        pmap[row['Model']] = float(row['P-value'])
            prepared.append((p, df, pmap))
            all_models.extend(df['Model'].tolist())
            y_vals.extend(df[left].tolist())
            y_vals.extend(df[right].tolist())
        if not prepared:
            print("  [Warning] No slope rows to plot.")
            return

        y_lo, y_hi = min(y_vals) - 0.05, max(y_vals) + 0.05
        import matplotlib.colors as mcolors
        # [REVISION] slope chart style: 흰 배경에서 구분되는 진한 색
        tab_colors = [mcolors.to_hex(c) for c in sns.color_palette("tab10", 10)]
        model_color_map = {m: tab_colors[i % len(tab_colors)] for i, m in enumerate(sorted(set(all_models)))}

        def _star(pv):
            if pv is None or pd.isna(pv):
                return ""
            if pv < 0.001:
                return "***"
            if pv < 0.01:
                return "**"
            if pv < 0.05:
                return "*"
            return ""

        # [REVISION] Fig 3B: 가로≈Fig 3A(최종 ~17.5in), 세로는 3A보다 짧게. 패널은 키움
        fig, axes = plt.subplots(1, len(prepared), figsize=(4.75 * len(prepared), 7.6), sharey=True)  # [REVISION] 세로도 키움 (가로≈3A)
        axes = np.atleast_1d(axes)
        tick_step = 0.1
        tick_start = np.ceil(y_lo / tick_step) * tick_step
        tick_values = np.round(np.arange(tick_start, y_hi, tick_step), 2)
        tick_len = 0.03
        dash_cycle = ['--', ':', '-.']

        for ax, (p, df, pmap) in zip(axes, prepared):
            left, right = p['col_left'], p['col_right']
            order = df.sort_values(right)['Model'].tolist()
            seen = {}
            label_specs = []  # [REVISION] slope chart style
            for model in order:
                row = df.loc[df['Model'] == model].iloc[0]
                ys = np.array([float(row[left]), float(row[right])])
                color = model_color_map[model]
                key = tuple(np.round(ys, 6))
                rank = seen.get(key, 0)
                seen[key] = rank + 1
                style = '-' if rank == 0 else dash_cycle[(rank - 1) % len(dash_cycle)]
                face = color if rank == 0 else 'none'
                ax.plot([0, 1], ys, marker='o', color=color, linewidth=2.2, linestyle=style,
                        markerfacecolor=face, markeredgecolor=color, markeredgewidth=1.4, markersize=8, zorder=3)
                star = _star(pmap.get(model))
                shown = (model_abbrev or {}).get(model, model)  # [REVISION] 약어
                label_specs.append((float(ys[1]), f"{shown} {star}".strip(), color))  # [REVISION] slope chart style
            # [REVISION] slope chart style: 오른쪽 점보다 오른쪽, 세로로 겹치면 최소 간격으로 밀어 냄
            label_specs.sort(key=lambda t: t[0])
            min_gap = 0.028
            adj_y = [t[0] for t in label_specs]
            for i in range(1, len(adj_y)):
                if adj_y[i] < adj_y[i - 1] + min_gap:
                    adj_y[i] = adj_y[i - 1] + min_gap
            top = y_hi - 0.012
            if adj_y and adj_y[-1] > top:
                adj_y[-1] = top
                for i in range(len(adj_y) - 2, -1, -1):
                    if adj_y[i] > adj_y[i + 1] - min_gap:
                        adj_y[i] = adj_y[i + 1] - min_gap
            for y_lab, (_, text, color) in zip(adj_y, label_specs):
                ax.text(1.16, y_lab, text, va='center', ha='left', fontsize=8, color=color, clip_on=False)
            ax.set_xlim(-0.28, 1.22)
            ax.set_ylim(y_lo, y_hi)
            ax.set_xticks([0, 1])
            ax.set_xticklabels([p['left_label'], p['right_label']], fontsize=11, fontweight='bold')
            ax.set_title(p.get('title') or f"{p['left_label']} vs {p['right_label']}", fontsize=12, fontweight='bold',
                         pad=28)  # [REVISION] 제목과 그래프 사이 간격
            ax.set_yticks([])
            for spine in ('top', 'right', 'left', 'bottom'):
                ax.spines[spine].set_visible(False)
            ax.axvline(0, color='black', linewidth=1.0, zorder=0)
            ax.axvline(1, color='black', linewidth=1.0, zorder=0)
            for tv in tick_values:
                ax.hlines(tv, xmin=-tick_len, xmax=0, color='black', linewidth=1.0, zorder=1)
                ax.text(-tick_len - 0.02, tv, f"{tv:.1f}", va='center', ha='right', fontsize=8)  # [REVISION] slope chart style: 왼쪽 눈금만
                ax.hlines(tv, xmin=1, xmax=1 + tick_len, color='black', linewidth=1.0, zorder=1)

        handles = [
            plt.Line2D([0], [0], color=model_color_map[m], marker='o', linewidth=2,
                       label=f"{model_abbrev[m]} = {m}" if model_abbrev and model_abbrev.get(m, m) != m else m)  # [REVISION] 약어 설명
            for m in sorted(model_color_map)
        ]
        legend = fig.legend(handles=handles, loc='center left', bbox_to_anchor=(1.0, 0.5), frameon=True, fontsize=8, title='Model', title_fontsize=8)  # [REVISION] slope chart style (범례 글자 9 → 8)
        # [REVISION] 논문 Figure 3B: 전체 제목 대신 범례 바로 아래에 유의수준 표기
        fig.tight_layout(w_pad=2.2)  # [REVISION] 가로를 3A에 맞추며 패널 폭 확보
        # [REVISION] 글자 크기: 범례 기준 위치라 글자를 키워 다시 배치해도 범례 바로 아래에 붙는다
        from matplotlib.text import Annotation
        fig.add_artist(Annotation("*p<0.05, **p<0.01, ***p<0.001", xy=(0.5, 0), xycoords=legend,  # [REVISION] 범례 상자 가운데 정렬
                                           xytext=(0, -14), textcoords='offset points', ha='center', va='top', fontsize=8))

        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_name = self._get_filename(filename) if hasattr(self, '_get_filename') else filename
        final_name = "".join(c for c in final_name if c not in '<>:"/\\|?*\n\r').strip()
        final_path = os.path.join(safe_path, final_name)
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] Slope comparisons saved: {os.path.basename(final_path)}")

    def plot_bar_chart(self, results_df, xlabel="", filename=None):
        """
        [Output] 모델별 성능 비교 막대 그래프
        results_df:
            long 형식 ['Set', 'Model', 'AUROC (Test)', 'AUROC (Std)'] 또는
            wide 형식 [Model | Set A ... | Set B ... | Set C ... | Set A (Std) | Set B (Std) ...]
        xlabel: x축 라벨. 기본값 ""(제목 없음). 넣고 싶으면 예: xlabel="Model"
        filename: 출력 파일명(예: "My_BarChart.png"). None이면 기본값 사용.
        """
        save_path = self._check_dir("03_ModelPerformance")
        results_df = results_df.copy()

        # -----------------------------
        # 1) wide 형식이면 long으로 변환
        # -----------------------------
        if 'Set' not in results_df.columns:
            model_col = 'Model' if 'Model' in results_df.columns else results_df.columns[0]

            # std 컬럼과 mean 컬럼 구분
            std_cols = [c for c in results_df.columns if c != model_col and 'STD' in str(c).upper()]
            value_cols = [c for c in results_df.columns if c != model_col and c not in std_cols]

            if not value_cols:
                raise ValueError("plot_bar_chart: 'Set' 컬럼 또는 Set별 AUROC 컬럼이 필요합니다.")

            # mean long
            mean_long = results_df.melt(
                id_vars=[model_col],
                value_vars=value_cols,
                var_name='Set',
                value_name='AUROC (Test)'
            )

            # std long
            std_mapping = {}
            for c in std_cols:
                # 예: "Set A (Std)" -> "Set A"
                base_name = str(c).replace("(Std)", "").replace("(STD)", "").strip()
                std_mapping[c] = base_name

            if std_cols:
                std_df = results_df[[model_col] + std_cols].copy()
                std_df = std_df.rename(columns=std_mapping)

                std_long = std_df.melt(
                    id_vars=[model_col],
                    value_vars=list(std_mapping.values()),
                    var_name='Set',
                    value_name='AUROC (Std)'
                )

                results_df = pd.merge(
                    mean_long,
                    std_long,
                    on=[model_col, 'Set'],
                    how='left'
                )
            else:
                results_df = mean_long
                results_df['AUROC (Std)'] = 0

            if model_col != 'Model':
                results_df = results_df.rename(columns={model_col: 'Model'})

        # -----------------------------
        # 2) target 컬럼 설정
        # -----------------------------
        target_col = (
            'AUROC (Test)' if 'AUROC (Test)' in results_df.columns
            else ('AUROC (Mean)' if 'AUROC (Mean)' in results_df.columns else 'AUROC')
        )

        std_col = 'AUROC (Std)' if 'AUROC (Std)' in results_df.columns else None

        # 파스텔 색상: Set A (연한 파랑), Set B (연한 분홍/빨강), Set C (연한 녹색)
        def get_set_color_for_bar(set_name):
            """Set 이름에서 색상 추출 (유연한 매칭)"""
            set_name_upper = str(set_name).upper()
            if 'SET A' in set_name_upper or 'SET_A' in set_name_upper or 'CLINICAL' in set_name_upper:
                return '#6BAED6'  # Set A: 파랑
            elif 'SET B' in set_name_upper or 'SET_B' in set_name_upper or 'MICROBIOME' in set_name_upper:
                return '#74C476'  # Set B: 녹색
            elif 'SET C' in set_name_upper or 'SET_C' in set_name_upper or 'INTEGRATED' in set_name_upper:
                return '#FB6A4A'  # Set C: 빨강
            return None

        # Set 이름 통일
        results_df_copy = results_df.copy()
        results_df_copy['Set'] = results_df_copy['Set'].apply(self._format_set_name)

        # Model 이름 변경
        # model_name_map = {
        #     'LogisticRegression': 'LR',
        #     'GradientBoosting': 'GB',
        #     'DecisionTree': 'DT',
        #     'RandomForest': 'RF',
        # }
        # results_df_copy['Model'] = results_df_copy['Model'].replace(model_name_map)

        # std가 없으면 0으로 채움
        if std_col is None:
            results_df_copy['AUROC (Std)'] = 0
            std_col = 'AUROC (Std)'
        else:
            results_df_copy[std_col] = pd.to_numeric(results_df_copy[std_col], errors='coerce').fillna(0)

        results_df_copy[target_col] = pd.to_numeric(results_df_copy[target_col], errors='coerce').fillna(0)

        # Set 이름에서 색상 매핑
        unique_sets = sorted(results_df_copy['Set'].unique())
        palette_list = [get_set_color_for_bar(set_name) for set_name in unique_sets]

        # matplotlib bar를 직접 사용하여 Set 간 간격 추가
        bar_fig_width_in = 14 / 2.54
        bar_fig_height_in = 7.41 / 2.54
        fig, ax = plt.subplots(figsize=(bar_fig_width_in, bar_fig_height_in))

        models = sorted(results_df_copy['Model'].unique())
        n_models = len(models)
        n_sets = len(unique_sets)

        # 각 모델 그룹 사이에 간격을 주기 위한 설정
        group_width = 1.0
        group_spacing = 1.4
        bar_width_ratio = 0.95
        inner_gap_ratio = 0.02
        slot_width = group_width / n_sets
        inner_gap = slot_width * inner_gap_ratio
        bar_width = (slot_width - inner_gap) * bar_width_ratio
        bar_center_spacing = slot_width

        x_positions = np.arange(n_models) * group_spacing

        # -----------------------------
        # 3) 각 Set별 막대 + std error bar
        # -----------------------------
        # 각 Set별로 막대 그리기
        for i, set_name in enumerate(unique_sets):
            set_data = results_df_copy[results_df_copy['Set'] == set_name]

            values = []
            std_values = []

            for model in models:
                model_set_data = set_data[set_data['Model'] == model]

                if len(model_set_data) > 0:
                    mean_val = float(model_set_data[target_col].values[0])

                    if 'AUROC (Std)' in model_set_data.columns:
                        std_val = float(model_set_data['AUROC (Std)'].values[0])
                    else:
                        std_val = 0.0

                    values.append(mean_val)
                    std_values.append(std_val)

                else:
                    values.append(0)
                    std_values.append(0)

            # 각 막대의 x 위치 계산
            offset = (i - n_sets / 2 + 0.5) * bar_center_spacing
            x_pos = x_positions + offset

            # 색상 선택
            if None in palette_list:
                color = plt.cm.viridis(i / max(1, n_sets - 1))
            else:
                color = palette_list[i] if i < len(palette_list) else '#808080'

            ax.bar(
                x_pos,
                values,
                bar_width,
                label=set_name,
                color=color
            )

            # std 수동 표시
            cap_width = bar_width * 0.28  # cap 길이

            for x, mean_val, std_val in zip(x_pos, values, std_values):
                lower = mean_val - std_val
                upper = mean_val + std_val

                # 세로선
                ax.vlines(
                    x=x,
                    ymin=lower,
                    ymax=upper,
                    colors='black',
                    linewidth=1.2,
                    zorder=5
                )

                # 위/아래 cap
                ax.hlines(
                    y=upper,
                    xmin=x - cap_width / 2,
                    xmax=x + cap_width / 2,
                    colors='black',
                    linewidth=1.2,
                    zorder=5
                )
                ax.hlines(
                    y=lower,
                    xmin=x - cap_width / 2,
                    xmax=x + cap_width / 2,
                    colors='black',
                    linewidth=1.2,
                    zorder=5
                )

        ax.set_xticks(x_positions)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=10)
        ax.set_ylim(0.10, 0.95)
        ax.tick_params(axis='y', labelsize=10)
        ax.tick_params(axis='x', pad=5)
        ax.set_xlabel(xlabel if xlabel else "", fontsize=10)
        ax.set_ylabel("AUROC (Mean)", fontsize=11, labelpad=10)
        ax.grid(False, axis='y')
        ax.grid(False, axis='x')
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_linewidth(0.8)

        # 6개 통일 그래프와 동일 axes 레이아웃
        fig.subplots_adjust(top=SUBPLOTS_TOP, left=SUBPLOTS_LEFT, right=SUBPLOTS_RIGHT, bottom=SUBPLOTS_BOTTOM)
        ax.set_position([AXES_LEFT, AXES_BOTTOM, AXES_WIDTH, AXES_HEIGHT])

        pos = ax.get_position()
        title_x = (pos.x0 + pos.x1) / 2.0
        _bar_suptitle = fig.suptitle(
            "AUROC by Model and Set", fontsize=12, fontweight=TITLE_FONTWEIGHT, x=title_x, y=0.96, ha='center'
        )
        _bar_suptitle.set_visible(False)

        ax.set_clip_on(False)
        for lbl in ax.get_xticklabels() + ax.get_yticklabels():
            lbl.set_clip_on(False)
        ax.xaxis.get_label().set_clip_on(False)
        ax.yaxis.get_label().set_clip_on(False)

        # bbox_inches='tight' 저장 시 figure 좌표 범례가 잘리는 경우 있음 → Legend를 bbox_extra_artists에 넘김
        leg = plt.legend(
            bbox_to_anchor=(0.98, 0.96),
            loc='upper right',
            bbox_transform=fig.transFigure,
            borderaxespad=0.,
            fontsize=10,
            handlelength=1.2,
            handletextpad=0.6,
            frameon=True,
        )

        png_name = self._get_filename(filename if filename else "Figure2_Alternative_BarChart.png")
        self._save_figure(
            save_path,
            png_name,
            dpi=UNIFIED_DPI,
            fixed_size=True,
            fig_width=bar_fig_width_in,
            fig_height=bar_fig_height_in,
            bbox_tight=True,
            bbox_extra_artists=[leg],
        )
        plt.close()
        print(f"  [Output] 막대 그래프 저장 완료 (PNG + SVG)")

    def plot_bar_chart_with_errorbar_from_excel(self, excel_path, mean_sheet=1, std_sheet=2, filename=None):
        """
        엑셀의 두 시트에서 평균과 표준편차를 읽어 오차막대가 포함된 막대그래프 생성
        
        Args:
            excel_path: Figure2_Alternative_BarChart.xlsx 파일 경로
            mean_sheet: 평균 데이터가 있는 시트 (기본: 1, 두 번째 시트)
            std_sheet: 표준편차 데이터가 있는 시트 (기본: 2, 세 번째 시트)
            filename: 출력 파일명 (예: "Figure2_Alternative_BarChart_WithErrorBar.png")
        """
        if not os.path.isfile(excel_path):
            print(f"  ⚠️ 엑셀 파일 없음: {excel_path}")
            return
        
        try:
            # 1. 두 번째 시트에서 평균 데이터 읽기
            mean_df = pd.read_excel(excel_path, sheet_name=mean_sheet, index_col=0)
            
            # 2. 세 번째 시트에서 표준편차 데이터 읽기
            std_df = pd.read_excel(excel_path, sheet_name=std_sheet, index_col=0)
            
            # 3. 평균과 표준편차를 하나의 데이터프레임으로 합치기
            bar_df = mean_df.copy()
            for col in std_df.columns:
                bar_df[f'{col} (Std)'] = std_df[col]
            
            bar_df = bar_df.reset_index()
            
            # 4. 막대그래프 생성 (오차막대 포함)
            self.plot_bar_chart(bar_df, filename=filename)
            print(f"  [Output] 오차막대 포함 막대그래프 생성 완료")
            
        except Exception as e:
            print(f"  ⚠️ 막대그래프 생성 실패: {e}")



    def run_bootstrap_comparison(self, y_true, predictions_dict, excel_save_dir=None, filename_suffix=""):
        """
        Bootstrap AUC 검정 수행 후 엑셀 저장 및 CI/Forest 시각화.
        predictions_dict: Set별 예측 확률 배열, 예) {'Set_A (Clinical)': array, 'Set_B (Microbiome)': array, 'Set_C (Integrated)': array}
        excel_save_dir: Bootstrap_AUC_Comparison.xlsx 저장 경로 (None이면 엑셀 미저장)
        filename_suffix: plot_bootstrap_ci/forest 파일명 접미사 (예: "Step5.5")
        """
        try:
            from src.sta_bootstrap import bootstrap_auc_test
        except ImportError:
            print("  ⚠️ Bootstrap 검정을 위해 sta_bootstrap을 로드할 수 없습니다.")
            return None

        preds = predictions_dict or {}
        bootstrap_results = []

        if 'Set_A (Clinical)' in preds and 'Set_C (Integrated)' in preds:
            print("\n [1] Set A vs Set C")
            result_ac = bootstrap_auc_test(
                y_true=y_true,
                y_pred_1=preds['Set_A (Clinical)'],
                y_pred_2=preds['Set_C (Integrated)'],
                n_bootstraps=2000,
                seed=42
            )
            bootstrap_results.append({
                'Comparison': 'Set A vs Set C',
                'Model_1': 'Set A',
                'Model_2': 'Set C',
                'AUC_1': result_ac['auc_1'],
                'AUC_2': result_ac['auc_2'],
                'Difference': result_ac['diff'],
                'CI_Lower': result_ac['ci_lower'],
                'CI_Upper': result_ac['ci_upper'],
                'P_value': result_ac['p_value'],
                'Significant': 'Yes' if result_ac['p_value'] < 0.05 else 'No'
            })

        if 'Set_B (Microbiome)' in preds and 'Set_C (Integrated)' in preds:
            print("\n [2] Set B vs Set C")
            result_bc = bootstrap_auc_test(
                y_true=y_true,
                y_pred_1=preds['Set_B (Microbiome)'],
                y_pred_2=preds['Set_C (Integrated)'],
                n_bootstraps=2000,
                seed=42
            )
            bootstrap_results.append({
                'Comparison': 'Set B vs Set C',
                'Model_1': 'Set B',
                'Model_2': 'Set C',
                'AUC_1': result_bc['auc_1'],
                'AUC_2': result_bc['auc_2'],
                'Difference': result_bc['diff'],
                'CI_Lower': result_bc['ci_lower'],
                'CI_Upper': result_bc['ci_upper'],
                'P_value': result_bc['p_value'],
                'Significant': 'Yes' if result_bc['p_value'] < 0.05 else 'No'
            })

        if 'Set_A (Clinical)' in preds and 'Set_B (Microbiome)' in preds:
            print("\n [3] Set Avs Set B ")
            result_ab = bootstrap_auc_test(
                y_true=y_true,
                y_pred_1=preds['Set_A (Clinical)'],
                y_pred_2=preds['Set_B (Microbiome)'],
                n_bootstraps=4000,
                seed=42
            )
            bootstrap_results.append({
                'Comparison': 'Set A vs Set B',
                'Model_1': 'Set A',
                'Model_2': 'Set B',
                'AUC_1': result_ab['auc_1'],
                'AUC_2': result_ab['auc_2'],
                'Difference': result_ab['diff'],
                'CI_Lower': result_ab['ci_lower'],
                'CI_Upper': result_ab['ci_upper'],
                'P_value': result_ab['p_value'],
                'Significant': 'Yes' if result_ab['p_value'] < 0.05 else 'No'
            })

        if not bootstrap_results:
            print("\n⚠️ Bootstrap 검정을 수행할 예측값이 없습니다.")
            return None

        bootstrap_df = pd.DataFrame(bootstrap_results)
        if excel_save_dir:
            os.makedirs(excel_save_dir, exist_ok=True)
            bootstrap_save_path = os.path.join(excel_save_dir, "Bootstrap_AUC_Comparison.xlsx")
            bootstrap_df.round(4).to_excel(bootstrap_save_path, index=False)
            print("\n" + "=" * 60)
            print("📊 Bootstrap 검정 요약")
            print("=" * 60)
            print(bootstrap_df.to_string(index=False))
            print("=" * 60)
            print(f"\n✅ Bootstrap 검정 완료! '{os.path.basename(bootstrap_save_path)}'를 확인하세요.")

        self.plot_bootstrap_ci(bootstrap_df, filename_suffix=filename_suffix)
        self.plot_bootstrap_forest(bootstrap_df, filename_suffix=filename_suffix)
        return bootstrap_df

    def plot_bootstrap_ci(self, bootstrap_df, filename_suffix=""):
        """Paired Bootstrap 결과의 AUC 차이와 95% CI 막대 그래프"""
        save_path = self._check_dir("03_ModelPerformance")
        order = bootstrap_df['Comparison']
        diff_values = bootstrap_df['Difference']
        ci_lower = bootstrap_df['CI_Lower']
        ci_upper = bootstrap_df['CI_Upper']
        fig, ax = plt.subplots(figsize=(6, 5))  # (가로 인치, 세로 인치) — 가로 줄이려면 첫 값 감소
        bar_spacing = 0.5   # 막대 중심 간격 (작을수록 막대들 서로 가까움)
        bar_width = 0.3    # 막대 굵기 (bar_spacing보다 작게)
        x_pos = np.arange(len(order)) * bar_spacing
        ax.bar(x_pos, diff_values, width=bar_width, color='steelblue', alpha=0.8)
        ax.errorbar(x_pos, diff_values, yerr=[diff_values - ci_lower, ci_upper - diff_values],
                    fmt='none', color='black', capsize=4)
        ax.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        ax.set_xticks(x_pos)
        xtick_rotation = 0   # x축 라벨 각도 (0=가로, 35=비스듬히)
        ax.set_xticklabels(order, rotation=xtick_rotation, ha='center', fontsize=10)
        ax.set_yticks([-0.3, -0.2, -0.1, 0, 0.1])
        # y축 틱: labelsize는 tick_params, 틱 위치/개수는 set_yticks(예: ax.set_yticks([-0.2, -0.1, 0, 0.1]))
        ax.tick_params(axis='y', labelsize=10)
        ax.set_ylabel("Difference in AUC", fontsize=12, labelpad=10)
        ax.set_title("Bootstrap AUC Difference with 95% CI", fontsize=12, fontweight=TITLE_FONTWEIGHT)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(True)
        ax.spines['bottom'].set_visible(True)
        plt.tight_layout(rect=[0.12, 0.08, 0.98, 0.92])
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        filename = self._get_filename(f"Figure_Bootstrap_CI{suffix}.png")
        self._save_figure(save_path, filename, dpi=1800)
        plt.close()
        print(f"  [Output] Bootstrap CI 그래프 저장 완료 (PNG + SVG)")

    def plot_bootstrap_forest(self, bootstrap_df, filename_suffix=""):
        """Bootstrap ΔAUC Forest Plot (다이아몬드 마커, 신뢰구간 세로캡, 우측 ΔAUC [95% CI] 표)"""
        save_path = self._check_dir("03_ModelPerformance")
        plt.figure(figsize=(14, 5.5))  # 가로 넓게, 세로 좁게
        ax = plt.gca()

        df = bootstrap_df.copy()
        df['abs_diff'] = df['Difference'].abs()
        df = df.sort_values('abs_diff', ascending=True)
        n = len(df)

        y_pos = np.arange(n)
        color_study = "#1a5276"   # dark blue (유의함)
        color_ns = "#7f8c8d"     # gray (유의하지 않음)

        for i, (lo, up, sig) in enumerate(zip(df['CI_Lower'], df['CI_Upper'], df['Significant'])):
            color = color_study if sig == 'Yes' else color_ns
            ax.hlines(y=i, xmin=lo, xmax=up, color=color, linewidth=1.2, alpha=0.9)
            ax.vlines(x=[lo, up], ymin=i - 0.1, ymax=i + 0.1, color=color, linewidth=1)

        for i, (diff, sig) in enumerate(zip(df['Difference'], df['Significant'])):
            color = color_study if sig == 'Yes' else color_ns
            ax.scatter(diff, i, color=color, s=100, marker='D', edgecolor='none', zorder=3)

        # x축: 결과값(데이터) 범위만 표시
        x_min_data = min(df['CI_Lower'].min(), df['Difference'].min())
        x_max_data = max(df['CI_Upper'].max(), df['Difference'].max())
        pad = max(0.02, (x_max_data - x_min_data) * 0.05)
        x_min_plot = x_min_data - pad
        x_max_plot = x_max_data + pad
        if x_min_plot > 0:
            x_min_plot = min(x_min_plot, 0)
        if x_max_plot < 0:
            x_max_plot = max(x_max_plot, 0)
        ax.set_xlim(x_min_plot, x_max_plot)
        # y축 범위 축소 → x축·0기준선이 데이터와 붙어 보이도록
        y_bottom, y_top = -0.22, n + 0.08
        ax.set_ylim(y_bottom, y_top)

        # 우측 테이블: axes 좌표로 배치 (새 ylim에 맞춰 변환)
        plt.subplots_adjust(right=0.62)
        y_span = y_top - y_bottom
        def _data_to_ax(y_data):
            return (y_data - y_bottom) / y_span
        # 헤더 "ΔAUC [95% CI]" y 위치: 숫자 키우면 위로, 줄이면 아래로 (데이터 y 좌표)
        header_y_data = n - 0.79
        right_texts = []
        t0 = ax.text(1.05, _data_to_ax(header_y_data), "ΔAUC [95% CI]", fontweight='bold', ha='left', fontsize=13, transform=ax.transAxes, clip_on=False)
        right_texts.append(t0)
        for i, (diff, lo, up) in enumerate(zip(df['Difference'], df['CI_Lower'], df['CI_Upper'])):
            y_ax = _data_to_ax(i)
            t = ax.text(0.98, y_ax, f"{diff:.3f} [{lo:.3f}, {up:.3f}]", va='center', ha='left', fontsize=10, family='monospace', transform=ax.transAxes, clip_on=False)
            right_texts.append(t)

        # 0 기준선: x축(y_bottom)부터 데이터 상단까지 (x축과 붙어 보이게)
        ax.plot([0, 0], [y_bottom, n - 0.12], color='black', linestyle='--', linewidth=0.8, alpha=0.7)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df['Comparison'], fontsize=12, fontweight='normal')  # 12 → 더 키우려면 14 등
        # x축: labelsize=숫자 크기, width=눈금선 굵기, size(또는 length)=눈금 길이
        ax.tick_params(axis='x', labelsize=12, width=1.2, size=4)
        # x축 가로선(스파인) 굵기: ax.spines['bottom'].set_linewidth(1.5)  등으로 조절
        ax.set_ylabel("Difference in AUC", fontsize=13, labelpad=10)

        # 제목: 전체 캔버스(figure) 기준 가운데 정렬 (axes가 62%만 쓰므로 suptitle 사용)
        fig = plt.gcf()
        title_obj = fig.suptitle("Statistical Comparison of Model Performance (Bootstrap)", x=0.32
        , y=0.88, ha='center', fontsize=15, fontweight='bold')
        right_texts.append(title_obj)

        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(False)

        plt.tight_layout(rect=[0, 0, 0.62, 1])
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        filename = self._get_filename(f"Figure_Bootstrap_Forest_Modern{suffix}.png")
        self._save_figure(save_path, filename, dpi=600, bbox_tight=True, bbox_extra_artists=right_texts)
        plt.close()
        print(f"  [Output] Bootstrap Forest 그래프 저장 완료 (PNG + SVG)")

    def plot_nri_summary(self, nri_df, filename_suffix=""):
        """
        NRI 계산 결과를 막대그래프로 요약
        """
        save_path = self._check_dir("03_ModelPerformance")
        # NRI 막대그래프: 가로 넓게, 세로 짧게 (인치)
        FIG_NRI_WIDTH, FIG_NRI_HEIGHT = 5.0, 3.5
        plt.figure(figsize=(FIG_NRI_WIDTH, FIG_NRI_HEIGHT))

        # 그룹 간 간격: nri_group_spacing 작을수록 "Set B vs C"와 "Set A vs C" 막대 그룹이 가까워짐 (기본 1.0 → 0.5~0.7 권장)
        nri_group_spacing = 0.65
        # 첫 번째 그룹(Set B vs C)이 y축에서 떨어지도록: nri_x_offset 클수록 더 오른쪽으로 (0.15~0.25 권장)
        nri_x_offset = 0.3
        n_groups = len(nri_df)
        x = np.linspace(nri_x_offset, nri_x_offset + nri_group_spacing * max(0, n_groups - 1), n_groups) if n_groups else np.arange(n_groups)
        # 막대 굵기: width 클수록 두꺼움 (0.2~0.35 권장)
        width = 0.13

        plt.bar(x - width, nri_df["Total_NRI"], width, label="Total NRI", color="#ff6b6b")
        plt.bar(x, nri_df["NRI_Event"], width, label="Event", color="#4ecdc4")
        plt.bar(x + width, nri_df["NRI_Nonevent"], width, label="Nonevent", color="#ffe066")

        # NRI 제목 위치: pad=제목과 그래프 사이 간격(클수록 위로), y=세로 위치(1=축 상단, 1.05 등으로 더 위로)
        plt.title("Net Reclassification Improvement by Comparison", fontsize=13, fontweight=TITLE_FONTWEIGHT, pad=10, y=1.02, x=0.45, ha='center')
        # NRI x축 라벨 위치: rotation=각도(0=가로), ha='left'|'center'|'right' (가로 정렬)
        plt.xticks(x, nri_df["Comparison"], rotation=0, ha="center")
        plt.ylabel("NRI Value", fontsize=12)
        plt.legend(loc='upper left', frameon=True, fontsize=9)  # 그래프 안쪽에 배치해 잘리지 않도록
        plt.grid(axis="y", linestyle="--", alpha=0.5)
    
        # NRI 그래프 x·y축 숫자 크기 — nri_tick_size 로 조정. pad= x축 라벨과 축선 사이 거리(클수록 아래로)
        ax = plt.gca()
        nri_tick_size = 10
        ax.tick_params(axis='x', labelsize=nri_tick_size, pad=4)
        ax.tick_params(axis='y', labelsize=nri_tick_size)
        # 그룹 간격·오프셋에 맞춘 x축 표시 범위 (nri_x_offset, nri_group_spacing 참고)
        x_min = -0.05
        x_max = nri_x_offset + (nri_group_spacing * max(0, n_groups - 1)) + 0.22
        ax.set_xlim(x_min, x_max)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        plt.tight_layout()

        suffix = f"_{filename_suffix}" if filename_suffix else ""
        filename = self._get_filename(f"Figure_NRI_Comparison{suffix}.png")
        self._save_figure(save_path, filename, dpi=600)
        plt.close()
        print(f"  [Output] NRI 그래프 저장 완료 (PNG + SVG)")

    def plot_idi_summary(self, idi_df, filename_suffix=""):
        """
        IDI(Integrated Discrimination Improvement) 결과 막대그래프.
        idi_df: Comparison, IDI, Relative_IDI 컬럼.
        """
        save_path = self._check_dir("03_ModelPerformance")
        plt.figure(figsize=(FIG_WIDTH, FIG_HEIGHT))
        x = np.arange(len(idi_df))
        width = 0.35
        plt.bar(x - width / 2, idi_df["IDI"], width, label="IDI", color="#9b59b6")
        if "Relative_IDI" in idi_df.columns and idi_df["Relative_IDI"].notna().any():
            plt.bar(x + width / 2, idi_df["Relative_IDI"], width, label="Relative IDI", color="#3498db", alpha=0.8)
        plt.axhline(0, color="gray", linestyle="-", linewidth=0.8)
        plt.title("Integrated Discrimination Improvement by Comparison", fontsize=TITLE_FONTSIZE, fontweight=TITLE_FONTWEIGHT)
        plt.xlabel("Comparison", fontsize=LABEL_FONTSIZE)
        plt.xticks(x, idi_df["Comparison"], rotation=20, ha="right")
        plt.ylabel("IDI / Relative IDI", fontsize=LABEL_FONTSIZE)
        plt.legend(loc="upper right", frameon=True)
        plt.grid(axis="y", linestyle="--", alpha=0.5)
        plt.tight_layout(rect=[0, 0, 0.85, 1])
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        filename = self._get_filename(f"Figure_IDI_Comparison{suffix}.png")
        self._save_figure(save_path, filename, dpi=600)
        plt.close()
        print(f"  [Output] IDI 그래프 저장 완료 (PNG + SVG)")

    def plot_nri_scatter(self, y_true, y_pred_ref, y_pred_new, cutoff=0.5, filename_suffix=""):
        """
        Set B vs Set C 예측확률 산점도. Set B에서 놓치고 Set C에서 잡은 환자를 강조.
        """
        save_path = self._check_dir("03_ModelPerformance")
        # 가로·세로(인치): nri_scatter_width 키우면 가로 넓어짐, nri_scatter_height 키우면 세로 길어짐
        nri_scatter_width, nri_scatter_height = 7.0, 4.0
        plt.figure(figsize=(nri_scatter_width, nri_scatter_height))

        y_true = np.array(y_true)
        y_pred_ref = np.array(y_pred_ref)
        y_pred_new = np.array(y_pred_new)

        # 1348 기준: 0=sarcopenia. improved = sarcopenia 환자, Set B에서 놓치고 Set C에서 잡은 경우
        improved = (y_true == 0) & (y_pred_ref < cutoff) & (y_pred_new >= cutoff)
        others = ~improved

        plt.scatter(y_pred_ref[others], y_pred_new[others], 
                    c='lightsteelblue', edgecolor='gray', alpha=0.55, s=28, label='Others')
        if improved.any():
            plt.scatter(y_pred_ref[improved], y_pred_new[improved], 
                        c='red', edgecolor='black', s=80, label='Set B miss, Set C catch')

        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', linewidth=1)
        plt.axvline(cutoff, color='gray', linestyle=':', linewidth=1)
        plt.axhline(cutoff, color='gray', linestyle=':', linewidth=1)

        plt.title("NRI Scatter Plot (Model Comparison)", fontsize=12, fontweight=TITLE_FONTWEIGHT,pad=10, y=1.02, x=0.62, ha='center')
        plt.xlabel("Set B Predicted Probability", fontsize=10)
        plt.ylabel("Set C Predicted Probability", fontsize=10, labelpad=12)
        plt.xlim(0, 1)
        plt.ylim(0, 1)
        plt.grid(alpha=0.3)
        # x·y축 눈금 숫자 크기: nri_tick_fontsize 로 조절 (작을수록 작게)
        nri_tick_fontsize = 9
        ax = plt.gca()
        ax.tick_params(axis='x', labelsize=nri_tick_fontsize)
        ax.tick_params(axis='y', labelsize=nri_tick_fontsize)
        # 원점(0,0)에서 0 한 번만 표시: y축 0은 빈 문자열로, x축 0은 "0"으로 통일
        def _nri_is_zero_tick(s):
            s = (s or '').strip()
            if s == '0':
                return True
            try:
                return float(s) == 0
            except (ValueError, TypeError):
                return False
        xlabels = [t.get_text() for t in ax.get_xticklabels()]
        ylabels = [t.get_text() for t in ax.get_yticklabels()]
        if any(_nri_is_zero_tick(t) for t in xlabels) and any(_nri_is_zero_tick(t) for t in ylabels):
            xticks_pos = ax.get_xticks()
            yticks_pos = ax.get_yticks()
            new_xlabels = ['0' if _nri_is_zero_tick(t) else t for t in xlabels]
            new_ylabels = ['' if _nri_is_zero_tick(t) else t for t in ylabels]
            ax.xaxis.set_major_locator(FixedLocator(xticks_pos))
            ax.xaxis.set_major_formatter(FixedFormatter(new_xlabels))
            ax.yaxis.set_major_locator(FixedLocator(yticks_pos))
            ax.yaxis.set_major_formatter(FixedFormatter(new_ylabels))
        # 범례: 플롯 우측 외부에 배치. "Highlighted patients"는 범례 제목으로 넣어 겹침 방지
        # 범례 항목 크기: fontsize, 범례 제목 크기: leg.get_title().set_fontsize()
        nri_legend_fontsize = 7
        nri_legend_title_fontsize = 8
        legend_title = f"Highlighted patients: {int(improved.sum())}" if improved.any() else None
        leg = plt.legend(loc='upper left', bbox_to_anchor=(1.02, 1), frameon=True, title=legend_title, fontsize=nri_legend_fontsize)
        if leg.get_title():
            leg.get_title().set_color('red')
            leg.get_title().set_fontsize(nri_legend_title_fontsize)

        plt.tight_layout(rect=[0, 0, 0.82, 1])
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        filename = self._get_filename(f"Figure_NRI_Scatter{suffix}.png")
        self._save_figure(save_path, filename, dpi=600, bbox_tight=True, bbox_extra_artists=[leg])
        plt.close()
        print(f"  [Output] NRI 산점도 저장 완료 (PNG + SVG)")

        #Lasso hyperparameter optimization(clinical & microbiome)

    def plot_lasso_path(self, results_df, filename_suffix="", xlim=None, ylim=None, xticks=None, yticks=None):
        """
        [Output] 변수 개수(Number of Features)에 따른 AUC 성능 변화 그래프
        results_df: ['C_value', 'Num_Features', 'AUROC'], dataframe
        filename_suffix: 파일명에 추가할 접미사 (예: "Clinical")
        xlim: (x_min, x_max) 튜플. None이면 데이터 기준 자동
        ylim: (y_min, y_max) 튜플. None이면 Clinical/Microbiome별 기본값
        xticks: x축 눈금 리스트. None이면 Clinical/Microbiome별 기본값
        yticks: y축 눈금 리스트. None이면 Clinical/Microbiome별 기본값

        축을 직접 지정할 때 예:
            viz.plot_lasso_path(
                lasso_path_df_clinical,
                filename_suffix="Clinical",
                xlim=(0, 30),
                ylim=(0.35, 0.65),
                xticks=[0, 10, 20, 30],
                yticks=[0.35, 0.45, 0.55, 0.65],
            )
        """
        offset = 0.5
        # Clinical/Microbiome 구분: 대소문자 무시 (Clinical, clinical, CLINICAL 모두 인식)
        _suffix = (filename_suffix or "").strip()
        is_clinical = bool(_suffix and "clinical" in _suffix.lower())

        # --- LASSO Path 축 기본값: Clinical / Microbiome별로 여기서만 수정 ---
        clinical_ylim = (0.39, 0.61)
        clinical_xticks = [0, 5, 10, 15, 20, 25]
        clinical_yticks = [0.45, 0.5, 0.55, 0.6]
        microbiome_ylim = (0.47, 0.82)
        microbiome_xticks = [0, 10, 20, 30, 40, 50]
        microbiome_yticks = [0.5, 0.6, 0.7, 0.8]

        # x축: None이면 데이터 기준, 아니면 호출 시 넘긴 값 사용
        x_min_data = results_df['Num_Features'].min()
        x_max_data = results_df['Num_Features'].max()
        _xlim = (x_min_data - offset, x_max_data + offset) if xlim is None else xlim

        if is_clinical:
            _ylim = clinical_ylim if ylim is None else ylim
            _xticks = clinical_xticks if xticks is None else xticks
            _yticks = clinical_yticks if yticks is None else yticks
            print(f"  [LASSO Path] Clinical 축 사용 (ylim={_ylim})")
        else:
            _ylim = microbiome_ylim if ylim is None else ylim
            _xticks = microbiome_xticks if xticks is None else xticks
            _yticks = microbiome_yticks if yticks is None else yticks
            print(f"  [LASSO Path] Microbiome 축 사용 (ylim={_ylim})")

        save_path = self._check_dir("02_FeatureSelection")
        
        plt.figure(figsize=(16, 8))

        # 선 그래프
        ax = sns.lineplot(data=results_df, x='Num_Features', y='AUROC', marker='o', 
                     color='darkblue', linewidth=2, errorbar=None)
        
        # 최대 성능 지점 먼저 찾기 (C 값 레이블 위치 조정에 사용)
        best_row = results_df.loc[results_df['AUROC'].idxmax()]
        best_n = int(best_row['Num_Features'])
        best_auc = best_row['AUROC']
        
        # 최대 성능 지점에 빨간 점선
        plt.axvline(x=best_n, color='red', linestyle='--', linewidth=2, 
                    zorder=1)

        ax.tick_params(axis='y', which='major', length=6, color='black', direction='out')

        ## Remove the spines of the graph (plot_lasso_coefs와 동일: top/right 제거, left/bottom 두껍게)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_linewidth(2.0)

        # x, y축 눈금 및 범위 (Clinical/Microbiome 각각 적용)
        ax.set_xticks(_xticks)
        ax.set_yticks(_yticks)
        plt.xlim(_xlim)
        plt.ylim(_ylim)
        # x축에 optimal 숫자 빨간색으로 표시 (다른 x축 눈금 레이블과 동일한 세로 선상)
        ax.text(best_n, -0.01, str(best_n), color='red', fontsize=24, fontweight='bold',
                ha='center', va='top', zorder=2, clip_on=False,
                transform=ax.get_xaxis_transform())
        # 눈금 숫자(레이블) 폰트 크기 줄이기 
        ax.tick_params(axis='both', labelsize=24)

        filename = self._get_filename(f'{filename_suffix}.png')

        # 제목 및 축 레이블
        title = "LASSO Hyperparameter Optimization for Feature Count"
        if is_clinical:
            title = f"{title} (Clinical)"
        else:
            title = f"{title} (Microbiome)"
        plt.title(title, fontsize=28, fontweight=TITLE_FONTWEIGHT, pad=25)
        plt.xlabel("Number of Selected Features (LASSO)", fontsize=26, labelpad=20)
        plt.ylabel("Mean Test AUC (5-Fold CV)", fontsize=26, labelpad=20) 
        
        plt.tight_layout()
        
        # 큰 figure(예: 16x8)를 2000 DPI로 저장하면 메모리 사용량이 급증하므로 안전하게 상한 적용
        fig_width, fig_height = plt.gcf().get_size_inches()
        max_pixels = 6000  # 긴 변 기준 최대 픽셀
        dpi_capped = min(2000, max_pixels / max(fig_width, fig_height))
        self._save_figure(save_path, filename, dpi=dpi_capped)
        plt.close()
        print(f"  [Output] 변수 개수 최적화 그래프 저장 완료 ({filename_suffix if filename_suffix else 'Microbiome'}) (PNG + SVG)")

    def plot_venn_diagram(self, set1_features, set2_features, set3_features=None,
                          set_labels=('Set 1', 'Set 2', 'Set 3'), filename_suffix=""):
        """
        [Output] 변수 집합 간의 벤 다이어그램 (2개 또는 3개 집합 지원)
        교집합 변수들을 텍스트 박스로 표시 (점선으로 연결)
        """
        save_path = self._check_dir("02_FeatureSelection")
        
        set1 = set(set1_features) if set1_features is not None else set()
        set2 = set(set2_features) if set2_features is not None else set()
        set3 = set(set3_features) if set3_features is not None else None
        
        # 모두 비어 있으면 스킵
        if not set1 and not set2 and (set3 is None or not set3):
            print("  ⚠️ 벤 다이어그램: 모든 집합이 비어 있어 스킵합니다.")
            return
        
        try:
            from matplotlib_venn import venn2, venn3
        except ImportError:
            print("  ⚠️ [Error] matplotlib-venn 라이브러리가 설치되지 않았습니다.")
            print("      설치: pip install matplotlib-venn")
            return
        
        # 그림 크기를 키워서 텍스트 박스 공간 확보
        plt.figure(figsize=(FIG_WIDTH * 1.5, FIG_HEIGHT * 1.05))
        ax = plt.gca()
        
        try:
            # ========== 벤 다이어그램 글자/숫자 크기·해상도 (여기서 조정) ==========
            SET_LABEL_FONTSIZE = 22     # 원에 붙는 집합 이름 (예: Set B, Set C)
            SUBSET_LABEL_FONTSIZE = 20   # 영역 안 숫자·텍스트 (예: 5\nfeatures, Overlap\n3)
            VENN_TITLE_FONTSIZE = 24     # 그래프 제목
            VENN_DPI = 2000             # PNG 저장 해상도 (클수록 선명, 용량 증가)
            # =====================================================================
            # 색상 매핑: Set A (파랑), Set B (녹색), Set C (빨강), MWU (노란색)
            def get_set_color(label):
                if 'Set A' in label or 'Set_A' in label:
                    return '#6BAED6'  # Set A: 파랑
                elif 'Set B' in label or 'Set_B' in label:
                    return '#74C476'  # Set B: 녹색
                elif 'Set C' in label or 'Set_C' in label:
                    return '#FB6A4A'  # Set C: 빨강
                elif 'MWU' in label:
                    return '#e6d3a3'  # MWU: 연한 베이지색
                return None
            
            if set3 is None:
                # 2개 집합 (venn2)
                venn = venn2([set1, set2], set_labels=set_labels[:2])
                
                # 색상 적용 (patch가 None일 수 있음)
                color1 = get_set_color(set_labels[0]) or 'skyblue'
                color2 = get_set_color(set_labels[1]) or 'lightcoral'
                if hasattr(venn, 'get_patch_by_id'):
                    for pid, color, alpha in [('10', color1, 0.3), ('01', color2, 0.3), ('11', '#d4a574', 0.5)]:
                        p = venn.get_patch_by_id(pid) if hasattr(venn, 'get_patch_by_id') else None
                        if p is not None:
                            p.set_color(color)
                            p.set_alpha(alpha)
                
                for lid, text in [('10', f"{len(set1 - set2)}\nfeatures"), ('01', f"{len(set2 - set1)}\nfeatures"), ('11', f"Overlap\n{len(set1 & set2)}")]:
                    lbl = venn.get_label_by_id(lid) if hasattr(venn, 'get_label_by_id') else None
                    if lbl is not None:
                        lbl.set_text(text)
                
            else:
                # 3개 집합 (venn3)
                venn = venn3([set1, set2, set3], set_labels=set_labels)
                
                # 색상 적용
                color1 = get_set_color(set_labels[0]) or 'skyblue'
                color2 = get_set_color(set_labels[1]) or 'lightcoral'
                color3 = get_set_color(set_labels[2]) or 'lightgreen'
                
                # 색상을 RGB로 변환하는 헬퍼 함수
                def hex_to_rgb(hex_color):
                    hex_color = hex_color.lstrip('#')
                    return tuple(int(hex_color[i:i+2], 16) / 255.0 for i in (0, 2, 4))
                
                def blend_colors(color1_hex, color2_hex, ratio=0.5):
                    """두 색상을 블렌딩"""
                    rgb1 = hex_to_rgb(color1_hex)
                    rgb2 = hex_to_rgb(color2_hex)
                    blended = tuple(rgb1[i] * (1 - ratio) + rgb2[i] * ratio for i in range(3))
                    return '#{:02x}{:02x}{:02x}'.format(
                        int(blended[0] * 255),
                        int(blended[1] * 255),
                        int(blended[2] * 255)
                    )
                
                if hasattr(venn, 'get_patch_by_id'):
                    patches = ['100', '010', '001', '110', '101', '011', '111']
                    overlap_brown = '#d4a574'  # 연한 브라운 색상 (3개 모두 겹치는 부분만)
                    for patch_id in patches:
                        try:
                            patch = venn.get_patch_by_id(patch_id)
                        except (KeyError, TypeError):
                            patch = None
                        if patch:
                            if patch_id == '111':  # 3개 모두 겹치는 부분: 갈색
                                patch.set_color(overlap_brown)
                            elif patch_id == '110':  # Set 1과 Set 2 교집합: 색상 블렌딩
                                blended_color = blend_colors(color1, color2, ratio=0.5)
                                patch.set_color(blended_color)
                            elif patch_id == '101':  # Set 1과 Set 3 교집합: 색상 블렌딩
                                blended_color = blend_colors(color1, color3, ratio=0.5)
                                patch.set_color(blended_color)
                            elif patch_id == '011':  # Set 2와 Set 3 교집합: 색상 블렌딩
                                blended_color = blend_colors(color2, color3, ratio=0.5)
                                patch.set_color(blended_color)
                            elif patch_id == '100':  # Set 1만
                                patch.set_color(color1)
                            elif patch_id == '010':  # Set 2만
                                patch.set_color(color2)
                            elif patch_id == '001':  # Set 3만
                                patch.set_color(color3)
                            patch.set_alpha(0.3)
                
                # 각 영역에 개수 표시
                # 100, 010, 001, 110, 101, 011, 111 등의 ID 사용 가능
                # 여기서는 기본 동작(개수 표시)을 그대로 두고, 제목만 설정
                
            # 집합 이름(Set B, Set C 등) 글자 크기 적용
            if hasattr(venn, 'set_labels') and venn.set_labels:
                for t in venn.set_labels:
                    if t is not None:
                        t.set_fontsize(SET_LABEL_FONTSIZE)
            # 영역 안 숫자·텍스트(예: 5\nfeatures, Overlap) 글자 크기 적용
            if hasattr(venn, 'subset_labels') and venn.subset_labels:
                for t in venn.subset_labels:
                    if t is not None:
                        t.set_fontsize(SUBSET_LABEL_FONTSIZE)
            
            # 벤 다이어그램 제목
            _labels = set_labels[:2] if set3 is None else set_labels
            title = f"Venn Diagram of Selected Features ({' & '.join(_labels)})"
            plt.title(title, fontsize=VENN_TITLE_FONTSIZE, fontweight='bold')
            plt.tight_layout()
            suffix = f"_{filename_suffix}" if filename_suffix else ""
            filename = self._get_filename(f"Figure_Venn_Diagram{suffix}.png")
            self._save_figure(save_path, filename, dpi=VENN_DPI)
            plt.close()
            print(f"  [Output] 벤 다이어그램 저장 완료 ({'3 sets' if set3 else '2 sets'}) (PNG + SVG)")
            
        except ImportError:
            print("  ⚠️ [Error] matplotlib-venn 라이브러리가 설치되지 않았습니다.")
        except Exception as e:
            print(f"  ⚠️ 벤 다이어그램 생성 중 오류 발생: {e}")
            import traceback
            traceback.print_exc()

    def _read_sheet_as_list(self, excel_path, sheet_name):
        """엑셀 시트를 읽어 첫 번째 컬럼을 리스트로 반환 (NaN/빈값 제외)"""
        try:
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
        except Exception as e:
            print(f"  ⚠️ 시트 '{sheet_name}' 읽기 실패: {e}")
            return []
        if df.empty or len(df.columns) == 0:
            return []
        col = df.columns[0]
        return [str(x).strip() for x in df[col].dropna() if str(x).strip()]

    def plot_venn_diagram_from_excel(self, excel_path=None, path_candidates=None,
                                     labels_3set=('MWU', 'Set B', 'Set C'),
                                     suffix_3set="MWU_vs_LASSO",
                                     labels_a_c=('Set A', 'Set C'),
                                     suffix_a_c="SetA_vs_SetC",
                                     labels_b_c=('Set B', 'Set C'),
                                     suffix_b_c="SetB_vs_SetC"):
        """
        벤 다이어그램 엑셀에서 MWU/SetA/SetB/SetC 시트를 읽어 3종 벤 다이어그램을 그립니다.
        excel_path 또는 path_candidates를 넘기면 해당 경로를 사용하고,
        없으면 기본 후보( base_dir/04_Excel, 상위폴더/my_test_run/04_Excel, 123_Excel )를 시도합니다.
        """
        excel_name = "Figure_Venn_Diagram_MWU_vs_LASSO.xlsx"
        if excel_path and os.path.isfile(excel_path):
            chosen = excel_path
        elif path_candidates:
            chosen = None
            for p in path_candidates:
                if os.path.isfile(p):
                    chosen = p
                    break
        else:
            base_abs = os.path.abspath(self.base_dir)
            cands = [
                os.path.join(self.base_dir, "04_Excel", excel_name),
                os.path.join(os.path.dirname(os.path.dirname(base_abs)), os.path.basename(self.base_dir), "04_Excel", excel_name),
                os.path.join(os.path.expanduser("~"), "Desktop", "MK3", "123_Excel", excel_name),
            ]
            chosen = None
            for p in cands:
                if os.path.isfile(p):
                    chosen = p
                    break
        if not chosen or not os.path.isfile(chosen):
            print(f"  ⚠️ Venn 엑셀 없음. 경로를 지정하거나 엑셀을 준비하세요.")
            return
        print(f"\n--- Venn Diagram (엑셀: {os.path.basename(chosen)}) ---")
        list_mwu = self._read_sheet_as_list(chosen, "MWU")
        list_seta = self._read_sheet_as_list(chosen, "SetA")
        list_setb = self._read_sheet_as_list(chosen, "SetB")
        list_setc = self._read_sheet_as_list(chosen, "SetC")
        if list_mwu or list_setb or list_setc:
            self.plot_venn_diagram(list_mwu, list_setb, list_setc,
                                   set_labels=labels_3set, filename_suffix=suffix_3set)
            print(f"  [Output] 3-set Venn 저장 ({suffix_3set})")
        if list_seta or list_setc:
            self.plot_venn_diagram(list_seta, list_setc, None,
                                   set_labels=labels_a_c, filename_suffix=suffix_a_c)
            print(f"  [Output] 2-set Venn 저장 ({suffix_a_c})")
        if list_setb or list_setc:
            self.plot_venn_diagram(list_setb, list_setc, None,
                                   set_labels=labels_b_c, filename_suffix=suffix_b_c)
            print(f"  [Output] 2-set Venn 저장 ({suffix_b_c})")

    def plot_calibration(self, y_true, probs_dict, n_bins=10, filename_suffix="", save_excel_path=None):
        """
        [Output] Calibration Plot (보정 곡선) — 곡선(위) + 확률 히스토그램(아래)
        """
        save_path = self._check_dir("03_ModelPerformance")
        calib_save_path = os.path.join(save_path, f"Figure_Calibration_Comparison{'_' + filename_suffix if filename_suffix else ''}.png")

        fig = plt.figure(figsize=(10, 10))
        gs = gridspec.GridSpec(2, 1, height_ratios=[3, 1], hspace=0.3)
        ax_curve = fig.add_subplot(gs[0])
        ax_hist = fig.add_subplot(gs[1])

        ax_curve.plot([0, 1], [0, 1], "k:", label="Perfectly Calibrated", alpha=0.6)

        color_map = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
        marker_map = {'Set A': '^', 'Set B': 's', 'Set C': 'o'}

        def _lookup(mapping, name):
            normalized_name = name.lower().replace(" ", "").replace("_", "")
            for key, value in mapping.items():
                normalized_key = key.lower().replace(" ", "").replace("_", "")
                if normalized_key in normalized_name:
                    return value
            return mapping['Set C']

        excel_summary_rows = []
        excel_bin_tables = {}

        for name, prob in probs_dict.items():
            color = _lookup(color_map, name)
            marker = _lookup(marker_map, name)
            score = brier_score_loss(y_true, prob, pos_label=0)
            prob_true, prob_pred = calibration_curve(y_true, prob, n_bins=n_bins, pos_label=0)
            # y축에서 시작하도록 (0, 첫 구간 실제 비율) 추가, 오른쪽은 (1, 마지막 구간 비율) 추가
            x_plot = np.concatenate([[0.0], np.asarray(prob_pred), [1.0]])
            y_plot = np.concatenate([[prob_true[0]], np.asarray(prob_true), [prob_true[-1]]])
            ax_curve.plot(x_plot, y_plot, marker=marker, color=color,
                          linewidth=2, label=f"{name}\n(Brier Score: {score:.2f})")
            ax_hist.hist(prob, bins=n_bins, range=(0, 1), histtype="step", linewidth=2,
                         color=color, label=name)

            edges = np.linspace(0, 1, n_bins + 1)
            bin_ids = np.digitize(prob, edges[1:-1], right=True)
            bin_stats = []
            for b in range(n_bins):
                idx = bin_ids == b
                count = int(np.sum(idx))
                if count == 0:
                    mean_pred, frac_pos = np.nan, np.nan
                else:
                    mean_pred = float(np.mean(prob[idx]))
                    frac_pos = float(np.mean(np.array(y_true)[idx] == 0))  # 1348: 0=sarcopenia (positive)
                bin_stats.append({
                    "bin": b + 1, "bin_start": float(edges[b]), "bin_end": float(edges[b + 1]),
                    "count": count, "mean_predicted": mean_pred, "fraction_positive": frac_pos,
                })
            excel_bin_tables[name] = pd.DataFrame(bin_stats)
            excel_summary_rows.append({"Model": name, "BrierScore": float(score), "N": int(len(prob)), "Bins": int(n_bins)})

        ax_curve.set_ylabel("Fraction of positives (Actual Risk)", fontsize=14)
        ax_curve.set_xlim(0, 1)  # y축에 붙어서 시작
        ax_curve.set_ylim(-0.02, 1.02)
        # 제목 위치: pad 클수록 제목이 위로 올라감 (조정 가능)
        ax_curve.set_title("Calibration Plot with Probability Distribution", fontsize=16, fontweight='bold', pad=20)
        ax_curve.legend(loc="upper left", fontsize=12, frameon=True, shadow=True)
        ax_curve.grid(True, linestyle='--', alpha=0.4)
        ax_curve.spines['top'].set_visible(False)
        ax_curve.spines['right'].set_visible(False)
        # Calibration Plot x·y축 숫자(틱) 크기 — calib_tick_size 만 바꾸면 됨 (위 곡선 + 아래 히스토그램)
        calib_tick_size = 12
        ax_curve.tick_params(axis='x', labelsize=calib_tick_size)
        ax_curve.tick_params(axis='y', labelsize=calib_tick_size)
        # x·y축 0 중복 제거: 모서리에 0 하나만 표시
        _xt, _yt = ax_curve.get_xticks(), ax_curve.get_yticks()
        _xlabs = [t.get_text() for t in ax_curve.get_xticklabels()]
        _ylabs = [t.get_text() for t in ax_curve.get_yticklabels()]
        for _i in range(min(len(_xt), len(_xlabs))):
            if abs(_xt[_i]) < 1e-9:
                _xlabs[_i] = ''
                break
        for _i in range(min(len(_yt), len(_ylabs))):
            if abs(_yt[_i]) < 1e-9:
                _ylabs[_i] = ''
                break
        ax_curve.set_xticklabels(_xlabs)
        ax_curve.set_yticklabels(_ylabs)
        # 원점 "0" 위치 조정: (x0, y0)=기준점(데이터 좌표), ha=수평 정렬('left'/'center'/'right'), va=수직 정렬('top'/'center'/'bottom')
        x0_origin, y0_origin = 0.0, -0.03
        ax_curve.text(x0_origin, y0_origin, '0', transform=ax_curve.transData, fontsize=calib_tick_size,
                      ha='right', va='top', clip_on=False)
        ax_hist.set_xlabel("Mean predicted value (Predicted Probability)", fontsize=14)
        ax_hist.set_ylabel("Frequency", fontsize=12)
        ax_hist.legend(loc="upper center", fontsize=10, ncol=2)
        ax_hist.grid(True, linestyle=':', alpha=0.4)
        ax_hist.tick_params(axis='x', labelsize=calib_tick_size)
        ax_hist.tick_params(axis='y', labelsize=calib_tick_size)
        ax_hist.spines['top'].set_visible(False)
        ax_hist.spines['right'].set_visible(False)

        plt.tight_layout()
        self.apply_italic_to_microbiome_all_axes(fig)
        plt.savefig(calib_save_path, dpi=600)
        plt.close()

        if save_excel_path:
            os.makedirs(os.path.dirname(save_excel_path) or ".", exist_ok=True)
            with pd.ExcelWriter(save_excel_path) as writer:
                pd.DataFrame(excel_summary_rows).to_excel(writer, index=False, sheet_name="Summary")
                for name, df in excel_bin_tables.items():
                    sheet_name = name.replace("/", "_")[:31]
                    df.to_excel(writer, index=False, sheet_name=sheet_name)

            print(f"  [Output] Calibration Plot 저장 완료 (PNG)")

    def plot_radar(self, radar_metrics, title="Holistic Model Performance Radar", filename_suffix=""):
        """
        [Output] Radar Chart (성능 레이더 차트) — 5대 지표 AUC, Sensitivity, Specificity, Accuracy, Calibration
        """
        save_path = self._check_dir("03_ModelPerformance")
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        base_name = f"Figure_Radar_Performance{suffix}.png"
        radar_save_path = os.path.join(save_path, self._get_filename(base_name))

        categories = [
            'AUC\n(Discrimination)',
            'Sensitivity\n(Patient Finding)',
            'Specificity\n(Avoiding Misdiagnosis)',
            'Accuracy\n(Overall)',
            'Calibration\n(Reliability, 1-Brier)'
        ]
        N = len(categories)
        angles = [n / float(N) * 2 * pi for n in range(N)]
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(12, 8.4), subplot_kw=dict(polar=True))
        color_map = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
        marker_map = {'Set A': '^', 'Set B': 's', 'Set C': 'o'}
        linestyle_map = {'Set A': '-', 'Set B': '--', 'Set C': '-.'}

        def _get_style(mapping, name):
            for key, val in mapping.items():
                if key in name:
                    return val
            return list(mapping.values())[0]

        for name, data in radar_metrics.items():
            values = list(data) + list(data)[:1]
            color = _get_style(color_map, name)
            marker = _get_style(marker_map, name)
            linestyle = _get_style(linestyle_map, name)
            ax.plot(angles, values, linewidth=2, linestyle=linestyle, label=name, color=color, marker=marker)
            ax.fill(angles, values, color=color, alpha=0.15)
            for angle, val in zip(angles[:-1], values[:-1]):
                offset = 0.06
                ha = 'left' if (angle == 0 or angle == 2 * pi) else ('right' if angle == pi else 'center')
                va = 'bottom' if val >= 0.5 else 'top'
                text_y = val + (offset if val < 0.9 else -offset * 1.2)
                ax.text(angle, text_y, f"{val:.2f}", color=color, fontsize=24, fontweight='bold', ha=ha, va=va)

        plt.xticks(angles[:-1], categories, size=24, fontweight='bold')
        ax.tick_params(axis='x', pad=14)
        for label in ax.get_xticklabels():
            label.set_zorder(10)
            label.set_clip_on(False)
        ax.set_rlabel_position(0)
        plt.yticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1.0"], color="grey", size=24)
        plt.ylim(0, 1.05)
        ax.set_xlabel("Metrics", fontsize=24, fontweight='bold')
        ax.set_ylabel("Score", fontsize=24, fontweight='bold')
        plt.title(title, size=24, y=1.1, fontweight='bold')
        plt.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=24)
        plt.tight_layout(rect=[0, 0, 0.85, 1])

        self.apply_italic_to_microbiome(ax)
        plt.savefig(radar_save_path, dpi=1200, bbox_inches='tight')
        svg_path = radar_save_path.replace('.png', '.svg')
        plt.savefig(svg_path, format='svg', bbox_inches='tight')
        plt.close()
        print(f"  [Output] Radar Chart 저장 완료 (PNG + SVG)")
    
    def plot_or_forest_from_excel(self, excel_path, sheet_name=0, clip_threshold=50, filename=None):
        """
        OR 분석 결과 엑셀에서 Forest Plot 생성
        
        Args:
            excel_path: Sarcopenia_Risk_Analysis_Result.xlsx 경로
            sheet_name: 시트 이름 또는 인덱스 (기본: 0)
            clip_threshold: CI upper 클리핑 임계값 (기본: 50)
            filename: 저장할 파일명 (기본: "Forest_Plot_Sarcopenia_Risk.png")
        """
        save_path = self._check_dir("03_ModelPerformance")
        
        try:
            # 엑셀 읽기
            df = pd.read_excel(excel_path, sheet_name=sheet_name)
            
            # 컬럼 매핑 (유연한 매칭)
            col_map = {}
            for col in df.columns:
                col_lower = str(col).lower()
                if 'variable' in col_lower:
                    col_map['Variable'] = col
                elif 'odds' in col_lower or col.strip() == 'OR':
                    col_map['OR'] = col
                elif 'ci_lower' in col_lower or 'lower' in col_lower:
                    col_map['CI_Lower'] = col
                elif 'ci_upper' in col_lower or 'upper' in col_lower:
                    col_map['CI_Upper'] = col
                elif 'p-value' in col_lower or 'p_value' in col_lower or 'pvalue' in col_lower:
                    col_map['P-value'] = col
            
            # 필수 컬럼 확인
            required_keys = ['Variable', 'OR', 'CI_Lower', 'CI_Upper', 'P-value']
            if not all(key in col_map for key in required_keys):
                print(f"  ⚠️ 필수 컬럼을 찾을 수 없습니다.")
                print(f"  실제 컬럼: {list(df.columns)}")
                print(f"  찾은 매핑: {col_map}")
                return
            
            # 표준 컬럼명으로 변경
            df_renamed = df.rename(columns={v: k for k, v in col_map.items()})
            
            # 숫자 변환
            df_renamed['OR_num'] = pd.to_numeric(df_renamed['OR'], errors='coerce')
            df_renamed['CI_Lower_num'] = pd.to_numeric(df_renamed['CI_Lower'], errors='coerce')
            df_renamed['CI_Upper_num'] = pd.to_numeric(df_renamed['CI_Upper'], errors='coerce')
            df_renamed['P-value'] = pd.to_numeric(df_renamed['P-value'], errors='coerce')
            
            # 유효한 데이터만 필터링 + p < 0.05 필터링
            plot_df = df_renamed[
                df_renamed['OR_num'].notna() & 
                df_renamed['CI_Lower_num'].notna() & 
                df_renamed['CI_Upper_num'].notna() &
                (df_renamed['P-value'] < 0.05)
            ].copy()
            
            if len(plot_df) == 0:
                print("  ⚠️ p < 0.05인 유효한 OR 데이터가 없습니다.")
                return
            
            print(f"  ℹ️ p < 0.05 필터링: {len(plot_df)}개 변수 표시 (전체 {len(df_renamed)}개 중)")
            
            # CI upper 클리핑
            plot_df_display = plot_df.copy()
            plot_df_display['CI_Upper_num'] = plot_df_display['CI_Upper_num'].clip(upper=clip_threshold)
            
            # 그래프 크기 설정 (변수 간격 조정)
            n_vars = len(plot_df)
            fig_height = max(10, n_vars * 0.3)  # 0.35 -> 0.3, 최소 높이 10
            fig_width = 18
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            
            # Y축 위치
            y_positions = np.arange(n_vars)[::-1]
            
            # X축 범위 설정 (CI가 모두 들어오도록 여유있게, 왼쪽 더 확대)
            min_or = max(0.01, plot_df_display['CI_Lower_num'].min() * 0.5)  # 왼쪽 더 넓게
            max_or_plot = plot_df_display['CI_Upper_num'].max() * 1.3  # 플롯 영역 (실제 x축 표시)
            # max_or는 xlim에만 사용하여 텍스트 공간 확보
            max_or = min(max_or_plot * 2.0, 100)  # 100 이하로 제한하여 10^2 방지
            
            # P-value 기반 점 크기 계산
            pvals = plot_df_display['P-value'].fillna(1.0).clip(lower=1e-6)
            neglogp = -np.log10(pvals)
            max_neglogp = max(neglogp.max(), 1.0)
            
            # 각 변수 그리기
            for i, (idx, row) in enumerate(plot_df_display.iterrows()):
                or_val = row['OR_num']
                ci_lower = row['CI_Lower_num']
                ci_upper = row['CI_Upper_num']
                y = y_positions[i]
                
                # 클리핑 여부 확인
                original_ci_upper = plot_df.loc[idx, 'CI_Upper_num']
                is_clipped = original_ci_upper > clip_threshold
                
                # 색상 및 크기
                point_color = '#d62728' if or_val >= 1 else '#1f77b4'
                p_val = row['P-value'] if pd.notna(row['P-value']) else 1.0
                p_val = max(p_val, 1e-6)
                size_scale = (-np.log10(p_val)) / max_neglogp
                point_size = 80 + 160 * size_scale
                
                # CI 선
                if is_clipped:
                    ax.plot([ci_lower, ci_upper], [y, y], 
                           color='gray', linewidth=2, alpha=0.7, linestyle='--')
                    ax.annotate('', xy=(ci_upper, y), xytext=(ci_upper-0.5, y),
                               arrowprops=dict(arrowstyle='->', color='red', lw=1.5))
                    # 클리핑된 경우에도 텍스트 표시 안 함
                else:
                    ax.plot([ci_lower, ci_upper], [y, y], 
                           color='gray', linewidth=2, alpha=0.7)
                    # CI 범위 텍스트 제거 (표시 안 함)
                
                # OR 점
                ax.scatter([or_val], [y], 
                          color=point_color, s=point_size, zorder=3, 
                          edgecolors='black', linewidths=0.8)
                
                # 오른쪽에 OR (CI_Lower, CI_Upper) 텍스트 추가
                # 원본 CI_Upper 값 사용 (클리핑 전)
                original_ci_lower = plot_df.loc[idx, 'CI_Lower_num']
                text_str = f"{or_val:.2f} ({original_ci_lower:.2f}, {original_ci_upper:.2f})"
                # 플롯 영역 끝에서 조금 떨어진 곳에 텍스트 배치
                text_x = max_or_plot * 1.15
                ax.text(text_x, y, text_str, 
                       va='center', ha='left', fontsize=24, color='black', clip_on=False)
            
            # OR=1 선
            ax.axvline(x=1, color='#333333', linestyle='--', linewidth=2.0, alpha=0.8)
            
            # Y축 설정
            ax.set_yticks(y_positions)
            _var_labels = [self.format_plot_feature_label(v) for v in plot_df['Variable'].values]
            ax.set_yticklabels(_var_labels, fontsize=24)
            for lbl, raw in zip(ax.get_yticklabels(), plot_df['Variable'].values):
                lbl.set_fontstyle("italic" if self._is_microbiome_label(str(raw)) else "normal")
            
            # X축 설정 (log scale)
            ax.set_xscale('log')
            ax.set_xlabel('Odds ratio (log scale)', fontsize=24, labelpad=10)
            ax.xaxis.get_label().set_clip_on(False)
            ax.set_ylabel('')
            ax.set_xlim([min_or, max_or])
            
            # X축 눈금
            from matplotlib.ticker import FixedLocator, FuncFormatter, LogLocator
            tick_values = [0.1, 0.5, 1, 5, 10, 20, 30, 50]
            tick_values = [v for v in tick_values if min_or <= v <= max_or]
            ax.xaxis.set_major_locator(FixedLocator(tick_values))
            
            def format_func(value, pos=None):
                if value < 1:
                    return f'{value:.1f}'
                elif value == int(value):
                    return f'{int(value)}'
                else:
                    return f'{value:.1f}'
            
            ax.xaxis.set_major_formatter(FuncFormatter(format_func))
            ax.tick_params(axis='x', labelsize=22, direction='out')  # 바깥쪽으로 ticks
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(0.1, 1, 0.1), numticks=100))
            ax.tick_params(axis='x', which='minor', length=3, color='gray', direction='out')
            ax.tick_params(axis='x', which='major', length=5, direction='out')
            
            # 제목
            # ax.set_title('Sarcopenia Risk Factors (Odds Ratios with 95% CI)', 
            #             fontsize=20, pad=15, fontweight='bold')
            
            # 그리드 제거
            ax.grid(False)
            ax.set_axisbelow(True)
            
            # 박스: 아래쪽만 남기고 위, 오른쪽, 왼쪽 제거
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
            ax.spines['left'].set_visible(False)
            ax.spines['bottom'].set_visible(True)
            ax.spines['bottom'].set_linewidth(0.8)
            ax.spines['bottom'].set_color('black')
            
            # 레이아웃 조정 (왼쪽 여백 증가, 오른쪽 여백 적절하게)
            fig.subplots_adjust(left=0.25, right=0.80, top=0.98, bottom=0.10)
            
            # 저장 (fixed_size=True로 설정하여 bbox=None이 되도록)
            if filename is None:
                filename = "Forest_Plot_Sarcopenia_Risk.png"
            filename = self._get_filename(filename)
            
            # Microbiome italic 적용
            fig = plt.gcf()
            self.apply_italic_to_microbiome_all_axes(fig)
            
            # 직접 savefig 사용하여 오른쪽 텍스트 보존
            png_path = os.path.join(save_path, filename)
            svg_path = png_path.replace('.png', '.svg')
            plt.savefig(png_path, dpi=1200, bbox_inches=None, pad_inches=0)
            plt.savefig(svg_path, format='svg', bbox_inches=None, pad_inches=0)
            plt.close()
            
            print(f"  [Output] Forest Plot 저장 완료: {png_path}")
            
        except Exception as e:
            print(f"  ⚠️ Forest Plot 생성 실패: {e}")

    def plot_lasso_stability_frequency(self, stability_df, set_name="", freq_threshold=75, filename_suffix="",
                                       fixed_figsize=None, fixed_margins_in=None):
        # [REVISION] fixed_figsize=(w, h) 인치, fixed_margins_in=(left, right, bottom, top) 인치: Set끼리 그림·축 크기를 같게 저장
        """
        [Output] LASSO Feature Selection Stability Frequency Bar Chart (0-100%)
        stability_df: columns=['Feature', 'Frequency_Pct', 'Mean_Coefficient']
        """
        save_path = self._check_dir("02_FeatureSelection")
        
        df = stability_df.copy()
        # Filter by threshold
        df = df[df['Frequency_Pct'] >= freq_threshold].sort_values(by='Frequency_Pct', ascending=True)
        
        if df.empty:
            print(f"  [Warning] No features met the {freq_threshold}% frequency threshold for {set_name}.")
            return

        # Figure sizing based on number of stable features
        base_fig_height = getattr(self, 'FIG_HEIGHT', 8)
        base_fig_width = getattr(self, 'FIG_WIDTH', 10)
        fig_height = max(base_fig_height, len(df) * 0.3)
        fig_width = max(base_fig_width, fig_height / 0.6)
        fixed_layout = bool(fixed_figsize and fixed_margins_in)  # [REVISION]
        if fixed_layout:
            fig_width, fig_height = fixed_figsize

        fig, ax = plt.subplots(figsize=(fig_width, fig_height))
        
        # [REVISION] LASSO 색: SHAP과 통일. label 1 = normal이므로 계수 < 0 = sarcopenia 쪽(빨강), > 0 = normal 쪽(파랑)
        colors = ['#4A90D9' if coef > 0 else '#FF6B6B' for coef in df['Mean_Coefficient']]
        
        y_positions = np.arange(len(df))
        ax.barh(y_positions, df['Frequency_Pct'], height=0.6, color=colors, edgecolor='#444444', linewidth=0.8)

        # Y-axis feature labels
        if hasattr(self, 'format_plot_feature_label'):
            display_y = [self.format_plot_feature_label(str(n)) for n in df['Feature']]
        else:
            display_y = [str(n) for n in df['Feature']]
            
        ax.set_yticks(y_positions)
        ax.set_yticklabels(display_y, fontsize=10)
        ax.tick_params(axis='y', length=5, width=1, direction='out', labelcolor='black')

        # X-axis settings (0 to 100 percentage)
        ax.set_xlim(0, 105)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.tick_params(axis='x', labelsize=10)
        
        # Threshold line (e.g., 75% or 80%)
        ax.axvline(x=freq_threshold, color='gray', linestyle='--', linewidth=1.2, alpha=0.8)

        ax.grid(True, axis='x', linestyle='--', linewidth=0.7, color='lightgray', alpha=0.7)
        ax.grid(False, axis='y')

        # Title & Labels
        # [REVISION] LASSO stability: 제목 제거
        ax.set_xlabel("Selection Frequency Across Folds (%)", fontsize=11, labelpad=10)

        # Italicize microbiome labels if helper exists
        if hasattr(self, '_is_microbiome_label'):
            for tick_lbl, raw in zip(ax.get_yticklabels(), df['Feature']):
                tick_lbl.set_fontstyle("italic" if self._is_microbiome_label(str(raw)) else "normal")

        # Spines
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_visible(True)
            ax.spines[spine_name].set_linewidth(1.0)
            ax.spines[spine_name].set_color('black')

        if fixed_layout:  # [REVISION] 여백 고정 (tight_layout 대신)
            ml, mr, mb, mt = fixed_margins_in
            fig.subplots_adjust(left=ml / fig_width, right=1 - mr / fig_width, bottom=mb / fig_height, top=1 - mt / fig_height)
        else:
            plt.tight_layout()
        
        # Save figure safely
        suffix = f"_{filename_suffix}" if filename_suffix else ""
        base_name = f"Figure_LASSO_Stability_Freq{suffix}.png"
        
        if hasattr(self, '_get_filename'):
            filename = self._get_filename(base_name)
        else:
            filename = base_name
            
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches=None if fixed_layout else 'tight')  # [REVISION]
            
        plt.close(fig)
        print(f"  [Output] LASSO Stability Frequency plot saved: {os.path.basename(final_path)}")

    # ==========================================
    # 5. CLINICAL VALIDATION & ADVANCED PLOTS
    # ==========================================
    
    def plot_mean_roc_curves(self, oof_data_dict, filename="Figure4_Mean_ROC_Curves.png"):
        """
        [Output] Mean ROC Curves comparing models based on Out-of-Fold (OOF) probabilities.
        oof_data_dict: dict formatted as {'Set A': {'y_true': [...], 'y_prob': [...]}, 'Set C': ...}
        """
        from sklearn.metrics import roc_curve, auc
        import os
        
        save_path = self._check_dir("03_ModelPerformance")
        fig, ax = plt.subplots(figsize=(8, 8))
        
        colors = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
        
        for set_name, data in oof_data_dict.items():
            if data is None or len(data['y_prob']) == 0: continue
            
            # OOF 확률은 P(sarcopenia=0). 엑셀 AUROC와 같이 사건도 class 0.
            fpr, tpr, _ = roc_curve(data['y_true'], data['y_prob'], pos_label=0)
            roc_auc = auc(fpr, tpr)
            
            c = colors.get(set_name, '#333333')
            ax.plot(fpr, tpr, color=c, lw=2.5, label=f'{set_name} (AUC = {roc_auc:.3f})')
            
        ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--')
        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (1 - Specificity)', fontsize=12, labelpad=10)
        ax.set_ylabel('True Positive Rate (Sensitivity)', fontsize=12, labelpad=10)
        ax.set_title('Cross-Validated ROC Curves (OOF Probabilities)', fontsize=14, fontweight='bold', pad=15)
        ax.legend(loc="lower right", fontsize=11, frameon=True, edgecolor='black')
        ax.grid(False)  # [REVISION] ROC: 격자 제거
        # [REVISION] ROC: 축 숫자 축소, 0.0 대신 꼭짓점 대각선 아래에 0 하나만 표시
        from matplotlib.ticker import FixedLocator, FuncFormatter
        roc_ticks = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        roc_fmt = FuncFormatter(lambda v, _: "" if abs(v) < 1e-9 else f"{v:.1f}")
        for axis in (ax.xaxis, ax.yaxis):
            axis.set_major_locator(FixedLocator(roc_ticks))
            axis.set_major_formatter(roc_fmt)
        ax.tick_params(axis='both', labelsize=12)
        ax.text(-0.015, -0.015, "0", transform=ax.transAxes, ha='right', va='top', fontsize=12)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        for spine_name in ('left', 'bottom'):
            ax.spines[spine_name].set_linewidth(1.2)
            
        plt.tight_layout()
        
        # Safe Save
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] ROC Curve saved: {os.path.basename(final_path)}")

    def plot_confusion_matrices(self, oof_data_dict, class_names=["Sarcopenia (0)", "Normal (1)"], filename="Figure5_Confusion_Matrices.png"):
        """
        [Output] Confusion matrices computed at the optimal Youden's J threshold.
        oof_data_dict: dict formatted as {'Set A': {'y_true': [...], 'y_prob': [...]}, ...}
        """
        from sklearn.metrics import roc_curve, confusion_matrix
        import os
        
        save_path = self._check_dir("03_ModelPerformance")
        num_sets = len([k for k, v in oof_data_dict.items() if v is not None])
        if num_sets == 0: return
        
        fig, axes = plt.subplots(1, num_sets, figsize=(5 * num_sets, 5))
        if num_sets == 1: axes = [axes]
        
        idx = 0
        for set_name, data in oof_data_dict.items():
            if data is None or len(data['y_prob']) == 0: continue
            
            y_true = np.array(data['y_true'])
            y_prob = np.array(data['y_prob'])
            
            # Find optimal Youden's J Threshold
            fpr, tpr, thresholds = roc_curve(y_true, y_prob)
            youden_j = tpr - fpr
            optimal_idx = np.argmax(youden_j)
            opt_thresh = thresholds[optimal_idx]
            
            y_pred = (y_prob >= opt_thresh).astype(int)
            cm = confusion_matrix(y_true, y_pred)
            
            ax = axes[idx]
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                        xticklabels=class_names, yticklabels=class_names,
                        annot_kws={"size": 14, "weight": "bold"})
            ax.set_title(f'{set_name}\n(Threshold: {opt_thresh:.3f})', fontsize=12, fontweight='bold', pad=10)
            ax.set_ylabel('True Clinical Diagnosis', fontsize=11)
            ax.set_xlabel('Predicted Risk Class', fontsize=11)
            idx += 1
            
        plt.tight_layout()
        
        # Safe Save
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] Confusion Matrices saved: {os.path.basename(final_path)}")

    def plot_confusion_matrices_from_counts(self, metrics_df, filename="Figure5_Confusion_Matrices.png",
                                            panel_size_in=(3.1, 3.2), compact=False):
        # [REVISION] 글자 크기: panel_size_in = 패널 하나의 (가로, 세로) 인치. compact=True면 눈금 이름을 바깥 행·열에만 두고 class 이름을 두 줄로 쓴다
        """
        Final_Model_Metrics_Average.xlsx의 TP/TN/FP/FN으로 Set × Model 행렬을 각각 그린다.
        엑셀의 양성은 sarcopenia(0): TP=실제 0·예측 0, FN=실제 0·예측 1, FP=실제 1·예측 0, TN=실제 1·예측 1.
        """
        import os
        save_path = self._check_dir("03_ModelPerformance")
        df = metrics_df.copy()
        required = {'Set', 'Model', 'TP', 'TN', 'FP', 'FN'}
        missing = required - set(df.columns)
        if missing:
            print(f"  [Warning] Confusion matrix columns missing: {sorted(missing)}")
            return

        if hasattr(self, '_format_set_name'):
            df['Set'] = df['Set'].apply(self._format_set_name)
        df['Set'] = df['Set'].replace({
            'Set_A (Clinical)': 'Set A', 'Set_B (Microbiome)': 'Set B', 'Set_C (Integrated)': 'Set C',
            'Set_A': 'Set A', 'Set_B': 'Set B', 'Set_C': 'Set C',
        })

        set_order = [s for s in ['Set A', 'Set B', 'Set C'] if s in set(df['Set'])]
        model_order = sorted(df['Model'].dropna().unique().tolist())
        if not set_order or not model_order:
            print("  [Warning] No Set/Model rows for confusion matrices.")
            return

        n_rows, n_cols = len(set_order), len(model_order)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(panel_size_in[0] * n_cols, panel_size_in[1] * n_rows))  # [REVISION]
        axes = np.atleast_2d(axes)
        class_names = ["Sarcopenia (0)", "Normal (1)"]
        if compact:  # [REVISION]
            class_names = ["Sarcopenia\n(0)", "Normal\n(1)"]

        for r, set_name in enumerate(set_order):
            for c, model in enumerate(model_order):
                ax = axes[r, c]
                row = df[(df['Set'] == set_name) & (df['Model'] == model)]
                if row.empty:
                    ax.axis('off')
                    continue
                rec = row.iloc[0]
                tp, fn = int(rec['TP']), int(rec['FN'])
                fp, tn = int(rec['FP']), int(rec['TN'])
                cm = np.array([[tp, fn], [fp, tn]])
                sns.heatmap(
                    cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax,
                    xticklabels=class_names, yticklabels=class_names,
                    annot_kws={"size": 8, "weight": "bold"},  # [REVISION] 칸 안 숫자 11→9→8pt
                )
                thresh = rec['Optimal_Threshold'] if 'Optimal_Threshold' in rec.index else np.nan
                # [REVISION] thr 숫자 표시. inf(Youden 최적점이 첫 임계값)는 '—†'
                if pd.isna(thresh):
                    thr_txt = ""
                elif np.isinf(float(thresh)):
                    thr_txt = "thr —†"
                else:
                    thr_txt = f"thr {float(thresh):.3f}"
                # [REVISION] 모델명은 bold, thr는 일반체
                if compact:
                    if r == 0:
                        ax.set_title(model, fontsize=9, fontweight='bold', pad=14 if thr_txt else 6)
                    else:
                        ax.set_title(" ", fontsize=9, fontweight='bold', pad=14 if thr_txt else 6)
                    if thr_txt:
                        ax.text(0.5, 1.01, thr_txt, transform=ax.transAxes, ha='center', va='bottom',
                                fontsize=8, fontweight='normal', clip_on=False)
                else:
                    ax.set_title(f"{set_name} | {model}", fontsize=9, fontweight='bold', pad=14 if thr_txt else 6)
                    if thr_txt:
                        ax.text(0.5, 1.01, thr_txt, transform=ax.transAxes, ha='center', va='bottom',
                                fontsize=8, fontweight='normal', clip_on=False)
                ax.set_xlabel("Predicted", fontsize=8)
                ax.set_ylabel("True" if c == 0 else "", fontsize=8)
                ax.tick_params(axis='both', labelsize=7)
                if compact:  # [REVISION] 바깥 행·열에만 눈금 이름
                    plt.setp(ax.get_yticklabels(), rotation=0, va='center', multialignment='center')
                    plt.setp(ax.get_xticklabels(), rotation=0, ha='center', multialignment='center')
                    ax.set_xlabel("")
                    # [REVISION] 행 왼쪽 축 이름 자리에 Set 이름 ("True"·"Predicted"는 그림 전체에 한 번씩)
                    ax.set_ylabel(set_name if c == 0 else "", fontsize=10, fontweight='bold')
                    if r < n_rows - 1:
                        ax.set_xticklabels([])
                    if c > 0:
                        ax.set_yticklabels([])

        # [REVISION] 논문 Figure 4: 제목 제거
        if compact:  # [REVISION] "True"·"Predicted"를 패널 묶음 바로 왼쪽·아래에 한 번씩
            from matplotlib.transforms import Bbox
            plt.tight_layout()
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            to_fig = fig.transFigure.inverted()
            outer = Bbox.union([a.get_tightbbox(renderer) for a in axes.flat]).transformed(to_fig)
            panels = Bbox.union([a.get_position() for a in axes.flat])
            gap_x, gap_y = 0.14 / fig.get_figwidth(), 0.06 / fig.get_figheight()
            fig.text(outer.x0 - gap_x, (panels.y0 + panels.y1) / 2, "True", rotation=90,
                     ha='right', va='center', fontsize=9)
            fig.text((panels.x0 + panels.x1) / 2, outer.y0 - gap_y, "Predicted",
                     ha='center', va='top', fontsize=9)
        else:
            plt.tight_layout()

        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(ch for ch in filename if ch not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] Confusion Matrices saved: {os.path.basename(final_path)} ({n_rows * n_cols} panels)")
        # 선택: PAPER_FIGURES_DIR 환경변수가 있으면 논문용 이름으로 복사
        import shutil
        _paper = os.environ.get("PAPER_FIGURES_DIR", "").strip()
        if _paper:
            os.makedirs(_paper, exist_ok=True)
            _dst = os.path.join(_paper, "Fig 4 - confusion matrix.png")
            shutil.copy2(final_path, _dst)
            print(f"  [Output] paper_names: {_dst}")

    def plot_decision_curve_analysis(self, oof_data_dict, filename="Figure6_Decision_Curve_Analysis.png"):
        """
        [Output] Decision Curve Analysis (Net Benefit vs. Threshold Probability).
        """
        import os
        save_path = self._check_dir("03_ModelPerformance")
        fig, ax = plt.subplots(figsize=(8, 6))  # [REVISION] 캔버스 원상복귀
        
        colors = {'Set A': '#6BAED6', 'Set B': '#74C476', 'Set C': '#FB6A4A'}
        pt_arr = np.linspace(0.01, 0.99, 100)
        y_true_ref = None

        # OOF 확률은 P(sarcopenia=0). 기준 이상이면 sarcopenia로 예측하고, 사건도 class 0.
        for set_name, data in oof_data_dict.items():
            if data is None or len(data['y_prob']) == 0: continue

            y_true = np.asarray(data['y_true'])
            y_prob = np.asarray(data['y_prob'])
            y_true_ref = y_true
            nb_df = self._dca_net_benefit(y_true, y_prob, pt_arr)

            c = colors.get(set_name, '#333333')
            ax.plot(nb_df['Threshold'], nb_df['Net_Benefit'], color=c, lw=2, label=f'{set_name}')

        if y_true_ref is not None:
            y_all = np.ones_like(y_true_ref, dtype=float)
            treat_all = self._dca_net_benefit(y_true_ref, y_all, pt_arr)
            ax.plot(treat_all['Threshold'], treat_all['Net_Benefit'], color='black', lw=1.5, linestyle=':', label='Treat All')
            prevalence = float(np.mean(y_true_ref == 0))
        else:
            prevalence = 0.5

        ax.axhline(0, color='black', lw=1.5, linestyle='-', label='Treat None')

        ax.set_xlim([0.0, 1.0])
        y_top = max(0.5, prevalence + 0.1)
        ax.set_ylim([-0.3, y_top])
        # [REVISION] y축 -0.3 눈금 라벨은 표시하지 않음 (범위는 유지)
        ax.set_yticks([t for t in [-0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4, 0.5] if t <= y_top + 1e-9])
        # [REVISION] 축 제목: FONT_SCALE(1.8) 후 ≈14pt
        _dca_axis_label_fs = 14.0 / 1.8
        ax.set_xlabel('Threshold Probability', fontsize=_dca_axis_label_fs, labelpad=10)
        ax.set_ylabel('Net Benefit', fontsize=_dca_axis_label_fs, labelpad=10)
        ax.tick_params(axis='both', labelsize=8)  # [REVISION] DCA: 축 눈금 숫자만 축소
        # [REVISION] 논문 Figure 5A: 제목 제거. 범례 fontsize 7
        ax.legend(loc="upper right", fontsize=7, frameon=True, edgecolor='black')
        ax.grid(False)  # [REVISION] DCA: 격자 제거
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        # Safe Save
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] DCA saved: {os.path.basename(final_path)}")

    def plot_nri_summary(self, nri_df, filename="Figure7_NRI_Summary.png"):
        """
        [Output] NRI Breakdown Bar Chart (Events vs Non-Events Reclassified)
        nri_df expects standard rows representing NRI components.
        """
        import os
        save_path = self._check_dir("03_ModelPerformance")
        
        # Ensure correct column targeting (adapt names based on your Excel sheet's exact structure)
        # Assumes df has 'Component' and 'Value' columns for the breakdown
        if 'Component' not in nri_df.columns or 'Value' not in nri_df.columns:
            print("  [Warning] NRI Dataframe requires 'Component' and 'Value' columns. Skipping plot.")
            return
            
        fig, ax = plt.subplots(figsize=(6, 4))
        
        colors = ['#4ECDC4' if val > 0 else '#FF6B6B' for val in nri_df['Value']]
        sns.barplot(data=nri_df, x='Value', y='Component', palette=colors, ax=ax, edgecolor='black', linewidth=1)
        
        ax.axvline(0, color='black', lw=1.2, linestyle='-')
        ax.set_xlabel('Reclassification Improvement', fontsize=11, labelpad=10)
        ax.set_ylabel('')
        ax.set_title('Net Reclassification Improvement (Set C vs. Set A)', fontsize=12, fontweight='bold', pad=15)
        
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='x', linestyle='--', alpha=0.6)
        
        plt.tight_layout()
        
        # Safe Save
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] NRI Summary saved: {os.path.basename(final_path)}")

    def plot_nri_comparisons(self, stat_df, filename="Figure7_NRI_Summary.png"):
        """
        Best_Model_NRI 시트의 비교(A vs C, B vs C, A vs B)를 한 그림에 나란히 그린다.
        막대 = NRI, 오차막대 = bootstrap 95% CI (CI 문자열 "[lo, hi]"가 있을 때).
        """
        import os
        import re as _re
        save_path = self._check_dir("03_ModelPerformance")

        components = [
            ('Total NRI', 'Total_NRI', 'Total_NRI_95CI'),
            ('Event NRI (Sarcopenia)', 'Event_NRI', 'Event_NRI_95CI'),
            ('Non-Event NRI (Normal)', 'Non-Event_NRI', 'Non-Event_NRI_95CI'),
        ]

        def _parse_ci(text):
            nums = _re.findall(r'-?\d+\.?\d*', str(text))
            return (float(nums[0]), float(nums[1])) if len(nums) >= 2 else None

        n = len(stat_df)
        if n == 0:
            print("  [Warning] No NRI rows to plot.")
            return

        all_vals = []
        for _, row in stat_df.iterrows():
            for _, val_col, ci_col in components:
                all_vals.append(float(row[val_col]))
                ci = _parse_ci(row.get(ci_col, ''))
                if ci:
                    all_vals.extend(ci)
        lim = max(0.5, max(abs(v) for v in all_vals) * 1.35)

        fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 5.8), sharey=True)  # [REVISION] 캔버스 원상복귀
        axes = np.atleast_1d(axes)
        y_pos = np.arange(len(components))

        for ax, (_, row) in zip(axes, stat_df.iterrows()):
            values = [float(row[val_col]) for _, val_col, _ in components]
            colors = ['#4ECDC4' if v > 0 else '#FF6B6B' for v in values]
            ax.barh(y_pos, values, color=colors, edgecolor='black', linewidth=1, height=0.6)

            for i, (_, _, ci_col) in enumerate(components):
                ci = _parse_ci(row.get(ci_col, ''))
                if ci:
                    ax.errorbar(values[i], y_pos[i], xerr=[[values[i] - ci[0]], [ci[1] - values[i]]],
                                fmt='none', ecolor='#222222', elinewidth=1.1, capsize=4)
                gap = lim * 0.03
                if values[i] >= 0:
                    ax.text((ci[1] if ci else values[i]) + gap, y_pos[i], f"{values[i]:.3f}", va='center', ha='left', fontsize=10)
                else:
                    ax.text((ci[0] if ci else values[i]) - gap, y_pos[i], f"{values[i]:.3f}", va='center', ha='right', fontsize=10)

            base_model = str(row.get('Baseline_Model', '')).split(' (')[-1].split(' - ')[0]
            new_model = str(row.get('New_Model', '')).split(' (')[-1].split(' - ')[0]
            ax.set_title(f"{row.get('Comparison', '')}\n{base_model} → {new_model}", fontsize=12, fontweight='bold',
                         pad=36)  # [REVISION] 제목과 그래프 사이 간격
            ax.axvline(0, color='black', lw=1.2)
            ax.set_xlim(-lim, lim)
            ax.set_xlabel('')
            ax.tick_params(axis='x', labelsize=10)
            ax.grid(True, axis='x', linestyle='--', alpha=0.6)
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)

        axes[0].set_yticks(y_pos)
        axes[0].set_yticklabels([label for label, _, _ in components], fontsize=11)
        axes[0].invert_yaxis()
        # [REVISION] 논문 Figure 5B: 전체 제목 제거. x축 이름은 가운데 패널 아래에 한 번
        from matplotlib.text import Annotation
        fig.tight_layout()
        fig.add_artist(Annotation('Reclassification Improvement', xy=(0.5, 0), xycoords=axes[n // 2].transAxes,
                                  xytext=(0, -26), textcoords='offset points',
                                  ha='center', va='top', fontsize=11))

        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] NRI Comparisons saved: {os.path.basename(final_path)}")

    def _format_shap_feature_ticks(self, ax):
        """[REVISION] SHAP y축: 미생물 변수는 접두(B.Bai. 등)를 뺀 학명으로 바꾸고 이탤릭, 나머지는 그대로."""
        ax.figure.canvas.draw()
        labels = ax.get_yticklabels()
        raw_names = [lbl.get_text() for lbl in labels]
        fontsize = labels[0].get_fontsize() if labels else 10
        ax.set_yticks(ax.get_yticks())
        ax.set_yticklabels([self.format_plot_feature_label(n) for n in raw_names], fontsize=fontsize)
        for lbl, raw in zip(ax.get_yticklabels(), raw_names):
            lbl.set_fontstyle('italic' if self._is_microbiome_label(raw) else 'normal')

    def plot_shap_from_excel(self, excel_path, max_display=20, summary_figsize=None, bar_figsize=None):
        # [REVISION] summary_figsize / bar_figsize=(가로, 세로) 인치: 변수 개수와 상관없이 캔버스 고정
        """
        main_p_revisionver.py가 저장한 SHAP_Values_{Set}_{Model}.xlsx로 summary(beeswarm)와 평균 |SHAP| 막대그래프를 그린다.
        SHAP은 class 0 (Sarcopenia) 기준: 양수 = 근감소증 쪽으로 기여.
        """
        save_path = self._check_dir("03_ModelPerformance")
        shap_df = pd.read_excel(excel_path, sheet_name='SHAP_Values', index_col=0)
        feat_df = pd.read_excel(excel_path, sheet_name='Feature_Values', index_col=0)[shap_df.columns]
        mean_df = pd.read_excel(excel_path, sheet_name='Mean_Abs_SHAP')
        info = pd.read_excel(excel_path, sheet_name='Info').iloc[0]
        set_label = str(info.get('Set', ''))
        model_label = str(info.get('Model', ''))
        tag = os.path.splitext(os.path.basename(excel_path))[0].replace('SHAP_Values_', '')

        # [REVISION] summary만 세로를 키워 점 행 간격↑ (가로는 그대로 → Word 7pt 유지)
        _sz = summary_figsize or (10, max(5, 0.4 * min(max_display, shap_df.shape[1]) + 2))
        shap.summary_plot(shap_df.values, feat_df, max_display=max_display, show=False, plot_size=list(_sz))
        fig = plt.gcf()
        fig.set_size_inches(*_sz)
        ax = plt.gca()
        ax.set_xlabel('SHAP value', fontsize=11)  # [REVISION] (positive = toward sarcopenia) 제거
        # [REVISION] SHAP summary: 제목 제거, 행별 점선(shap 기본 #cccccc)을 진하게
        from matplotlib.colors import to_hex
        for line in ax.get_lines():
            if to_hex(line.get_color()) == '#cccccc':
                line.set_color('#7F7F7F')
                line.set_linewidth(0.9)
        self._format_shap_feature_ticks(ax)  # [REVISION] 미생물: 짧은 학명 + 이탤릭
        summary_name = self._get_filename(f"SHAP_Summary_{tag}.png")
        fig.savefig(os.path.join(save_path, summary_name), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] SHAP Summary saved: {summary_name}")

        top = mean_df.sort_values('Mean_Abs_SHAP', ascending=False).head(max_display).iloc[::-1]
        direction = {f: feat_df[f].astype(float).corr(shap_df[f].astype(float), method='spearman')
                     if feat_df[f].std() > 0 and shap_df[f].std() > 0 else 0.0
                     for f in top['Feature']}
        colors = ['#FF6B6B' if direction[f] > 0 else '#4A90D9' for f in top['Feature']]
        fig, ax = plt.subplots(figsize=(bar_figsize or (9, max(4, 0.35 * len(top) + 1.5))))  # [REVISION]
        ax.barh(top['Feature'], top['Mean_Abs_SHAP'], color=colors, edgecolor='black', linewidth=0.6)
        ax.set_xlabel('Mean |SHAP value|', fontsize=11)
        ax.tick_params(axis='y', labelsize=10)
        ax.tick_params(axis='x', labelsize=10)
        self._format_shap_feature_ticks(ax)  # [REVISION] 미생물: 짧은 학명 + 이탤릭
        # [REVISION] SHAP bar: 제목·범례 제거 (빨강 = sarcopenia, 파랑 = normal은 본문/caption)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.grid(True, axis='x', linestyle='--', alpha=0.5)
        fig.tight_layout()
        bar_name = self._get_filename(f"SHAP_Bar_{tag}.png")
        fig.savefig(os.path.join(save_path, bar_name), dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] SHAP Bar saved: {bar_name}")

    def plot_spearman_correlation_heatmap(self, data_df, feature_names, target_col="DH", filename="Figure8_Spearman_DH.png"):
        """
        [Output] 1D Heatmap showing Spearman Correlation of Top LASSO Features vs Target (Dominant Handgrip).
        """
        import os
        from scipy.stats import spearmanr
        
        save_path = self._check_dir("02_FeatureSelection")
        
        # Intersect available columns
        available_features = [f for f in feature_names if f in data_df.columns]
        if target_col not in data_df.columns or len(available_features) == 0:
            print(f"  [Warning] Correlation targets missing in data. Check target_col='{target_col}' or feature names.")
            return

        corrs = []
        p_vals = []
        display_names = []
        for feat in available_features:
            coef, p = spearmanr(data_df[feat].fillna(data_df[feat].median()), data_df[target_col].dropna())
            corrs.append(coef)
            p_vals.append(p)
            
            # Use formatter if available
            name = self.format_plot_feature_label(feat) if hasattr(self, 'format_plot_feature_label') else feat
            if p < 0.05: name += "*"
            if p < 0.01: name += "*"
            if p < 0.001: name += "*"
            display_names.append(name)
            
        corr_df = pd.DataFrame({'Correlation': corrs}, index=display_names)
        
        # Sort by magnitude of correlation
        corr_df['Abs'] = corr_df['Correlation'].abs()
        corr_df = corr_df.sort_values(by='Abs', ascending=False).drop(columns=['Abs'])

        fig_height = max(4, len(corr_df) * 0.4)
        fig, ax = plt.subplots(figsize=(3, fig_height))
        
        sns.heatmap(corr_df, annot=True, fmt=".2f", cmap="coolwarm", center=0,
                    cbar_kws={'label': "Spearman's ρ"}, ax=ax, vmin=-0.6, vmax=0.6,
                    annot_kws={"size": 10})
                    
        ax.set_title(f'Correlation with {target_col}\n(* p<0.05, ** p<0.01)', fontsize=11, fontweight='bold', pad=15)
        ax.tick_params(axis='y', rotation=0, labelsize=10)
        ax.tick_params(axis='x', bottom=False, labelbottom=False)
        
        plt.tight_layout()
        
        # Safe Save
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(c for c in filename if c not in '<>:"/\\|?*\n\r').strip())
        with open(final_path, 'wb') as f:
            fig.savefig(f, format='png', dpi=300, bbox_inches='tight')
        plt.close(fig)
        print(f"  [Output] Spearman Heatmap saved: {os.path.basename(final_path)}")

    def plot_spearman_results_from_excel(self, excel_path, filename="Figure8_Spearman_DH.png"):
        """[REVISION] cluster spearman: 저장된 rho와 부트스트랩 p로 DH 상관 히트맵을 그린다."""
        import os
        if not os.path.isfile(excel_path):
            print(f"  [Warning] Spearman excel not found: {excel_path}")
            return
        df = pd.read_excel(excel_path)
        needed = {'Variable_1', 'Variable_2', 'Spearman_Rho', 'P-value'}
        if not needed.issubset(df.columns):
            print(f"  [Warning] Spearman excel is missing columns: {sorted(needed - set(df.columns))}")
            return

        rho = df.pivot(index='Variable_1', columns='Variable_2', values='Spearman_Rho').astype(float)
        pvals = df.pivot(index='Variable_1', columns='Variable_2', values='P-value').astype(float)
        order = rho.abs().iloc[0].sort_values(ascending=False).index if len(rho.index) else rho.columns
        rho = rho[order]
        pvals = pvals[order]

        def _star(p):
            if pd.isna(p):
                return ""
            if p < 0.001:
                return "***"
            if p < 0.01:
                return "**"
            if p < 0.05:
                return "*"
            return ""

        annot = pd.DataFrame(index=rho.index, columns=rho.columns, dtype=object)
        for r in rho.index:
            for c in rho.columns:
                annot.loc[r, c] = f"{rho.loc[r, c]:.2f}{_star(pvals.loc[r, c])}"

        save_path = self._check_dir("02_FeatureSelection")
        fig_width = max(8, len(rho.columns) * 0.85)
        fig, ax = plt.subplots(figsize=(fig_width, 2.8))
        sns.heatmap(
            rho, annot=annot, fmt="", cmap="coolwarm", center=0, vmin=-1, vmax=1,
            linewidths=0.4, linecolor="gray", cbar_kws={"label": "Spearman Rho"}, ax=ax,
        )
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.set_xticklabels(
            [self.format_plot_feature_label(c) if hasattr(self, "format_plot_feature_label") else c for c in rho.columns],
            rotation=45, ha="right", fontsize=10,
        )
        for label, raw in zip(ax.get_xticklabels(), rho.columns):
            label.set_fontstyle("italic" if self._is_microbiome_label(str(raw)) else "normal")
        ax.tick_params(axis="y", rotation=0, labelsize=10)
        plt.tight_layout()
        safe_path = os.path.normpath(str(save_path).strip())
        os.makedirs(safe_path, exist_ok=True)
        final_path = os.path.join(safe_path, "".join(ch for ch in filename if ch not in '<>:"/\\|?*\n\r').strip())
        fig.savefig(final_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        print(f"  [Output] Spearman heatmap from excel saved: {os.path.basename(final_path)}")