"""
Etapa 6 — Avaliação unificada no conjunto de teste (R3, R4, R5),
decomposição sistemática de erros, análise estratificada (escala, BI-RADS,
aparelho e histologia) e geração das figuras prontas para o artigo da SBC.
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image

from metrics_utils import (
    compute_iou_matrix,
    evaluate_at_threshold,
    evaluate_detection_suite,
    select_threshold_on_val,
)


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "busbra_splits.csv"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
EVAL_DIR = PROJECT_ROOT / "outputs" / "evaluation"
FIG_DIR = EVAL_DIR / "figures"

SEEDS = [42, 123, 2026]
NEURAL_MODELS = [
    ("fasterrcnn_frozen", "Faster R-CNN\n(Congelado - R5)"),
    ("yolo11s", "YOLO11s\n(1-Est. Anchor-Free)"),
    ("ssd300_vgg16", "SSD300-VGG16\n(1-Est. Clássico)"),
    ("fasterrcnn_ft", "Faster R-CNN\n(Fine-Tuning)"),
]
SHORT_LABELS = {
    "otsu_baseline": "Otsu (Baseline Clássica)",
    "fasterrcnn_frozen": "FRCNN Cong.",
    "yolo11s": "YOLO11s",
    "ssd300_vgg16": "SSD300-VGG16",
    "fasterrcnn_ft": "FRCNN FT",
}
LONG_LABELS = {
    "otsu_baseline": "Otsu (Baseline Clássica)",
    "fasterrcnn_frozen": "Faster R-CNN (Congelado)",
    "yolo11s": "YOLO11s",
    "ssd300_vgg16": "SSD300-VGG16",
    "fasterrcnn_ft": "Faster R-CNN (Fine-Tuning)",
}

plt.rcParams.update({
    "font.size": 9.2,
    "axes.titlesize": 10.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.2,
    "xtick.labelsize": 8.6,
    "ytick.labelsize": 8.6,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def build_gt_dict(df: pd.DataFrame) -> dict:
    gt = {}
    for _, row in df.iterrows():
        gt[row["ID"]] = {
            "boxes": [[float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]],
            "labels": [int(row["class_id"])],
        }
    return gt


def mean_std(vals):
    arr = np.asarray(vals, dtype=np.float64)
    arr = arr[~np.isnan(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    if len(arr) == 1:
        return float(arr[0]), 0.0
    return float(np.mean(arr)), float(np.std(arr, ddof=1))


def decompose_errors_per_image(df_split: pd.DataFrame, pred_by_id: dict, conf_thr: float) -> pd.DataFrame:
    """
    Como cada imagem do BUS-BRA contém exatamente 1 lesão (benign=0 ou malignant=1),
    classifica o desfecho de cada imagem no limiar operacional em 5 categorias mutuamente exclusivas:
      - TP_clean         : IoU>=0.50 com classe correta e SEM caixa conflitante da classe oposta
      - TP_dual_conflict : IoU>=0.50 com classe correta E também caixa da classe oposta (IoU>=0.50)
      - CLS_error        : IoU>=0.50 apenas com a classe ERRADA (localizou mas trocou benigno<->maligno)
      - LOC_error        : 0.10 <= max_IoU < 0.50 (erro de localização, sem acerto >=0.50)
      - MISS_fn          : max_IoU < 0.10 ou nenhuma detecção acima do limiar (lesão perdida)
    Também contabiliza falsos positivos puros de fundo (caixas acima do limiar com IoU < 0.10).
    """
    rows = []
    for _, row in df_split.iterrows():
        img_id = row["ID"]
        gt_box = np.array([[float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]])
        gt_cls = int(row["class_id"])

        pred = pred_by_id.get(img_id, {"boxes": [], "scores": [], "labels": []})
        p_boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)
        p_scores = np.asarray(pred["scores"], dtype=np.float64)
        p_labels = np.asarray(pred["labels"], dtype=np.int64)

        keep = p_scores >= conf_thr
        p_boxes, p_scores, p_labels = p_boxes[keep], p_scores[keep], p_labels[keep]

        if len(p_boxes) == 0:
            outcome = "MISS_fn"
            max_iou = 0.0
            bg_fps = 0
            top_pred_cls = -1
            top_pred_score = 0.0
        else:
            ious = compute_iou_matrix(p_boxes, gt_box)[:, 0]
            max_iou = float(ious.max())
            bg_fps = int((ious < 0.10).sum())
            best_idx = int(np.argmax(p_scores))
            top_pred_cls = int(p_labels[best_idx])
            top_pred_score = float(p_scores[best_idx])

            correct_hits = np.any((ious >= 0.50) & (p_labels == gt_cls))
            wrong_hits = np.any((ious >= 0.50) & (p_labels != gt_cls))

            if correct_hits and not wrong_hits:
                outcome = "TP_clean"
            elif correct_hits and wrong_hits:
                outcome = "TP_dual_conflict"
            elif wrong_hits:
                outcome = "CLS_error"
            elif max_iou >= 0.10:
                outcome = "LOC_error"
            else:
                outcome = "MISS_fn"

        rows.append({
            "ID": img_id,
            "Case": int(row["Case"]),
            "Pathology": row["Pathology"],
            "class_id": gt_cls,
            "BIRADS": int(row["BIRADS"]),
            "Device": row["Device"],
            "device_group": row["device_group"],
            "scale_bin": row["scale_bin"],
            "Histology": row["Histology"],
            "mask_area_ratio": float(row["mask_area_ratio"]),
            "outcome": outcome,
            "max_iou": max_iou,
            "bg_fps": bg_fps,
            "n_preds_kept": int(len(p_boxes)),
            "top_pred_cls": top_pred_cls,
            "top_pred_score": top_pred_score,
        })
    return pd.DataFrame(rows)


def make_figures(
    summary_df: pd.DataFrame,
    seed_records: dict,
    err_df_all: pd.DataFrame,
    strat_df: pd.DataFrame,
    test_df: pd.DataFrame,
    preds_cache: dict,
    val_thresholds: dict,
):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    palette = {
        "fasterrcnn_frozen": "#72B7B2",
        "yolo11s": "#F58518",
        "ssd300_vgg16": "#54A24B",
        "fasterrcnn_ft": "#4C78A8",
    }

    # --- FIGURA 2A: Comparação principal no teste (largura total SBC, fontes grandes) ---
    fig, ax1 = plt.subplots(1, 1, figsize=(6.4, 2.9), dpi=300)

    metrics_to_plot = [
        ("mAP50", "mAP@0.50"),
        ("mAP50_95", "mAP@0.50:0.95"),
        ("AP50_benign", "AP50 (Benigno)"),
        ("AP50_malignant", "AP50 (Maligno)"),
    ]
    x = np.arange(len(metrics_to_plot))
    width = 0.195
    for idx, (m_key, _) in enumerate(NEURAL_MODELS):
        row = summary_df[summary_df["model"] == m_key].iloc[0]
        means = [row[f"{k}_mean"] for k, _ in metrics_to_plot]
        stds = [row[f"{k}_std"] for k, _ in metrics_to_plot]
        offset = (idx - 1.5) * width
        bars = ax1.bar(
            x + offset, means, width, yerr=stds, capsize=3.0,
            label=SHORT_LABELS[m_key], color=palette[m_key], edgecolor="black", linewidth=0.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"}
        )
        for b, mu, sd in zip(bars, means, stds):
            val_txt = f"{mu:.2f}".replace(".", ",")
            ax1.text(
                b.get_x() + b.get_width() / 2, mu + sd + 0.018, val_txt,
                ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#111111"
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in metrics_to_plot], fontsize=9.0, fontweight="bold")
    ax1.set_ylim(0.0, 1.09)
    ax1.set_ylabel("Pontuação no Teste")
    ax1.set_title("Desempenho no Conjunto de Teste (Média ± DP, 3 sementes)", pad=22)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=True,
               facecolor="white", columnspacing=1.0, handletextpad=0.4, fontsize=8.4)
    ax1.grid(axis="x", visible=False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2a_main_metrics.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURA 2B: Trade-off Velocidade (FPS) x Precisão (figura independente) ---
    fig, ax2 = plt.subplots(1, 1, figsize=(6.4, 2.85), dpi=300)
    label_offsets = {
        "fasterrcnn_ft": (8, 7, "left"),
        "fasterrcnn_frozen": (8, -14, "left"),
        "yolo11s": (0, 11, "center"),
        "ssd300_vgg16": (-8, 8, "right"),
    }
    for m_key, _ in NEURAL_MODELS:
        row = summary_df[summary_df["model"] == m_key].iloc[0]
        fps_m, fps_s = row["test_fps_mean"], row["test_fps_std"]
        m50_m, m50_s = row["mAP50_mean"], row["mAP50_std"]
        m95_m, m95_s = row["mAP50_95_mean"], row["mAP50_95_std"]

        ax2.errorbar(
            fps_m, m50_m, xerr=fps_s, yerr=m50_s, fmt="o", markersize=8.5, capsize=3.5, lw=1.4,
            color=palette[m_key], ecolor=palette[m_key], markeredgecolor="#111111", markeredgewidth=0.6
        )
        ax2.errorbar(
            fps_m, m95_m, xerr=fps_s, yerr=m95_s, fmt="s", markersize=7.2, capsize=3.0, lw=1.2,
            color=palette[m_key], ecolor=palette[m_key], alpha=0.65, markeredgecolor="#111111", markeredgewidth=0.5
        )
        ax2.plot([fps_m, fps_m], [m95_m, m50_m], linestyle=":", lw=1.3, color=palette[m_key], alpha=0.7)

        dx, dy, ha = label_offsets[m_key]
        ax2.annotate(
            LONG_LABELS[m_key], (fps_m, m50_m), xytext=(dx, dy), textcoords="offset points",
            fontsize=8.6, fontweight="bold", ha=ha, color="#111111",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.8)
        )

    from matplotlib.lines import Line2D
    shape_handles = [
        Line2D([0], [0], marker="o", color="#333333", linestyle="None", markersize=7.5, label="mAP@0.50 (círculo)"),
        Line2D([0], [0], marker="s", color="#333333", linestyle="None", markersize=6.8, alpha=0.65, label="mAP@0.50:0.95 (quadrado)"),
    ]
    ax2.legend(handles=shape_handles, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2,
               frameon=True, facecolor="white", framealpha=0.95, fontsize=8.4)
    ax2.set_xlabel("Velocidade de Inferência na RTX 3060 Ti (FPS, batch = 1)")
    ax2.set_ylabel("mAP no Teste")
    ax2.set_xlim(14, 98)
    ax2.set_ylim(0.44, 0.93)
    ax2.set_title("Compromisso Velocidade × Precisão (1-Estágio vs. 2-Estágios)", pad=22)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig2b_tradeoff_fps_map.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURA 3: Decomposição de erros (EMPILHADA 2x1 — barras 2,5x mais largas!) ---
    outcomes_order = ["TP_clean", "TP_dual_conflict", "CLS_error", "LOC_error", "MISS_fn"]
    outcome_labels = {
        "TP_clean": "Acerto limpo (TP)",
        "TP_dual_conflict": "Dupla conflitante (B+M)",
        "CLS_error": "Erro de classe (B↔M)",
        "LOC_error": "Erro de loc. (0,1≤IoU<0,5)",
        "MISS_fn": "Lesão perdida (FN)",
    }
    outcome_colors = {
        "TP_clean": "#2E7D32",
        "TP_dual_conflict": "#F9A825",
        "CLS_error": "#E53935",
        "LOC_error": "#8E24AA",
        "MISS_fn": "#455A64",
    }

    fig, axes = plt.subplots(2, 1, figsize=(6.5, 3.75), sharex=True, dpi=300)
    for ax, pat, pat_title in zip(axes, ["benign", "malignant"], ["(a) Lesões Benignas (n = 194)", "(b) Lesões Malignas (n = 93)"]):
        sub_p = err_df_all[err_df_all["Pathology"] == pat]
        y_pos = np.arange(len(NEURAL_MODELS))
        lefts = np.zeros(len(NEURAL_MODELS))

        for oc in outcomes_order:
            pcts = []
            for m_key, _ in NEURAL_MODELS:
                seed_pcts = []
                for s in SEEDS:
                    ss = sub_p[(sub_p["model"] == m_key) & (sub_p["seed"] == s)]
                    seed_pcts.append(100.0 * (ss["outcome"] == oc).mean())
                pcts.append(np.mean(seed_pcts))
            pcts = np.array(pcts)
            ax.barh(y_pos, pcts, left=lefts, height=0.62, label=outcome_labels[oc],
                    color=outcome_colors[oc], edgecolor="white", linewidth=0.8)
            for yi, val, lft in zip(y_pos, pcts, lefts):
                if val >= 6.0:
                    txt_color = "white" if oc != "TP_dual_conflict" else "#111111"
                    val_txt = f"{val:.1f}%".replace(".", ",")
                    ax.text(lft + val / 2, yi, val_txt, ha="center", va="center",
                            fontsize=8.2, fontweight="bold", color=txt_color)
            lefts += pcts

        ax.set_yticks(y_pos)
        ax.set_yticklabels([SHORT_LABELS[m] for m, _ in NEURAL_MODELS], fontsize=8.8, fontweight="bold")
        ax.set_xlim(0, 100)
        ax.set_title(pat_title, loc="left", fontsize=9.6, pad=4)
        ax.grid(axis="y", visible=False)

    axes[1].set_xlabel("Proporção das imagens de teste (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3,
               frameon=True, facecolor="white", fontsize=8.2, columnspacing=0.9, handletextpad=0.4)
    plt.tight_layout(rect=[0, 0, 1, 0.90], h_pad=0.8)
    plt.savefig(FIG_DIR / "fig3_error_decomposition.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURA 4A: Estratificação por Escala e Aparelho (DESAGRUPADA em 1x2, fontes grandes) ---
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.95), dpi=300)

    scale_order = [("small", "Pequena\n(≤4,0%)"), ("medium", "Média\n(4,0–9,6%)"), ("large", "Grande\n(>9,6%)")]
    xs = np.arange(len(scale_order))
    w = 0.195
    for idx, (m_key, _) in enumerate(NEURAL_MODELS):
        means, stds = [], []
        for s_code, _ in scale_order:
            r = strat_df[(strat_df["model"] == m_key) & (strat_df["group_type"] == "scale_bin") & (strat_df["group_value"] == s_code)].iloc[0]
            means.append(r["mAP50_mean"])
            stds.append(r["mAP50_std"])
        axes[0].bar(xs + (idx - 1.5) * w, means, w, yerr=stds, capsize=2.6,
                    label=SHORT_LABELS[m_key], color=palette[m_key], edgecolor="black", linewidth=0.45,
                    error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
    axes[0].set_xticks(xs)
    axes[0].set_xticklabels([l for _, l in scale_order], fontsize=8.4)
    axes[0].set_ylim(0.40, 1.02)
    axes[0].set_ylabel("mAP@0.50 (Média ± DP)")
    axes[0].set_title("(a) Desempenho por Escala")
    axes[0].grid(axis="x", visible=False)

    dev_order = [
        ("GE Logiq 5", "GE Logiq 5\n(n=125)"),
        ("GE Logiq 7", "GE Logiq 7\n(n=137)"),
        ("Toshiba + U-Systems", "Tosh.+U-Sys.\n(n=25)"),
    ]
    xd = np.arange(len(dev_order))
    for idx, (m_key, _) in enumerate(NEURAL_MODELS):
        means, stds = [], []
        for d_code, _ in dev_order:
            r = strat_df[(strat_df["model"] == m_key) & (strat_df["group_type"] == "device_group") & (strat_df["group_value"] == d_code)].iloc[0]
            means.append(r["mAP50_mean"])
            stds.append(r["mAP50_std"])
        axes[1].bar(xd + (idx - 1.5) * w, means, w, yerr=stds, capsize=2.6,
                    label=SHORT_LABELS[m_key], color=palette[m_key], edgecolor="black", linewidth=0.45,
                    error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
    axes[1].set_xticks(xd)
    axes[1].set_xticklabels([l for _, l in dev_order], fontsize=8.4)
    axes[1].set_ylim(0.40, 1.02)
    axes[1].set_title("(b) Desempenho por Aparelho")
    axes[1].grid(axis="x", visible=False)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=4,
               frameon=True, facecolor="white", fontsize=8.4, columnspacing=1.0, handletextpad=0.4)
    plt.tight_layout(rect=[0, 0, 1, 0.91], w_pad=1.0)
    plt.savefig(FIG_DIR / "fig4a_stratified_scale_device.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURA 4B: Acerto Limpo por Categoria BI-RADS (figura dedicada, valores nas barras) ---
    fig, ax = plt.subplots(1, 1, figsize=(6.4, 2.65), dpi=300)
    birads_order = ["2", "3", "4", "5"]
    birads_lbls = ["BI-RADS 2\n(n=70; 70B/0M)", "BI-RADS 3\n(n=73; 68B/5M)", "BI-RADS 4\n(n=123; 56B/67M)", "BI-RADS 5\n(n=21; 0B/21M)"]
    xb = np.arange(len(birads_order))
    wb = 0.195
    for idx, (m_key, _) in enumerate(NEURAL_MODELS):
        means, stds = [], []
        for b_code in birads_order:
            r = strat_df[(strat_df["model"] == m_key) & (strat_df["group_type"] == "BIRADS") & (strat_df["group_value"] == b_code)].iloc[0]
            means.append(100.0 * r["tp_clean_rate_mean"])
            stds.append(100.0 * r["tp_clean_rate_std"])
        bars = ax.bar(xb + (idx - 1.5) * wb, means, wb, yerr=stds, capsize=2.8,
                      label=SHORT_LABELS[m_key], color=palette[m_key], edgecolor="black", linewidth=0.45,
                      error_kw={"elinewidth": 0.9, "ecolor": "#222222"})
        for b, mu, sd in zip(bars, means, stds):
            ax.text(b.get_x() + b.get_width() / 2, min(mu + sd + 1.8, 108.5), f"{mu:.0f}%",
                    ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#111111")

    ax.set_xticks(xb)
    ax.set_xticklabels(birads_lbls, fontsize=8.4)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Acerto Limpo TP_clean (%)")
    ax.set_title("Taxa de Acerto Limpo por Categoria BI-RADS (Média ± DP)", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=4, frameon=True,
              facecolor="white", fontsize=8.4, columnspacing=1.0, handletextpad=0.4)
    ax.grid(axis="x", visible=False)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig4b_stratified_birads.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURA 5: Curvas de aprendizado na validação (1x2, legenda compartilhada acima) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.5, 2.7), dpi=300)
    tv_models = ["fasterrcnn_frozen", "ssd300_vgg16", "fasterrcnn_ft"]
    for m_key in tv_models:
        epochs_arr = np.arange(1, 31)
        m50_mat = np.array([[h["val_mAP50"] for h in seed_records[m_key][s]["history"]] for s in SEEDS])
        m95_mat = np.array([[h["val_mAP50_95"] for h in seed_records[m_key][s]["history"]] for s in SEEDS])
        m50_mu, m50_sd = m50_mat.mean(axis=0), m50_mat.std(axis=0, ddof=1)
        m95_mu, m95_sd = m95_mat.mean(axis=0), m95_mat.std(axis=0, ddof=1)

        ax1.plot(epochs_arr, m50_mu, label=LONG_LABELS[m_key], color=palette[m_key], lw=1.9)
        ax1.fill_between(epochs_arr, m50_mu - m50_sd, m50_mu + m50_sd, color=palette[m_key], alpha=0.18)

        ax2.plot(epochs_arr, m95_mu, label=LONG_LABELS[m_key], color=palette[m_key], lw=1.9)
        ax2.fill_between(epochs_arr, m95_mu - m95_sd, m95_mu + m95_sd, color=palette[m_key], alpha=0.18)

    for ax in (ax1, ax2):
        ax.set_xticks([0, 5, 10, 15, 20, 25, 30])
        ax.set_xlabel("Época")

    ax1.set_title("(a) Validação mAP@0.50")
    ax1.set_ylabel("mAP@0.50")
    ax1.set_ylim(0.68, 0.90)

    ax2.set_title("(b) Validação mAP@0.50:0.95")
    ax2.set_ylabel("mAP@0.50:0.95")
    ax2.set_ylim(0.35, 0.65)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.05), ncol=3,
               frameon=True, facecolor="white", fontsize=8.3, columnspacing=0.9, handlelength=1.6)
    plt.tight_layout(rect=[0, 0, 1, 0.90], w_pad=1.0)
    plt.savefig(FIG_DIR / "fig5_learning_curves.png", bbox_inches="tight", dpi=300)
    plt.close()

    # --- FIGURAS 6A e 6B: Galeria qualitativa DESAGRUPADA (1x2 acertos + 2x2 falhas) ---
    ft_err = err_df_all[(err_df_all["model"] == "fasterrcnn_ft") & (err_df_all["seed"] == 42)].copy()
    ft_preds = preds_cache[("fasterrcnn_ft", 42)]
    ft_thr = val_thresholds[("fasterrcnn_ft", 42)]
    otsu_preds = preds_cache[("otsu_baseline", 0)]

    chosen_cases = []
    c1 = ft_err[(ft_err["Pathology"] == "malignant") & (ft_err["outcome"] == "TP_clean")].sort_values("max_iou", ascending=False)
    if len(c1) > 0:
        chosen_cases.append((c1.iloc[0]["ID"], "Acerto Limpo (Maligno)"))
    c2 = ft_err[(ft_err["Pathology"] == "benign") & (ft_err["scale_bin"] == "small") & (ft_err["outcome"] == "TP_clean")].sort_values("max_iou", ascending=False)
    if len(c2) > 0:
        chosen_cases.append((c2.iloc[0]["ID"], "Acerto Limpo (Benigno Pequeno)"))
    c3 = ft_err[(ft_err["Pathology"] == "malignant") & (ft_err["outcome"] == "CLS_error")].sort_values("max_iou", ascending=False)
    if len(c3) > 0:
        chosen_cases.append((c3.iloc[0]["ID"], "FN Clínico: Maligno → Benigno"))
    c4 = ft_err[(ft_err["Pathology"] == "benign") & (ft_err["outcome"] == "CLS_error")].sort_values("BIRADS", ascending=False)
    if len(c4) > 0:
        chosen_cases.append((c4.iloc[0]["ID"], "FP Clínico: Benigno → Maligno"))
    c5 = ft_err[ft_err["outcome"] == "TP_dual_conflict"].sort_values("max_iou", ascending=False)
    if len(c5) > 0:
        chosen_cases.append((c5.iloc[0]["ID"], "Dupla Conflitante (B+M)"))
    c6 = ft_err[ft_err["outcome"].isin(["LOC_error", "MISS_fn"])].sort_values("max_iou", ascending=True)
    if len(c6) == 0:
        c6 = ft_err.sort_values("max_iou", ascending=True)
    if len(c6) > 0:
        chosen_cases.append((c6.iloc[0]["ID"], f"Lesão Perdida ({c6.iloc[0]['outcome']})"))

    test_lookup = test_df.set_index("ID")
    legend_handles = [
        patches.Patch(edgecolor="#00E676", facecolor="none", linestyle="--", lw=2.2, label="Ground Truth (Máscara)"),
        patches.Patch(edgecolor="#00B0FF", facecolor="none", lw=2.2, label="Predição Benigno (FRCNN FT)"),
        patches.Patch(edgecolor="#FF1744", facecolor="none", lw=2.2, label="Predição Maligno (FRCNN FT)"),
        patches.Patch(edgecolor="#FFD600", facecolor="none", linestyle=":", lw=2.0, label="Otsu Top-1 (Clássica)"),
    ]

    def draw_qual_panel(ax, img_id, title_tag):
        row = test_lookup.loc[img_id]
        im = np.array(Image.open(RAW_DIR / "Images" / f"{img_id}.png"))
        ax.imshow(im, cmap="gray")

        gx1, gy1, gx2, gy2 = row["x1"], row["y1"], row["x2"], row["y2"]
        ax.add_patch(patches.Rectangle(
            (gx1, gy1), gx2 - gx1, gy2 - gy1,
            lw=2.3, edgecolor="#00E676", linestyle="--", facecolor="none"
        ))

        op = otsu_preds.get(img_id, {"boxes": []})
        if len(op["boxes"]) > 0:
            ox1, oy1, ox2, oy2 = op["boxes"][0]
            ax.add_patch(patches.Rectangle(
                (ox1, oy1), ox2 - ox1, oy2 - oy1,
                lw=1.7, edgecolor="#FFD600", linestyle=":", facecolor="none"
            ))

        pr = ft_preds[img_id]
        kept = [(b, sc, lb) for b, sc, lb in zip(pr["boxes"], pr["scores"], pr["labels"]) if sc >= ft_thr]
        for k_idx, (b, sc, lb) in enumerate(kept):
            px1, py1, px2, py2 = b
            c_col = "#00B0FF" if lb == 0 else "#FF1744"
            lbl_s = "B" if lb == 0 else "M"
            ax.add_patch(patches.Rectangle(
                (px1, py1), px2 - px1, py2 - py1,
                lw=2.3, edgecolor=c_col, facecolor="none"
            ))
            tx = px1 + 3 if lb == 0 else max(px1 + 3, px2 - 68)
            ty = max(18, py1 - 6) if k_idx == 0 else min(im.shape[0] - 10, py2 + 18)
            ax.text(
                tx, ty, f"{lbl_s}:{sc:.2f}",
                color="white", fontsize=8.8, fontweight="bold",
                bbox=dict(facecolor=c_col, alpha=0.90, pad=1.8, edgecolor="none")
            )

        pat_pt = "Maligno" if row["Pathology"] == "malignant" else "Benigno"
        ax.set_title(f"{title_tag}\n{img_id} | {pat_pt} (BI-RADS {row['BIRADS']})", fontsize=9.0, fontweight="bold", pad=4)
        ax.set_xticks([])
        ax.set_yticks([])

    # 6A: Acertos limpos (1x2 — ultrassons grandes e nítidos)
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.15), dpi=300)
    for ax, (img_id, title_tag) in zip(axes, chosen_cases[:2]):
        draw_qual_panel(ax, img_id, title_tag)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2,
               frameon=True, facecolor="white", fontsize=8.3, columnspacing=1.2)
    plt.tight_layout(rect=[0, 0, 1, 0.87], w_pad=0.8)
    plt.savefig(FIG_DIR / "fig6a_qualitative_hits.png", bbox_inches="tight", dpi=300)
    plt.close()

    # 6B: Quatro modos de falha (2x2 — ultrassons grandes e nítidos)
    fig, axes = plt.subplots(2, 2, figsize=(6.4, 5.15), dpi=300)
    for ax, (img_id, title_tag) in zip(axes.ravel(), chosen_cases[2:6]):
        draw_qual_panel(ax, img_id, title_tag)
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2,
               frameon=True, facecolor="white", fontsize=8.3, columnspacing=1.2)
    plt.tight_layout(rect=[0, 0, 1, 0.91], w_pad=0.6, h_pad=0.65)
    plt.savefig(FIG_DIR / "fig6b_qualitative_failures.png", bbox_inches="tight", dpi=300)
    plt.close()


def main():
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SPLITS_CSV)
    # Agrupa aparelhos minoritários (Toshiba + U-Systems) conforme protocolo revisado
    def map_dev_group(d):
        if "Logiq 5" in d:
            return "GE Logiq 5"
        if "Logiq 7" in d:
            return "GE Logiq 7"
        return "Toshiba + U-Systems"

    df["device_group"] = df["Device"].map(map_dev_group)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    gt_val = build_gt_dict(val_df)
    gt_test = build_gt_dict(test_df)

    seed_records = {}
    preds_cache = {}
    val_thresholds = {}
    per_seed_rows = []
    err_dfs = []

    # 1. Baseline clássica Otsu (determinística)
    otsu_meta = json.loads((RUNS_DIR / "otsu_baseline_meta.json").read_text(encoding="utf-8"))
    otsu_test_pred = json.loads((PRED_DIR / "otsu_baseline_test.json").read_text(encoding="utf-8"))
    preds_cache[("otsu_baseline", 0)] = otsu_test_pred
    otsu_suite = evaluate_detection_suite(gt_test, otsu_test_pred)

    # 2. Modelos neurais (4 modelos x 3 sementes)
    for m_key, _ in NEURAL_MODELS:
        seed_records[m_key] = {}
        for s in SEEDS:
            meta = json.loads((RUNS_DIR / f"{m_key}_seed{s}_meta.json").read_text(encoding="utf-8"))
            seed_records[m_key][s] = meta
            val_pred = json.loads((PRED_DIR / f"{m_key}_seed{s}_val.json").read_text(encoding="utf-8"))
            test_pred = json.loads((PRED_DIR / f"{m_key}_seed{s}_test.json").read_text(encoding="utf-8"))
            preds_cache[(m_key, s)] = test_pred

            # Limiar operacional travado na VALIDAÇÃO (R2) maximizando F1 de malignant
            thr_val, val_op = select_threshold_on_val(gt_val, val_pred, target="malignant_f1")
            val_thresholds[(m_key, s)] = thr_val

            test_suite = evaluate_detection_suite(gt_test, test_pred)
            test_op = evaluate_at_threshold(gt_test, test_pred, conf_thr=thr_val, iou_thr=0.50)

            # Decomposição de erros no teste
            edf = decompose_errors_per_image(test_df, test_pred, conf_thr=thr_val)
            edf["model"] = m_key
            edf["seed"] = s
            err_dfs.append(edf)

            per_seed_rows.append({
                "model": m_key,
                "seed": s,
                "val_conf_thr": thr_val,
                "mAP50": test_suite["mAP50"],
                "mAP75": test_suite["mAP75"],
                "mAP50_95": test_suite["mAP50_95"],
                "AP50_benign": test_suite["AP50_benign"],
                "AP50_malignant": test_suite["AP50_malignant"],
                "loc_AP50": test_suite["loc_AP50"],
                "loc_top1_recall50": test_suite["loc_top1_recall50"],
                "loc_top1_mean_iou": test_suite["loc_top1_mean_iou"],
                "mal_recall": test_op["malignant"]["recall"],
                "mal_precision": test_op["malignant"]["precision"],
                "mal_f1": test_op["malignant"]["f1"],
                "ben_recall": test_op["benign"]["recall"],
                "ben_precision": test_op["benign"]["precision"],
                "ben_f1": test_op["benign"]["f1"],
                "macro_f1": test_op["macro_f1"],
                "tp_clean_rate": float((edf["outcome"] == "TP_clean").mean()),
                "dual_conflict_rate": float((edf["outcome"] == "TP_dual_conflict").mean()),
                "cls_error_rate": float((edf["outcome"] == "CLS_error").mean()),
                "loc_error_rate": float((edf["outcome"] == "LOC_error").mean()),
                "miss_fn_rate": float((edf["outcome"] == "MISS_fn").mean()),
                "bg_fp_per_img": float(edf["bg_fps"].mean()),
                "test_ms_per_img": meta["test_ms_per_img"],
                "test_fps": meta["test_fps"],
                "train_seconds": meta["train_seconds"],
                "best_epoch": meta.get("best_epoch", np.nan),
                "n_params_total": meta["n_params_total"],
                "n_params_trainable": meta["n_params_trainable"],
            })

    per_seed_df = pd.DataFrame(per_seed_rows)
    err_df_all = pd.concat(err_dfs, ignore_index=True)

    # 3. Tabela agregada (média ± desvio padrão)
    agg_metrics = [
        "val_conf_thr", "mAP50", "mAP75", "mAP50_95",
        "AP50_benign", "AP50_malignant",
        "loc_AP50", "loc_top1_recall50", "loc_top1_mean_iou",
        "mal_recall", "mal_precision", "mal_f1",
        "ben_recall", "ben_precision", "ben_f1", "macro_f1",
        "tp_clean_rate", "dual_conflict_rate", "cls_error_rate", "loc_error_rate", "miss_fn_rate", "bg_fp_per_img",
        "test_ms_per_img", "test_fps", "train_seconds",
    ]
    summary_rows = []
    # Inclui Otsu na tabela
    otsu_row = {"model": "otsu_baseline", "label": SHORT_LABELS["otsu_baseline"], "n_params_total": 0, "n_params_trainable": 0}
    for k in agg_metrics:
        otsu_row[f"{k}_mean"] = np.nan
        otsu_row[f"{k}_std"] = np.nan
    otsu_row["loc_AP50_mean"] = otsu_suite["loc_AP50"]
    otsu_row["loc_top1_recall50_mean"] = otsu_suite["loc_top1_recall50"]
    otsu_row["loc_top1_mean_iou_mean"] = otsu_suite["loc_top1_mean_iou"]
    otsu_row["test_ms_per_img_mean"] = otsu_meta["test_ms_per_img"]
    otsu_row["test_fps_mean"] = otsu_meta["test_fps"]
    summary_rows.append(otsu_row)

    for m_key, _ in NEURAL_MODELS:
        sub = per_seed_df[per_seed_df["model"] == m_key]
        row = {
            "model": m_key,
            "label": SHORT_LABELS[m_key],
            "n_params_total": int(sub["n_params_total"].iloc[0]),
            "n_params_trainable": int(sub["n_params_trainable"].iloc[0]),
        }
        for k in agg_metrics:
            mu, sd = mean_std(sub[k].values)
            row[f"{k}_mean"] = mu
            row[f"{k}_std"] = sd
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)

    # 4. Diferenças pareadas por semente (para verificar o que está dentro vs fora do desvio!)
    paired_diffs = {}
    pairs = [
        ("fasterrcnn_ft", "fasterrcnn_frozen"),
        ("fasterrcnn_ft", "ssd300_vgg16"),
        ("fasterrcnn_ft", "yolo11s"),
        ("ssd300_vgg16", "yolo11s"),
        ("ssd300_vgg16", "fasterrcnn_frozen"),
    ]
    for a, b in pairs:
        sa = per_seed_df[per_seed_df["model"] == a].set_index("seed")
        sb = per_seed_df[per_seed_df["model"] == b].set_index("seed")
        d_info = {}
        for metric in ("mAP50", "mAP50_95", "AP50_benign", "AP50_malignant", "mal_recall", "mal_f1"):
            diffs = [float(sa.loc[s, metric] - sb.loc[s, metric]) for s in SEEDS]
            mu, sd = mean_std(diffs)
            d_info[metric] = {"diffs_per_seed": [round(x, 4) for x in diffs], "mean": round(mu, 4), "std": round(sd, 4)}
        paired_diffs[f"{a}_minus_{b}"] = d_info

    # 5. Análise estratificada (escala, aparelho, BI-RADS, top histologias)
    strat_rows = []
    group_specs = [
        ("scale_bin", ["small", "medium", "large"]),
        ("device_group", ["GE Logiq 5", "GE Logiq 7", "Toshiba + U-Systems"]),
        ("BIRADS", [2, 3, 4, 5]),
        ("Histology", ["fibroadenoma", "invasive ductal carcinoma", "cyst", "fibrocystic changes", "invasive lobular carcinoma"]),
    ]

    for g_col, g_vals in group_specs:
        for g_val in g_vals:
            sub_df = test_df[test_df[g_col] == g_val]
            sub_gt = build_gt_dict(sub_df)
            n_imgs = len(sub_df)
            n_ben = int((sub_df["Pathology"] == "benign").sum())
            n_mal = int((sub_df["Pathology"] == "malignant").sum())

            for m_key, _ in NEURAL_MODELS:
                m50s, m95s, ap_bs, ap_ms, loc_aps, loc_recs = [], [], [], [], [], []
                tp_cleans, duals, cls_errs, misses, mal_recs = [], [], [], [], []
                for s in SEEDS:
                    sub_pred = {iid: preds_cache[(m_key, s)][iid] for iid in sub_gt.keys()}
                    st = evaluate_detection_suite(sub_gt, sub_pred)
                    m50s.append(st["mAP50"])
                    m95s.append(st["mAP50_95"])
                    ap_bs.append(st["AP50_benign"])
                    ap_ms.append(st["AP50_malignant"])
                    loc_aps.append(st["loc_AP50"])
                    loc_recs.append(st["loc_top1_recall50"])

                    edf_sub = err_df_all[
                        (err_df_all["model"] == m_key) & (err_df_all["seed"] == s) & (err_df_all[g_col] == g_val)
                    ]
                    tp_cleans.append(float((edf_sub["outcome"] == "TP_clean").mean()))
                    duals.append(float((edf_sub["outcome"] == "TP_dual_conflict").mean()))
                    cls_errs.append(float((edf_sub["outcome"] == "CLS_error").mean()))
                    misses.append(float((edf_sub["outcome"] == "MISS_fn").mean()))
                    mal_sub = edf_sub[edf_sub["Pathology"] == "malignant"]
                    if len(mal_sub) > 0:
                        mal_recs.append(float(mal_sub["outcome"].isin(["TP_clean", "TP_dual_conflict"]).mean()))

                strat_rows.append({
                    "group_type": g_col,
                    "group_value": str(g_val),
                    "n_images": n_imgs,
                    "n_benign": n_ben,
                    "n_malignant": n_mal,
                    "model": m_key,
                    "mAP50_mean": mean_std(m50s)[0],
                    "mAP50_std": mean_std(m50s)[1],
                    "mAP50_95_mean": mean_std(m95s)[0],
                    "mAP50_95_std": mean_std(m95s)[1],
                    "AP50_benign_mean": mean_std(ap_bs)[0],
                    "AP50_malignant_mean": mean_std(ap_ms)[0],
                    "loc_AP50_mean": mean_std(loc_aps)[0],
                    "loc_top1_recall50_mean": mean_std(loc_recs)[0],
                    "tp_clean_rate_mean": mean_std(tp_cleans)[0],
                    "tp_clean_rate_std": mean_std(tp_cleans)[1],
                    "dual_conflict_rate_mean": mean_std(duals)[0],
                    "cls_error_rate_mean": mean_std(cls_errs)[0],
                    "miss_fn_rate_mean": mean_std(misses)[0],
                    "mal_hit_rate_mean": mean_std(mal_recs)[0] if mal_recs else np.nan,
                })

    strat_df = pd.DataFrame(strat_rows)

    # 6. Decomposição agregada por modelo e por classe GT (Benigno vs Maligno)
    err_summary_rows = []
    for m_key, _ in NEURAL_MODELS:
        for pat in ("all", "benign", "malignant"):
            sub_e = err_df_all[err_df_all["model"] == m_key]
            if pat != "all":
                sub_e = sub_e[sub_e["Pathology"] == pat]
            row = {"model": m_key, "pathology_subset": pat}
            for oc in ("TP_clean", "TP_dual_conflict", "CLS_error", "LOC_error", "MISS_fn"):
                vals = [100.0 * (sub_e[sub_e["seed"] == s]["outcome"] == oc).mean() for s in SEEDS]
                mu, sd = mean_std(vals)
                row[f"{oc}_pct_mean"] = round(mu, 2)
                row[f"{oc}_pct_std"] = round(sd, 2)
            bg_vals = [float(sub_e[sub_e["seed"] == s]["bg_fps"].mean()) for s in SEEDS]
            row["bg_fp_per_img_mean"], row["bg_fp_per_img_std"] = [round(v, 3) for v in mean_std(bg_vals)]
            err_summary_rows.append(row)
    err_summary_df = pd.DataFrame(err_summary_rows)

    # Salva todos os CSVs e JSONs
    per_seed_df.to_csv(EVAL_DIR / "per_seed_metrics.csv", index=False)
    summary_df.to_csv(EVAL_DIR / "main_results_summary.csv", index=False)
    err_summary_df.to_csv(EVAL_DIR / "error_decomposition_summary.csv", index=False)
    strat_df.to_csv(EVAL_DIR / "stratified_analysis.csv", index=False)
    err_df_all.to_csv(EVAL_DIR / "error_per_image_all_seeds.csv", index=False)

    full_report = {
        "main_results": summary_df.to_dict(orient="records"),
        "paired_differences": paired_diffs,
        "error_decomposition": err_summary_df.to_dict(orient="records"),
    }
    (EVAL_DIR / "full_evaluation_report.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
    )

    # Gera todas as figuras para o artigo SBC
    make_figures(summary_df, seed_records, err_df_all, strat_df, test_df, preds_cache, val_thresholds)

    # Imprime resumo limpo no console
    print("=== TABELA PRINCIPAL NO TESTE (MÉDIA ± DP, 3 SEMENTES) ===")
    for _, r in summary_df.iterrows():
        if r["model"] == "otsu_baseline":
            print(f"{r['label']:28s} | loc_AP50={r['loc_AP50_mean']:.4f} | Top1_Rec50={r['loc_top1_recall50_mean']:.4f} | Top1_IoU={r['loc_top1_mean_iou_mean']:.4f} | {r['test_fps_mean']:.1f} FPS (CPU)")
        else:
            print(
                f"{r['label']:28s} | mAP50={r['mAP50_mean']:.4f}±{r['mAP50_std']:.4f} | "
                f"mAP50:95={r['mAP50_95_mean']:.4f}±{r['mAP50_95_std']:.4f} | "
                f"AP_B={r['AP50_benign_mean']:.4f}±{r['AP50_benign_std']:.4f} | "
                f"AP_M={r['AP50_malignant_mean']:.4f}±{r['AP50_malignant_std']:.4f} | "
                f"loc_AP50={r['loc_AP50_mean']:.4f} | "
                f"Mal_Rec={r['mal_recall_mean']:.4f}±{r['mal_recall_std']:.4f} | "
                f"Mal_F1={r['mal_f1_mean']:.4f}±{r['mal_f1_std']:.4f} | "
                f"thr={r['val_conf_thr_mean']:.2f} | {r['test_fps_mean']:.1f}±{r['test_fps_std']:.1f} FPS"
            )

    print("\n=== DECOMPOSIÇÃO DE ERROS (% DAS IMAGENS DE TESTE, MÉDIA EM 3 SEMENTES) ===")
    print(err_summary_df.to_string(index=False))

    print("\n=== DIFERENÇAS PAREADAS POR SEMENTE ===")
    print(json.dumps(paired_diffs, indent=2))

    print("\n=== ESTRATIFICAÇÃO (mAP@0.50 e TP_clean) ===")
    cols_show = ["group_type", "group_value", "n_images", "model", "mAP50_mean", "mAP50_std", "tp_clean_rate_mean", "cls_error_rate_mean", "dual_conflict_rate_mean", "mal_hit_rate_mean"]
    print(strat_df[cols_show].to_string(index=False))


if __name__ == "__main__":
    main()
