"""
Etapa 5A — Linha de base clássica de localização (R5): Limiarização de Otsu.
Baseada diretamente nos conteúdos da disciplina (filtro Gaussiano + limiar global de Otsu +
morfologia + componentes conectados) para localização class-agnostic de lesões hipoecoicas.
"""

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.ndimage import binary_closing, binary_opening, gaussian_filter, label

from metrics_utils import evaluate_detection_suite


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "busbra_splits.csv"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"


def otsu_threshold(gray: np.ndarray) -> float:
    """Limiar global de Otsu em imagem uint8 [0..255]."""
    hist, _ = np.histogram(gray.ravel(), bins=256, range=(0, 256))
    total = gray.size
    if total == 0:
        return 128.0
    prob = hist.astype(np.float64) / total
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_t = mu[-1]
    denom = omega * (1.0 - omega)
    valid = denom > 1e-12
    sigma_b2 = np.zeros(256, dtype=np.float64)
    sigma_b2[valid] = ((mu_t * omega[valid] - mu[valid]) ** 2) / denom[valid]
    return float(np.argmax(sigma_b2))


def detect_otsu_candidates(img_arr: np.ndarray, sigma: float = 3.0, margin_frac: float = 0.05):
    """
    Localiza regiões hipoecoicas candidatas via suavização Gaussiana + Otsu + morfologia.
    Retorna listas (boxes, scores, labels) no formato unificado (label=0 class-agnostic).
    """
    h, w = img_arr.shape
    smooth = gaussian_filter(img_arr.astype(np.float32), sigma=sigma)

    # Ignora margens extremas (bordas do transdutor / texto inferior) para calcular Otsu
    my = max(1, int(round(h * margin_frac)))
    mx = max(1, int(round(w * margin_frac)))
    roi = smooth[my:h - my, mx:w - mx]
    thr = otsu_threshold(np.clip(roi, 0, 255).astype(np.uint8))

    # Lesões mamárias em ultrassom são tipicamente hipoecoicas (mais escuras que o fundo)
    fg = np.zeros((h, w), dtype=bool)
    fg[my:h - my, mx:w - mx] = roi < thr

    # Limpeza morfológica (abertura remove ruído speckle; fechamento preenche buracos)
    struct = np.ones((5, 5), dtype=bool)
    fg = binary_opening(fg, structure=struct)
    fg = binary_closing(fg, structure=struct)

    labeled, n_comp = label(fg)
    if n_comp == 0:
        return [], [], []

    img_area = float(h * w)
    cx_img, cy_img = w / 2.0, h * 0.42  # lesões costumam ficar na metade superior-central
    diag = float(np.hypot(w, h))

    candidates = []
    for cid in range(1, n_comp + 1):
        comp = labeled == cid
        area = int(comp.sum())
        area_ratio = area / img_area
        if area_ratio < 0.004 or area_ratio > 0.65:
            continue
        ys, xs = np.where(comp)
        x1, y1 = int(xs.min()), int(ys.min())
        x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1
        bw, bh = x2 - x1, y2 - y1
        if bw < 8 or bh < 8:
            continue

        # Pontuação puramente geométrica/intensidade (sem aprendizado):
        # combina quão escura é a região, quão preenchida é a caixa e proximidade do centro
        mean_darkness = 1.0 - float(smooth[comp].mean()) / 255.0
        fill_ratio = area / float(bw * bh)
        cx_c = 0.5 * (x1 + x2)
        cy_c = 0.5 * (y1 + y2)
        dist_norm = np.hypot(cx_c - cx_img, cy_c - cy_img) / diag
        center_prior = max(0.0, 1.0 - 1.5 * dist_norm)
        score = float(np.clip(0.45 * mean_darkness + 0.30 * fill_ratio + 0.25 * center_prior, 0.01, 0.99))
        candidates.append((score, [float(x1), float(y1), float(x2), float(y2)]))

    candidates.sort(key=lambda x: x[0], reverse=True)
    candidates = candidates[:10]
    boxes = [c[1] for c in candidates]
    scores = [c[0] for c in candidates]
    labels = [0] * len(candidates)  # class-agnostic
    return boxes, scores, labels


def run_split(df_split: pd.DataFrame):
    gt_by_id = {}
    pred_by_id = {}
    t0 = time.perf_counter()
    for _, row in df_split.iterrows():
        img_id = row["ID"]
        gt_by_id[img_id] = {
            "boxes": [[float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]],
            "labels": [int(row["class_id"])],
        }
        img_arr = np.array(Image.open(RAW_DIR / "Images" / f"{img_id}.png"))
        boxes, scores, labels = detect_otsu_candidates(img_arr)
        pred_by_id[img_id] = {"boxes": boxes, "scores": scores, "labels": labels}
    elapsed = time.perf_counter() - t0
    ms_per_img = 1000.0 * elapsed / len(df_split)
    fps = len(df_split) / elapsed
    return gt_by_id, pred_by_id, ms_per_img, fps


def main():
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(SPLITS_CSV)

    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    gt_val, pred_val, val_ms, val_fps = run_split(val_df)
    gt_test, pred_test, test_ms, test_fps = run_split(test_df)

    val_metrics = evaluate_detection_suite(gt_val, pred_val)
    test_metrics = evaluate_detection_suite(gt_test, pred_test)

    (PRED_DIR / "otsu_baseline_val.json").write_text(json.dumps(pred_val), encoding="utf-8")
    (PRED_DIR / "otsu_baseline_test.json").write_text(json.dumps(pred_test), encoding="utf-8")

    meta = {
        "model": "otsu_baseline",
        "type": "classical_class_agnostic",
        "device": "CPU",
        "val_loc_AP50": val_metrics["loc_AP50"],
        "val_loc_top1_recall50": val_metrics["loc_top1_recall50"],
        "val_loc_top1_mean_iou": val_metrics["loc_top1_mean_iou"],
        "test_loc_AP50": test_metrics["loc_AP50"],
        "test_loc_top1_recall50": test_metrics["loc_top1_recall50"],
        "test_loc_top1_mean_iou": test_metrics["loc_top1_mean_iou"],
        "test_ms_per_img": round(test_ms, 2),
        "test_fps": round(test_fps, 2),
    }
    (RUNS_DIR / "otsu_baseline_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
