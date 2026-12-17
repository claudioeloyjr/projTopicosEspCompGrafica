"""
Etapa 5C — Treinamento e exportação unificada de YOLO11s (Ultralytics, RTX 3060 Ti CUDA).
Augmentation estritamente alinhado aos modelos TorchVision (fliplr=0.5 + brilho hsv_v=0.15;
Mosaic, MixUp, CopyPaste, Erasing, flipud e distorções geométricas DESATIVADOS).
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO

from metrics_utils import evaluate_detection_suite


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "busbra_splits.csv"
YOLO_YAML = PROJECT_ROOT / "data" / "processed" / "yolo_busbra" / "dataset.yaml"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
YOLO_RUNS = PROJECT_ROOT / "outputs" / "yolo_runs"


def build_gt_dict(df: pd.DataFrame) -> dict:
    gt = {}
    for _, row in df.iterrows():
        gt[row["ID"]] = {
            "boxes": [[float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]],
            "labels": [int(row["class_id"])],
        }
    return gt


def predict_split(model: YOLO, df_split: pd.DataFrame, imgsz: int = 512):
    preds = {}
    img_paths = [str(RAW_DIR / "Images" / f"{img_id}.png") for img_id in df_split["ID"]]
    # Inferência padronizada (conf=0.01, iou=0.50, max_det=50)
    results = model.predict(
        source=img_paths,
        imgsz=imgsz,
        conf=0.01,
        iou=0.50,
        max_det=50,
        device=0,
        verbose=False,
        stream=True,
    )
    for img_id, res in zip(df_split["ID"], results):
        if res.boxes is None or len(res.boxes) == 0:
            preds[img_id] = {"boxes": [], "scores": [], "labels": []}
        else:
            preds[img_id] = {
                "boxes": res.boxes.xyxy.detach().cpu().numpy().tolist(),
                "scores": res.boxes.conf.detach().cpu().numpy().tolist(),
                "labels": res.boxes.cls.detach().cpu().numpy().astype(int).tolist(),
            }
    return preds


def benchmark_yolo_inference(model: YOLO, df_test: pd.DataFrame, imgsz: int = 512):
    """Mede latência batch=1 (ms/img) e FPS na RTX 3060 Ti com imagens pré-carregadas na RAM."""
    imgs = [Image.open(RAW_DIR / "Images" / f"{img_id}.png").convert("RGB") for img_id in df_test["ID"]]
    for im in imgs[:20]:
        _ = model.predict(source=im, imgsz=imgsz, conf=0.01, iou=0.50, max_det=50, device=0, verbose=False)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in imgs:
        _ = model.predict(source=im, imgsz=imgsz, conf=0.01, iou=0.50, max_det=50, device=0, verbose=False)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return 1000.0 * elapsed / len(imgs), len(imgs) / elapsed


def train_one_seed(seed: int, epochs: int = 30, imgsz: int = 512, weights: str = "yolo11s.pt"):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    YOLO_RUNS.mkdir(parents=True, exist_ok=True)

    model_name = "yolo11s"
    meta_path = RUNS_DIR / f"{model_name}_seed{seed}_meta.json"
    if meta_path.exists():
        print(f"[SKIP] {model_name} seed={seed} já concluído ({meta_path.name}).")
        return

    df = pd.read_csv(SPLITS_CSV)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    gt_val = build_gt_dict(val_df)
    gt_test = build_gt_dict(test_df)

    print(f"\n=== Iniciando {model_name} | seed={seed} | epochs={epochs} | imgsz={imgsz} ===", flush=True)
    t_start = time.perf_counter()

    model = YOLO(weights)
    n_total = sum(p.numel() for p in model.model.parameters())
    model.train(
        data=str(YOLO_YAML),
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        seed=seed,
        deterministic=False,
        device=0,
        workers=4,
        project=str(YOLO_RUNS),
        name=f"{model_name}_seed{seed}",
        exist_ok=True,
        pretrained=True,
        optimizer="AdamW",
        lr0=1e-3,
        lrf=0.05,
        weight_decay=1e-4,
        warmup_epochs=2.0,
        cos_lr=True,
        patience=epochs,  # sem parada prematura desigual; sempre avalia todas as 30 épocas e salva best.pt
        # Augmentation estritamente alinhado aos modelos TorchVision:
        fliplr=0.5,
        flipud=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.15,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        erasing=0.0,
        auto_augment=None,
        plots=False,
        verbose=False,
    )
    train_seconds = time.perf_counter() - t_start

    best_pt = YOLO_RUNS / f"{model_name}_seed{seed}" / "weights" / "best.pt"
    best_model = YOLO(str(best_pt))

    val_preds = predict_split(best_model, val_df, imgsz=imgsz)
    test_preds = predict_split(best_model, test_df, imgsz=imgsz)
    val_final = evaluate_detection_suite(gt_val, val_preds)
    test_final = evaluate_detection_suite(gt_test, test_preds)

    test_ms, test_fps = benchmark_yolo_inference(best_model, test_df, imgsz=imgsz)

    (PRED_DIR / f"{model_name}_seed{seed}_val.json").write_text(json.dumps(val_preds), encoding="utf-8")
    (PRED_DIR / f"{model_name}_seed{seed}_test.json").write_text(json.dumps(test_preds), encoding="utf-8")

    meta = {
        "model": model_name,
        "weights": weights,
        "seed": seed,
        "epochs": epochs,
        "imgsz": imgsz,
        "batch_size": 16,
        "n_params_total": n_total,
        "n_params_trainable": n_total,
        "train_seconds": round(train_seconds, 1),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "test_ms_per_img": round(test_ms, 2),
        "test_fps": round(test_fps, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"=== Concluído {model_name} s={seed} em {train_seconds:.1f}s | "
        f"TEST mAP50={test_final['mAP50']:.4f} | mAP50-95={test_final['mAP50_95']:.4f} | {test_fps:.1f} FPS ===",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=512)
    args = parser.parse_args()

    for s in args.seeds:
        train_one_seed(s, epochs=args.epochs, imgsz=args.imgsz)


if __name__ == "__main__":
    main()
