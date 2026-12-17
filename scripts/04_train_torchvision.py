"""
Etapa 5B — Treinamento e exportação unificada de modelos TorchVision (RTX 3060 Ti CUDA):
  - fasterrcnn_frozen : Baseline neural R5 (ResNet-50-FPN-v2, backbone congelado)
  - fasterrcnn_ft     : Dois estágios (ResNet-50-FPN-v2, fine-tuning completo)
  - ssd300_vgg16      : Estágio único clássico (SSD300-VGG16, fine-tuning completo)

Orçamento alinhado: 30 épocas, sementes [42, 123, 2026], augmentation alinhado
(flip horizontal p=0.5 + jitter leve de brilho/contraste, SEM flip vertical/Mosaic).
"""

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights,
    SSD300_VGG16_Weights,
    fasterrcnn_resnet50_fpn_v2,
    ssd300_vgg16,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.ssd import SSDClassificationHead
from torchvision.models.detection import _utils as det_utils

from metrics_utils import evaluate_detection_suite


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
SPLITS_CSV = PROJECT_ROOT / "data" / "processed" / "busbra_splits.csv"
PRED_DIR = PROJECT_ROOT / "outputs" / "predictions"
RUNS_DIR = PROJECT_ROOT / "outputs" / "runs"
CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints"


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


class BUSBRAObjectDataset(Dataset):
    """Dataset BUS-BRA para TorchVision (labels: 1=benign, 2=malignant; 0=background).
    Pré-carrega imagens na RAM (~130 MB) para evitar gargalo de I/O e instabilidade de
    multiprocessing/pin_memory no Windows WDDM."""

    def __init__(self, df: pd.DataFrame, is_train: bool = False):
        self.df = df.reset_index(drop=True)
        self.is_train = is_train
        self.images = []
        for img_id in self.df["ID"]:
            with Image.open(RAW_DIR / "Images" / f"{img_id}.png") as im:
                self.images.append(im.convert("RGB").copy())

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img_id = row["ID"]
        img = self.images[idx].copy()
        w, h = img.size

        x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
        # Augmentation fisicamente compatível com ultrassom (alinhado com YOLO)
        if self.is_train:
            if random.random() < 0.5:
                img = TF.hflip(img)
                x1, x2 = w - x2, w - x1
            if random.random() < 0.5:
                b_factor = random.uniform(0.85, 1.15)
                c_factor = random.uniform(0.85, 1.15)
                img = TF.adjust_brightness(img, b_factor)
                img = TF.adjust_contrast(img, c_factor)

        img_tensor = TF.to_tensor(img)  # float32 [0, 1], shape (3, H, W)
        boxes = torch.tensor([[x1, y1, x2, y2]], dtype=torch.float32)
        labels = torch.tensor([int(row["class_id"]) + 1], dtype=torch.int64)  # 1=benign, 2=malignant

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor([idx]),
            "img_id_str": img_id,
        }
        return img_tensor, target


def collate_fn(batch):
    return tuple(zip(*batch))


def build_model(model_name: str, num_classes: int = 3):
    if model_name == "fasterrcnn_frozen":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            trainable_backbone_layers=0,
            min_size=512,
            max_size=640,
            box_score_thresh=0.01,
            box_nms_thresh=0.50,
            box_detections_per_img=50,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if model_name == "fasterrcnn_ft":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT,
            trainable_backbone_layers=5,
            min_size=512,
            max_size=640,
            box_score_thresh=0.01,
            box_nms_thresh=0.50,
            box_detections_per_img=50,
        )
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        return model

    if model_name == "ssd300_vgg16":
        model = ssd300_vgg16(
            weights=SSD300_VGG16_Weights.DEFAULT,
            trainable_backbone_layers=5,
            score_thresh=0.01,
            nms_thresh=0.50,
            detections_per_img=50,
        )
        in_channels = det_utils.retrieve_out_channels(model.backbone, (300, 300))
        num_anchors = model.anchor_generator.num_anchors_per_location()
        model.head.classification_head = SSDClassificationHead(in_channels, num_anchors, num_classes)
        return model

    raise ValueError(f"Modelo desconhecido: {model_name}")


@torch.no_grad()
def predict_loader(model, loader, device, use_amp: bool = True):
    model.eval()
    preds = {}
    for images, targets in loader:
        images_gpu = [im.to(device) for im in images]
        with torch.amp.autocast("cuda", enabled=use_amp):
            outputs = model(images_gpu)
        for out, tgt in zip(outputs, targets):
            img_id = tgt["img_id_str"]
            boxes = out["boxes"].detach().cpu().numpy().tolist()
            scores = out["scores"].detach().cpu().numpy().tolist()
            # Mapeia de volta: 1->0 (benign), 2->1 (malignant)
            labels = (out["labels"].detach().cpu().numpy() - 1).tolist()
            preds[img_id] = {"boxes": boxes, "scores": scores, "labels": labels}
    return preds


@torch.no_grad()
def benchmark_inference(model, dataset: Dataset, device, use_amp: bool = True):
    """Mede latência (ms/img) e FPS com batch=1 no conjunto de teste com sincronização CUDA."""
    model.eval()
    # Warmup
    n_warm = min(20, len(dataset))
    for i in range(n_warm):
        im, _ = dataset[i]
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model([im.to(device)])
    torch.cuda.synchronize()

    # Pré-carrega tensores na RAM para medir inferência pura na GPU (sem gargalo de disco)
    tensors = [dataset[i][0] for i in range(len(dataset))]
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for im in tensors:
        with torch.amp.autocast("cuda", enabled=use_amp):
            _ = model([im.to(device)])
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    ms_per_img = 1000.0 * elapsed / len(tensors)
    fps = len(tensors) / elapsed
    return ms_per_img, fps


def build_gt_dict(df: pd.DataFrame) -> dict:
    gt = {}
    for _, row in df.iterrows():
        gt[row["ID"]] = {
            "boxes": [[float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])]],
            "labels": [int(row["class_id"])],
        }
    return gt


def train_one_run(model_name: str, seed: int, epochs: int = 30):
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    meta_path = RUNS_DIR / f"{model_name}_seed{seed}_meta.json"
    if meta_path.exists():
        print(f"[SKIP] {model_name} seed={seed} já concluído ({meta_path.name}).")
        return

    seed_everything(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA não disponível!"

    df = pd.read_csv(SPLITS_CSV)
    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    gt_val = build_gt_dict(val_df)
    gt_test = build_gt_dict(test_df)

    batch_size = 8 if model_name == "ssd300_vgg16" else 6
    lr = 2e-4 if model_name == "ssd300_vgg16" else (2e-4 if model_name == "fasterrcnn_frozen" else 1e-4)
    use_amp = model_name != "ssd300_vgg16"  # SSD300 em FP32 evita overflow em L2Norm/box loss

    train_ds = BUSBRAObjectDataset(train_df, is_train=True)
    val_ds = BUSBRAObjectDataset(val_df, is_train=False)
    test_ds = BUSBRAObjectDataset(test_df, is_train=False)

    g = torch.Generator()
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0,
        pin_memory=False, collate_fn=collate_fn, generator=g
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=False, collate_fn=collate_fn
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0,
        pin_memory=False, collate_fn=collate_fn
    )

    model = build_model(model_name, num_classes=3).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in params)
    n_total = sum(p.numel() for p in model.parameters())

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    warmup_epochs = 2

    def lr_lambda(ep):
        if ep < warmup_epochs:
            return float(ep + 1) / float(warmup_epochs)
        progress = float(ep - warmup_epochs) / float(max(1, epochs - warmup_epochs))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_map50 = -1.0
    best_epoch = 0
    ckpt_path = CKPT_DIR / f"{model_name}_seed{seed}_best.pt"
    history = []

    print(f"\n=== Iniciando {model_name} | seed={seed} | epochs={epochs} | bs={batch_size} | lr={lr} | amp={use_amp} | trainable={n_trainable:,}/{n_total:,} ===", flush=True)
    t_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        ep_losses = []
        for images, targets in train_loader:
            images_gpu = [im.to(device) for im in images]
            targets_gpu = [
                {"boxes": t["boxes"].to(device), "labels": t["labels"].to(device)}
                for t in targets
            ]

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images_gpu, targets_gpu)
                loss = sum(loss_dict.values())

            if not torch.isfinite(loss):
                continue

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(params, max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()
            ep_losses.append(float(loss.detach().cpu()))

        scheduler.step()
        mean_loss = float(np.mean(ep_losses)) if ep_losses else float("nan")

        # Avalia na validação a cada época
        val_preds = predict_loader(model, val_loader, device, use_amp=use_amp)
        val_m = evaluate_detection_suite(gt_val, val_preds)
        history.append({
            "epoch": epoch,
            "train_loss": round(mean_loss, 4),
            "val_mAP50": round(val_m["mAP50"], 4),
            "val_mAP50_95": round(val_m["mAP50_95"], 4),
            "val_loc_AP50": round(val_m["loc_AP50"], 4),
        })

        improved = ""
        if val_m["mAP50"] > best_val_map50:
            best_val_map50 = val_m["mAP50"]
            best_epoch = epoch
            torch.save(model.state_dict(), ckpt_path)
            improved = " *"

        if epoch == 1 or epoch % 5 == 0 or epoch == epochs or improved:
            print(
                f"  [{model_name} s={seed}] Ep {epoch:02d}/{epochs} | loss={mean_loss:.4f} | "
                f"val mAP50={val_m['mAP50']:.4f} (B={val_m['AP50_benign']:.3f}, M={val_m['AP50_malignant']:.3f}) | "
                f"mAP50-95={val_m['mAP50_95']:.4f}{improved}",
                flush=True,
            )

    train_seconds = time.perf_counter() - t_start

    # Recarrega melhor checkpoint e exporta predições de validação e teste
    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    val_preds = predict_loader(model, val_loader, device, use_amp=use_amp)
    test_preds = predict_loader(model, test_loader, device, use_amp=use_amp)
    val_final = evaluate_detection_suite(gt_val, val_preds)
    test_final = evaluate_detection_suite(gt_test, test_preds)

    test_ms, test_fps = benchmark_inference(model, test_ds, device, use_amp=use_amp)

    (PRED_DIR / f"{model_name}_seed{seed}_val.json").write_text(json.dumps(val_preds), encoding="utf-8")
    (PRED_DIR / f"{model_name}_seed{seed}_test.json").write_text(json.dumps(test_preds), encoding="utf-8")

    meta = {
        "model": model_name,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "lr": lr,
        "use_amp": use_amp,
        "n_params_total": n_total,
        "n_params_trainable": n_trainable,
        "best_epoch": best_epoch,
        "train_seconds": round(train_seconds, 1),
        "val_metrics": val_final,
        "test_metrics": test_final,
        "test_ms_per_img": round(test_ms, 2),
        "test_fps": round(test_fps, 2),
        "history": history,
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"=== Concluído {model_name} s={seed} em {train_seconds:.1f}s | best_ep={best_epoch} | "
        f"TEST mAP50={test_final['mAP50']:.4f} | mAP50-95={test_final['mAP50_95']:.4f} | {test_fps:.1f} FPS ===",
        flush=True,
    )
    del model, optimizer, scheduler, scaler
    gc.collect()
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["fasterrcnn_frozen", "fasterrcnn_ft", "ssd300_vgg16"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--cooldown", type=int, default=15)
    args = parser.parse_args()

    for m in args.models:
        for i, s in enumerate(args.seeds):
            train_one_run(m, s, epochs=args.epochs)
            if args.cooldown > 0 and i < len(args.seeds) - 1:
                time.sleep(args.cooldown)


if __name__ == "__main__":
    main()
