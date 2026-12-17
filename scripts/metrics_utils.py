"""
Módulo independente e unificado de métricas de detecção de objetos.
Garante que Otsu, Faster R-CNN, SSD300-VGG16 e YOLO11s sejam avaliados exatamente
pela mesma implementação de IoU, AP (interpolação all-point), mAP@0.50, mAP@0.50:0.95
e sensibilidade clínica (Recall da classe maligna).
"""

import numpy as np


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """boxes_a: (N, 4), boxes_b: (M, 4) no formato [x1, y1, x2, y2]."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float64)
    a = np.asarray(boxes_a, dtype=np.float64)
    b = np.asarray(boxes_b, dtype=np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def compute_ap_all_point(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Average Precision com interpolação all-point (VOC 2010+ / COCO)."""
    if len(recalls) == 0:
        return 0.0
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([1.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def compute_class_ap(gt_by_id: dict, pred_by_id: dict, class_id: int | None, iou_thr: float = 0.50) -> float:
    """
    Calcula AP para uma classe específica (class_id=0 ou 1) ou class-agnostic (class_id=None).
    gt_by_id[img_id]   = {"boxes": [[x1,y1,x2,y2], ...], "labels": [0|1, ...]}
    pred_by_id[img_id] = {"boxes": [[x1,y1,x2,y2], ...], "scores": [...], "labels": [0|1, ...]}
    """
    gt_boxes_map = {}
    gt_matched_map = {}
    total_gt = 0

    for img_id, gt in gt_by_id.items():
        boxes = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
        labels = np.asarray(gt["labels"], dtype=np.int64)
        if class_id is not None:
            mask = labels == class_id
            boxes = boxes[mask]
        gt_boxes_map[img_id] = boxes
        gt_matched_map[img_id] = np.zeros(len(boxes), dtype=bool)
        total_gt += len(boxes)

    if total_gt == 0:
        return float("nan")

    dets = []
    for img_id in gt_by_id.keys():
        pred = pred_by_id.get(img_id, {"boxes": [], "scores": [], "labels": []})
        p_boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)
        p_scores = np.asarray(pred["scores"], dtype=np.float64)
        p_labels = np.asarray(pred["labels"], dtype=np.int64)
        if class_id is not None:
            mask = p_labels == class_id
            p_boxes = p_boxes[mask]
            p_scores = p_scores[mask]
        for b, s in zip(p_boxes, p_scores):
            dets.append((float(s), img_id, b))

    if len(dets) == 0:
        return 0.0

    dets.sort(key=lambda x: x[0], reverse=True)
    tp = np.zeros(len(dets), dtype=np.float64)
    fp = np.zeros(len(dets), dtype=np.float64)

    for i, (_, img_id, box) in enumerate(dets):
        g_boxes = gt_boxes_map[img_id]
        if len(g_boxes) == 0:
            fp[i] = 1.0
            continue
        ious = compute_iou_matrix(box[None, :], g_boxes)[0]
        best_j = int(np.argmax(ious))
        if ious[best_j] >= iou_thr and not gt_matched_map[img_id][best_j]:
            tp[i] = 1.0
            gt_matched_map[img_id][best_j] = True
        else:
            fp[i] = 1.0

    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(fp)
    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
    return compute_ap_all_point(recalls, precisions)


def evaluate_detection_suite(gt_by_id: dict, pred_by_id: dict, class_ids=(0, 1)) -> dict:
    """Retorna mAP@0.50, AP por classe, mAP@0.50:0.95 e localização class-agnostic."""
    ap50_per_class = {c: compute_class_ap(gt_by_id, pred_by_id, c, 0.50) for c in class_ids}
    map50 = float(np.nanmean(list(ap50_per_class.values())))

    iou_thrs = [round(0.50 + 0.05 * k, 2) for k in range(10)]
    ap_grid = []
    for thr in iou_thrs:
        aps = [compute_class_ap(gt_by_id, pred_by_id, c, thr) for c in class_ids]
        ap_grid.append(float(np.nanmean(aps)))
    map50_95 = float(np.mean(ap_grid))

    ap75_per_class = {c: compute_class_ap(gt_by_id, pred_by_id, c, 0.75) for c in class_ids}
    map75 = float(np.nanmean(list(ap75_per_class.values())))

    # Localização pura (class-agnostic): AP@0.50 + Top-1 Recall@0.50 + Top-1 Mean IoU
    loc_ap50 = compute_class_ap(gt_by_id, pred_by_id, None, 0.50)
    top1_ious = []
    top1_hits50 = 0
    for img_id, gt in gt_by_id.items():
        g_boxes = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
        pred = pred_by_id.get(img_id, {"boxes": [], "scores": [], "labels": []})
        p_boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)
        p_scores = np.asarray(pred["scores"], dtype=np.float64)
        if len(p_boxes) == 0:
            top1_ious.append(0.0)
            continue
        best_p = int(np.argmax(p_scores))
        iou = float(compute_iou_matrix(p_boxes[best_p:best_p + 1], g_boxes).max())
        top1_ious.append(iou)
        if iou >= 0.50:
            top1_hits50 += 1

    n_imgs = max(1, len(gt_by_id))
    return {
        "mAP50": map50,
        "mAP75": map75,
        "mAP50_95": map50_95,
        "AP50_benign": ap50_per_class.get(0, float("nan")),
        "AP50_malignant": ap50_per_class.get(1, float("nan")),
        "loc_AP50": loc_ap50,
        "loc_top1_recall50": top1_hits50 / n_imgs,
        "loc_top1_mean_iou": float(np.mean(top1_ious)) if top1_ious else 0.0,
    }


def evaluate_at_threshold(gt_by_id: dict, pred_by_id: dict, conf_thr: float, iou_thr: float = 0.50) -> dict:
    """Calcula Precision, Recall e F1 por classe e macro em um limiar de confiança fixo."""
    stats = {}
    for cls_id, cls_name in ((0, "benign"), (1, "malignant")):
        tp = fp = fn = 0
        tp_ious = []
        for img_id, gt in gt_by_id.items():
            g_boxes = np.asarray(gt["boxes"], dtype=np.float64).reshape(-1, 4)
            g_labels = np.asarray(gt["labels"], dtype=np.int64)
            g_boxes = g_boxes[g_labels == cls_id]
            matched = np.zeros(len(g_boxes), dtype=bool)

            pred = pred_by_id.get(img_id, {"boxes": [], "scores": [], "labels": []})
            p_boxes = np.asarray(pred["boxes"], dtype=np.float64).reshape(-1, 4)
            p_scores = np.asarray(pred["scores"], dtype=np.float64)
            p_labels = np.asarray(pred["labels"], dtype=np.int64)
            keep = (p_labels == cls_id) & (p_scores >= conf_thr)
            p_boxes = p_boxes[keep]
            p_scores = p_scores[keep]
            order = np.argsort(-p_scores)
            for idx in order:
                if len(g_boxes) == 0:
                    fp += 1
                    continue
                ious = compute_iou_matrix(p_boxes[idx:idx + 1], g_boxes)[0]
                best_j = int(np.argmax(ious))
                if ious[best_j] >= iou_thr and not matched[best_j]:
                    tp += 1
                    matched[best_j] = True
                    tp_ious.append(float(ious[best_j]))
                else:
                    fp += 1
            fn += int((~matched).sum())

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        stats[cls_name] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "mean_tp_iou": float(np.mean(tp_ious)) if tp_ious else 0.0,
        }
    stats["macro_f1"] = 0.5 * (stats["benign"]["f1"] + stats["malignant"]["f1"])
    return stats


def select_threshold_on_val(gt_val: dict, pred_val: dict, target: str = "malignant_f1") -> tuple[float, dict]:
    """Escolhe limiar de confiança estritamente na validação (R2)."""
    best_thr = 0.50
    best_score = -1.0
    best_stats = None
    for thr in np.linspace(0.05, 0.90, 35):
        st = evaluate_at_threshold(gt_val, pred_val, float(thr), iou_thr=0.50)
        score = st["malignant"]["f1"] if target == "malignant_f1" else st["macro_f1"]
        if score > best_score:
            best_score = score
            best_thr = float(round(thr, 4))
            best_stats = st
    return best_thr, best_stats
