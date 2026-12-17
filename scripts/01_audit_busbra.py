"""
Etapa 2 — Auditoria completa dos dados do BUS-BRA (Requisito R1 e checagem R2).
Gera relatório estruturado em JSON/CSV e figuras diagnósticas em outputs/audit/.
"""

import ast
import hashlib
import json
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
OUT_DIR = PROJECT_ROOT / "outputs" / "audit"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def compute_iou_xywh(b1, b2):
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)
    inter = max(0.0, xb - xa) * max(0.0, yb - ya)
    area1 = max(0.0, w1) * max(0.0, h1)
    area2 = max(0.0, w2) * max(0.0, h2)
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def count_connected_components(binary_mask: np.ndarray):
    """Conta componentes conectados (8-conectividade) e retorna lista de áreas."""
    try:
        from scipy.ndimage import label
        labeled, n = label(binary_mask, structure=np.ones((3, 3), dtype=int))
        if n == 0:
            return 0, []
        counts = np.bincount(labeled.ravel())[1:]
        return int(n), sorted([int(c) for c in counts], reverse=True)
    except ImportError:
        # Fallback simples (4-conectividade em numpy/python)
        h, w = binary_mask.shape
        visited = np.zeros_like(binary_mask, dtype=bool)
        ys, xs = np.where(binary_mask)
        areas = []
        for y0, x0 in zip(ys, xs):
            if visited[y0, x0]:
                continue
            stack = [(int(y0), int(x0))]
            visited[y0, x0] = True
            area = 0
            while stack:
                cy, cx = stack.pop()
                area += 1
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and binary_mask[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
            areas.append(area)
        return len(areas), sorted(areas, reverse=True)


def main():
    csv_path = DATA_DIR / "bus_data.csv"
    df = pd.read_csv(csv_path)

    img_dir = DATA_DIR / "Images"
    mask_dir = DATA_DIR / "Masks"
    img_files = {p.stem: p for p in img_dir.glob("*.png")}
    mask_files = {p.stem: p for p in mask_dir.glob("*.png")}

    csv_ids = set(df["ID"].astype(str))
    expected_mask_ids = {i.replace("bus_", "mask_") for i in csv_ids}

    missing_imgs = sorted(csv_ids - set(img_files.keys()))
    orphan_imgs = sorted(set(img_files.keys()) - csv_ids)
    missing_masks = sorted(expected_mask_ids - set(mask_files.keys()))
    orphan_masks = sorted(set(mask_files.keys()) - expected_mask_ids)

    # Auditoria por imagem/máscara
    records = []
    issues = []
    sha_to_ids = {}
    img_modes = Counter()
    mask_modes = Counter()
    mask_unique_sets = Counter()

    for _, row in df.iterrows():
        img_id = str(row["ID"])
        mask_id = img_id.replace("bus_", "mask_")
        img_path = img_files.get(img_id)
        mask_path = mask_files.get(mask_id)

        if img_path is None or mask_path is None:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "missing_file", "detail": f"img={img_path}, mask={mask_path}"})
            continue

        # Hash para duplicatas exatas
        raw_bytes = img_path.read_bytes()
        sha = hashlib.sha256(raw_bytes).hexdigest()
        sha_to_ids.setdefault(sha, []).append(img_id)

        with Image.open(img_path) as im:
            img_modes[im.mode] += 1
            actual_w, actual_h = im.size
            arr = np.array(im)

        with Image.open(mask_path) as mk:
            mask_modes[mk.mode] += 1
            mk_w, mk_h = mk.size
            m_arr = np.array(mk)

        # Checa cor (se RGB com pixels coloridos - possíveis marcadores/Doppler)
        has_color_pixels = False
        color_pixel_ratio = 0.0
        if arr.ndim == 3 and arr.shape[2] >= 3:
            diff_rg = np.abs(arr[:, :, 0].astype(int) - arr[:, :, 1].astype(int))
            diff_gb = np.abs(arr[:, :, 1].astype(int) - arr[:, :, 2].astype(int))
            color_mask = (diff_rg > 5) | (diff_gb > 5)
            color_pixel_ratio = float(color_mask.mean())
            has_color_pixels = color_pixel_ratio > 0.0005

        # Dimensões CSV vs reais vs máscara
        csv_w, csv_h = int(row["Width"]), int(row["Height"])
        if (actual_w, actual_h) != (csv_w, csv_h):
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "csv_dim_mismatch", "detail": f"csv=({csv_w},{csv_h}) actual=({actual_w},{actual_h})"})
        if (mk_w, mk_h) != (actual_w, actual_h):
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "mask_dim_mismatch", "detail": f"img=({actual_w},{actual_h}) mask=({mk_w},{mk_h})"})

        # Valores únicos da máscara
        if m_arr.ndim == 3:
            m_gray = m_arr[:, :, 0]
        else:
            m_gray = m_arr
        uniq_vals = tuple(int(v) for v in np.unique(m_gray))
        mask_unique_sets[uniq_vals if len(uniq_vals) <= 6 else ("non_binary_gt6", len(uniq_vals))] += 1

        if not set(uniq_vals).issubset({0, 1, 255}):
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "non_binary_mask", "detail": f"unique_count={len(uniq_vals)}, sample={uniq_vals[:6]}"})

        bin_mask = m_gray > 127 if m_gray.max() > 1 else m_gray > 0
        fg_pixels = int(bin_mask.sum())
        img_area = actual_w * actual_h
        mask_area_ratio = fg_pixels / img_area if img_area > 0 else 0.0

        n_comp, comp_areas = count_connected_components(bin_mask)
        if fg_pixels == 0:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "empty_mask", "detail": "0 foreground pixels"})
            mx = my = mw = mh = 0
        else:
            ys, xs = np.where(bin_mask)
            mx, my = int(xs.min()), int(ys.min())
            mw, mh = int(xs.max() - mx + 1), int(ys.max() - my + 1)

        if n_comp > 1:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "multi_component_mask", "detail": f"n_comp={n_comp}, areas={comp_areas[:5]}"})

        # Audita BBOX do CSV
        bbox = ast.literal_eval(str(row["BBOX"]))
        bx, by, bw, bh = [float(v) for v in bbox]
        oob = (bx < 0) or (by < 0) or (bx + bw > actual_w) or (by + bh > actual_h)
        invalid_box = (bw <= 0) or (bh <= 0)
        iou_mask_bbox = compute_iou_xywh((bx, by, bw, bh), (mx, my, mw, mh)) if fg_pixels > 0 else 0.0
        bbox_area_ratio = (bw * bh) / img_area if img_area > 0 else 0.0

        if oob:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "bbox_out_of_bounds", "detail": f"bbox={bbox}, img=({actual_w},{actual_h})"})
        if invalid_box:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "invalid_bbox", "detail": f"bbox={bbox}"})
        if iou_mask_bbox < 0.90:
            issues.append({"ID": img_id, "Case": row["Case"], "issue": "bbox_mask_mismatch", "detail": f"iou={iou_mask_bbox:.4f}, csv={bbox}, mask=[{mx},{my},{mw},{mh}]"})

        # Checa lesão tocando a borda da imagem
        touches_border = False
        if fg_pixels > 0:
            touches_border = (mx == 0) or (my == 0) or (mx + mw >= actual_w) or (my + mh >= actual_h)

        # Checa bordas pretas (margens zeradas)
        gray = arr.mean(axis=2) if arr.ndim == 3 else arr
        zero_border_ratio = float((gray == 0).mean())

        records.append({
            "ID": img_id,
            "Case": int(row["Case"]),
            "Pathology": row["Pathology"],
            "BIRADS": row["BIRADS"],
            "Histology": row["Histology"],
            "Device": row["Device"],
            "Side": row["Side"],
            "actual_w": actual_w,
            "actual_h": actual_h,
            "aspect_ratio": actual_w / actual_h,
            "fg_pixels": fg_pixels,
            "mask_area_ratio": mask_area_ratio,
            "bbox_w": bw,
            "bbox_h": bh,
            "bbox_area_ratio": bbox_area_ratio,
            "bbox_aspect": bw / bh if bh > 0 else np.nan,
            "iou_mask_bbox": iou_mask_bbox,
            "n_components": n_comp,
            "touches_border": touches_border,
            "has_color_pixels": has_color_pixels,
            "color_pixel_ratio": color_pixel_ratio,
            "zero_pixel_ratio": zero_border_ratio,
            "mean_intensity": float(gray.mean()),
            "std_intensity": float(gray.std()),
        })

    rec_df = pd.DataFrame(records)
    issues_df = pd.DataFrame(issues)

    # Duplicatas exatas
    exact_dups = {k: v for k, v in sha_to_ids.items() if len(v) > 1}
    for sha, ids in exact_dups.items():
        issues.append({"ID": ",".join(ids), "Case": -1, "issue": "exact_duplicate_image", "detail": f"count={len(ids)}, sha={sha[:12]}"})
    issues_df = pd.DataFrame(issues)

    # Consistência por paciente (Case)
    case_pathology_n = df.groupby("Case")["Pathology"].nunique()
    case_birads_n = df.groupby("Case")["BIRADS"].nunique()
    case_device_n = df.groupby("Case")["Device"].nunique()
    case_hist_n = df.groupby("Case")["Histology"].nunique()
    imgs_per_case = df.groupby("Case").size()

    # Checagem dos splits oficiais (5-fold e 10-fold)
    cv_audit = {}
    for cv_name in ["5-fold-cv.csv", "10-fold-cv.csv"]:
        cv_df = pd.read_csv(DATA_DIR / cv_name)
        fold_cols = [c for c in cv_df.columns if c.lower().startswith("fold") or c != "ID"]
        # Inspeciona estrutura exata
        cv_info = {
            "columns": list(cv_df.columns),
            "rows": int(len(cv_df)),
            "head": cv_df.head(3).to_dict(orient="records"),
        }
        # Verifica vazamento por paciente
        if "ID" in cv_df.columns:
            if "Case" in cv_df.columns:
                merged = cv_df.copy()
            else:
                merged = cv_df.merge(df[["ID", "Case"]], on="ID", how="left")
            leakage = {}
            for col in cv_df.columns:
                if col in ("ID", "Case", "Pathology", "BIRADS", "Histology", "Device", "Side"):
                    continue
                g = merged.groupby("Case")[col].nunique()
                leakage[col] = int((g > 1).sum())
            cv_info["patient_leakage_per_col"] = leakage
        cv_audit[cv_name] = cv_info

    # Cross-tab Device x Pathology (por imagem e por paciente)
    dev_path_img = pd.crosstab(df["Device"], df["Pathology"]).to_dict()
    case_first = df.drop_duplicates("Case")
    dev_path_case = pd.crosstab(case_first["Device"], case_first["Pathology"]).to_dict()
    birads_path = pd.crosstab(df["BIRADS"], df["Pathology"]).to_dict()

    # Missing values
    missing_cols = df.isna().sum().to_dict()
    missing_cols = {k: int(v) for k, v in missing_cols.items() if v > 0}

    summary = {
        "n_rows_csv": int(len(df)),
        "n_images_dir": len(img_files),
        "n_masks_dir": len(mask_files),
        "missing_imgs": missing_imgs,
        "orphan_imgs": orphan_imgs,
        "missing_masks": missing_masks,
        "orphan_masks": orphan_masks,
        "missing_csv_values": missing_cols,
        "exact_duplicate_groups": len(exact_dups),
        "exact_duplicates_detail": list(exact_dups.values())[:20],
        "n_unique_patients": int(df["Case"].nunique()),
        "images_per_patient_counts": {str(k): int(v) for k, v in imgs_per_case.value_counts().sort_index().items()},
        "patients_with_multi_pathology": int((case_pathology_n > 1).sum()),
        "patients_with_multi_birads": int((case_birads_n > 1).sum()),
        "patients_with_multi_device": int((case_device_n > 1).sum()),
        "patients_with_multi_histology": int((case_hist_n > 1).sum()),
        "pathology_by_image": {str(k): int(v) for k, v in df["Pathology"].value_counts().items()},
        "pathology_by_patient": {str(k): int(v) for k, v in case_first["Pathology"].value_counts().items()},
        "birads_by_image": {str(k): int(v) for k, v in df["BIRADS"].value_counts().sort_index().items()},
        "device_by_image": {str(k): int(v) for k, v in df["Device"].value_counts().items()},
        "side_by_image": {str(k): int(v) for k, v in df["Side"].value_counts(dropna=False).items()},
        "top_histology": {str(k): int(v) for k, v in df["Histology"].value_counts(dropna=False).head(15).items()},
        "n_unique_histology": int(df["Histology"].nunique(dropna=True)),
        "device_x_pathology_image": dev_path_img,
        "device_x_pathology_patient": dev_path_case,
        "birads_x_pathology_image": birads_path,
        "image_modes": dict(img_modes),
        "mask_modes": dict(mask_modes),
        "mask_unique_value_patterns": {str(k): int(v) for k, v in mask_unique_sets.items()},
        "resolution_stats": {
            "width_min": int(rec_df["actual_w"].min()),
            "width_median": float(rec_df["actual_w"].median()),
            "width_mean": float(rec_df["actual_w"].mean()),
            "width_max": int(rec_df["actual_w"].max()),
            "height_min": int(rec_df["actual_h"].min()),
            "height_median": float(rec_df["actual_h"].median()),
            "height_mean": float(rec_df["actual_h"].mean()),
            "height_max": int(rec_df["actual_h"].max()),
            "n_unique_resolutions": int(rec_df.groupby(["actual_w", "actual_h"]).ngroups),
        },
        "lesion_scale_stats": {
            "mask_area_ratio_min": float(rec_df["mask_area_ratio"].min()),
            "mask_area_ratio_q25": float(rec_df["mask_area_ratio"].quantile(0.25)),
            "mask_area_ratio_median": float(rec_df["mask_area_ratio"].median()),
            "mask_area_ratio_q75": float(rec_df["mask_area_ratio"].quantile(0.75)),
            "mask_area_ratio_max": float(rec_df["mask_area_ratio"].max()),
            "bbox_area_ratio_median": float(rec_df["bbox_area_ratio"].median()),
            "bbox_w_min": float(rec_df["bbox_w"].min()),
            "bbox_w_median": float(rec_df["bbox_w"].median()),
            "bbox_w_max": float(rec_df["bbox_w"].max()),
            "bbox_h_min": float(rec_df["bbox_h"].min()),
            "bbox_h_median": float(rec_df["bbox_h"].median()),
            "bbox_h_max": float(rec_df["bbox_h"].max()),
            "median_mask_area_ratio_by_pathology": {
                str(k): float(v) for k, v in rec_df.groupby("Pathology")["mask_area_ratio"].median().items()
            },
            "iou_mask_bbox_min": float(rec_df["iou_mask_bbox"].min()),
            "iou_mask_bbox_median": float(rec_df["iou_mask_bbox"].median()),
            "iou_mask_bbox_lt_099": int((rec_df["iou_mask_bbox"] < 0.99).sum()),
            "iou_mask_bbox_lt_090": int((rec_df["iou_mask_bbox"] < 0.90).sum()),
            "touches_border_count": int(rec_df["touches_border"].sum()),
            "has_color_pixels_count": int(rec_df["has_color_pixels"].sum()),
            "multi_component_masks": int((rec_df["n_components"] > 1).sum()),
        },
        "issues_count_by_type": {str(k): int(v) for k, v in issues_df["issue"].value_counts().items()} if len(issues_df) > 0 else {},
        "cv_splits_audit": cv_audit,
    }

    (OUT_DIR / "audit_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    rec_df.to_csv(OUT_DIR / "audit_per_image.csv", index=False)
    issues_df.to_csv(OUT_DIR / "audit_issues.csv", index=False)

    # Figura diagnóstica R1 (4 painéis — largura nativa compatível com SBC, fontes legíveis)
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 9.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "legend.fontsize": 8.2,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    dev_short_map = {
        "GE Logiq 5 @10-12MHz": "GE\nLogiq 5",
        "GE Logiq 7 @10-14MHz": "GE\nLogiq 7",
        "Toshiba Aplio 300 @12-14 MHz": "Toshiba",
        "U-Systems @10-14MHz": "U-Sys.",
    }
    dev_leg_map = {
        "GE\nLogiq 5": "GE Logiq 5",
        "GE\nLogiq 7": "GE Logiq 7",
        "Toshiba": "Toshiba",
        "U-Sys.": "U-Systems",
    }
    dev_order = ["GE\nLogiq 5", "GE\nLogiq 7", "Toshiba", "U-Sys."]
    df_plot = df.copy()
    df_plot["DeviceShort"] = df_plot["Device"].map(lambda x: dev_short_map.get(x, x))
    df_plot["PatPT"] = df_plot["Pathology"].map({"benign": "Benigno", "malignant": "Maligno"})
    rec_plot = rec_df.copy()
    rec_plot["DeviceShort"] = rec_plot["Device"].map(lambda x: dev_short_map.get(x, x))

    fig, axes = plt.subplots(2, 2, figsize=(6.6, 4.75), dpi=300)

    # 1. Patologia por Aparelho (viés de aquisição)
    ct = pd.crosstab(df_plot["DeviceShort"], df_plot["PatPT"]).reindex(dev_order)[["Benigno", "Maligno"]]
    ct.plot(kind="bar", stacked=True, ax=axes[0, 0], color=["#4C78A8", "#E45756"], edgecolor="white", linewidth=0.5, width=0.60)
    axes[0, 0].set_title("(a) Patologia por Aparelho")
    axes[0, 0].set_ylabel("Nº de Imagens")
    axes[0, 0].set_xlabel("")
    axes[0, 0].tick_params(axis="x", rotation=0)
    axes[0, 0].legend(title="", loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    axes[0, 0].grid(axis="y", alpha=0.25)

    # 2. Resoluções (Largura x Altura) por Aparelho
    dev_colors = {"GE\nLogiq 5": "#4C78A8", "GE\nLogiq 7": "#F58518", "Toshiba": "#54A24B", "U-Sys.": "#E45756"}
    for dev in dev_order:
        grp = rec_plot[rec_plot["DeviceShort"] == dev]
        axes[0, 1].scatter(grp["actual_w"], grp["actual_h"], alpha=0.55, s=14, label=dev_leg_map[dev], color=dev_colors[dev], edgecolors="none")
    axes[0, 1].set_title("(b) Resolução por Aparelho")
    axes[0, 1].set_xlabel("Largura (px)")
    axes[0, 1].set_ylabel("Altura (px)")
    axes[0, 1].legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, markerscale=1.3, handletextpad=0.3)
    axes[0, 1].grid(alpha=0.25)

    # 3. Razão área da lesão / área da imagem por Patologia
    for pat, lbl_pt, col in [("benign", "Benigno", "#4C78A8"), ("malignant", "Maligno", "#E45756")]:
        sub = rec_plot.loc[rec_plot["Pathology"] == pat, "mask_area_ratio"] * 100
        med_str = f"{sub.median():.1f}".replace(".", ",")
        axes[1, 0].hist(sub, bins=30, alpha=0.62, label=f"{lbl_pt} (med. {med_str}%)", color=col, edgecolor="white", linewidth=0.3)
    axes[1, 0].set_title("(c) Área Relativa da Lesão")
    axes[1, 0].set_xlabel("Área da máscara / imagem (%)")
    axes[1, 0].set_ylabel("Frequência")
    axes[1, 0].legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.9)
    axes[1, 0].grid(axis="y", alpha=0.25)

    # 4. BI-RADS vs Patologia
    ct_b = pd.crosstab(df_plot["BIRADS"], df_plot["PatPT"])[["Benigno", "Maligno"]]
    ct_b.plot(kind="bar", stacked=True, ax=axes[1, 1], color=["#4C78A8", "#E45756"], edgecolor="white", linewidth=0.5, width=0.60)
    axes[1, 1].set_title("(d) BI-RADS vs. Biópsia")
    axes[1, 1].set_xlabel("Categoria BI-RADS")
    axes[1, 1].set_ylabel("Nº de Imagens")
    axes[1, 1].set_ylim(0, 770)
    axes[1, 1].tick_params(axis="x", rotation=0)
    axes[1, 1].legend(title="", loc="upper right", frameon=True, facecolor="white", framealpha=0.92)
    axes[1, 1].grid(axis="y", alpha=0.25)

    plt.tight_layout(pad=0.9, w_pad=1.1, h_pad=1.2)
    plt.savefig(OUT_DIR / "r1_audit_overview.png", bbox_inches="tight", dpi=300)
    plt.close()

    # Figura diagnóstica do defeito bus_0845-s (alta legibilidade, legenda acima da imagem)
    anom_rows = df[df["ID"] == "bus_0845-s"]
    if len(anom_rows) > 0:
        arow = anom_rows.iloc[0]
        img_a = np.array(Image.open(DATA_DIR / "Images" / "bus_0845-s.png"))
        msk_a = (np.array(Image.open(DATA_DIR / "Masks" / "mask_0845-s.png")) > 0).astype(np.uint8)
        cx, cy, cw, ch = ast.literal_eval(str(arow["BBOX"]))
        ys_a, xs_a = np.where(msk_a > 0)
        mx1, my1, mx2, my2 = int(xs_a.min()), int(ys_a.min()), int(xs_a.max()), int(ys_a.max())
        mw, mh = mx2 - mx1 + 1, my2 - my1 + 1
        iou_a = compute_iou_xywh((cx, cy, cw, ch), (mx1, my1, mw, mh))
        iou_str = f"{iou_a:.3f}".replace(".", ",")

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.4, 3.05), dpi=300)
        ax1.imshow(img_a, cmap="gray")
        ax1.set_title("Original (Maligno, BI-RADS 5)", fontsize=9.5, fontweight="bold", pad=5)
        ax1.axis("off")

        ax2.imshow(img_a, cmap="gray")
        overlay = np.zeros((*msk_a.shape, 4), dtype=np.float32)
        overlay[msk_a > 0] = [1.0, 0.15, 0.15, 0.42]
        ax2.imshow(overlay)
        ax2.add_patch(patches.Rectangle((cx, cy), cw, ch, lw=2.3, edgecolor="#00E5FF", facecolor="none"))
        ax2.add_patch(patches.Rectangle((mx1, my1), mw, mh, lw=2.3, edgecolor="#00E676", linestyle="--", facecolor="none"))
        ax2.set_title(f"CSV vs. Máscara (IoU = {iou_str})", fontsize=9.5, fontweight="bold", pad=5)
        ax2.axis("off")

        leg_handles = [
            patches.Patch(edgecolor="#00E5FF", facecolor="none", lw=2.2, label=f"Caixa CSV [{cx}, {cy}, {cw}, {ch}]"),
            patches.Patch(edgecolor="#00E676", facecolor="none", linestyle="--", lw=2.2, label=f"Caixa Máscara [{mx1}, {my1}, {mw}, {mh}]"),
            patches.Patch(facecolor=(1.0, 0.15, 0.15, 0.55), edgecolor="none", label="Máscara manual"),
        ]
        fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3,
                   frameon=True, facecolor="white", fontsize=8.2, columnspacing=1.0, handlelength=1.6)
        plt.tight_layout(rect=[0, 0, 1, 0.87], w_pad=0.8)
        plt.savefig(OUT_DIR / "bus_0845_s_anomaly.png", bbox_inches="tight", dpi=300)
        plt.close()

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
