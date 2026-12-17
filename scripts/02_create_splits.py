"""
Etapa 4 — Geração do conjunto de caixas derivadas das máscaras verificadas,
divisão estrita por paciente (R2: 70/15/15 estratificada por Pathology x Device),
exportação para formato YOLO e painel amostral estratificado por aparelho (R1).
"""

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedShuffleSplit


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = PROJECT_ROOT / "data" / "raw" / "BUSBRA"
PROC_DIR = PROJECT_ROOT / "data" / "processed"
YOLO_DIR = PROC_DIR / "yolo_busbra"
AUDIT_DIR = PROJECT_ROOT / "outputs" / "audit"

SPLIT_SEED = 2026
CLASS_MAP = {"benign": 0, "malignant": 1}


def extract_mask_bbox(mask_path: Path):
    """Retorna (x1, y1, x2, y2, w_img, h_img, mask_area) a partir da máscara binária."""
    with Image.open(mask_path) as mk:
        w_img, h_img = mk.size
        m_arr = np.array(mk)
    if m_arr.ndim == 3:
        m_arr = m_arr[:, :, 0]
    bin_mask = m_arr > 127 if m_arr.max() > 1 else m_arr > 0
    ys, xs = np.where(bin_mask)
    assert len(xs) > 0, f"Máscara vazia detectada: {mask_path}"
    x1, y1 = int(xs.min()), int(ys.min())
    x2, y2 = int(xs.max()) + 1, int(ys.max()) + 1  # exclusivo, em [0, W] e [0, H]
    return x1, y1, x2, y2, w_img, h_img, int(bin_mask.sum())


def build_device_artifact_panel(df: pd.DataFrame):
    """Gera painel visual com 24 imagens (6 por aparelho: 3 benign, 3 malignant) para inspeção R1."""
    rng = np.random.default_rng(SPLIT_SEED)
    devices = sorted(df["Device"].unique())
    n_rows = len(devices)
    n_cols = 6

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(16, 11.5), dpi=140)
    sampled_ids = []
    for r, dev in enumerate(devices):
        sub_b = df[(df["Device"] == dev) & (df["Pathology"] == "benign")]
        sub_m = df[(df["Device"] == dev) & (df["Pathology"] == "malignant")]
        # Seleciona pacientes distintos sempre que possível
        sel_b = sub_b.drop_duplicates("Case").sample(n=min(3, sub_b["Case"].nunique()), random_state=SPLIT_SEED)
        sel_m = sub_m.drop_duplicates("Case").sample(n=min(3, sub_m["Case"].nunique()), random_state=SPLIT_SEED)
        chosen = pd.concat([sel_b, sel_m], ignore_index=True)

        for c in range(n_cols):
            ax = axes[r, c]
            row = chosen.iloc[c]
            img_path = RAW_DIR / "Images" / f"{row['ID']}.png"
            im = np.array(Image.open(img_path))
            ax.imshow(im, cmap="gray")
            color = "#00E5FF" if row["Pathology"] == "benign" else "#FF5252"
            rect = patches.Rectangle(
                (row["x1"], row["y1"]),
                row["x2"] - row["x1"],
                row["y2"] - row["y1"],
                linewidth=1.5,
                edgecolor=color,
                facecolor="none",
            )
            ax.add_patch(rect)
            tag = "B" if row["Pathology"] == "benign" else "M"
            ax.set_title(f"{row['ID']} ({tag}, BI-{row['BIRADS']})", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                short_dev = dev.split("@")[0].strip()
                ax.set_ylabel(short_dev, fontsize=9, fontweight="bold")
            sampled_ids.append({
                "Device": dev,
                "ID": row["ID"],
                "Case": int(row["Case"]),
                "Pathology": row["Pathology"],
                "BIRADS": int(row["BIRADS"]),
            })

    fig.suptitle(
        "Amostra Estratificada por Aparelho (6 imgs/aparelho: 3 Benignas [ciano], 3 Malignas [vermelho])",
        fontsize=12,
        fontweight="bold",
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = AUDIT_DIR / "r1_device_artifacts_sample.png"
    plt.savefig(out_png, bbox_inches="tight")
    plt.close()
    pd.DataFrame(sampled_ids).to_csv(AUDIT_DIR / "r1_device_artifacts_sample.csv", index=False)
    print(f"Painel amostral salvo em: {out_png}")


def export_yolo_dataset(df: pd.DataFrame):
    """Exporta imagens e rótulos no formato Ultralytics YOLO usando as caixas derivadas das máscaras."""
    if YOLO_DIR.exists():
        shutil.rmtree(YOLO_DIR)

    for split in ("train", "val", "test"):
        (YOLO_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (YOLO_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)

    for _, row in df.iterrows():
        split = row["split"]
        img_id = row["ID"]
        src_img = RAW_DIR / "Images" / f"{img_id}.png"
        dst_img = YOLO_DIR / "images" / split / f"{img_id}.png"
        shutil.copy2(src_img, dst_img)

        w_img = float(row["img_w"])
        h_img = float(row["img_h"])
        x1, y1, x2, y2 = float(row["x1"]), float(row["y1"]), float(row["x2"]), float(row["y2"])
        cx = ((x1 + x2) / 2.0) / w_img
        cy = ((y1 + y2) / 2.0) / h_img
        bw = (x2 - x1) / w_img
        bh = (y2 - y1) / h_img
        cls_id = int(row["class_id"])

        assert 0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < bw <= 1.0 and 0.0 < bh <= 1.0, (
            f"Caixa YOLO fora de [0,1] em {img_id}: {cx},{cy},{bw},{bh}"
        )
        lbl_path = YOLO_DIR / "labels" / split / f"{img_id}.txt"
        lbl_path.write_text(f"{cls_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")

    yaml_text = (
        f"path: {YOLO_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "names:\n"
        "  0: benign\n"
        "  1: malignant\n"
    )
    (YOLO_DIR / "dataset.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Dataset YOLO exportado em: {YOLO_DIR}")


def main():
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(RAW_DIR / "bus_data.csv")

    # 1. Derivar caixas exatas das máscaras binárias verificadas
    bbox_rows = []
    for _, row in df.iterrows():
        img_id = str(row["ID"])
        mask_path = RAW_DIR / "Masks" / f"{img_id.replace('bus_', 'mask_')}.png"
        x1, y1, x2, y2, w_img, h_img, mask_area = extract_mask_bbox(mask_path)
        bbox_rows.append({
            "ID": img_id,
            "img_w": w_img,
            "img_h": h_img,
            "x1": x1,
            "y1": y1,
            "x2": x2,
            "y2": y2,
            "box_w": x2 - x1,
            "box_h": y2 - y1,
            "mask_area": mask_area,
            "mask_area_ratio": mask_area / (w_img * h_img),
            "bbox_area_ratio": ((x2 - x1) * (y2 - y1)) / (w_img * h_img),
        })
    bbox_df = pd.DataFrame(bbox_rows)
    df = df.merge(bbox_df, on="ID", how="left")
    df["class_id"] = df["Pathology"].map(CLASS_MAP).astype(int)

    # 2. Divisão estrita por paciente (Case), estratificada por Pathology x Device (70 / 15 / 15)
    patient_df = df.groupby("Case", as_index=False).agg(
        Pathology=("Pathology", "first"),
        Device=("Device", "first"),
        n_images=("ID", "count"),
    )
    patient_df["strata"] = patient_df["Pathology"] + "__" + patient_df["Device"]

    # Passo A: 70% train vs 30% temp (val+test)
    sss1 = StratifiedShuffleSplit(n_splits=1, test_size=0.30, random_state=SPLIT_SEED)
    train_idx, temp_idx = next(sss1.split(patient_df, patient_df["strata"]))
    train_patients = patient_df.iloc[train_idx].copy()
    temp_patients = patient_df.iloc[temp_idx].copy()

    # Passo B: 50% / 50% do temp -> 15% val e 15% test
    sss2 = StratifiedShuffleSplit(n_splits=1, test_size=0.50, random_state=SPLIT_SEED)
    val_idx, test_idx = next(sss2.split(temp_patients, temp_patients["strata"]))
    val_patients = temp_patients.iloc[val_idx].copy()
    test_patients = temp_patients.iloc[test_idx].copy()

    case_to_split = {}
    for c in train_patients["Case"]:
        case_to_split[int(c)] = "train"
    for c in val_patients["Case"]:
        case_to_split[int(c)] = "val"
    for c in test_patients["Case"]:
        case_to_split[int(c)] = "test"

    df["split"] = df["Case"].map(case_to_split)

    # 3. Verificações estritas anti-vazamento (R2)
    train_cases = set(df.loc[df["split"] == "train", "Case"])
    val_cases = set(df.loc[df["split"] == "val", "Case"])
    test_cases = set(df.loc[df["split"] == "test", "Case"])

    assert len(train_cases & val_cases) == 0, "VAZAMENTO train <-> val!"
    assert len(train_cases & test_cases) == 0, "VAZAMENTO train <-> test!"
    assert len(val_cases & test_cases) == 0, "VAZAMENTO val <-> test!"
    assert len(train_cases | val_cases | test_cases) == df["Case"].nunique()
    assert df["split"].isna().sum() == 0

    # Tercis de escala (calculados SOMENTE no treino para não vazar estatística do teste!)
    q33, q67 = df.loc[df["split"] == "train", "mask_area_ratio"].quantile([1 / 3, 2 / 3]).tolist()
    def assign_scale(r):
        if r <= q33:
            return "small"
        elif r <= q67:
            return "medium"
        return "large"
    df["scale_bin"] = df["mask_area_ratio"].map(assign_scale)

    # Salvar tabela mestre congelada
    out_csv = PROC_DIR / "busbra_splits.csv"
    df.to_csv(out_csv, index=False)

    # Resumo estatístico da divisão
    summary = {
        "split_seed": SPLIT_SEED,
        "patient_overlap_train_val": len(train_cases & val_cases),
        "patient_overlap_train_test": len(train_cases & test_cases),
        "patient_overlap_val_test": len(val_cases & test_cases),
        "scale_tertile_thresholds_from_train": {"q33": float(q33), "q67": float(q67)},
        "splits": {},
    }
    for sp in ("train", "val", "test"):
        sub = df[df["split"] == sp]
        sub_p = sub.drop_duplicates("Case")
        summary["splits"][sp] = {
            "n_images": int(len(sub)),
            "pct_images": round(100.0 * len(sub) / len(df), 2),
            "n_patients": int(sub["Case"].nunique()),
            "pct_patients": round(100.0 * sub["Case"].nunique() / df["Case"].nunique(), 2),
            "pathology_images": {str(k): int(v) for k, v in sub["Pathology"].value_counts().items()},
            "malignant_rate_images_pct": round(100.0 * (sub["Pathology"] == "malignant").mean(), 2),
            "pathology_patients": {str(k): int(v) for k, v in sub_p["Pathology"].value_counts().items()},
            "device_images": {str(k): int(v) for k, v in sub["Device"].value_counts().items()},
            "device_patients": {str(k): int(v) for k, v in sub_p["Device"].value_counts().items()},
            "scale_bins_images": {str(k): int(v) for k, v in sub["scale_bin"].value_counts().items()},
        }

    (PROC_DIR / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    # 4. Painel visual de artefatos por aparelho (R1)
    build_device_artifact_panel(df)

    # 5. Exportar dataset YOLO com caixas derivadas das máscaras
    export_yolo_dataset(df)

    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
