#!/usr/bin/env python3
"""Run baseline/innovation training and export unified experiment summaries."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_ROOT = ROOT / "runs" / "experiments"
TRAIN_PROJECT_DEFAULT = EXPERIMENT_ROOT / "train"
GENERATED_DIR = EXPERIMENT_ROOT / "generated"
DATASET_ROOT_DEFAULT = ROOT / "datasets" / "float"
CLASSES_FILE_DEFAULT = DATASET_ROOT_DEFAULT / "labels" / "train" / "classes.txt"
DATA_YAML_GENERATED = GENERATED_DIR / "float_auto.yaml"
SUMMARY_ALL_CSV = EXPERIMENT_ROOT / "summary_all.csv"
FINAL_TABLE_CSV = EXPERIMENT_ROOT / "final_table_latest.csv"
FINAL_TABLE_MD = EXPERIMENT_ROOT / "final_table_latest.md"

MODEL_PATHS = {
    "baseline": ROOT / "ultralytics-main" / "ultralytics" / "cfg" / "models" / "v8" / "YOLOv8n.yaml",
    "innovation": ROOT / "ultralytics-main" / "ultralytics" / "cfg" / "models" / "v8" / "4-yolov8-improve-DW.yaml",
}

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run YOLO experiment with a fixed baseline/innovation recipe.")
    parser.add_argument("--variant", choices=("baseline", "innovation"), required=True)
    parser.add_argument("--epochs", type=int, default=1000)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--device", default=None, help="e.g. cpu, 0, 0,1")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--name", default=None, help="Experiment run name.")
    parser.add_argument("--project", default=str(TRAIN_PROJECT_DEFAULT), help="Ultralytics project dir.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fraction", type=float, default=1.0, help="Fraction of data used for training.")
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        if hasattr(value, "item"):
            value = value.item()
        return float(value)
    except Exception:
        return None


def warning_if_not_venv() -> None:
    preferred = (ROOT / ".venv" / "bin" / "python").resolve()
    current = Path(sys.executable).resolve()
    if preferred.exists() and preferred != current:
        print(
            f"[WARN] Preferred interpreter is {preferred}, but current is {current}. "
            "Use scripts/run_baseline.sh or scripts/run_innovation.sh for auto-selection.",
            flush=True,
        )


def read_class_names(classes_file: Path) -> list[str]:
    if not classes_file.is_file():
        raise FileNotFoundError(f"classes.txt not found: {classes_file}")
    names = [line.strip() for line in classes_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not names:
        raise ValueError(f"No class names found in {classes_file}")
    return names


def _image_stems(split_dir: Path) -> set[str]:
    stems: set[str] = set()
    for file in split_dir.iterdir():
        if file.is_file() and file.suffix.lower() in IMAGE_SUFFIXES:
            stems.add(file.stem)
    return stems


def validate_dataset(dataset_root: Path, class_names: list[str]) -> dict[str, int]:
    required_dirs = [
        dataset_root / "images" / "train",
        dataset_root / "images" / "val",
        dataset_root / "labels" / "train",
        dataset_root / "labels" / "val",
    ]
    for req in required_dirs:
        if not req.is_dir():
            raise FileNotFoundError(f"Required dataset directory missing: {req}")

    summary: dict[str, int] = {}
    n_classes = len(class_names)

    for split in ("train", "val"):
        image_dir = dataset_root / "images" / split
        label_dir = dataset_root / "labels" / split
        image_stems = _image_stems(image_dir)
        label_files = sorted(p for p in label_dir.glob("*.txt") if p.name != "classes.txt")

        if not image_stems:
            raise ValueError(f"No images found in {image_dir}")
        if not label_files:
            raise ValueError(f"No label files found in {label_dir}")

        checked_boxes = 0
        for label_file in label_files:
            if label_file.stem not in image_stems:
                raise ValueError(
                    f"Label file has no matching image in split '{split}': {label_file.name} "
                    f"(expected stem in {image_dir})"
                )
            lines = label_file.read_text(encoding="utf-8").splitlines()
            for line_num, raw in enumerate(lines, start=1):
                line = raw.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) < 5:
                    raise ValueError(
                        f"Invalid label format in {label_file}:{line_num}. "
                        f"Expected 'class x_center y_center width height', got: {raw}"
                    )
                try:
                    cls_float = float(parts[0])
                except ValueError as exc:
                    raise ValueError(
                        f"Invalid class id in {label_file}:{line_num}: {parts[0]}"
                    ) from exc
                cls_id = int(cls_float)
                if cls_float != cls_id:
                    raise ValueError(
                        f"Class id must be integer-like in {label_file}:{line_num}, got: {parts[0]}"
                    )
                if cls_id < 0 or cls_id >= n_classes:
                    raise ValueError(
                        f"Class id out of range in {label_file}:{line_num}: {cls_id}, "
                        f"valid range is [0, {n_classes - 1}]"
                    )
                checked_boxes += 1

        summary[f"{split}_images"] = len(image_stems)
        summary[f"{split}_labels"] = len(label_files)
        summary[f"{split}_boxes"] = checked_boxes

    return summary


def write_generated_data_yaml(dataset_root: Path, class_names: list[str], output_yaml: Path) -> Path:
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "path": str(dataset_root.resolve()),
        "train": "images/train",
        "val": "images/val",
        "names": {i: name for i, name in enumerate(class_names)},
    }
    with output_yaml.open("w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False, allow_unicode=False)
    return output_yaml


def best_epoch_from_results_csv(results_csv: Path) -> tuple[int | None, int | None]:
    """Return (best_epoch_by_map5095, last_epoch)."""
    if not results_csv.is_file():
        return None, None

    with results_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None, None

    best_epoch: int | None = None
    best_map = float("-inf")
    last_epoch: int | None = None
    for row in rows:
        try:
            epoch = int(float(row["epoch"]))
            metric = float(row["metrics/mAP50-95(B)"])
        except (KeyError, TypeError, ValueError):
            continue
        last_epoch = epoch
        if metric > best_map:
            best_map = metric
            best_epoch = epoch
    return best_epoch, last_epoch


def build_train_kwargs(args: argparse.Namespace, data_yaml: Path, run_name: str) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "epochs": args.epochs,
        "patience": args.patience,
        "batch": args.batch,
        "imgsz": args.imgsz,
        "save": True,
        "save_period": -1,
        "cache": False,
        "workers": args.workers,
        "project": str(Path(args.project).resolve()),
        "name": run_name,
        "exist_ok": False,
        "pretrained": False,
        "optimizer": "auto",
        "verbose": True,
        "seed": args.seed,
        "deterministic": True,
        "single_cls": False,
        "rect": False,
        "cos_lr": False,
        "resume": False,
        "amp": False,
        "fraction": args.fraction,
        "profile": False,
        "freeze": None,
        "overlap_mask": True,
        "mask_ratio": 4,
        "dropout": 0.0,
        "lr0": 0.01,
        "lrf": 0.01,
        "momentum": 0.937,
        "weight_decay": 0.0005,
        "warmup_epochs": 3.0,
        "warmup_momentum": 0.8,
        "warmup_bias_lr": 0.1,
        "box": 7.5,
        "cls": 0.5,
        "dfl": 1.5,
        "pose": 12.0,
        "kobj": 1.0,
        "label_smoothing": 0.0,
        "nbs": 64,
        "hsv_h": 0.015,
        "hsv_s": 0.7,
        "hsv_v": 0.4,
        "translate": 0.1,
        "scale": 0.9,
        "shear": 0.0,
        "perspective": 0.0,
        "flipud": 0.0,
        "fliplr": 0.5,
        "mosaic": 1.0,
        "mixup": 0.0,
        "copy_paste": 0.5,
        "close_mosaic": 10,
        "degrees": 0.0,
    }
    if args.device is not None:
        kwargs["device"] = args.device
    return kwargs


def extract_metrics(metrics: Any) -> dict[str, float | None]:
    results_dict = getattr(metrics, "results_dict", {}) or {}
    precision = to_float(results_dict.get("metrics/precision(B)"))
    recall = to_float(results_dict.get("metrics/recall(B)"))
    map50 = to_float(results_dict.get("metrics/mAP50(B)"))
    map5095 = to_float(results_dict.get("metrics/mAP50-95(B)"))

    box = getattr(metrics, "box", None)
    if precision is None and box is not None:
        precision = to_float(getattr(box, "mp", None))
    if recall is None and box is not None:
        recall = to_float(getattr(box, "mr", None))
    if map50 is None and box is not None:
        map50 = to_float(getattr(box, "map50", None))
    if map5095 is None and box is not None:
        map5095 = to_float(getattr(box, "map", None))

    return {
        "precision_B": precision,
        "recall_B": recall,
        "map50_B": map50,
        "map50_95_B": map5095,
    }


def append_csv_row(csv_path: Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    exists = csv_path.is_file()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def parse_iso(value: str) -> float:
    try:
        return datetime.fromisoformat(value).timestamp()
    except Exception:
        return 0.0


def write_latest_tables(summary_csv: Path, csv_out: Path, md_out: Path) -> None:
    if not summary_csv.is_file():
        return

    with summary_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return

    latest: dict[str, dict[str, str]] = {}
    for row in rows:
        variant = row.get("variant", "")
        if variant not in {"baseline", "innovation"}:
            continue
        if variant not in latest:
            latest[variant] = row
            continue
        if parse_iso(row.get("timestamp_utc", "")) >= parse_iso(latest[variant].get("timestamp_utc", "")):
            latest[variant] = row

    ordered = [latest[v] for v in ("baseline", "innovation") if v in latest]
    if not ordered:
        return

    table_fields = [
        "variant",
        "timestamp_utc",
        "model_yaml",
        "run_dir",
        "best_pt",
        "precision_B",
        "recall_B",
        "map50_B",
        "map50_95_B",
        "best_epoch",
        "last_epoch",
    ]

    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=table_fields)
        writer.writeheader()
        for row in ordered:
            writer.writerow({k: row.get(k, "") for k in table_fields})

    lines = [
        "| " + " | ".join(table_fields) + " |",
        "| " + " | ".join(["---"] * len(table_fields)) + " |",
    ]
    for row in ordered:
        lines.append("| " + " | ".join(str(row.get(k, "")) for k in table_fields) + " |")
    md_out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    warning_if_not_venv()

    if args.variant not in MODEL_PATHS:
        raise ValueError(f"Unknown variant: {args.variant}")
    model_yaml = MODEL_PATHS[args.variant].resolve()
    if not model_yaml.is_file():
        raise FileNotFoundError(f"Model YAML does not exist: {model_yaml}")

    dataset_root = DATASET_ROOT_DEFAULT.resolve()
    classes_file = CLASSES_FILE_DEFAULT.resolve()

    class_names = read_class_names(classes_file)
    dataset_stats = validate_dataset(dataset_root, class_names)
    data_yaml = write_generated_data_yaml(dataset_root, class_names, DATA_YAML_GENERATED.resolve())

    run_name = args.name or f"{args.variant}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    train_kwargs = build_train_kwargs(args, data_yaml, run_name)

    print(f"[INFO] Variant: {args.variant}")
    print(f"[INFO] Model YAML: {model_yaml}")
    print(f"[INFO] Data YAML: {data_yaml}")
    print(f"[INFO] Run name: {run_name}")
    print(f"[INFO] Dataset stats: {dataset_stats}")

    start_ts = utc_now()
    start_monotonic = time.perf_counter()

    model = YOLO(str(model_yaml), task="detect")
    model.train(**train_kwargs)

    run_dir = Path(model.trainer.save_dir).resolve()
    best_pt = run_dir / "weights" / "best.pt"
    if not best_pt.is_file():
        raise FileNotFoundError(f"best.pt not found: {best_pt}")

    val_model = YOLO(str(best_pt))
    val_kwargs: dict[str, Any] = {
        "data": str(data_yaml),
        "split": "val",
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "plots": False,
        "verbose": False,
    }
    if args.device is not None:
        val_kwargs["device"] = args.device
    metrics = val_model.val(**val_kwargs)

    elapsed_sec = round(time.perf_counter() - start_monotonic, 3)
    end_ts = utc_now()

    metric_values = extract_metrics(metrics)
    best_epoch, last_epoch = best_epoch_from_results_csv(run_dir / "results.csv")

    summary = {
        "timestamp_utc": end_ts,
        "variant": args.variant,
        "model_yaml": str(model_yaml),
        "data_yaml": str(data_yaml),
        "run_name": run_name,
        "run_dir": str(run_dir),
        "best_pt": str(best_pt),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "patience": args.patience,
        "device": args.device if args.device is not None else "",
        "workers": args.workers,
        "seed": args.seed,
        "fraction": args.fraction,
        "pretrained": False,
        "amp": False,
        "precision_B": metric_values["precision_B"],
        "recall_B": metric_values["recall_B"],
        "map50_B": metric_values["map50_B"],
        "map50_95_B": metric_values["map50_95_B"],
        "best_epoch": best_epoch if best_epoch is not None else "",
        "last_epoch": last_epoch if last_epoch is not None else "",
        "started_at_utc": start_ts,
        "duration_sec": elapsed_sec,
    }

    summary_json = run_dir / "summary.json"
    summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")

    fieldnames = [
        "timestamp_utc",
        "variant",
        "model_yaml",
        "data_yaml",
        "run_name",
        "run_dir",
        "best_pt",
        "epochs",
        "imgsz",
        "batch",
        "patience",
        "device",
        "workers",
        "seed",
        "fraction",
        "pretrained",
        "amp",
        "precision_B",
        "recall_B",
        "map50_B",
        "map50_95_B",
        "best_epoch",
        "last_epoch",
        "started_at_utc",
        "duration_sec",
    ]
    append_csv_row(SUMMARY_ALL_CSV, summary, fieldnames)
    write_latest_tables(SUMMARY_ALL_CSV, FINAL_TABLE_CSV, FINAL_TABLE_MD)

    print(f"[OK] Summary JSON: {summary_json}")
    print(f"[OK] Summary CSV: {SUMMARY_ALL_CSV}")
    print(f"[OK] Latest table CSV: {FINAL_TABLE_CSV}")
    print(f"[OK] Latest table MD: {FINAL_TABLE_MD}")


if __name__ == "__main__":
    main()
