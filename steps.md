# Experiment Steps

This project provides two ready-to-run scripts:
- Baseline: `YOLOv8n.yaml`
- Innovation: `4-yolov8-improve-DW.yaml`

Both use full-budget defaults:
- `epochs=1000`
- `imgsz=1280`
- `batch=16`
- `patience=50`
- `pretrained=False`
- `amp=False`

## 1) Activate environment

```bash
cd /Users/wf24018/home/Improve
source .venv/bin/activate
```

## 2) Run baseline

```bash
bash scripts/run_baseline.sh
```

## 3) Run innovation

```bash
bash scripts/run_innovation.sh
```

## 4) Optional parameter overrides

Example:

```bash
bash scripts/run_baseline.sh --epochs 300 --device 0
```

You can override:
- `--epochs`
- `--imgsz`
- `--batch`
- `--device`
- `--workers`
- `--name`
- `--project`

## 5) Quick smoke test (before full run)

Use a tiny budget to verify script flow:

```bash
bash scripts/run_baseline.sh --epochs 1 --imgsz 640 --batch 2 --workers 0 --fraction 0.02 --device cpu
bash scripts/run_innovation.sh --epochs 1 --imgsz 640 --batch 2 --workers 0 --fraction 0.02 --device cpu
```

## 6) Output files for final table

Per-run outputs:
- `<run_dir>/weights/best.pt`
- `<run_dir>/summary.json`

Global summary and latest comparison table:
- `runs/experiments/summary_all.csv`
- `runs/experiments/final_table_latest.csv`
- `runs/experiments/final_table_latest.md`

`final_table_latest.*` always keeps the latest one baseline row and latest one innovation row.
