"""Train DeepSEA on dataset v2 and write the full protocol deliverables folder.

Example (from the "TFBS Prediction" folder):
    python benchmark\\train.py --config benchmark\\configs\\deepsea.json
    python benchmark\\train.py --config benchmark\\configs\\deepsea.json --resume
    python benchmark\\train.py --config benchmark\\configs\\deepsea.json --smoke     # quick pipeline check
"""
from __future__ import annotations

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from core.trainer import train_and_evaluate  # noqa: E402
from models.deepsea import build_deepsea  # noqa: E402
from models.danq import build_danq  # noqa: E402

MODEL_BUILDERS = {"DeepSEA": build_deepsea, "DanQ": build_danq}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=os.path.join(HERE, "configs", "deepsea.json"))
    ap.add_argument("--run_dir", default=None, help="default: runs/<track>/<model>_seed<seed>")
    ap.add_argument("--dataset_dir", default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--train_mode", choices=["auto", "gpu", "ram", "stream"], default=None)
    ap.add_argument("--max_epochs", type=int, default=None)
    ap.add_argument("--patience", type=int, default=None)
    ap.add_argument("--pred_format", choices=["parquet", "tsv"], default=None)
    ap.add_argument("--resume", action="store_true", help="continue from last_state.pt in run_dir")
    ap.add_argument("--skip_test", action="store_true",
                    help="do not open, score or export the test split (val-only run)")
    ap.add_argument("--smoke", action="store_true",
                    help="pipeline check: 200k train rows, 2 epochs x 2000 steps, full val/test export")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if args.dataset_dir:
        cfg["data"]["dataset_dir"] = args.dataset_dir
    if not os.path.isabs(cfg["data"]["dataset_dir"]):
        cfg["data"]["dataset_dir"] = os.path.normpath(os.path.join(PROJECT_ROOT, cfg["data"]["dataset_dir"]))
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.train_mode:
        cfg["data"]["train_mode"] = args.train_mode
    if args.max_epochs is not None:
        cfg["train"]["max_epochs"] = args.max_epochs
    if args.patience is not None:
        cfg["train"]["patience"] = args.patience
    if args.pred_format:
        cfg["export"]["pred_format"] = args.pred_format
    if args.skip_test:
        cfg["skip_test"] = True
    if args.smoke:
        cfg["data"]["train_subset_rows"] = 200_000
        cfg["train"]["max_epochs"] = 2
        cfg["train"]["max_train_batches"] = 2000
        cfg["train"]["log_every"] = 500
        cfg["smoke_test"] = True

    model_name = cfg["model_name"]
    if model_name not in MODEL_BUILDERS:
        raise SystemExit(f"unknown model {model_name!r}; available: {list(MODEL_BUILDERS)}")
    run_dir = args.run_dir or os.path.join(
        PROJECT_ROOT, "runs", cfg.get("track", "track1_sequence_only"),
        f"{model_name.lower()}_seed{cfg['seed']}" + ("_smoke" if args.smoke else ""))
    if os.path.exists(os.path.join(run_dir, "best_model.pt")) and not args.resume:
        raise SystemExit(f"{run_dir} already contains best_model.pt; use --resume or a different --run_dir")
    results = train_and_evaluate(cfg, run_dir, MODEL_BUILDERS[model_name], resume=args.resume)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
