"""Re-run val/test inference from a run's best_model.pt and regenerate the eval deliverables.

    python benchmark\\evaluate.py --run_dir runs\\track1_sequence_only\\deepsea_seed42
"""
from __future__ import annotations

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from core.data import load_columns, load_manifest  # noqa: E402
from core.trainer import EvalSet, predict, torch_load, write_eval_outputs  # noqa: E402
from core.utils import get_logger  # noqa: E402
from models.deepsea import build_deepsea  # noqa: E402
from models.danq import build_danq  # noqa: E402

MODEL_BUILDERS = {"DeepSEA": build_deepsea, "DanQ": build_danq}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--out_dir", default=None, help="default: the run_dir itself")
    ap.add_argument("--splits", nargs="+", default=["val", "test"], choices=["val", "test"])
    ap.add_argument("--dataset_dir", default=None)
    ap.add_argument("--pred_format", choices=["parquet", "tsv"], default=None)
    ap.add_argument("--eval_batch_size", type=int, default=None)
    args = ap.parse_args()

    out_dir = args.out_dir or args.run_dir
    os.makedirs(out_dir, exist_ok=True)
    log = get_logger(out_dir, "evaluate").info
    ckpt = torch_load(os.path.join(args.run_dir, "best_model.pt"))
    cfg = ckpt["config"]
    dataset_dir = args.dataset_dir or cfg["data"]["dataset_dir"]
    columns = load_columns(dataset_dir)
    if list(ckpt["columns"]) != columns:
        raise SystemExit("checkpoint target order differs from _columns.tsv")
    manifest = load_manifest(dataset_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MODEL_BUILDERS[cfg["model_name"]](cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state"])
    log(f"loaded {cfg['model_name']} epoch {ckpt['epoch']} (val macro AUPRC {ckpt['val_macro_auprc']:.5f}) on {device}")
    fmt = args.pred_format or cfg.get("export", {}).get("pred_format", "parquet")
    bs = args.eval_batch_size or cfg["train"].get("eval_batch_size", 512)
    amp, amp_dtype = cfg["train"].get("amp", False), cfg["train"].get("amp_dtype", "fp16")
    for split in args.splits:
        es = EvalSet(dataset_dir, split, cache_in_ram=True, log=log)
        P, loss = predict(model, es, device, bs, amp, amp_dtype)
        write_eval_outputs(out_dir, es, P, columns, manifest, fmt, log,
                           {"model_name": cfg["model_name"], "best_epoch": int(ckpt["epoch"]),
                            "seed": cfg["seed"], "loss": loss})
        es.close()


if __name__ == "__main__":
    main()
