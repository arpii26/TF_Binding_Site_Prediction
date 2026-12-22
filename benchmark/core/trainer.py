"""Training loop with masked-AUPRC checkpointing, final evaluation and prediction export.

Protocol mapping:
  * 495 logits in _columns.tsv order                    -> models/deepsea.py
  * unweighted masked BCE                               -> core/loss.py
  * no built-in / full-matrix AUC anywhere              -> only core/metrics.score_targets is used
  * checkpoint on masked val macro AUPRC (RC-averaged), max_epochs=60, patience 3-5
  * best checkpoint (reloaded from disk) is used for val/test export, never the last epoch
  * val/test predictions: sigmoid -> 0.5*(p_fwd+p_rc) -> one row per labelled entry
"""
from __future__ import annotations

import csv
import math
import os
import time
from datetime import datetime
from typing import Optional

import numpy as np
import torch

from .batching import ChunkStreamBatches, GpuResidentBatches, HostRamBatches
from .data import N_TARGETS, H5Split, labels_per_bin, load_columns, load_manifest
from .export import export_predictions
from .loss import masked_bce_with_logits
from .metrics import score_targets, write_per_target_csv
from .utils import available_ram_bytes, get_logger, hardware_info, set_seed, write_json

HISTORY_FIELDS = [
    "epoch", "train_loss", "val_loss", "val_macro_auprc", "val_macro_auroc", "elapsed_sec",
    "epoch_sec", "lr", "val_targets_scored", "is_best",
]
GiB = 2**30


# --------------------------------------------------------------------------- helpers
def torch_load(path: str, map_location="cpu"):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=map_location)


def make_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler("cuda", enabled=enabled)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=enabled)


def autocast_ctx(device: torch.device, amp: bool, amp_dtype: str):
    dtype = torch.bfloat16 if amp_dtype == "bf16" else torch.float16
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=bool(amp and device.type == "cuda"))


def save_atomic(obj, path: str) -> None:
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_history(path: str, history) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS)
        w.writeheader()
        for row in history:
            w.writerow(row)
    os.replace(tmp, path)


def build_optimizer(model: torch.nn.Module, ocfg: dict) -> torch.optim.Optimizer:
    name = str(ocfg.get("name", "sgd")).lower()
    lr = float(ocfg["lr"])
    wd = float(ocfg.get("weight_decay", 0.0))
    if name == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=float(ocfg.get("momentum", 0.0)),
            dampening=float(ocfg.get("dampening", 0.0)),
            weight_decay=wd,
            nesterov=bool(ocfg.get("nesterov", False)),
        )
    if name == "adam":
        betas = tuple(ocfg.get("betas", (0.9, 0.999)))
        return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, weight_decay=wd)
    if name == "adamw":
        betas = tuple(ocfg.get("betas", (0.9, 0.999)))
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=betas, weight_decay=wd)
    if name == "rmsprop":
        return torch.optim.RMSprop(
            model.parameters(),
            lr=lr,
            alpha=float(ocfg.get("alpha", 0.99)),
            momentum=float(ocfg.get("momentum", 0.0)),
            weight_decay=wd,
        )
    raise ValueError(f"unsupported optimizer {name!r}; expected sgd, adam, adamw, or rmsprop")


def count_params(model: torch.nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


# --------------------------------------------------------------------------- eval data
class EvalSet:
    """val/test split: labels per bin, coordinates, and X cached in RAM (or streamed from HDF5)."""

    def __init__(self, dataset_dir: str, split: str, cache_in_ram: bool, log=print):
        self.split = split
        self.h5 = H5Split(dataset_dir, split)
        self.bins = self.h5.bin_index()
        self.Y_rows = self.h5.read_rows("Y", log=log)
        self.Y_bin = labels_per_bin(self.Y_rows)
        self.X = self.h5.read_rows("X", log=log) if cache_in_ram else self.h5.X
        self.slab = self.h5.slab_rows()

    def close(self) -> None:
        self.X = None
        self.h5.close()


@torch.no_grad()
def predict(model, es: EvalSet, device: torch.device, batch_size: int, amp: bool = False, amp_dtype: str = "fp16"):
    """Return (P_bin (n_bins, 495) float32 RC-averaged probabilities, masked val/test loss on raw rows)."""
    if batch_size % 2 != 0:
        raise ValueError("eval batch size must be even to keep fwd/rc pairs together")
    model.eval()
    n = es.h5.n_rows
    P = np.empty((n // 2, N_TARGETS), dtype=np.float32)
    loss_sum = torch.zeros((), dtype=torch.float64, device=device)
    count = torch.zeros((), dtype=torch.int64, device=device)
    nb = device.type == "cuda"
    for a in range(0, n, es.slab):  # es.slab is even, so every batch starts on a fwd row
        b = min(n, a + es.slab)
        Xs = es.X[a:b]
        Ys = es.Y_rows[a:b]
        for i in range(0, b - a, batch_size):
            xb = torch.from_numpy(np.ascontiguousarray(Xs[i:i + batch_size])).to(device, non_blocking=nb).float()
            yb = torch.from_numpy(np.ascontiguousarray(Ys[i:i + batch_size])).to(device, non_blocking=nb)
            with autocast_ctx(device, amp, amp_dtype):
                logits = model(xb)
            logits = logits.float()
            _, s, c = masked_bce_with_logits(logits, yb)
            loss_sum += s.double()
            count += c
            p = torch.sigmoid(logits)  # sigmoid first ...
            p = 0.5 * (p[0::2] + p[1::2])  # ... then average fwd / rc
            r0 = (a + i) // 2
            P[r0:r0 + p.shape[0]] = p.cpu().numpy()
    val_loss = float(loss_sum.item() / max(int(count.item()), 1))
    return P, val_loss


def write_eval_outputs(run_dir: str, es: EvalSet, P: np.ndarray, columns, manifest, fmt: str, log=print,
                       extra_summary: Optional[dict] = None) -> dict:
    rows, summary = score_targets(es.Y_bin, P, columns, split=es.split, manifest=manifest, strict=True)
    if summary["targets_scored"] != len(columns):
        raise RuntimeError(f"only {summary['targets_scored']}/{len(columns)} targets scored on {es.split}")
    ext = "parquet" if fmt == "parquet" else "tsv"
    pred_path = os.path.join(run_dir, f"{es.split}_predictions.{ext}")
    t0 = time.time()
    n_rows = export_predictions(pred_path, es.Y_bin, P, columns, es.bins, es.split, fmt=fmt)
    if n_rows != summary["n_labelled_entries"]:
        raise RuntimeError(f"exported {n_rows} rows but {summary['n_labelled_entries']} labelled entries")
    log(f"[export] {pred_path} rows={n_rows:,} ({time.time() - t0:.1f}s)")
    write_per_target_csv(os.path.join(run_dir, f"{es.split}_per_target_metrics.csv"), rows)
    summary = dict(summary)
    summary["predictions_file"] = os.path.basename(pred_path)
    summary["prediction_rows"] = n_rows
    if extra_summary:
        summary.update(extra_summary)
    write_json(os.path.join(run_dir, f"{es.split}_metrics_summary.json"), summary)
    log(f"[{es.split}] macro AUPRC={summary['macro_auprc']:.5f} median AUPRC={summary['median_auprc']:.5f} "
        f"macro AUROC={summary['macro_auroc']:.5f} median AUROC={summary['median_auroc']:.5f} "
        f"targets scored={summary['targets_scored']}/{summary['targets_total']}")
    return summary


# --------------------------------------------------------------------------- train data
def choose_train_mode(requested: str, split: H5Split, n_rows: int, device: torch.device, dcfg: dict, log) -> str:
    if requested != "auto":
        return requested
    need = split.nbytes("X", n_rows) + split.nbytes("Y", n_rows)
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        margin = float(dcfg.get("gpu_margin_gb", 3.5)) * GiB
        log(f"[data] auto: GPU free {free / GiB:.1f} GiB, train needs {need / GiB:.1f} GiB + {margin / GiB:.1f} GiB margin")
        if free - need > margin:
            return "gpu"
    ram = available_ram_bytes()
    margin = float(dcfg.get("ram_margin_gb", 6.0)) * GiB
    if ram is not None:
        log(f"[data] auto: host RAM available {ram / GiB:.1f} GiB, train needs {need / GiB:.1f} GiB + {margin / GiB:.1f} GiB margin")
        if ram - need > margin:
            return "ram"
    return "stream"


def build_train_batches(mode: str, split: H5Split, device, batch_size, seed, n_rows, dcfg, log):
    if mode == "gpu":
        return GpuResidentBatches(split, device, batch_size, seed, n_rows, log=log)
    if mode == "ram":
        return HostRamBatches(split, device, batch_size, seed, n_rows, log=log)
    if mode == "stream":
        return ChunkStreamBatches(split, device, batch_size, seed, n_rows,
                                  chunks_in_buffer=dcfg.get("stream_chunks_in_buffer", 16), log=log)
    raise ValueError(f"unknown train_mode {mode!r}")


# --------------------------------------------------------------------------- main entry
def train_and_evaluate(cfg: dict, run_dir: str, model_builder, resume: bool = False) -> dict:
    os.makedirs(run_dir, exist_ok=True)
    logger = get_logger(run_dir)
    log = logger.info
    dcfg, tcfg, ocfg, ecfg = cfg["data"], cfg["train"], cfg["optim"], cfg.get("export", {})
    dataset_dir = dcfg["dataset_dir"]
    seed = int(cfg["seed"])
    set_seed(seed)

    dev_name = cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(dev_name)
    if device.type != "cuda" and not cfg.get("allow_cpu", False):
        raise RuntimeError("CUDA is not available; refusing to train on CPU (set allow_cpu=true to override)")
    torch.backends.cudnn.benchmark = bool(tcfg.get("cudnn_benchmark", True))
    if tcfg.get("deterministic", False):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True, warn_only=True)

    amp = bool(tcfg.get("amp", False))
    amp_dtype = tcfg.get("amp_dtype", "fp16")
    max_epochs = int(tcfg.get("max_epochs", 60))
    patience = int(tcfg.get("patience", 5))
    if not 3 <= patience <= 5:
        log(f"[warn] patience={patience} is outside the protocol range 3-5")
    min_delta = float(tcfg.get("min_delta", 0.0))
    batch_size = int(tcfg["batch_size"])
    eval_bs = int(tcfg.get("eval_batch_size", 512))
    log_every = int(tcfg.get("log_every", 2000))
    max_train_batches = tcfg.get("max_train_batches")  # smoke tests only
    fmt = ecfg.get("pred_format", "parquet")
    if fmt == "parquet":
        import pyarrow  # noqa: F401  (fail early, not after 60 epochs)

    columns = load_columns(dataset_dir)
    manifest = load_manifest(dataset_dir)

    model = model_builder(cfg["model"]).to(device)
    n_params = count_params(model)
    log(f"[model] {cfg['model_name']} params={n_params:,} outputs={N_TARGETS}")

    optimizer = build_optimizer(model, ocfg)
    lr_decay = float(ocfg.get("lr_decay", 0.0))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0 / (1.0 + lr_decay * step))
    scaler = make_grad_scaler(enabled=amp and amp_dtype == "fp16" and device.type == "cuda")
    l1_hidden = float(ocfg.get("l1_hidden", 0.0))
    l1_reduction = str(ocfg.get("l1_reduction", "sum")).lower()
    max_norm = ocfg.get("max_norm")
    grad_clip = ocfg.get("grad_clip")

    best_path = os.path.join(run_dir, "best_model.pt")
    last_path = os.path.join(run_dir, "last_state.pt")
    hist_path = os.path.join(run_dir, "history.csv")
    cfg_path = os.path.join(run_dir, "config.json")

    start_epoch, best_auprc, best_epoch, bad_epochs = 1, -math.inf, 0, 0
    history, elapsed_offset, training_done, stop_reason = [], 0.0, False, None
    if resume and os.path.exists(last_path):
        st = torch_load(last_path)
        model.load_state_dict(st["model_state"])
        optimizer.load_state_dict(st["optimizer_state"])
        scheduler.load_state_dict(st["scheduler_state"])
        scaler.load_state_dict(st["scaler_state"])
        torch.set_rng_state(st["torch_rng"])
        if device.type == "cuda" and st.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(st["cuda_rng"])
        start_epoch = st["epoch"] + 1
        best_auprc, best_epoch, bad_epochs = st["best_auprc"], st["best_epoch"], st["bad_epochs"]
        history, elapsed_offset = st["history"], st["elapsed_sec"]
        training_done, stop_reason = st.get("training_done", False), st.get("stop_reason")
        log(f"[resume] from epoch {st['epoch']} (best epoch {best_epoch}, val AUPRC {best_auprc:.5f})")

    run_info = {
        "model_name": cfg["model_name"],
        "track": cfg.get("track"),
        "seed": seed,
        "parameter_count": n_params,
        "hyperparameters": {"model": cfg["model"], "optim": ocfg, "train": tcfg},
        "data": dict(dcfg),
        "export": ecfg,
        "hardware": hardware_info(),
        "protocol": {
            "n_targets": N_TARGETS,
            "loss": "unweighted masked BCEWithLogits (Y == -1 excluded)",
            "checkpoint_metric": "masked val macro AUPRC after RC averaging",
            "rc_averaging": "sigmoid then 0.5*(p_fwd + p_rc), one row per bin",
        },
        "started_at": datetime.now().isoformat(timespec="seconds"),
    }

    if resume and os.path.exists(cfg_path):
        import json

        with open(cfg_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        for key in ("derived", "started_at"):
            if key in prev:
                run_info[key] = prev[key]

    t_start = time.time()
    val = None
    if not training_done and start_epoch <= max_epochs:
        train_split = H5Split(dataset_dir, "train")
        n_train = int(dcfg.get("train_subset_rows") or train_split.n_rows)
        n_train = min(n_train, train_split.n_rows)
        mode = choose_train_mode(dcfg.get("train_mode", "auto"), train_split, n_train, device, dcfg, log)
        log(f"[data] train mode={mode} rows={n_train:,} batch_size={batch_size}")
        try:
            batches = build_train_batches(mode, train_split, device, batch_size, seed, n_train, dcfg, log)
        except torch.cuda.OutOfMemoryError:
            if dcfg.get("train_mode", "auto") != "auto" or mode != "gpu":
                raise
            torch.cuda.empty_cache()
            fallback = choose_train_mode("auto", train_split, n_train, torch.device("cpu"), dcfg, log)
            log(f"[warn] GPU preload hit CUDA OOM; falling back to train mode={fallback}")
            mode = fallback
            batches = build_train_batches(mode, train_split, device, batch_size, seed, n_train, dcfg, log)
        val = EvalSet(dataset_dir, "val", bool(dcfg.get("eval_cache_in_ram", True)), log=log)
        run_info["derived"] = {"train_mode": mode, "n_train_rows": n_train, "steps_per_epoch": len(batches),
                               "device": str(device)}
        write_json(cfg_path, run_info)

        for epoch in range(start_epoch, max_epochs + 1):
            model.train()
            t0 = time.time()
            loss_sum = torch.zeros((), dtype=torch.float64, device=device)
            n_valid = torch.zeros((), dtype=torch.int64, device=device)
            for step, (xb, yb) in enumerate(batches.epoch(epoch), 1):
                with autocast_ctx(device, amp, amp_dtype):
                    logits, hidden = model(xb, return_hidden=True)
                loss, s, c = masked_bce_with_logits(logits, yb)
                if l1_hidden > 0:
                    h_pen = hidden.float().abs().sum()
                    if l1_reduction == "batchmean":
                        h_pen = h_pen / max(xb.size(0), 1)
                    total = loss + l1_hidden * h_pen
                else:
                    total = loss
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(total).backward()
                if grad_clip:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                if max_norm:
                    model.apply_max_norm(float(max_norm))
                loss_sum += s.double()
                n_valid += c
                if step % log_every == 0:
                    avg = loss_sum.item() / max(int(n_valid.item()), 1)
                    if not math.isfinite(avg):
                        raise FloatingPointError(f"non-finite training loss at epoch {epoch} step {step}")
                    rate = step / (time.time() - t0)
                    log(f"  epoch {epoch} step {step}/{len(batches)} train_loss={avg:.5f} "
                        f"lr={optimizer.param_groups[0]['lr']:.4g} ({rate:.0f} it/s)")
                if max_train_batches and step >= int(max_train_batches):
                    break
            train_loss = loss_sum.item() / max(int(n_valid.item()), 1)
            if not math.isfinite(train_loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")

            P_val, val_loss = predict(model, val, device, eval_bs, amp, amp_dtype)
            _, vsum = score_targets(val.Y_bin, P_val, columns, split="val", manifest=manifest, strict=True)
            auprc, auroc = vsum["macro_auprc"], vsum["macro_auroc"]
            is_best = auprc > best_auprc + min_delta
            if is_best:
                best_auprc, best_epoch, bad_epochs = auprc, epoch, 0
                save_atomic({
                    "model_name": cfg["model_name"], "model_state": model.state_dict(), "epoch": epoch,
                    "val_macro_auprc": auprc, "val_macro_auroc": auroc, "val_loss": val_loss,
                    "columns": columns, "config": cfg,
                }, best_path)
            else:
                bad_epochs += 1
            elapsed = elapsed_offset + (time.time() - t_start)
            history.append({
                "epoch": epoch, "train_loss": round(train_loss, 6), "val_loss": round(val_loss, 6),
                "val_macro_auprc": round(auprc, 6), "val_macro_auroc": round(auroc, 6),
                "elapsed_sec": round(elapsed, 1), "epoch_sec": round(time.time() - t0, 1),
                "lr": optimizer.param_groups[0]["lr"], "val_targets_scored": vsum["targets_scored"],
                "is_best": int(is_best),
            })
            write_history(hist_path, history)
            log(f"[epoch {epoch}] train_loss={train_loss:.5f} val_loss={val_loss:.5f} "
                f"val_macro_AUPRC={auprc:.5f} val_macro_AUROC={auroc:.5f} "
                f"targets={vsum['targets_scored']} {'*best*' if is_best else f'(no improvement {bad_epochs}/{patience})'}")
            if bad_epochs >= patience:
                stop_reason = f"early stopping: no val macro AUPRC improvement for {patience} epochs"
            elif epoch == max_epochs:
                stop_reason = f"reached max_epochs={max_epochs}"
            training_done = stop_reason is not None
            save_atomic({
                "model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(), "scaler_state": scaler.state_dict(),
                "torch_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "epoch": epoch, "best_auprc": best_auprc, "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                "history": history, "elapsed_sec": elapsed, "training_done": training_done,
                "stop_reason": stop_reason,
            }, last_path)
            if training_done:
                log(f"[train] {stop_reason}; best epoch {best_epoch} (val macro AUPRC {best_auprc:.5f})")
                break
        del batches
        train_split.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # ---------------- final evaluation with the BEST checkpoint (reloaded from disk)
    if not os.path.exists(best_path):
        raise FileNotFoundError("best_model.pt not found; training produced no checkpoint")
    ckpt = torch_load(best_path)
    model.load_state_dict(ckpt["model_state"])
    log(f"[final] loaded best checkpoint from epoch {ckpt['epoch']} (val macro AUPRC {ckpt['val_macro_auprc']:.5f})")
    extra = {"model_name": cfg["model_name"], "best_epoch": int(ckpt["epoch"]), "seed": seed}

    if val is None:
        val = EvalSet(dataset_dir, "val", bool(dcfg.get("eval_cache_in_ram", True)), log=log)
    P_val, val_loss = predict(model, val, device, eval_bs, amp, amp_dtype)
    val_summary = write_eval_outputs(run_dir, val, P_val, columns, manifest, fmt, log, dict(extra, loss=val_loss))
    val.close()
    del P_val, val

    skip_test = bool(cfg.get("skip_test", False))
    if skip_test:
        test_summary = None
        log("[final] skip_test set: test split not opened, scored or exported")
    else:
        test = EvalSet(dataset_dir, "test", bool(dcfg.get("eval_cache_in_ram", True)), log=log)
        P_test, test_loss = predict(model, test, device, eval_bs, amp, amp_dtype)
        test_summary = write_eval_outputs(run_dir, test, P_test, columns, manifest, fmt, log, dict(extra, loss=test_loss))
        test.close()

    run_info.setdefault("derived", {})
    results = {
        "best_epoch": int(ckpt["epoch"]),
        "epochs_run": len(history),
        "stop_reason": stop_reason,
        "best_val_macro_auprc": val_summary["macro_auprc"],
        "best_val_macro_auroc": val_summary["macro_auroc"],
    }
    if skip_test:
        results["test_skipped"] = True
    else:
        results["test_macro_auprc"] = test_summary["macro_auprc"]
        results["test_macro_auroc"] = test_summary["macro_auroc"]
        results["test_targets_scored"] = test_summary["targets_scored"]
    results["total_elapsed_sec"] = round(elapsed_offset + (time.time() - t_start), 1)
    results["finished_at"] = datetime.now().isoformat(timespec="seconds")
    run_info["results"] = results
    write_json(cfg_path, run_info)
    if not cfg.get("keep_last_state", False) and os.path.exists(last_path):
        os.remove(last_path)
    log("[done] all deliverables written to " + run_dir)
    return run_info["results"]
