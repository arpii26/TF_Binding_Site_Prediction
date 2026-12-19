# DeepSEA benchmark on the DeepSEA-style dataset v2 (495 targets)

PyTorch code that follows the *TF-DNA Binding Benchmark Protocol*. It trains DeepSEA, picks the checkpoint by masked val macro AUPRC, and writes the full set of deliverables for each run.

## Setup (Windows, CUDA GPU with 16 GB+ VRAM)

```powershell
cd "C:\Users\Anindya Dasgupta\OneDrive\Documents\TFBS Prediction"
pip install torch --index-url https://download.pytorch.org/whl/cu124   # pick the CUDA build that matches your driver
pip install -r benchmark\requirements.txt
python benchmark\check_env.py
```

## Run

```powershell
# quick end-to-end check (~200k train rows, 2 short epochs, full val/test export)
python benchmark\train.py --smoke

# full run: max 60 epochs, patience 5 (original published DeepSEA Torch7 SGD recipe)
python benchmark\train.py --config benchmark\configs\deepsea.json

# optional high-throughput Adam + FP16 AMP recipe (batch 256, lr 1e-3, L2 1e-6)
python benchmark\train.py --config benchmark\configs\deepsea_adam.json --run_dir runs\track1_sequence_only\deepsea_adam_seed42

# continue an interrupted run (last_state.pt is saved after every epoch)
python benchmark\train.py --resume

# other seeds
python benchmark\train.py --seed 1
```

Each run writes its output to `runs\track1_sequence_only\deepsea_seed<seed>\`:

| File | Content |
|---|---|
| `config.json` | model name, all hyperparameters, seed, parameter count, hardware/GPU, data mode, final results |
| `history.csv` | epoch, train_loss, val_loss, val_macro_auprc, val_macro_auroc, elapsed_sec (+ epoch_sec, lr, val_targets_scored, is_best) |
| `best_model.pt` | the checkpoint with the highest masked val macro AUPRC |
| `val_predictions.parquet`, `test_predictions.parquet` | target, chrom, start, end, split, score: one row per labelled entry after RC averaging |
| `test_metrics_summary.json`, `test_per_target_metrics.csv` | macro/median AUPRC and AUROC, targets scored, and all 495 per-target scores (the same files are also written for val) |
| `train.log` | full log |

## Rescoring any model's predictions

```powershell
python benchmark\rescore_predictions.py --predictions runs\track1_sequence_only\deepsea_seed42\test_predictions.parquet `
    --compare runs\track1_sequence_only\deepsea_seed42\test_metrics_summary.json
```

The rescorer reads labels from the HDF5 file, not from the predictions. It checks the schema, the score range, that the coordinates match, that there are no duplicates, that no `-1` entries were exported, and that every labelled entry is present (21,703,508 for val and 25,566,790 for test). It then scores the file with exactly the same code path used in training.

To regenerate val/test outputs from an existing checkpoint, run `python benchmark\evaluate.py --run_dir <run>`.

## How the protocol rules are implemented

- **495 outputs:** `Linear(925 → 495)` gives raw logits in `_columns.tsv` order. The checkpoint stores the column list, and `evaluate.py` checks it.
- **Masked loss:** `core/loss.py` computes `(BCE_none(logits, y.clamp(min=0)) * (y>=0)).sum() / (y>=0).sum().clamp(min=1)`. It is unweighted, so `-1` entries get zero gradient.
- **No full-matrix AUC:** there are no built-in metrics anywhere. Metrics come only from `core/metrics.score_targets`, which filters each column to `Y[:, j] >= 0`.
- **Checkpointing:** after every epoch the code runs sigmoid → `0.5*(p_fwd+p_rc)` on val.h5, computes masked macro AUPRC, keeps the best epoch, and stops after 5 epochs with no improvement (max 60). Final val/test outputs always come from `best_model.pt` reloaded from disk.
- **Exports:** Parquet with zstd compression and a fixed schema (`string, string, int32, int32, string, float32`). Use `--pred_format tsv` if you need TSV instead.

## DeepSEA recipe (`configs/deepsea.json`)

The architecture is the original one: conv 320/480/960 with kernel 8, max-pool 4, dropout 0.2/0.2/0.5, and FC 925. Training follows the original Torch7 recipe:

- SGD with momentum 0.9 and dampening 0.9 (in Torch7 `optim.sgd`, dampening defaults to the momentum value)
- lr 1.0 with `1/(1 + 8e-7·t)` decay
- L2 5e-7
- L1 1e-8 on the activations of the 925-unit layer
- max-norm 0.9 on every weight layer
- batch 16, FP32

> Please check these optimizer values against the DeepSEA paper's Online Methods / original training code before the main run. They are all in the config file, and `config.json` records whatever was actually used.

## Data loading

The `X` chunks in train.h5 are `(18396, 1, 16)`. That makes random row reads cost about 29 ms each, or roughly 19 h per epoch. To avoid this, `train_mode: auto` picks one of three modes:

- `gpu`: all of train X/Y (10.6 GB int8) is kept on the GPU and shuffled with `randperm`. This is used when there is at least 3.5 GB of headroom.
- `ram`: the same data is kept in host RAM.
- `stream`: a low-RAM fallback that shuffles across buffers of 16 random chunk-aligned slabs.

Val and test are read sequentially and cached in RAM (1.8 GB and 2.2 GB).
