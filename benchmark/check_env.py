"""Pre-flight check: Python packages, CUDA GPU, RAM, and dataset files.

    python benchmark\\check_env.py
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

DATASET = os.path.join(PROJECT_ROOT, "deepsea_style_dataset", "deepsea_style_dataset")


def main() -> int:
    problems = []
    print(f"python {sys.version.split()[0]} ({sys.executable})")
    for mod in ("numpy", "h5py", "sklearn", "pandas", "pyarrow"):
        try:
            m = __import__(mod)
            print(f"  {mod:8s} {m.__version__}")
        except Exception as e:
            print(f"  {mod:8s} MISSING ({e})")
            problems.append(f"install {mod}")
    try:
        import torch

        print(f"  torch    {torch.__version__} (CUDA build {torch.version.cuda})")
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            free, total = torch.cuda.mem_get_info(0)
            print(f"  GPU      {p.name}, {total / 2**30:.1f} GiB total, {free / 2**30:.1f} GiB free")
            if total < 15 * 2**30:
                print("  note: <16 GB VRAM -> training data will be kept in host RAM (train_mode auto)")
        else:
            problems.append("torch.cuda.is_available() is False: install a CUDA build of PyTorch")
    except Exception as e:
        print(f"  torch    FAILED to import ({e})")
        problems.append("install / repair PyTorch with CUDA (see README)")

    from core.utils import available_ram_bytes

    ram = available_ram_bytes()
    if ram:
        print(f"  host RAM available: {ram / 2**30:.1f} GiB")

    from core.data import H5Split, load_columns

    try:
        cols = load_columns(DATASET)
        print(f"  _columns.tsv: {len(cols)} targets")
        for split in ("train", "val", "test"):
            s = H5Split(DATASET, split)
            print(f"  {split}.h5: X{tuple(s.X.shape)} Y{tuple(s.Y.shape)} chunk_rows={s.chunk_rows}")
            s.close()
    except Exception as e:
        problems.append(f"dataset: {e}")
    if problems:
        print("\nPROBLEMS:\n  - " + "\n  - ".join(problems))
        return 1
    print("\nenvironment OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
