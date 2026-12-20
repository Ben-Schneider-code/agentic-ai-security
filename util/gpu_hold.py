#!/usr/bin/env python3
"""Keep one of our two core GPUs between two of our own queued jobs.

Started and stopped only by util/gpu_queue.py (see ``plan_holds`` there): when one
of our jobs frees a core GPU and the next queued job cannot start on it yet (e.g. it
needs two GPUs and the other is still busy), this process holds a small allocation
so the GPU stays with us until the runner hands it to that job. It is honestly named
on purpose: anyone running nvidia-smi / ps sees what it is and whose it is.

Exits by itself when the runner that started it is gone or after --max-s, so a
crashed runner never leaves a GPU held.
"""
from __future__ import annotations

import argparse
import os
import time


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cuda", required=True, help="CUDA index to hold (PCI_BUS_ID order)")
    ap.add_argument("--for-job", required=True, help="queued job the GPU is kept for (label only)")
    ap.add_argument("--runner-pid", type=int, required=True)
    ap.add_argument("--mib", type=int, default=1024)
    ap.add_argument("--max-s", type=int, default=4 * 3600)
    a = ap.parse_args()
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = a.cuda
    import torch  # after CUDA_VISIBLE_DEVICES

    buf = torch.empty(a.mib * 1024 * 1024, dtype=torch.uint8, device="cuda")  # noqa: F841
    t0 = time.time()
    while time.time() - t0 < a.max_s:
        try:
            os.kill(a.runner_pid, 0)
        except OSError:
            return 0
        time.sleep(5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
