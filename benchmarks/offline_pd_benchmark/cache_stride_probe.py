"""Isolate A5 indexer cache writes at the measured old/new page strides."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch_npu  # noqa: F401

import capacity_probe  # noqa: F401

from vllm_ascend.device.device_op import A5DeviceAdaptor


def measure(page_stride, rows, repeats):
    # Match the live 128K caches: about 8320 kernel pages of [128, 1, 128].
    pages, tokens, width = 8322, 128, 128
    raw = torch.zeros(pages * page_stride, dtype=torch.bfloat16, device="npu")
    cache = raw.as_strided((pages, tokens, 1, width), (page_stride, width, width, 1))
    slots = torch.arange(rows, dtype=torch.int64, device="npu") * tokens
    updates = torch.ones((rows, width), dtype=torch.bfloat16, device="npu")
    for _ in range(5):
        A5DeviceAdaptor.scatter_cache_rows(cache, slots, updates)
    torch.npu.synchronize()
    start = time.perf_counter()
    for _ in range(repeats):
        A5DeviceAdaptor.scatter_cache_rows(cache, slots, updates)
    torch.npu.synchronize()
    return {
        "page_stride_bf16_elements": page_stride,
        "cache_contiguous": cache.is_contiguous(),
        "updates": rows,
        "repeats": repeats,
        "mean_write_ms": (time.perf_counter() - start) * 1000 / repeats,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    torch.npu.set_device(0)
    results = []
    for stride in (16384, 90112):
        results.append(measure(stride, rows=160, repeats=20))
        torch.npu.empty_cache()
    Path(args.output).write_text(json.dumps(results, indent=2))
    print("[cache-stride-probe] " + json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
