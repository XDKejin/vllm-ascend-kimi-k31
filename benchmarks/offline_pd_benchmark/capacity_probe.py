"""Benchmark-only PD layout capability and read-only scheduler observations."""

import json
import sys
import time
from pathlib import Path

from vllm.v1.core.sched.async_scheduler import AsyncScheduler

import vllm_ascend.patch.platform  # noqa: F401


def enable_synthetic_pd_layout():
    """The typed synthetic loader supports the same raw pages as Mooncake.

    Old releases conservatively reject every external connector. Advertise
    this loader's capability in the benchmark only, leaving production source,
    layout selection, views and memory accounting unchanged.
    """
    from vllm_ascend.core import kv_cache_interface

    original = kv_cache_interface.supports_component_major_mla_pd
    if getattr(original, "_synthetic_pd", False):
        return

    def supported(config):
        transfer = config.kv_transfer_config
        if (
            transfer is not None
            and transfer.kv_connector == "DecodeBenchSharedConnector"
            and transfer.kv_connector_module_path == "decode_bench_shared"
        ):
            return True
        return original(config)

    supported._synthetic_pd = True
    for name, module in list(sys.modules.items()):
        if name.startswith("vllm_ascend.") and getattr(module, "supports_component_major_mla_pd", None) is original:
            module.supports_component_major_mla_pd = supported


class CapacityScheduler(AsyncScheduler):
    """Keep production scheduling; record live allocation and overlap."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        extra = self.vllm_config.kv_transfer_config.kv_connector_extra_config
        self.probe_dir = Path(extra["capacity_probe_dir"])
        self.probe_dir.mkdir(parents=True, exist_ok=True)
        config = self.kv_cache_config
        # Scheduler projection unwraps UniformType specs but retains every
        # component name. Derive physical bytes from the raw descriptors;
        # summing projected names would count MLA/indexer slots twice.
        backing_sizes = {t.size for t in config.kv_cache_tensors}
        if len(backing_sizes) != 1:
            raise ValueError("Capacity probe expects one packed raw backing")
        allocated = backing_sizes.pop()
        layout = {
            "num_blocks": config.num_blocks,
            "bytes_per_block": allocated // config.num_blocks,
            # Packed descriptors are overlapping views of one raw backing.
            "allocated_bytes": allocated,
            "descriptors": [
                {"layers": t.layers, "offset": t.offset, "layer_stride": t.layer_stride, "block_stride": t.block_stride}
                for t in config.kv_cache_tensors
            ],
            "groups": [
                {
                    "layers": g.layer_names,
                    "spec": repr(g.kv_cache_spec),
                    "manager": type(m).__name__,
                    "block_size": m.block_size,
                }
                for g, m in zip(config.kv_cache_groups, self.kv_cache_manager.coordinator.single_type_managers)
            ],
        }
        (self.probe_dir / "layout.json").write_text(json.dumps(layout, indent=2))
        self.trace = (self.probe_dir / "scheduler.jsonl").open("a", buffering=1)

    def schedule(self, *args, **kwargs):
        output = super().schedule(*args, **kwargs)
        managers = self.kv_cache_manager.coordinator.single_type_managers
        requests = list(self.running)
        group_counts = []
        union = set()
        per_request = []
        for request in requests:
            counts = []
            for manager in managers:
                blocks = manager.req_to_blocks.get(request.request_id, ())
                ids = {b.block_id for b in blocks if not b.is_null}
                counts.append(len(ids))
                union.update(ids)
            per_request.append(counts)
        for i in range(len(managers)):
            values = [counts[i] for counts in per_request]
            group_counts.append([min(values, default=0), max(values, default=0), sum(values)])
        tokens = [r.num_output_tokens for r in requests]
        row = {
            "t": time.monotonic(),
            "requests": [r.request_id for r in requests],
            "running": len(requests),
            "waiting": len(self.waiting) + len(self.skipped_waiting),
            "scheduled": len(output.num_scheduled_tokens),
            "scheduled_tokens": sum(output.num_scheduled_tokens.values()),
            "query_tokens_min_max": [
                min(output.num_scheduled_tokens.values(), default=0),
                max(output.num_scheduled_tokens.values(), default=0),
            ],
            "free": self.kv_cache_manager.block_pool.get_num_free_blocks(),
            "unique_live_ids": len(union),
            "group_blocks_min_max_sum": group_counts,
            "output_min": min(tokens, default=0),
            "output_max": max(tokens, default=0),
            "output_sum": sum(tokens),
            "preemptions": sum(r.num_preemptions for r in self.requests.values()),
        }
        self.trace.write(json.dumps(row) + "\n")
        return output

    def _preempt_request(self, *args, **kwargs):
        self.trace.write(json.dumps({"t": time.monotonic(), "event": "preempt", "request": args[0].request_id}) + "\n")
        return super()._preempt_request(*args, **kwargs)


class CapacityWorkerExtension:
    """Read memory through a named worker RPC; no callable serialization."""

    def capacity_memory(self):
        import torch

        free, total = torch.npu.mem_get_info()
        return {
            "rank": self.rank,
            "free": free,
            "total": total,
            "allocated": torch.npu.memory_allocated(),
            "reserved": torch.npu.memory_reserved(),
            "kv_budget": getattr(self, "available_kv_cache_memory_bytes", None),
            "weights": self.model_runner.model_memory_usage,
            "initial_free": self.init_snapshot.free_memory,
        }
