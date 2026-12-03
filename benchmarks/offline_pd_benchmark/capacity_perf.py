"""Measure identical-batch cache layouts, then profile one separate wave."""

import argparse
import json
from pathlib import Path

from capacity_bench import run_wave
from vllm import LLM
from vllm_infer import (
    build_llm_kwargs,
    build_token_prompts,
    load_config,
    load_seed_text,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batches", type=int, nargs="+", default=[40])
    args = parser.parse_args()
    cfg = load_config(args.config)
    directory = Path(args.output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    kwargs = build_llm_kwargs(cfg)
    kwargs["scheduler_cls"] = "capacity_probe.CapacityScheduler"
    kwargs["worker_extension_cls"] = "capacity_probe.CapacityWorkerExtension"
    kwargs["async_scheduling"] = True
    kwargs["kv_transfer_config"]["kv_connector_extra_config"]["capacity_probe_dir"] = (
        str(directory)
    )
    kwargs["profiler_config"] = {
        "profiler": "torch",
        "torch_profiler_dir": str(directory / "prof"),
        "torch_profiler_with_stack": False,
    }
    (directory / "engine_kwargs.json").write_text(json.dumps(kwargs, indent=2))
    llm = LLM(**kwargs)
    try:
        memory = llm.llm_engine.engine_core.collective_rpc("capacity_memory")
        (directory / "rank_memory.json").write_text(json.dumps(memory, indent=2))
        prompt = build_token_prompts(
            llm.get_tokenizer(),
            load_seed_text(cfg["data_config"]["dataset"]),
            cfg["data_config"]["input_max_len"],
            1,
        )
        waves = []
        for batch in args.batches:
            for label in ("warmup", "measured0", "measured1"):
                result = run_wave(llm, prompt, cfg, directory, batch, 1024, label)
                waves.append(result)
                if not result["capacity_success"]:
                    raise RuntimeError(
                        f"Identical-batch diagnostic failed: batch={batch} {label}"
                    )
            # Profiling overhead must never be folded into measured throughput.
            before = {p.name for p in (directory / "prof").glob("*_ascend_pt")}
            llm.start_profile()
            try:
                result = run_wave(llm, prompt, cfg, directory, batch, 64, "profiled")
                if not result["complete"]:
                    raise RuntimeError(f"Profile wave did not complete: batch={batch}")
            finally:
                llm.stop_profile()
            after = {p.name for p in (directory / "prof").glob("*_ascend_pt")}
            (directory / f"profile_batch{batch}.json").write_text(
                json.dumps(sorted(after - before), indent=2)
            )
        (directory / "perf_summary.json").write_text(
            json.dumps({"waves": waves}, indent=2)
        )
        print("[perf-complete]", flush=True)
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
