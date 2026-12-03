"""Independent-history capacity search and stable decode A/B measurement."""

import argparse
import json
import math
import random
import time
import uuid
from pathlib import Path

from capacity_probe import enable_synthetic_pd_layout

# multiprocessing spawn executes this module in every engine/worker process.
enable_synthetic_pd_layout()


def read_trace(path, offset):
    with path.open() as stream:
        stream.seek(offset)
        return [json.loads(line) for line in stream if line.strip()]


def run_wave(llm, prompt, cfg, directory, batch, tokens, label):
    from vllm import SamplingParams
    from vllm_infer import summarize

    # Preserve prefix-cache/Mamba align mode while preventing all cross-request
    # and cross-wave sharing, including the otherwise identical prompt tokens.
    salt = uuid.uuid4().hex
    tokenizer = llm.get_tokenizer()
    specials = set(tokenizer.all_special_ids)
    vocab = sorted(set(tokenizer.get_vocab().values()) - specials)
    tails = random.Random(data_seed := cfg["data_config"]["seed"]).sample(vocab, batch)
    prompts = []
    for i, tail in enumerate(tails):
        ids = list(prompt["prompt_token_ids"])
        ids[-1] = tail
        prompts.append({"prompt_token_ids": ids, "cache_salt": f"{salt}-{i}"})
    sampling = SamplingParams(max_tokens=tokens, ignore_eos=True, temperature=0, seed=1024, detokenize=False)
    print(f"[capacity-start] label={label} batch={batch} outputs={tokens} tail_seed={data_seed}", flush=True)
    trace_path = directory / "scheduler.jsonl"
    offset = trace_path.stat().st_size
    engine = llm.llm_engine
    original_step = engine.step
    cursor = offset
    stalled_steps = 0
    # Enqueue the entire burst before the asynchronous core starts executing.
    # This makes capacity waves reproducible and avoids mixing partially added
    # synthetic loads with requests already doing speculative decode.
    engine.engine_core.call_utility("pause_scheduler", "keep", False)
    paused = True

    def observed_step():
        nonlocal cursor, stalled_steps, paused
        if paused:
            engine.engine_core.call_utility("resume_scheduler")
            paused = False
        outputs = original_step()
        if label.startswith("search"):
            rows = read_trace(trace_path, cursor)
            cursor = trace_path.stat().st_size
            for row in rows:
                if row.get("waiting", 0) and row.get("output_min", 0) >= 32:
                    stalled_steps += 1
                else:
                    stalled_steps = 0
                if row.get("event") == "preempt" or stalled_steps >= 16:
                    # This is already an unsuccessful simultaneous-residency
                    # probe. Abort through the frontend API rather than spend
                    # the rest of the lease completing serial waves.
                    engine.abort_request(list(engine.output_processor.request_states), internal=True)
                    break
        return outputs

    engine.step = observed_step
    start = time.perf_counter()
    try:
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
    finally:
        engine.step = original_step
        if paused:
            engine.engine_core.call_utility("resume_scheduler")
    wall = time.perf_counter() - start
    rows = read_trace(trace_path, offset)
    steps = [row for row in rows if "running" in row]
    preemptions = sum(row.get("event") == "preempt" for row in rows)
    stable = [
        row
        for row in steps
        if row["running"] == batch
        and row["scheduled"] == batch
        and row["waiting"] == 0
        and row["output_min"] >= 32
        and row["output_max"] < tokens - 8
    ]
    stable_seconds = stable[-1]["t"] - stable[0]["t"] if len(stable) > 1 else 0
    stable_tokens = stable[-1]["output_sum"] - stable[0]["output_sum"] if len(stable) > 1 else 0
    complete = len(outputs) == batch and all(len(o.outputs[0].token_ids) == tokens for o in outputs)
    shared = any(row["unique_live_ids"] != sum(x[2] for x in row["group_blocks_min_max_sum"]) for row in steps)
    successful = complete and preemptions == 0 and len(stable) >= 4 and not shared
    wave_cfg = json.loads(json.dumps(cfg))
    wave_cfg["data_config"].update(batch_size=batch, max_new_tokens=tokens)
    report = summarize(outputs, wave_cfg, wall)
    report.update(
        label=label,
        capacity_success=successful,
        complete=complete,
        preemptions=preemptions,
        shared_live_ids=shared,
        peak_running=max((r["running"] for r in steps), default=0),
        peak_unique_live_ids=max((r["unique_live_ids"] for r in steps), default=0),
        min_free_blocks=min((r["free"] for r in steps), default=0),
        peak_group_blocks=[max((r["group_blocks_min_max_sum"][i][1] for r in steps), default=0) for i in range(5)],
        stable_steps=len(stable),
        stable_seconds=stable_seconds,
        stable_tokens=stable_tokens,
        stable_tps=stable_tokens / stable_seconds if stable_seconds else None,
        trace_offset=offset,
        prompt_tail_seed=data_seed,
        prompt_tail_token_ids=tails,
        batch_admission_barrier=True,
    )
    (directory / f"{label}_b{batch}_o{tokens}.json").write_text(json.dumps(report, indent=2))
    print(
        "[capacity-wave] "
        + json.dumps(
            {
                k: report[k]
                for k in (
                    "label",
                    "batch_size",
                    "capacity_success",
                    "peak_running",
                    "preemptions",
                    "min_free_blocks",
                    "peak_group_blocks",
                    "stable_tps",
                    "wall_time_s",
                )
            }
        ),
        flush=True,
    )
    return report


def main():
    from vllm import LLM
    from vllm_infer import build_llm_kwargs, build_token_prompts, load_config, load_seed_text

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--profile-only", action="store_true")
    parser.add_argument("--batches", type=int, nargs="*")
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--fixed-batch", type=int)
    args = parser.parse_args()
    cfg = load_config(args.config)
    directory = Path(args.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    kwargs = build_llm_kwargs(cfg)
    kwargs["scheduler_cls"] = "capacity_probe.CapacityScheduler"
    kwargs["worker_extension_cls"] = "capacity_probe.CapacityWorkerExtension"
    kwargs["async_scheduling"] = True
    kwargs["kv_transfer_config"]["kv_connector_extra_config"]["capacity_probe_dir"] = str(directory)
    (directory / "engine_kwargs.json").write_text(json.dumps(kwargs, indent=2))
    print("[capacity-engine] " + json.dumps(kwargs), flush=True)
    llm = LLM(**kwargs)
    memory = llm.llm_engine.engine_core.collective_rpc("capacity_memory")
    (directory / "rank_memory.json").write_text(json.dumps(memory, indent=2))
    layout = json.loads((directory / "layout.json").read_text())
    print("[capacity-layout] " + json.dumps(layout), flush=True)
    if args.profile_only:
        llm.llm_engine.engine_core.shutdown()
        return
    prompt = build_token_prompts(
        llm.get_tokenizer(),
        load_seed_text(cfg["data_config"]["dataset"]),
        cfg["data_config"]["input_max_len"],
        1,
    )
    calibration = run_wave(llm, prompt, cfg, directory, 1, cfg["data_config"]["max_new_tokens"], "calibration")
    if not calibration["capacity_success"]:
        raise RuntimeError("Single-request calibration did not complete")
    if args.fixed_batch:
        for label in ["warmup"] + [f"measured{i}" for i in range(args.repeats)]:
            run_wave(llm, prompt, cfg, directory, args.fixed_batch, cfg["data_config"]["max_new_tokens"], label)
        llm.llm_engine.engine_core.shutdown()
        return
    block = kwargs["block_size"]
    length = cfg["data_config"]["input_max_len"]
    per_request = calibration["peak_unique_live_ids"]
    prediction = (layout["num_blocks"] - 1) // per_request
    maximum = kwargs["max_num_seqs"]
    print(
        f"[capacity-search] block={block} input={length} blocks={layout['num_blocks']} "
        f"per_request_estimate={per_request} prediction={prediction} max_seqs={maximum}",
        flush=True,
    )
    summary = {
        "prediction_single_kda_state": (layout["num_blocks"] - 1) // (math.ceil((length + 256 + 4) / (block * 8)) + 7),
        "prediction_from_calibration": prediction,
        "layout": layout,
        "waves": [calibration],
    }
    best = 0
    candidate = min(prediction, maximum)
    low, high = 0, None
    for index in range(20):
        report = run_wave(
            llm, prompt, cfg, directory, candidate, cfg["data_config"]["max_new_tokens"], f"search{index}"
        )
        summary["waves"].append(report)
        if report["capacity_success"]:
            low, best = candidate, candidate
            if candidate == maximum:
                summary["limited_by_max_num_seqs"] = True
                break
            # Check the immediate neighbour before trying a much larger batch.
            # A single-request peak predicts a useful start, but asynchronous
            # request phases can make the actual capacity different.
            candidate = low + 1 if high is None else (low + high) // 2
        else:
            high = candidate
            candidate = (low + high) // 2
        (directory / "summary.json").write_text(json.dumps(summary, indent=2))
        if (high is not None and high - low <= 1) or candidate == best:
            break
    if not best:
        raise RuntimeError("No successful capacity probe")
    summary["first_failed_batch"] = high
    if high is None and best != maximum:
        raise RuntimeError("Capacity search ended without a tested boundary")
    # The output length is part of the capacity definition. Recheck the boundary
    # for the actual performance run, including SWA and KDA boundary changes.
    tokens = cfg["data_config"]["max_new_tokens"]
    while best:
        warmup = run_wave(llm, prompt, cfg, directory, best, tokens, "warmup")
        summary["waves"].append(warmup)
        if warmup["capacity_success"]:
            break
        best -= 1
    summary["max_batch"] = best
    for batch in sorted(set([best] + (args.batches or []))):
        for repeat in range(args.repeats):
            report = run_wave(llm, prompt, cfg, directory, batch, tokens, f"measured{repeat}")
            summary["waves"].append(report)
            (directory / "summary.json").write_text(json.dumps(summary, indent=2))
            if not report["capacity_success"]:
                raise RuntimeError(f"Measured capacity run failed at batch={batch}")
    print(f"[capacity-complete] max_batch={best} prediction={prediction}", flush=True)
    llm.llm_engine.engine_core.shutdown()


if __name__ == "__main__":
    main()
