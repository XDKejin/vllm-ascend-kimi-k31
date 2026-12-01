# SPDX-License-Identifier: Apache-2.0
"""Exercise PD window boundaries, concurrent requests and recycled KV pages."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def post(url, body):
    request = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(request, timeout=300) as response:
        return json.load(response)


def complete(base, prompt, name, output, max_tokens=64, cache_salt=None):
    body = {
        "model": "kimi-k3",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 1024,
        "ignore_eos": True,
        "return_token_ids": True,
        "logprobs": 5,
    }
    if cache_salt is not None:
        body["cache_salt"] = cache_salt
    started = time.monotonic()
    result = post(base + "/v1/completions", body)
    (output / (name + ".json")).write_text(json.dumps({"request": body, "response": result}, ensure_ascii=False))
    choice = result["choices"][0]
    tokens = choice.get("token_ids")
    assert tokens and len(tokens) == max_tokens, (name, choice, result.get("usage"))
    expected = len(prompt) if isinstance(prompt, list) else None
    if expected is not None:
        assert result["usage"]["prompt_tokens"] == expected, (name, expected, result["usage"])
    print(
        f"PASS {name}: prompt={result['usage']['prompt_tokens']} generated={len(tokens)} "
        f"seconds={time.monotonic() - started:.2f}",
        flush=True,
    )
    return tokens


def save_snapshot(output):
    repo = "/home/vllm-workspace/vllm-ascend"
    commit = subprocess.check_output(
        ["git", "-c", f"safe.directory={repo}", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    snapshot = {
        "commit": commit,
        "job": os.environ["QRUN_JOB_ID"],
        "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        "extensions": {
            str(path): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in Path(repo, "vllm_ascend").glob("vllm_ascend_C*.so")
        },
    }
    scripts = output / "launch_snapshot"
    scripts.mkdir(exist_ok=True)
    for name in (
        "case.json",
        "submit_pd.sh",
        "pd_smoke.sh",
        "prefill_container.sh",
        "decode_container.sh",
        "validate_requests.py",
    ):
        shutil.copyfile(Path(__file__).with_name(name), scripts / name)
    for role, variable in (("target", "MODEL_PATH"), ("draft", "DRAFT_MODEL_PATH")):
        path = Path(os.environ[variable])
        snapshot[role] = {"path": str(path), "config": json.loads((path / "config.json").read_text())}
    (output / "manifest.json").write_text(json.dumps(snapshot, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7180")
    parser.add_argument("--prefill", default="http://127.0.0.1:7100")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-only", action="store_true")
    parser.add_argument("--fresh-reference", "--reset-reference-cache", action="store_true")
    args = parser.parse_args()
    if args.snapshot_only:
        save_snapshot(args.output)
        return
    output = args.output / "requests"
    output.mkdir(exist_ok=True, parents=True)
    seed = post(args.prefill + "/tokenize", {"model": "kimi-k3", "prompt": " hello", "add_special_tokens": False})[
        "tokens"
    ]
    suffix = post(
        args.prefill + "/tokenize",
        {"model": "kimi-k3", "prompt": "\nCount from one to five:", "add_special_tokens": False},
    )["tokens"]
    profile = json.loads(Path(__file__).with_name("case.json").read_text())
    block = profile.get("block_size", 768 if profile["mla_cache_mode"] == "C16" else 1664)
    lengths = sorted(
        {
            32,
            block - 16,
            block - 1,
            block,
            block + 1,
            2 * block - 1,
            2 * block,
            2 * block + 1,
            1665,
            2040,
            2047,
            2048,
            2049,
            4097,
            6145,
            100000,
        }
    )
    prompts = {length: [seed[-1]] * (length - len(suffix)) + suffix for length in lengths}
    expected = {}
    failures = []
    for length in lengths:
        expected[length] = complete(args.url, prompts[length], f"serial_{length}", output)
    # The PD producer reserves only prefill weights/state. Build the entire
    # target reference through one-token prefill requests, without invoking
    # the producer's unsupported speculative decode path.
    for length in (32, 2049):
        reference_prompt = prompts[length].copy()
        reference = []
        for index in range(len(expected[length])):
            name = f"target_only_{length}_{index:02d}"
            salt = f"{name}-{time.monotonic_ns()}" if args.fresh_reference else None
            token = complete(args.prefill, reference_prompt, name, output, max_tokens=1, cache_salt=salt)
            reference.extend(token)
            reference_prompt.extend(token)
        if reference != expected[length]:
            first = next(i for i, (a, b) in enumerate(zip(reference, expected[length])) if a != b)
            failures.append(f"PD output differs from target prefill reference: {length}, first token index={first}")
    # Reuse a long prefix after other requests have returned their pool IDs.
    for length in (2049, 1665, 32, 100000):
        actual = complete(args.url, prompts[length], f"repeat_{length}", output)
        if actual != expected[length]:
            failures.append(f"Greedy output changed after cache reuse: {length}")
    concurrent_lengths = (32, 1665, 2049, 4097)
    for phase, order in (("concurrent", concurrent_lengths), ("reordered", concurrent_lengths[::-1])):
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                length: executor.submit(complete, args.url, prompts[length], f"{phase}_{length}", output)
                for length in order
            }
            for length, future in futures.items():
                if future.result() != expected[length]:
                    failures.append(f"Greedy output changed under {phase}: {length}")
    for role, url in (("prefill", args.prefill), ("decode", "http://127.0.0.1:7101")):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/metrics", timeout=10) as response:
            (args.output / (role + "_metrics.prom")).write_bytes(response.read())
    summary = {
        "status": "failed" if failures else "passed",
        "failures": failures,
        "fresh_reference": args.fresh_reference,
        "serial_lengths": lengths,
        "concurrent_requests": 4,
        "block_size": block,
        "checks": [
            "PD completion",
            "block/window crossings",
            "target prefill reference",
            "P eager prefill reference vs D graph",
            "prefix repeat",
            "KV reuse",
            "reordered concurrency",
        ],
    }
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    assert not failures, "; ".join(failures)
    print("PD VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    main()
