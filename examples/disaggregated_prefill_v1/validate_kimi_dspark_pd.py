# SPDX-License-Identifier: Apache-2.0
"""Exercise PD window boundaries, concurrent requests and recycled KV pages."""

import argparse
import json
import os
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


def complete(base, prompt, name, output, max_tokens=64):
    body = {
        "model": "kimi-k3",
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0,
        "seed": 1024,
        "ignore_eos": True,
        "return_token_ids": True,
    }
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7180")
    parser.add_argument("--prefill", default="http://127.0.0.1:7100")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--snapshot-only", action="store_true")
    args = parser.parse_args()
    if args.snapshot_only:
        repo = "/home/vllm-workspace/vllm-ascend"
        commit = subprocess.check_output(
            ["git", "-c", f"safe.directory={repo}", "-C", repo, "rev-parse", "HEAD"], text=True
        ).strip()
        snapshot = {
            "commit": commit,
            "job": os.environ["QRUN_JOB_ID"],
            "devices": os.environ["ASCEND_RT_VISIBLE_DEVICES"],
        }
        for role, variable in (("target", "MODEL_PATH"), ("draft", "DRAFT_MODEL_PATH")):
            path = Path(os.environ[variable])
            snapshot[role] = {"path": str(path), "config": json.loads((path / "config.json").read_text())}
        (args.output / "manifest.json").write_text(json.dumps(snapshot, indent=2))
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
    lengths = (32, 1648, 1663, 1664, 1665, 2040, 2047, 2048, 2049, 3327, 3328, 4097, 6145, 100000)
    prompts = {length: [seed[-1]] * (length - len(suffix)) + suffix for length in lengths}
    expected = {}
    for length in lengths:
        expected[length] = complete(args.url, prompts[length], f"serial_{length}", output)
    # Reuse a long prefix after other requests have returned their pool IDs.
    for length in (2049, 1665, 32, 100000):
        actual = complete(args.url, prompts[length], f"repeat_{length}", output)
        assert actual == expected[length], f"Greedy output changed after cache reuse: {length}"
    concurrent_lengths = (32, 1665, 2049, 4097)
    for phase, order in (("concurrent", concurrent_lengths), ("reordered", concurrent_lengths[::-1])):
        with ThreadPoolExecutor(max_workers=4) as executor:
            futures = {
                length: executor.submit(complete, args.url, prompts[length], f"{phase}_{length}", output)
                for length in order
            }
            for length, future in futures.items():
                assert future.result() == expected[length], f"Greedy output changed under {phase}: {length}"
    for role, url in (("prefill", args.prefill), ("decode", "http://127.0.0.1:7101")):
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(url + "/metrics", timeout=10) as response:
            (args.output / (role + "_metrics.prom")).write_bytes(response.read())
    summary = {
        "status": "passed",
        "serial_lengths": lengths,
        "concurrent_requests": 4,
        "checks": ["PD completion", "block/window crossings", "prefix repeat", "KV reuse", "reordered concurrency"],
    }
    (args.output / "validation.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("PD VALIDATION PASSED", flush=True)


if __name__ == "__main__":
    main()
