# SPDX-License-Identifier: Apache-2.0
"""Prepare separate Kimi PD cases from the site's qrun-enabled launch scripts."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

PROFILES = {
    "k3_c8_mla": ("/home/models/Kimi-K3-C8-112E", "/home/z00940086/Kimi-K3-DSpark-Block5", "C8", 3),
    "k3_c8_swa": ("/home/models/Kimi-K3-C8-112E", "/home/q00948745/swa_dspark", "C8", 7),
    "k31_bf16_swa": ("/home/models/Kimi-k31-112-expert-megakda", "/home/q00948745/swa_dspark", "C16", 7),
}


def prepare(template, output, name, submit):
    model, draft, mode, width = PROFILES[name]
    folder = output / name
    folder.mkdir(parents=True, exist_ok=False)
    for script in ("submit_pd.sh", "pd_smoke.sh", "prefill_container.sh", "decode_container.sh", "pd_proxy.py"):
        source = Path(__file__).with_name("kimi_dspark_submit.sh") if script == "submit_pd.sh" else template / script
        text = source.read_text()
        if script == "submit_pd.sh":
            text = text.replace("/home/models/Kimi-K3-C8-112E", model)
            text = text.replace("/home/z00940086/Kimi-K3-DSpark-Block5", draft)
            text = text.replace("mode=${PD_MODE:-serve}", "mode=${PD_MODE:-smoke}")
            text = text.replace("--name kimi-c8-p4d4", f"--name {name}-p4d4")
        elif script in ("prefill_container.sh", "decode_container.sh"):
            assert '"num_speculative_tokens":3' in text
            text = text.replace('"num_speculative_tokens":3', f'"num_speculative_tokens":{width}')
            text = text.replace('"mla_cache_mode":"C8"', f'"mla_cache_mode":"{mode}"')
            text = text.replace('"mla_cache_mode":', '"enable_mega_kda_replayssm":true,"mla_cache_mode":')
            text = text.replace("--max-model-len 8192", "--max-model-len 102400")
            # Long prompts are processed by P. Keep D's existing budget so
            # profiling fits before its temporary ND projections are released.
            if script == "prefill_container.sh":
                text = text.replace("--max-num-batched-tokens 512", "--max-num-batched-tokens 4096")
            text = text.replace("--limit-mm-per-prompt '{\"vision_chunk\": 2}'", "--language-model-only")
            if mode == "C16":
                text = text.replace("--block-size 1664", "--block-size 768")
                text = text.replace("--cp-kv-cache-interleave-size 1664", "--cp-kv-cache-interleave-size 768")
            if width == 7:
                runner_env = "export VLLM_USE_V2_MODEL_RUNNER=1"
                assert runner_env in text
                text = text.replace(runner_env, runner_env + "\nexport VLLM_KV_CACHE_LAYOUT=HND")
                text = text.replace('"cudagraph_capture_sizes": [4, 8, 16]', '"cudagraph_capture_sizes": [8, 16, 32]')
        elif script == "pd_smoke.sh":
            text = text.replace(
                "pids=()",
                'python3 "$root/validate_requests.py" --output "$work" --snapshot-only\npids=()',
            )
            text = text.replace(
                "if [[ $mode == smoke ]]; then exit 0; fi",
                'python3 "$root/validate_requests.py" --output "$work"\nif [[ $mode == smoke ]]; then exit 0; fi',
            )
        (folder / script).write_bytes(text.replace("\r\n", "\n").encode())
        (folder / script).chmod(0o755)
    shutil.copyfile(Path(__file__).with_name("validate_kimi_dspark_pd.py"), folder / "validate_requests.py")
    config = {
        "case": name,
        "target": model,
        "draft": draft,
        "mla_cache_mode": mode,
        "verify_tokens": width,
        "block_size": 768 if mode == "C16" else 1664,
        "max_model_len": 102400,
        "enable_mega_kda_replayssm": True,
        "language_model_only": True,
        "prefill_token_budget": 4096,
        "decode_token_budget": 512,
    }
    if width == 7:
        config["kv_cache_layout"] = "HND"
    (folder / "case.json").write_text(json.dumps(config, indent=2) + "\n")
    for script in folder.glob("*.sh"):
        subprocess.run(["bash", "-n", str(script)], check=True)
    print(json.dumps(config), flush=True)
    if submit:
        subprocess.run(["bash", str(folder / "submit_pd.sh")], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=Path("/home/q00948745/start"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cases", nargs="+", choices=PROFILES, default=list(PROFILES))
    parser.add_argument("--submit", action="store_true")
    args = parser.parse_args()
    for name in args.cases:
        prepare(args.template, args.output, name, args.submit)


if __name__ == "__main__":
    main()
