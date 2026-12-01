# SPDX-License-Identifier: Apache-2.0
"""Regress late platform alignment without importing torch/CANN."""

import ast
import sys
import unittest
from types import ModuleType
from types import SimpleNamespace as NS
from unittest.mock import patch

from test_kimi_gqa_unification_logic import ROOT, core_helpers


class GenericAlignmentCalled(Exception):
    pass


class Base:
    @classmethod
    def _align_hybrid_block_size(cls, config, backend):
        raise GenericAlignmentCalled


def platform():
    source = ast.parse((ROOT / "vllm_ascend/platform.py").read_text(encoding="utf-8"))
    cls = next(n for n in source.body if isinstance(n, ast.ClassDef) and n.name == "NPUPlatform")
    cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
    cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_align_hybrid_block_size"]
    future = ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0)
    tree = ast.fix_missing_locations(ast.Module(body=[future, cls], type_ignores=[]))
    namespace = {"Base": Base, "model_uses_kpool_indexer": lambda model: False}
    exec(compile(tree, "vllm_ascend/platform.py", "exec"), namespace)
    return namespace["NPUPlatform"]


def config(model_type, block, *, window=2048, mode="align", v2=True, architecture="Qwen3DSparkModel"):
    draft = NS(architectures=[architecture], use_mla=False, get_sliding_window=lambda: window)
    return NS(
        use_v2_model_runner=v2,
        model_config=NS(hf_config=NS(model_type=model_type), use_mla=True),
        cache_config=NS(block_size=block, mamba_block_size=132096, mamba_cache_mode=mode, cache_dtype="auto"),
        speculative_config=NS(method="dspark", draft_model_config=draft),
        additional_config={"enable_mega_kda_replayssm": True},
    )


class TestSWAAlignment(unittest.TestCase):
    def setUp(self):
        module = ModuleType("vllm_ascend.core.kv_cache_interface")
        module.uses_kimi_gqa_draft = core_helpers()["uses_kimi_gqa_draft"]
        self.modules = patch.dict(sys.modules, {module.__name__: module})
        self.modules.start()
        self.addCleanup(self.modules.stop)
        self.platform = platform()

    def test_replayssm_keeps_requested_token_blocks_on_both_pd_roles(self):
        for model, block in (("kimi_linear", 1664), ("kimi_k31", 768), ("kimi_k31", 896)):
            for dcp in (1, 4, 8):
                for mode in ("align", "none"):
                    with self.subTest(model=model, block=block, dcp=dcp, mode=mode):
                        cfg = config(model, block, mode=mode)
                        cfg.parallel_config = NS(decode_context_parallel_size=dcp)
                        for _ in range(2):
                            self.platform._align_hybrid_block_size(cfg, None)
                            self.assertEqual(cfg.cache_config.block_size, block)
                            expected_mamba = block if mode == "align" else 132096
                            self.assertEqual(cfg.cache_config.mamba_block_size, expected_mamba)

    def test_other_models_backends_and_v1_retain_generic_alignment(self):
        cases = [
            config("kimi_linear", 1664, window=None),
            config("kimi_k31", 768, window=None),
            config("kimi_linear", 1664, v2=False),
            config("kimi_k31", 768, v2=False),
            config("other", 768),
            config("kimi_linear", 1664, architecture="DeepSeekDSparkModel"),
        ]
        for cfg in cases:
            with self.subTest(config=cfg), self.assertRaises(GenericAlignmentCalled):
                self.platform._align_hybrid_block_size(cfg, None)


if __name__ == "__main__":
    unittest.main()
