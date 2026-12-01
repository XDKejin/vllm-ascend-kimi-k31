# SPDX-License-Identifier: Apache-2.0
"""Run the production DSpark weight-sharing checks without a device runtime."""

import ast
import unittest
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[3]


class Weight:
    def __init__(self, values, device):
        self.values = values
        self.device = NS(type=device)
        self.is_cuda = False
        self.copies = 0

    def cpu(self):
        self.copies += 1
        return Weight(self.values, "cpu")


class TestDSparkWeightSharing(unittest.TestCase):
    def setUp(self):
        def equal(left, right):
            self.assertEqual(left.device.type, "cpu")
            self.assertEqual(right.device.type, "cpu")
            return left.values == right.values

        self.ns = {"torch": NS(equal=equal)}
        path = ROOT / "vllm_ascend/patch/worker/patch_v2/patch_dspark.py"
        tree = ast.parse(path.read_text())
        functions = [
            node
            for node in tree.body
            if getattr(node, "name", None) in ("_npu_safe_should_share", "_load_dspark_model_with_target_quant")
        ]
        module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
        exec(compile(module, str(path), "exec"), self.ns)

        def original(model, flag, draft, target):
            if not getattr(model, flag, False) or draft is None:
                return True
            return target is not None and equal(draft.weight, target.weight)

        self.ns["_original_should_share"] = original
        self.share = self.ns["_npu_safe_should_share"]

    def test_npu_comparison_preserves_equal_and_different_owned_weights(self):
        for device in ("npu", "privateuseone"):
            for values, expected in (([1, 2], True), ([1, 3], False)):
                for flag in ("has_own_embed_tokens", "has_own_lm_head"):
                    with self.subTest(device=device, values=values, flag=flag):
                        draft = NS(weight=Weight(values, device))
                        target = NS(weight=Weight([1, 2], device))
                        self.assertEqual(self.share(NS(**{flag: True}), flag, draft, target), expected)
                        self.assertEqual((draft.weight.copies, target.weight.copies), (1, 1))
                        self.assertEqual(draft.weight.values, values)

    def test_missing_or_unowned_weights_keep_the_original_decision(self):
        weight = Weight([1, 2], "npu")
        for flag in ("has_own_embed_tokens", "has_own_lm_head"):
            self.assertTrue(self.share(NS(), flag, NS(weight=weight), None))
            self.assertTrue(self.share(NS(**{flag: True}), flag, None, None))
            self.assertFalse(self.share(NS(**{flag: True}), flag, NS(weight=weight), None))
        self.assertEqual(weight.copies, 0)

    def test_cpu_weights_keep_the_original_comparison(self):
        draft, target = NS(weight=Weight([1, 2], "cpu")), NS(weight=Weight([1, 2], "cpu"))
        self.assertTrue(self.share(NS(has_own_embed_tokens=True), "has_own_embed_tokens", draft, target))
        self.assertEqual((draft.weight.copies, target.weight.copies), (0, 0))

    def test_loader_restores_upstream_helpers_after_success_or_failure(self):
        original = self.ns["_original_should_share"]
        original_embed = Mock()
        eagle = NS(_should_share=original, maybe_share_target_embed=original_embed)
        self.ns.update(
            eagle_utils=eagle,
            resolve_spec_pp_support=lambda config: None,
            with_kimi_gqa_draft_dcp_config=lambda config: config,
            bypass_upstream_spec_pp_guard=lambda *args: nullcontext(),
            _original_maybe_share_target_embed=original_embed,
            _pp_safe_maybe_share_target_embed=Mock(),
            cast=lambda annotation, value: value,
            AbstractContextManager=AbstractContextManager,
            nullcontext=nullcontext,
        )
        config = NS(
            model_config=NS(model="target"),
            speculative_config=NS(draft_model_config=NS(model="draft")),
        )
        for fail in (False, True):

            def load(target, received, fail=fail):
                self.assertIs(eagle._should_share, self.share)
                if fail:
                    raise RuntimeError("loading failed")
                return target

            self.ns["_original_load_dspark_model"] = load
            if fail:
                with self.assertRaisesRegex(RuntimeError, "loading failed"):
                    self.ns["_load_dspark_model_with_target_quant"](None, config)
            else:
                target = object()
                self.assertIs(self.ns["_load_dspark_model_with_target_quant"](target, config), target)
            self.assertIs(eagle._should_share, original)
            self.assertIs(eagle.maybe_share_target_embed, original_embed)


if __name__ == "__main__":
    unittest.main()
