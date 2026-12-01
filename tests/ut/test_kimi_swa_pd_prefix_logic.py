# SPDX-License-Identifier: Apache-2.0
"""Replay divergent local prefix hits before stateful Mooncake admission."""

import ast
import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

from test_kimi_gqa_unification_logic import ROOT, extract


class TestKimiSwaPDPrefix(unittest.TestCase):
    def scheduler(self, shared=True, connector=True):
        class Base:
            def _get_local_prefix_cache_hit(self, request):
                return "MLA-only", self.local_hit, 0, True

        ns = dict(Base=Base)
        extract("vllm_ascend/models/kimi_k3/swa_cache.py", {"uses_kimi_swa_cache"}, ns)
        source = "vllm_ascend/core/recompute_scheduler.py"
        tree = ast.parse((ROOT / source).read_text(encoding="utf-8"))
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RecomputeScheduler")
        cls.bases = [ast.Name(id="Base", ctx=ast.Load())]
        cls.body = [n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "_get_local_prefix_cache_hit"]
        code = ast.fix_missing_locations(ast.Module(body=[cls], type_ignores=[]))
        exec(compile(code, source, "exec"), ns)
        scheduler = ns["RecomputeScheduler"]()
        scheduler.connector = object() if connector else None
        scheduler.kv_cache_config = NS(kv_cache_groups=[NS(kv_cache_spec=NS(shared_page_size=1024 if shared else 0))])
        scheduler.kv_cache_manager = NS(get_computed_blocks=Mock(return_value=("complete", 0, 0)))
        scheduler.local_hit = 1664
        return scheduler

    def test_remote_state_remains_loadable_with_deeper_mla_hit(self):
        ns = dict(logger=Mock())
        path = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/"
        extract(path + "base_scheduler.py", {"_state_prefill_token_count"}, ns, "MooncakeBaseConnectorScheduler")
        extract(path + "pull_scheduler.py", {"get_num_new_matched_tokens"}, ns, "MooncakePullConnectorScheduler")
        methods = ("_state_prefill_token_count", "get_num_new_matched_tokens")
        connector = type("Connector", (), {n: ns[n] for n in methods})()
        connector.need_truncate = True
        for k31, block in ((False, 1664), (True, 768), (True, 896)):
            for dcp in (4, 8):
                with self.subTest(k31=k31, block=block, dcp=dcp):
                    scheduler = self.scheduler()
                    scheduler.local_hit = block
                    request = NS(
                        prompt_token_ids=[1] * (block + 1),
                        num_prompt_tokens=block + 1,
                        kv_transfer_params={"do_remote_prefill": True, "remote_num_prompt_tokens": block},
                    )
                    blocks, local, _, diverged = scheduler._get_local_prefix_cache_hit(request)
                    self.assertEqual((blocks, local, diverged), ("complete", 0, False))
                    connector._kimi_c8_enabled, connector._kimi_k31_bf16 = not k31, k31
                    external, asynchronous = connector.get_num_new_matched_tokens(request, local)
                    self.assertEqual((external, asynchronous), (block, True))
                    self.assertLess(block, block * dcp)

    def test_unaffected_requests_keep_upstream_lookup(self):
        for shared, connector, params in (
            (False, True, {"do_remote_prefill": True}),
            (True, False, {"do_remote_prefill": True}),
            (True, True, {"do_remote_decode": True}),
            (True, True, None),
        ):
            scheduler = self.scheduler(shared, connector)
            result = scheduler._get_local_prefix_cache_hit(NS(kv_transfer_params=params))
            self.assertEqual(result, ("MLA-only", 1664, 0, True))
            scheduler.kv_cache_manager.get_computed_blocks.assert_not_called()


if __name__ == "__main__":
    unittest.main()
