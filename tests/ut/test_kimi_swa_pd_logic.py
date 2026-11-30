# SPDX-License-Identifier: Apache-2.0
"""Replay K3 shared-cache PD address generation without torch/CANN.

Run directly with Python. Planning, TP selection, block mapping and byte
addresses come from production methods; NumPy/ctypes provide CPU storage.
The optional sibling vLLM checkout also supplies real admission methods.
"""

import ctypes
import math
import unittest
from collections import defaultdict
from itertools import groupby, product
from types import SimpleNamespace as NS

import numpy as np

from test_kimi_gqa_unification_logic import ROOT, extract
from test_kimi_swa_cache_logic import Indexer, KDA, MLA, SWA, config, helpers, specs_for, views

MOONCAKE = "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/"
VLLM = ROOT.parent / "vllm" / "vllm"


def pull_worker(ns, rank):
    ns.update(
        np=np,
        FullAttentionSpec=MLA,
        MLAAttentionSpec=MLA,
        SlidingWindowSpec=SWA,
        SlidingWindowMLASpec=type("SlidingMLA", (), {}),
        AscendGQADraftSlidingWindowSpec=SWA,
        is_circular_kv_cache_spec=lambda _: False,
        get_kv_cache_dcp_size=lambda spec, dcp: 1 if isinstance(spec, SWA) else dcp,
    )
    extract(MOONCAKE + "utils.py", {"group_concurrent_contiguous"}, ns)
    methods = {
        "_expand_block_ids",
        "_select_remote_tp_rank",
        "_compute_group_block_ids",
        "_get_full_attention_dcp_sizes",
        "_get_kimi_k31_attention_blocks",
        "_get_layer_remote_tp_rank_groups",
        "_infer_total_num_kv_heads",
        "_get_attention_remote_tp_rank_groups",
        "_get_head_interval",
        "_append_block_transfer_addresses",
        "_append_c8_transfer_addresses",
        "_append_spec_transfer_addresses",
        "_build_transfer_block_buckets",
    }
    extract(MOONCAKE + "pull_worker.py", methods, ns, "MooncakePullRecvingThread")
    static = {"_expand_block_ids", "_select_remote_tp_rank", "_get_head_interval", "_append_block_transfer_addresses"}
    cls = type("Pull", (), {n: staticmethod(ns[n]) if n in static else ns[n] for n in methods})
    worker = cls()
    worker.tp_size, worker.tp_rank = 8, rank
    worker.pcp_size, worker.pcp_rank = 1, 0
    worker.dcp_size, worker.dcp_rank = 8, rank
    worker._kimi_c8_enabled, worker._kimi_k31_bf16 = True, False
    worker.vllm_config = NS(parallel_config=NS(cp_kv_cache_interleave_size=1664))
    return worker


def metadata(caches):
    contract = ("kimi_e4m3_pa_nz_native_v2", 0.25)
    components = caches
    return NS(
        layer_names=["target.layers.3.attn", "draft.layers.0.attn"],
        layer_block_sizes=[1664, 1664],
        group_indices=[0, 1],
        indexer_replication_sizes=[0, 0],
        block_shapes=[[tuple(c.shape[1:]) for c in group] for group in components],
        block_strides=[[c.stride(0) * c.element_size() for c in group] for group in components],
        block_lens=[[math.prod(c.shape[1:]) * c.element_size() for c in group] for group in components],
        block_size_scales=[[1], [13, 13]],
        kimi_c8_contracts=[contract, None],
        num_blocks_per_group=(),
        cp_kv_cache_interleave_size=1664,
    )


class TestKimiSwaPD(unittest.TestCase):
    def test_c8_prefill_dcp1_to_decode_dcp8(self):
        block, units, length = 1664, 13, 100000
        total_pages = math.ceil(length / block)
        live_start = (length - 2047) // block
        live_pages = total_pages - live_start
        ns = helpers()
        cfg = config()
        groups = ns["kimi_swa_cache_groups"](
            cfg, specs_for("k3", packed=True, main_count=1, kda_count=0, draft_count=1)
        )
        main_name, draft_name = groups[0].layer_names[0], groups[1].layer_names[0]
        specs = [ns["_layer_spec"](g, g.layer_names[0]) for g in groups]
        cfg.cache_config.num_gpu_blocks_override = total_pages + live_pages + 1
        p_plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
        _, producer = views(ns, p_plan, "HND")
        (p_main,) = producer[main_name]
        p_draft = producer[draft_name]
        # Fill every token and feature with non-constant data. Only valid MLA
        # IDs are written; the draft owns different IDs in the same storage.
        token_pattern = ((np.arange(block)[:, None] + np.arange(576)) % 251).astype(np.uint8)
        for page in range(total_pages):
            dense = (token_pattern.astype(np.uint16) + page) % 251
            p_main.array[page + 1, 0] = dense.reshape(block, 18, 32).transpose(1, 0, 2)
        for plane, cache in enumerate(p_draft):
            for offset in range(live_pages):
                ids = slice((total_pages + 1 + offset) * units, (total_pages + 2 + offset) * units)
                cache.array[ids] = np.arange(cache.array[ids].size).reshape(cache.array[ids].shape) % 211 + plane * 1000
        p_table = list(range(1, total_pages + 1))
        p_swa = [0] * live_start + list(range(total_pages + 1, total_pages + 1 + live_pages))
        p_meta = metadata([producer[main_name], p_draft])
        p_bases = [[c.data_ptr() for c in producer[name]] for name in (main_name, draft_name)]
        p_meta.metadata_by_pcp_rank = {
            0: NS(metadata_by_tp_rank={r: NS(kv_caches_base_addr=p_bases) for r in range(8)})
        }
        p_before = [c.array.copy() for c in (p_main, *p_draft)]

        for rank in range(8):
            with self.subTest(rank=rank):
                d_pages = math.ceil(total_pages / 8)
                cfg.cache_config.num_gpu_blocks_override = d_pages + live_pages + 1
                d_plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
                _, consumer = views(ns, d_plan, "HND")
                (d_main,) = consumer[main_name]
                d_draft = consumer[draft_name]
                # Expected components also alias one backing. A live SWA ID
                # changes the unused MLA view of that ID, which is allowed.
                _, expected = views(ns, d_plan, "HND")
                expected_main = expected[main_name][0].array
                expected_draft = [c.array for c in expected[draft_name]]
                d_swa_ids = list(range(d_pages + 1, d_pages + 1 + live_pages))
                d_swa = [0] * live_start + d_swa_ids
                for local_pos, remote_pos in enumerate(range(rank, total_pages, 8)):
                    # Only complete 128-token fragments through the prompt end
                    # are transferred, including the partially filled last one.
                    tokens = min(block, math.ceil((length - remote_pos * block) / 128) * 128)
                    expected_main[local_pos + 1, 0, :, :tokens] = p_main.array[remote_pos + 1, 0, :, :tokens]
                for offset, dst in enumerate(d_swa_ids):
                    src = total_pages + 1 + offset
                    for plane in range(2):
                        expected_draft[plane][dst * units : (dst + 1) * units] = p_draft[plane].array[
                            src * units : (src + 1) * units
                        ]

                thread = pull_worker(ns, rank)
                thread.kv_cache_specs = specs
                thread.spec_indices, thread.group_indices = [0, 1], [0, 1]
                local = metadata([consumer[main_name], d_draft])
                thread.local_metadata = local
                thread.layer_names = local.layer_names
                thread.kv_caches_base_addr = [[c.data_ptr() for c in consumer[n]] for n in (main_name, draft_name)]
                for name in ("layer_block_sizes", "block_shapes", "block_strides", "block_lens", "block_size_scales"):
                    setattr(thread, name, getattr(local, name))
                pairs = [(0, 0), (1, 1)]
                ranks = {
                    pair: thread._get_layer_remote_tp_rank_groups(*pair, specs[pair[0]], p_meta, 1, 8, 1)
                    for pair in pairs
                }
                self.assertEqual(ranks[(1, 1)], [[rank]])
                request = NS(
                    local_block_ids=(list(range(1, d_pages + 1)), d_swa_ids),
                    local_full_block_ids=(list(range(1, d_pages + 1)), d_swa),
                    remote_block_ids=(p_table, p_swa),
                    num_computed_tokens=0,
                    local_num_prompt_tokens=length,
                    remote_num_prompt_tokens=length,
                )
                buckets, _ = thread._build_transfer_block_buckets(p_meta, pairs, ranks, 1, 1, {"r": request}, {})
                for (_, remote_rank), by_spec in buckets.items():
                    for spec_index, entries in by_spec.items():
                        destinations, sources, lengths = [], [], []
                        thread._append_spec_transfer_addresses(
                            spec_index, 0, remote_rank, 1, 8, 1, entries, p_meta, destinations, sources, lengths
                        )
                        for dst, src, size in zip(destinations, sources, lengths):
                            ctypes.memmove(dst, src, size)
                np.testing.assert_array_equal(d_main.array, expected_main)
                for cache, expected in zip(d_draft, expected_draft):
                    np.testing.assert_array_equal(cache.array, expected)
        for cache, before in zip((p_main, *p_draft), p_before):
            np.testing.assert_array_equal(cache.array, before)

    @unittest.skipUnless((VLLM / "v1/kv_cache_interface.py").exists(), "requires sibling vLLM source checkout")
    def test_real_specs_account_for_async_prefill_and_mamba_align(self):
        ns = helpers()
        extract(str(VLLM / "v1/kv_cache_interface.py"), {"max_memory_usage_bytes"}, ns, "FullAttentionSpec")
        mla_type = type("RealMLAAdmission", (MLA,), {"max_memory_usage_bytes": ns["max_memory_usage_bytes"]})
        extract(str(VLLM / "v1/kv_cache_interface.py"), {"max_memory_usage_bytes"}, ns, "MambaSpec")
        kda_type = type("RealKDAAdmission", (KDA,), {"max_memory_usage_bytes": ns["max_memory_usage_bytes"]})
        extract(str(VLLM / "v1/kv_cache_interface.py"), {"max_admission_blocks_per_request"}, ns, "SlidingWindowSpec")
        extract(
            "vllm_ascend/core/kv_cache_interface.py", {"max_memory_usage_bytes"}, ns, "AscendGQADraftSlidingWindowSpec"
        )
        swa_type = type(
            "RealSWAAdmission",
            (SWA,),
            {n: ns[n] for n in ("max_memory_usage_bytes", "max_admission_blocks_per_request")},
        )
        for dcp, batches, wanted in ((1, 2, 108), (8, 2, 38), (8, 1, 29)):
            with self.subTest(dcp=dcp, concurrent_batches=batches):
                cfg = config()
                cfg.parallel_config.decode_context_parallel_size = dcp
                cfg.model_config.max_model_len = 132096
                cfg.cache_config.mamba_cache_mode = "align"
                cfg.max_in_flight_tokens = batches * 16384
                specs = specs_for("k3", packed=True)
                for name, spec in list(specs.items()):
                    if isinstance(spec, KDA):
                        specs[name] = kda_type(mamba_cache_mode="align")
                    elif isinstance(spec, SWA):
                        specs[name] = swa_type(block_size=1664)
                    elif isinstance(spec, MLA):
                        specs[name] = mla_type(block_size=1664, dtype=np.uint8, static_fp8_pa_nz=True)
                groups = ns["kimi_swa_cache_groups"](cfg, specs)
                self.assertEqual(ns["kimi_swa_max_memory"](cfg, groups), wanted * 23003136)
                self.assertEqual(ns["kimi_swa_cache_config"](cfg, groups, 16200000000).num_blocks, 704)

    @unittest.skipUnless((VLLM / "v1/worker/gpu/cudagraph_utils.py").exists(), "requires sibling vLLM source checkout")
    def test_script_graph_buckets_cover_all_64_requests(self):
        # Descriptor selection only: this does not capture an NPU graph.
        def descriptor(**kwargs):
            return NS(**{"max_query_len": None, "num_ubatches": 1, **kwargs})

        ns = dict(
            defaultdict=defaultdict,
            product=product,
            groupby=groupby,
            round_up=lambda n, m: math.ceil(n / m) * m,
            CUDAGraphMode=NS(NONE=0, FULL=1, PIECEWISE=2),
            BatchExecutionDescriptor=descriptor,
        )
        source = str(VLLM / "v1/worker/gpu/cudagraph_utils.py")
        extract(source, {"_is_compatible"}, ns)
        methods = {"_init_candidates", "dispatch", "_resolve_effective_loras"}
        extract(source, methods, ns, "CudaGraphManager")
        cls = type("Graph", (), {n: ns[n] for n in methods})
        for query_count in (3, 4):
            graph = cls()
            graph.compilation_config = NS(
                cudagraph_capture_sizes=[128, 160, 192, 224, 256, 320, 384],
                max_cudagraph_capture_size=384,
            )
            graph.cudagraph_mode = NS(decode_mode=lambda: 1, mixed_mode=lambda: 0, separate_routine=lambda: True)
            graph.max_num_reqs, graph.decode_query_len = 64, query_count
            graph.vllm_config = NS(speculative_config=None)
            graph.varlen_decode, graph._graphs_captured = False, True
            graph.lora_capture_cases = [0]
            graph._candidates, graph._capture_descs, graph._lora_dispatch_map = {}, {}, {}
            graph._maybe_ubatch_twin = lambda _: None
            graph._init_candidates()
            for requests in range(1, 65):
                desc = graph.dispatch(requests, requests * query_count, query_count, 0)
                self.assertEqual(desc.cg_mode, 1)
                self.assertLessEqual(desc.num_reqs, 64)
                self.assertEqual(desc.num_tokens, desc.num_reqs * query_count)


if __name__ == "__main__":
    unittest.main()
