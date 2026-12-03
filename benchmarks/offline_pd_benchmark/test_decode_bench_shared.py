"""CPU regression checks for the benchmark's typed shared-page fills."""

from importlib import import_module
from types import SimpleNamespace
from unittest.mock import patch

import torch
from decode_bench_shared import DecodeBenchSharedConnector, DecodeBenchSharedWorker
from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
from vllm.distributed.kv_transfer.kv_connector.v1.decode_bench_connector import (
    DecodeBenchConnector,
)
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec, MambaSpec, SlidingWindowSpec
from vllm.v1.request import Request

from vllm_ascend.core.kv_cache_interface import AscendGQADraftSlidingWindowSpec


def test_fill(device="cpu"):
    blocks, units, kernel_page = 5, 6, 16
    # Simulate two physical slots and packed MLA + indexer payloads.
    backing = torch.full((2, blocks * units, kernel_page), -1.0, device=device)
    mla = backing[0, :, :8]
    indexer = backing[0, :, 8:10]
    kda = backing[0].view(blocks, units, kernel_page)[:, 0, :4]
    swa_k = backing[1, :, :3]
    swa_v = backing[1, :, 3:6]
    worker = object.__new__(DecodeBenchSharedWorker)
    worker.num_blocks = blocks
    worker.fill_mean, worker.fill_std = 0.015, 0.0
    worker._zero_fill_group_ids = set()
    worker.group_to_layers = {0: ["mla", "indexer"], 1: ["kda"], 2: ["swa"]}
    worker.register_kv_caches({"mla": (mla,), "indexer": (indexer,), "kda": [kda], "swa": (swa_k, swa_v)})
    worker._fill_blocks(0, [1], 768)
    torch.testing.assert_close(
        backing[0, units : 2 * units, :10],
        torch.full((units, 10), 0.015, device=device),
    )
    assert (backing[0, units : 2 * units, 10:] == -1).all()
    assert (backing[:, :units] == -1).all()  # null page untouched
    worker._fill_blocks(1, [2], 768)
    before = backing.clone()
    worker._fill_blocks(2, [3], 2048)
    torch.testing.assert_close(backing[0], before[0])
    assert (backing[1, 3 * units : 4 * units, :6] == 0.015).all()
    assert (backing[1, 3 * units : 4 * units, 6:] == -1).all()
    assert (backing[:, 4 * units :] == -1).all()
    # A second fill cannot overwrite live recurrent state in another block.
    kda[2].fill_(9)
    worker._fill_blocks(1, [4], 768)
    assert (kda[2] == 9).all()
    for bad_ids in ([0], [-1], [blocks]):
        try:
            worker._fill_blocks(0, bad_ids, 1)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid IDs: {bad_ids}")
    print(f"[check] {device}: typed MLA/indexer, KDA and SWA preserve padding and other block owners: PASS")


def test_sparse_suffix():
    connector = object.__new__(DecodeBenchSharedConnector)
    full = FullAttentionSpec(block_size=768, num_kv_heads=1, head_size=4, dtype=torch.float32)
    swa = SlidingWindowSpec(
        block_size=768,
        num_kv_heads=1,
        head_size=4,
        dtype=torch.float32,
        sliding_window=2048,
    )
    kda = MambaSpec(block_size=768, shapes=((4,),), dtypes=(torch.float32,))
    connector.connector_scheduler = SimpleNamespace(
        kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec) for spec in [full, kda, swa]],
        _pending_fills={"test": (([5], [8], [11]), 2047)},
    )

    def block(i, refs=1):
        return SimpleNamespace(block_id=i, is_null=i == 0, ref_cnt=refs)

    blocks = SimpleNamespace(
        blocks=[
            [block(1, 2), block(5)],
            [block(0), block(7), block(8)],
            [block(0), block(9, 2), block(10), block(11)],
        ]
    )
    with patch.object(DecodeBenchConnector, "update_state_after_alloc"):
        connector.update_state_after_alloc(SimpleNamespace(request_id="test", num_tokens=131072), blocks, 2047)
    assert connector.connector_scheduler._pending_fills["test"][0] == (
        [5],
        [7, 8],
        [10, 11],
    )
    print(
        "[check] sparse groups fill their private window/state preceding the FA suffix; shared hits stay intact: PASS"
    )


def test_dcp8_swa_prefix_sharing():
    """Two synthetic 131K histories share MLA while missing sparse groups load."""
    import_module("vllm_ascend.patch.platform")
    register_all_kvcache_specs(None)
    init_none_hash(sha256)
    block_size, dcp = 768, 8
    config = KVCacheConfig(
        num_blocks=256,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["mla", "indexer"],
                FullAttentionSpec(block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float32),
            ),
            KVCacheGroupSpec(
                ["kda"],
                MambaSpec(block_size=block_size, shapes=((4,),), dtypes=(torch.float32,), mamba_cache_mode="align"),
            ),
            KVCacheGroupSpec(
                ["swa"],
                AscendGQADraftSlidingWindowSpec(
                    block_size=block_size, num_kv_heads=1, head_size=4, dtype=torch.float32, sliding_window=2048
                ),
            ),
        ],
    )
    manager = KVCacheManager(
        config,
        max_model_len=132608,
        max_in_flight_tokens=512,
        scheduler_block_size=block_size * dcp,
        hash_block_size=block_size,
        dcp_world_size=dcp,
        use_eagle=True,
    )
    connector = DecodeBenchSharedConnector(
        SimpleNamespace(parallel_config=SimpleNamespace(decode_context_parallel_size=dcp), kv_transfer_config=object()),
        KVConnectorRole.SCHEDULER,
        config,
    )
    connector.bind_kv_cache_manager(manager)
    first = None
    for index in range(2):
        request = Request(
            request_id=f"shared-{index}",
            prompt_token_ids=[1] * 131072,
            sampling_params=SamplingParams(max_tokens=1024),
            pooling_params=None,
            block_hasher=get_request_block_hasher(block_size, sha256),
        )
        computed, local_tokens, _, _ = manager.get_computed_blocks_for_connector(request)
        assert local_tokens % (block_size * dcp) == 0
        external_tokens, _ = connector.get_num_new_matched_tokens(request, local_tokens)
        assert (
            manager.allocate_slots(
                request,
                1,
                num_new_computed_tokens=local_tokens,
                new_computed_blocks=computed,
                num_external_computed_tokens=external_tokens,
            )
            is not None
        )
        allocated = manager.get_blocks(request.request_id)
        connector.update_state_after_alloc(request, allocated, external_tokens)
        if first is None:
            first = allocated
            assert local_tokens == 0
        else:
            assert local_tokens > 0
            shared = local_tokens // (block_size * dcp)
            assert allocated.blocks[0][:shared] == first.blocks[0][:shared]
            fills = connector.connector_scheduler._pending_fills[request.request_id][0]
            assert not set(fills[0]) & {b.block_id for b in first.blocks[0]}
            assert all(fills[group_id] for group_id in (1, 2))
            for group_id in (1, 2):
                assert not set(fills[group_id]) & {b.block_id for b in first.blocks[group_id]}
        manager.new_step_starts()
    print("[check] DCP8: shared MLA/indexer prefix with independent KDA and SWA loads: PASS")
