# SPDX-License-Identifier: Apache-2.0
"""Exercise production planning and strided views without torch/CANN.

Run directly with Python. NumPy supplies storage and view operations only;
all grouping, capacity, offsets and component views come from production code.
"""

import math
import re
import unittest
from dataclasses import dataclass, replace
from types import SimpleNamespace as NS

import numpy as np

from test_kimi_gqa_unification_logic import Cache, Group, Tensor, extract

MODULE = "vllm_ascend/models/kimi_k3/swa_cache.py"
WORKER = "vllm_ascend/worker/v2/attn_utils.py"


@dataclass(frozen=True)
class Spec:
    block_size: int = 128
    num_kv_heads: int = 1
    head_size: int = 576
    dtype: object = np.float16
    page_size_padded: int = None
    tokens_per_state: int = 1
    is_draft: bool = False
    shared_page_size: int = 0
    static_fp8_pa_nz: bool = False
    static_fp8_width: int = 576
    static_fp8_kernel_block_size: int = 128
    uses_packed_sfa_main_cache: bool = False

    @property
    def real_page_size_bytes(self):
        return self.block_size * self.num_kv_heads * self.head_size * np.dtype(self.dtype).itemsize

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.real_page_size_bytes

    def max_memory_usage_bytes(self, config):
        return (
            math.ceil(
                config.model_config.max_model_len
                / config.parallel_config.decode_context_parallel_size
                / self.block_size
            )
            * self.page_size_bytes
        )


class MLA(Spec):
    pass


@dataclass(frozen=True)
class Indexer(Spec):
    head_size: int = 128
    scale_dim: int = 0
    scale_dtype: object = np.float32
    sfa_dcp_replicated_indexer_size: int = 1
    cache_sparse_li_c4: bool = False
    cache_sparse_li_c8: bool = False
    cache_dtype_str: str = None

    @property
    def page_size_bytes(self):
        return self.real_page_size_bytes + self.block_size * self.scale_dim * np.dtype(self.scale_dtype).itemsize


@dataclass(frozen=True)
class SWA(Spec):
    head_size: int = 64
    head_size_v: int = 64
    num_kv_heads: int = 2
    sliding_window: int = 2048
    extra_retained_tokens: int = 0
    is_draft: bool = True

    @property
    def real_page_size_bytes(self):
        return 2 * super().real_page_size_bytes

    def max_memory_usage_bytes(self, config):
        return 3 * self.page_size_bytes


@dataclass(frozen=True)
class KDA:
    payload: int = 903168
    block_size: int = 1664
    page_size_padded: int = None
    mamba_cache_mode: str = "none"
    num_speculative_blocks: int = 0
    num_prefill_checkpoint_blocks: int = 0

    @property
    def page_size_bytes(self):
        return self.page_size_padded or self.payload

    def max_memory_usage_bytes(self, config):
        return self.page_size_bytes


@dataclass
class Uniform:
    kv_cache_specs: dict

    @classmethod
    def from_specs(cls, specs):
        return cls(specs)


def helpers():
    ns = dict(
        math=math,
        logger=NS(info=lambda *a: None),
        replace=replace,
        cdiv=lambda a, b: (a + b - 1) // b,
        get_dtype_size=lambda d: np.dtype(d).itemsize,
        extract_layer_index=lambda n: int(re.search(r"layers\.(\d+)", n)[1]),
        AscendMLAAttentionSpec=MLA,
        AscendSFAIndexerCacheSpec=Indexer,
        MambaSpec=KDA,
        UniformTypeKVCacheSpecs=Uniform,
        KVCacheGroupSpec=Group,
        KVCacheConfig=Cache,
        KVCacheTensor=Tensor,
        is_kimi_gqa_draft_spec=lambda s: isinstance(s, SWA),
        KIMI_CACHE_KERNEL_BLOCK_SIZE=128,
    )
    ns["create_kv_cache_group_specs"] = lambda specs, groups: [Group(names, specs[names[0]]) for names in groups]
    extract(
        "vllm_ascend/models/kimi_k3/cache_config.py", {"make_kimi_cache_groups", "append_kimi_gqa_draft_groups"}, ns
    )
    return extract(
        MODULE,
        {
            "uses_kimi_swa_cache",
            "_layer_spec",
            "kimi_swa_cache_groups",
            "kimi_swa_cache_layout",
            "kimi_swa_pool_bytes",
            "kimi_swa_max_memory",
            "kimi_swa_cache_config",
        },
        ns,
    )


def config():
    return NS(
        scheduler_config=NS(disable_hybrid_kv_cache_manager=False),
        cache_config=NS(num_gpu_blocks_override=None, prefix_cache_retention_interval=5),
        model_config=NS(max_model_len=100000),
        parallel_config=NS(decode_context_parallel_size=8),
    )


def specs_for(model="k31", packed=False, block=1664, main_count=24, kda_count=69, draft_count=5):
    main = MLA(
        block_size=block,
        dtype=np.uint8 if packed else np.float16,
        head_size=656 if packed and model == "k31" else 576,
        uses_packed_sfa_main_cache=packed and model == "k31",
        static_fp8_pa_nz=packed and model == "k3",
    )
    specs = {f"target.layers.{4*i+3}.attn": main for i in range(main_count)}
    if model == "k31":
        indexer = Indexer(block_size=block, dtype=np.uint8 if packed else np.float16, scale_dim=int(packed))
        specs.update({f"target.layers.{4*i+3}.indexer": indexer for i in range(main_count)})
    specs.update({f"target.layers.{4*i}.kda": KDA(block_size=block) for i in range(kda_count)})
    specs.update({f"draft.layers.{i}.attn": SWA(block_size=block) for i in range(draft_count)})
    return specs


class Array:
    """Minimal tensor view API; reshape must never silently copy storage."""

    def __init__(self, array, storage=None):
        self.array = array
        self.storage = array if storage is None else storage

    @property
    def shape(self):
        return self.array.shape

    @property
    def ndim(self):
        return self.array.ndim

    @property
    def device(self):
        return "cpu"

    @property
    def dtype(self):
        return self.array.dtype

    @property
    def nbytes(self):
        return self.array.nbytes

    def numel(self):
        return self.array.size

    def element_size(self):
        return self.array.itemsize

    def storage_offset(self):
        return (self.array.ctypes.data - self.storage.ctypes.data) // self.element_size()

    def stride(self, axis=None):
        strides = tuple(s // self.element_size() for s in self.array.strides)
        return strides if axis is None else strides[axis]

    def is_contiguous(self):
        return self.array.flags.c_contiguous

    def data_ptr(self):
        return self.array.ctypes.data

    def untyped_storage(self):
        return NS(data_ptr=lambda: self.storage.ctypes.data, nbytes=lambda: self.storage.nbytes)

    def copy_(self, other):
        self.array[...] = other.array

    def view(self, *args):
        if len(args) == 1 and not isinstance(args[0], (tuple, int)):
            dtype = np.dtype(args[0])
            shape = (*self.shape[:-1], self.shape[-1] * self.element_size() // dtype.itemsize)
            result = np.ndarray(
                shape,
                dtype,
                buffer=self.storage,
                offset=self.storage_offset() * self.element_size(),
                strides=(*self.array.strides[:-1], dtype.itemsize),
            )
        else:
            shape = args[0] if len(args) == 1 and isinstance(args[0], tuple) else args
            result = self.array.reshape(shape)
            if not np.shares_memory(result, self.array):
                raise RuntimeError("view would copy")
        return Array(result, self.storage)

    def __getitem__(self, index):
        return Array(self.array[index], self.storage)

    def __floordiv__(self, divisor):
        return Array(self.array // divisor)

    def __mod__(self, divisor):
        return Array(self.array % divisor)


def as_strided(tensor, size, stride, storage_offset=None):
    offset = tensor.storage_offset() if storage_offset is None else storage_offset
    dtype = tensor.dtype
    # ndarray checks the allocation bounds, including the last strided page.
    return Array(
        np.ndarray(
            tuple(size),
            dtype,
            buffer=tensor.storage,
            offset=offset * dtype.itemsize,
            strides=tuple(s * dtype.itemsize for s in stride),
        ),
        tensor.storage,
    )


def views(ns, plan, layout="NHD", flash=False):
    ns.update(
        torch=NS(
            as_strided=as_strided,
            uint8=np.uint8,
            Tensor=Array,
            float8_e4m3fn=object(),
            stack=lambda arrays: Array(np.stack([a.array for a in arrays])),
        ),
        get_current_vllm_config=lambda: NS(
            compilation_config=NS(
                static_forward_context={
                    n: NS(impl=NS(use_flashmla=flash)) for g in plan.kv_cache_groups for n in g.layer_names
                }
            )
        ),
        _get_attention_kv_cache_dims=lambda *_: (512, 64),
    )
    extract("vllm_ascend/worker/utils.py", {"row_major_strides", "make_page_strided_cache_view"}, ns)
    ns.update(K3_MLA_CACHE_WIDTH=576, PA_NZ_TILE=32, PA_NZ_BLOCK_SIZE=128)
    extract(
        "vllm_ascend/attention/kimi_c8_static.py",
        {"_kernel_blocks_per_manager", "validate_pa_nz_page_stride", "pa_nz_cache_view"},
        ns,
    )
    extract(
        WORKER,
        {
            "_reshape_combined_mla_kv_cache",
            "_reshape_combined_attention_kv_cache",
            "_reshape_kimi_swa_component",
            "kimi_swa_page_views",
        },
        ns,
    )
    page, slots, placements = ns["kimi_swa_cache_layout"](plan.kv_cache_groups)
    backing = np.zeros(slots * plan.num_blocks * page, dtype=np.uint8)
    root = Array(backing)
    backend = NS(get_kv_cache_shape=lambda n, b, h, d, *_: (2, n, h, b, d) if layout == "HND" else (2, n, b, h, d))
    caches = {}
    for group in plan.kv_cache_groups:
        for name in group.layer_names:
            spec = ns["_layer_spec"](group, name)
            slot, offset = placements[name]
            if isinstance(spec, KDA):
                continue
            raw = root[slot * plan.num_blocks * page : (slot + 1) * plan.num_blocks * page]
            kernel = spec.block_size if flash and isinstance(spec, MLA) else 128
            caches[name] = ns["_reshape_kimi_swa_component"](
                raw, spec, backend, plan.num_blocks, page, offset, name, kernel
            )
    return backing, caches


class TestKimiSwaCache(unittest.TestCase):
    def test_indexer_merge_keeps_shared_page_stride(self):
        ns = helpers()
        extract("vllm_ascend/core/kv_cache_interface.py", {"merge"}, ns, "AscendSFAIndexerCacheSpec")
        spec = Indexer(shared_page_size=128 * 704 * 2)
        self.assertEqual(ns["merge"](Indexer, [spec, spec]), spec)
        with self.assertRaisesRegex(AssertionError, "shared page stride"):
            ns["merge"](Indexer, [spec, replace(spec, shared_page_size=0)])

    def test_cache_row_writes_keep_neighbouring_components_intact(self):
        for gap in (0, 32):
            with self.subTest(padding=gap):
                block, width = 128, 8
                page = block * width + gap
                raw = Array(np.full(3 * page, -7, dtype=np.float16))
                cache = as_strided(raw, (3, block, 1, width), (page, width, width, 1))
                slots = Array(np.array([127, 128, 255, 256], dtype=np.int64))
                updates = Array(np.arange(4 * width, dtype=np.float16).reshape(4, 1, width))

                def scatter(destination, indices, values):
                    index = tuple(indices.array.T)
                    destination.array[index] = values.array

                ns = {"torch": NS(stack=lambda arrays, dim: Array(np.stack([a.array for a in arrays], axis=dim)))}
                extract("vllm_ascend/device/device_op.py", {"scatter_cache_rows"}, ns, "BaseDeviceAdaptor")
                ns["scatter_cache_rows"](NS(scatter_cache=scatter), cache, slots, updates)
                expected = np.full_like(raw.array, -7)
                for slot, update in zip(slots.array, updates.array):
                    start = (slot // block) * page + slot % block * width
                    expected[start : start + width] = update.flatten()
                self.assertTrue(np.array_equal(raw.array, expected))

    def test_capacity_100k(self):
        # Simplified steady decode: one recurrent state per group. Startup
        # admission with the real upstream specs is tested separately.
        for model, packed, page, blocks, batch in (
            ("k3", True, 958464, 704, 50),
            ("k31", False, 2342912, 288, 20),
            ("k31", True, 1311232, 514, 36),
        ):
            with self.subTest(model=model, packed=packed):
                ns = helpers()
                cfg = config()
                groups = ns["kimi_swa_cache_groups"](cfg, specs_for(model, packed))
                self.assertEqual([len(g.layer_names) for g in groups], [48 if model == "k31" else 24, 23, 23, 23, 5])
                self.assertEqual(ns["kimi_swa_pool_bytes"](groups), 24 * page)
                plan = ns["kimi_swa_cache_config"](cfg, groups, 16200000000)
                self.assertEqual(plan.num_blocks, blocks)
                self.assertEqual((blocks - 1) // 14, batch)
                self.assertEqual(ns["kimi_swa_max_memory"](cfg, groups), 14 * 24 * page)
                self.assertEqual(plan.prefix_cache_retention_interval, 5)

    def test_kda_largest_does_not_add_indexer_again(self):
        ns = helpers()
        specs = specs_for(block=128, kda_count=1)
        specs["target.layers.0.kda"] = KDA(payload=262144, block_size=128)
        groups = ns["kimi_swa_cache_groups"](config(), specs)
        self.assertEqual(ns["kimi_swa_pool_bytes"](groups), 24 * 262144)
        full = groups[0].kv_cache_spec.kv_cache_specs
        self.assertEqual(sum(s.page_size_bytes for s in full.values()), 24 * 262144)

    def test_replan_projection_and_idempotence(self):
        ns = helpers()
        cfg, specs = config(), specs_for()
        groups = ns["kimi_swa_cache_groups"](cfg, specs)
        self.assertEqual(groups, ns["kimi_swa_cache_groups"](cfg, specs))
        projected = [replace(g, layer_names=[n for n in g.layer_names if n.startswith("draft.")]) for g in groups]
        page, slots, _ = ns["kimi_swa_cache_layout"](projected)
        self.assertEqual(slots, 5)
        plan = ns["kimi_swa_cache_config"](cfg, projected, 11 * slots * page)
        self.assertEqual(plan.num_blocks, 11)
        self.assertEqual({t.offset for t in plan.kv_cache_tensors}, {i * 11 * page for i in range(5)})
        cfg.cache_config.num_gpu_blocks_override = 7
        self.assertEqual(ns["kimi_swa_cache_config"](cfg, projected, 0).num_blocks, 7)

    def test_views_keep_live_groups_disjoint_and_allow_recycling(self):
        for packed in (False, True):
            for block in (128, 1664):
                for layout in ("NHD", "HND"):
                    with self.subTest(packed=packed, block=block, layout=layout):
                        ns = helpers()
                        cfg = config()
                        cfg.cache_config.num_gpu_blocks_override = 4
                        groups = ns["kimi_swa_cache_groups"](
                            cfg, specs_for(packed=packed, block=block, main_count=2, kda_count=0, draft_count=2)
                        )
                        plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
                        backing, caches = views(ns, plan, layout)
                        ratio = block // 128
                        main, indexer, draft = (
                            caches[n]
                            for n in ("target.layers.3.attn", "target.layers.3.indexer", "draft.layers.0.attn")
                        )
                        for component in main:
                            component.array[ratio : 2 * ratio].fill(3)
                        for component in indexer:
                            component.array[ratio : 2 * ratio].fill(5)
                        for component in draft:
                            component.array[2 * ratio : 3 * ratio].fill(7)
                        self.assertTrue(all(np.all(c.array[ratio : 2 * ratio] == 3) for c in main))
                        self.assertTrue(all(np.all(c.array[ratio : 2 * ratio] == 5) for c in indexer))
                        self.assertTrue(all(np.all(c.array[3 * ratio : 4 * ratio] == 0) for c in main))
                        for c in (*main, *indexer):
                            c.array[ratio : 2 * ratio].fill(0)
                        for c in draft:
                            c.array[ratio : 2 * ratio].fill(9)
                        self.assertTrue(all(np.all(c.array[2 * ratio : 3 * ratio] == 7) for c in draft))
                        # The new owner really reuses the old MLA page's bytes.
                        self.assertTrue(any(np.any(c.array[ratio : 2 * ratio]) for c in main))
                        page, slots, _ = ns["kimi_swa_cache_layout"](groups)
                        self.assertEqual(backing.size, 4 * slots * page)
                        for name, components in caches.items():
                            for c in components:
                                self.assertEqual(c.stride()[0] * c.element_size(), page // ratio)

    def test_flashmla_keeps_native_pages(self):
        ns, cfg = helpers(), config()
        cfg.cache_config.num_gpu_blocks_override = 3
        groups = ns["kimi_swa_cache_groups"](cfg, specs_for("k3", block=768, kda_count=0))
        _, caches = views(ns, ns["kimi_swa_cache_config"](cfg, groups, 0), flash=True)
        main = caches["target.layers.3.attn"]
        self.assertEqual(main.shape, (3, 768, 1, 576))
        self.assertTrue(main.is_contiguous())

    def test_k3_static_c8_preserves_pa_nz_manager_pages(self):
        for kda_payload in (903168, 1100000):
            ns, cfg = helpers(), config()
            cfg.cache_config.num_gpu_blocks_override = 4
            specs = specs_for("k3", packed=True, main_count=2, kda_count=1, draft_count=2)
            specs["target.layers.0.kda"] = KDA(payload=kda_payload)
            groups = ns["kimi_swa_cache_groups"](cfg, specs)
            plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
            backing, caches = views(ns, plan)
            (main,) = caches["target.layers.3.attn"]
            draft = caches["draft.layers.0.attn"]
            page, _, _ = ns["kimi_swa_cache_layout"](groups)
            self.assertEqual(main.shape, (4, 1, 18, 1664, 32))
            self.assertEqual(main.stride(0), page)
            self.assertEqual(page % (128 * 576), 0)
            main.array[1].fill(3)
            for component in draft:
                component.array[26:39].fill(7)
            self.assertTrue(np.all(main.array[1] == 3))
            self.assertEqual(backing.size, 8 * page)

    def test_cow_snapshots_complete_pages_once(self):
        ns, cfg = helpers(), config()
        cfg.cache_config.num_gpu_blocks_override = 4
        groups = ns["kimi_swa_cache_groups"](cfg, specs_for(main_count=2, kda_count=0, draft_count=2))
        plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
        backing, caches = views(ns, plan)
        backing[:] = np.random.default_rng(42).integers(0, 256, size=backing.size, dtype=np.uint8)
        physical = ns["kimi_swa_page_views"](plan, caches)
        self.assertEqual(len(physical), 2)
        expected = [p.array.copy() for p in physical]
        extract("vllm_ascend/worker/utils.py", {"copy_kv_cache_blocks_inplace"}, ns)
        ns["copy_kv_cache_blocks_inplace"](
            physical, 4, [NS(src_block_id=1, dst_block_id=2), NS(src_block_id=2, dst_block_id=3)]
        )
        for cache, before in zip(physical, expected):
            self.assertTrue(np.array_equal(cache.array[[2, 3]], before[[1, 2]]))
            self.assertTrue(np.array_equal(cache.array[[0, 1]], before[[0, 1]]))

    def test_worker_allocates_one_backing_and_dispatches_all_components(self):
        ns, cfg = helpers(), config()
        cfg.cache_config.num_gpu_blocks_override = 4
        groups = ns["kimi_swa_cache_groups"](cfg, specs_for(main_count=2, kda_count=0, draft_count=2))
        plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
        _, expected = views(ns, plan)
        allocations = []

        def allocate(size, alignment, device):
            allocations.append(size)
            return Array(np.zeros(size, dtype=np.uint8))

        ns.update(
            _allocate_int8_cache_tensor=allocate,
            _is_dsv4_model=lambda c: False,
            is_deepseek_v41_cache=lambda s: False,
            _get_layer_kv_cache_specs=lambda c: {
                n: ns["_layer_spec"](g, n) for g in c.kv_cache_groups for n in g.layer_names
            },
            get_storage_block_size=lambda s: s.block_size,
        )
        extract(WORKER, {"_allocate_kv_cache", "_reshape_kv_cache_v2"}, ns)
        raw = ns["_allocate_kv_cache"](plan, {}, "cpu")
        self.assertEqual(allocations, [plan.kv_cache_tensors[0].size])
        self.assertEqual(len({id(t.storage) for t in raw.values()}), 1)
        backend = NS(get_kv_cache_shape=lambda n, b, h, d, *_: (2, n, b, h, d))
        attn_groups = [
            NS(kv_cache_group_id=i, kv_cache_spec=ns["_layer_spec"](g, name), layer_names=[name], backend=backend)
            for i, g in enumerate(groups)
            for name in g.layer_names
        ]
        actual = ns["_reshape_kv_cache_v2"](attn_groups, raw, "auto", [128] * len(groups), {}, plan)
        for name, components in actual.items():
            self.assertEqual([c.shape for c in components], [c.shape for c in expected[name]])
            self.assertEqual([c.stride() for c in components], [c.stride() for c in expected[name]])

    def test_pd_keeps_component_ranges_and_physical_strides(self):
        ns, cfg = helpers(), config()
        cfg.cache_config.num_gpu_blocks_override = 4
        groups = ns["kimi_swa_cache_groups"](cfg, specs_for(main_count=2, kda_count=0, draft_count=2))
        plan = ns["kimi_swa_cache_config"](cfg, groups, 0)
        _, caches = views(ns, plan, "HND")
        ns["tensor_storage_key"] = lambda t: t.untyped_storage().data_ptr()
        extract(
            "vllm_ascend/distributed/kv_transfer/kv_p2p/mooncake/base_worker.py",
            {"_get_shared_page_metadata", "_validate_gqa_draft_cache"},
            ns,
            "MooncakeBaseConnectorWorker",
        )
        page, _, _ = ns["kimi_swa_cache_layout"](groups)
        for name, components in caches.items():
            # MLA and indexer must transfer only their own payloads; a merged
            # whole-page transfer would overwrite bytes owned by another layer.
            self.assertIsNone(ns["_get_shared_page_metadata"](NS(num_blocks=4), components, 4))
            for cache in components:
                self.assertEqual(cache.stride()[0] * cache.element_size(), page // 13)
                self.assertTrue(cache[0].is_contiguous())
            if name.startswith("draft."):
                ns["_validate_gqa_draft_cache"](None, name, ns["_layer_spec"](groups[-1], name), components, 4)

    def test_rejects_incompatible_indexer_and_blocks(self):
        for change in ("orphan", "replicated", "block"):
            ns, cfg = helpers(), config()
            specs = specs_for()
            name = "target.layers.3.indexer"
            if change == "orphan":
                specs["target.layers.999.indexer"] = specs.pop(name)
            elif change == "replicated":
                specs[name] = replace(specs[name], sfa_dcp_replicated_indexer_size=8)
            else:
                specs[name] = replace(specs[name], block_size=128)
            with self.assertRaises(ValueError):
                ns["kimi_swa_cache_groups"](cfg, specs)


if __name__ == "__main__":
    unittest.main()
