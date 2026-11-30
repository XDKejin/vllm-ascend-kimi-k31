# K3 SWA DSpark：dp_start_swa PD 脚本核对

审查对象为工作区 `dp_start_swa/start_prefill.sh`、`start_decode.sh`，以及
`vllm-ascend-kimi-k31` 当前共享缓存实现。参考实现为 `vllm-ascend` 的
`89d02ef12`，容量示例来自 `mla_vs_swa_dspark_capacity_analysis.md`。

代码与 CPU 逻辑回归未发现这组参数在缓存规划、页面寻址、P→D 传输上的阻塞。
本地没有 torch、torch_npu、CANN、NPU，也不能读取脚本中的 `/mnt/share11` 权重，
因此这不是服务成功启动或输出精度通过的实机结论。

## 实际生效的拓扑

| 项目 | P 端 | D 端 |
|---|---|---|
| Runner | V2 | V2 |
| TP / DP / PP | 8 / 1 / 1 | 8 / 1 / 1 |
| Target DCP | 1（未显式指定） | 8 |
| Target interleave | DCP1，不分片 | 1664 |
| Draft DCP | 1 | 1，保留 TP head 分片 |
| Cache | C8、PA_NZ、ReplaySSM | C8、PA_NZ、ReplaySSM |
| Manager block size | 1664 | 1664 |
| DSpark | spec 3 + target 1 | spec 3 + target 1 |
| 图模式 | NONE | FULL_DECODE_ONLY |
| 每批 token / 请求上限 | 16384 / 64 | 16384 / 64 |
| 最大序列长度 | 132096 | 132096 |
| Connector | MooncakeConnectorV2 producer | MooncakeConnectorV2 consumer |

两端都启用 prefix caching。当前本地 vLLM 默认将 Mamba cache mode 设为 `align`，
支持此组合的 executor 默认开启 async scheduling。以下启动准入的异步数值以此为前提；
线上应以最终打印的配置为准。

`AscendDSparkSpeculator.attn_vllm_config` 为草稿建立局部 DCP1 配置，不改变 target
DCP8。K3 的平台校验允许 PCP1、PP1、target/draft TP 相等的组合。Mooncake 的
`get_required_kvcache_layout` 对 Kimi GQA draft 返回 HND，因此脚本不需要另设
`VLLM_KV_CACHE_LAYOUT`。

配置为 spec 3 时，草稿 query 数由 checkpoint 的 `sample_from_anchor` 决定，为 3 或
4。用脚本的图尺寸调用本地 vLLM 的实际 descriptor 选择函数，两种宽度均覆盖
1～64 个请求。该检查证明尺寸可匹配 FULL descriptor，不能证明 NPU 图捕获或重放成功。

## Page、group、block 数

沿用报告的几何：24 MLA、69 KDA、5 SWA，SWA window 2048，TP8。
实际权重应满足这些几何；路径名称本身不能证明其配置。

```text
MLA native page = 1664 × 576 = 958464 B
SWA native page = 1664 × (16 / 8 heads) × 64 × 2(K,V) × 2 B = 851968 B
KDA native page = 903168 B（报告的 ReplaySSM 状态形状）
C = max(958464, 851968, 903168) = 958464 B
```

该 C 已满足 13 个 128-token kernel page 的对齐和 C8 PA_NZ 对齐。
组顺序为 `[24 MLA, 23 KDA, 23 KDA, 23 KDA, 5 SWA]`。KDA、SWA 每层都 padding
到 C。草稿组仍是 SlidingWindowManager；KDA 组仍是 MambaManager。

```text
P = max(24×C, 23×C, 23×C, 23×C, 5×C) = 23003136 B / pool block ID
num_blocks = floor(actual_available_memory / P)
```

若每个 rank 实际可用于 KV 的预算恰好是 `16.2e9 B`，则为 704 个 ID，其中 1 个为
null block，剩余 703 个可用。`.90/.91` 是设备内存使用比例，不等于固定 16.2 GB
的 KV 预算；真实值取决于权重、workspace、图内存和 profile。

这恢复了参考 `vllm-ascend` 的最大组大小公式、共享 BlockPool、各组独立 live ID
和窗口回收语义。P 端和 D 端都用这个公式，各自的 block 数由各自的可用内存计算。

物理实现采用层槽位加页面 stride；参考仓库的打包 tensor 布局未逐字复制。
在同一槽位，MLA/KDA/SWA 对同一个数字 ID 的 view 可以互相覆盖，但共享池不允许
不同组同时持有同一 live ID。某组释放 ID 后，另一组才能使用它。不追加私有 SWA
区域，也没有第二个 draft pool。

## P→D 的数据路径

1. P 端 target prefill 计算 MLA KV 和 KDA 状态，通过 prompt auxiliary states
   初始化本地草稿上下文；Mooncake 发布各层的实际地址、stride 和 kernel page 比例。
2. D 端为各组申请自己的 ID，P/D ID 数字和 pool 容量不必相同。
3. MLA 在 P 端是完整历史，在 D 端按 1664-token stripe 分发至 8 个 DCP rank。
   C8 传输先按 128-token fragment 配对，再按 PA_NZ 页和特征 tile 生成字节地址，
   完整页可合并传输，尾部 fragment 保留正确的页内偏移。
4. SWA 的逻辑 block 两端均为 1664，每个 ID 展开为 13 个 kernel block。
   SWA 的 TP head 路由按局部 DCP1 计算，同一 TP rank 对接相同的草稿 head shard；
   传输 unhashed 的窗口后缀及两个 HND K/V 分量。
5. KDA 按 TP state shard 对接，使用现有 align-mode 状态选择和组件 stride。
   ReplaySSM 的三个辅助记录是页内状态组件，不新增逻辑 cache group。
6. D 端继续 target verify、采样和 proposal。SWA 按已完成 token 长度释放窗口外块；
   KDA 在跨状态块边界时保留前一状态用于复制，之后回收。prefix cache 命中仍按
   group ID 区分，不会把同一地址的其他角色当成命中。

新增 CPU 回归直接调用生产 planner、reshape、Mooncake TP 路由、bucket、block
映射和地址生成函数，以不同容量的 P/D backing 实际执行 `ctypes.memmove`。
100k prompt 覆盖 8 个 DCP rank、非整页尾部、61 个 P 端 MLA 页、SWA 的三个后缀页，
比较整个目标 backing 的 view，并确认源数据和其他 live ID 未被破坏。

## 与容量报告的差别

报告的**分配公式**与当前实现相符，但有算术和适用范围问题：

- `576×1664` 是 `958464`，不是 `957696`；对应 `24×C` 是 `23003136`，不是
  `22984704`。16.2 GB 预算下 block 数恰好仍是 704。
- 报告使用的是 DCP8，P 脚本实际为 DCP1。
- “KDA 每组 1 块、SWA 3 块”是 decode 简化估算。align-mode KDA 在跨块复制时
  可同时保留两个状态块；prefill 和异步调度中的 SWA 预留也更大。
- 100k 时报告自己给出约 50 路，故“10k/100k 均至少 64 路”的说法不成立。
- 脚本最大长度是 132096，不能直接运行报告的 1M 场景。

按 703 个可用 ID、无前缀共享、每个 KDA 组简化为一个 live 状态、每个 SWA 组
保守按三个窗口块计算：

| 端点 | 长度 | MLA ID | 三个 KDA 组 ID 合计 | SWA ID | 总 ID / 请求 | 理论 batch |
|---|---:|---:|---:|---:|---:|---:|
| P，DCP1 | 10k | 7 | 3 | 3 | 13 | 54 |
| P，DCP1 | 100k | 61 | 3 | 3 | 67 | 10 |
| D，DCP8 | 10k | 1 | 3 | 3 | 7 | 100，受 max_num_seqs 限为 64 |
| D，DCP8 | 100k | 8 | 3 | 3 | 14 | 50 |

P 端的数字表示同时持有完整 prompt KV 的理论容量，不是整个 PD 系统的输出并发。
P 完成传输后可以释放请求，系统容量还取决于 P/D 队列、转移时间和每端内存。

若三个 KDA 组都处于需要两个状态的边界，100k 的 D 端按
`8+3×2+3=17 ID/请求` 估算为 `floor(703/17)=41`，P 端为
`61+3×2+3=70 ID/请求`、约 10 路。这是计入状态转换的容量估算，实际调度与各请求
边界并不同步，不能将 41 或 50 当作实测精确上限。

启动检查使用的是另一套**单请求上界**。在当前 vLLM 默认的两个 in-flight batch 下：

```text
max_in_flight_tokens = 2 × 16384 = 32768
SWA bound = ceil((2047 + 32768) / 1664) + 1 = 22
KDA align bound = 2 / group（PD ReplaySSM 生效、speculative scratch=0）
P bound = ceil(132096/1664) + 3×2 + 22 = 108 pool IDs
D bound = ceil(132096/(1664×8)) + 3×2 + 22 = 38 pool IDs
```

分别约需 2.484 GB / 0.874 GB 的池空间来满足该上界检查；并非每个稳态 decode
请求永久占用 108 / 38 个 ID。同步调度时 SWA 上界为 13，D 端单请求上界为 29。
当前 planner 把各组上界相加；参考仓库的旧 packed UniformType 特例使用组间最大值，
其启动准入较宽松。这一检查口径差异不改变 P、num_blocks 或正常的 group ID 分配。

## 验证与实机验收

本地直接运行：

```bash
python tests/ut/test_kimi_swa_cache_logic.py
python tests/ut/test_kimi_gqa_unification_logic.py
python tests/ut/test_kimi_swa_pd_logic.py
```

共 28 项通过。新增文件的后两项从同级 vLLM 源码抽取实际 admission 和 graph
descriptor 方法；无该源码时会显式 skip。CPU 测试不能验证模型权重兼容性、算子
对 stride 的支持、通信完成时序和 NPU 图重放精度。

实机启动后首先确认共享 cache 日志是 `block=1664, bytes/page=958464`，组大小为
`[24,23,23,23,5]`，没有额外 draft pool；确认 P target DCP1、D target DCP8、draft
局部 DCP1，以及 Mooncake 注册的静态 C8 contract 两端一致。

功能验收使用相同权重与采样参数对照原参考服务，覆盖短 prompt、2048 滑窗边界、
1664 block 边界、16k chunk 边界、100k prompt、前缀重复、部分拒绝、请求退出和 ID
复用。D 端分别使用 eager 与脚本的 FULL_DECODE_ONLY，检查首 token、持续生成和
请求换序后的输出精度，并记录 KV 预算、block 数、接受率和吞吐。
