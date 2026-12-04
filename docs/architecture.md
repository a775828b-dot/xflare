# XFlare 架构设计说明（v0.4 · 复审闭环版）

## 1. 核心架构依据

### 1.1 为什么采用「通用混合底座 + 模型配方隔离」
在 `Ignition`（编译期 Python）+ `Helios`（运行期 100% 纯 Rust）分工下：
- **运行期底座完全与模型解耦**：CPU 专家线程池、大页分片、Node 0 Mapped-Host 信箱、SM120 原地 `b12x` 热槽执行核、跨层预测 L3 预装以及超块 Layer-Major 预填状态机，仅接收编译期导出的张量维度 `(H, I, E, top_k)` 与量化/激活枚举。
- **编译期配方封装模型与单卡适配**：上游 `recipes/deepseek41` 的单卡路径默认锁在 SM103 专用内核族上，而标准 SM120 `b12x` `prepare_rank` 默认限定多卡。`XFlare` 在独立 `recipes/deepseek41/` 配方中复用标准 SM120 `b12x` 主干解锁 `world_size=1`（由前置门禁 `T0.6a` 先行验证），不移植任何 `sm103_*` 算子；日后扩展 Inkling-2-Small 或 GLM-5.3 时同样只增配 `recipes/`。

### 1.2 为什么不用上游现成的 GPU 侧卸载方案（`tiered_moe_offload` / `sm103_expert_mover`）
上游两套方案的共同点是**没有 CPU 计算能力，未命中专家必须经 PCIe DMA 搬进显存再由 GPU 计算**：
- 在本机 PCIe 5.0 ×16（实测 `57.5 GB/s`）上，搬运 1 个 `17.93 MiB` 的 DeepSeek V4.1 专家耗时约 **`327 µs`**；单步每层若有 8–10 个未命中专家，光过 PCIe 就要 `2.6–3.3 ms/层`（40 层 `>100 ms/步`）。
- 而在双路 24 通道 DDR5-4800（实效 `650+ GB/s`）CPU 上原地计算 1 个专家仅需 **`~29 µs`**（命中 L3 时更低），PCIe 上只传几 KB 的激活与部分和——**单专家处理速度快约 `11×`**。这是 `XFlare` 坚持 GPU+CPU 并行混合计算的根本物理依据。

## 2. 五项核心工程机制

1. **原生 `b12x` `MXFP4` 定长热槽（免 Gather、零 CSF 自研风险）**：
   - 热槽直接存放 `b12x` 原生 `w4a8_mx` 格式（`17.93 MiB`/专家，含原始 `ue8m0` scale），可直接与上游 `b12x` 参考核做逐位 `torch.equal` 校验，并省去上游 `tiered_moe_gather_kernel` 每层每 token `113 MB` 的 HBM 拷贝。
2. **CPU 两段执行、跨路中间态同步与访存/计算重叠**：
   - **第一段（Gate/Up + Clamped SwiGLU）**：中间维 `I=2304` 均分至 8 个 NPS4 节点（每节点 `288` 列），各节点读取本地单流交织 `[32B gate | 32B up]` 大页分片，将局部激活写入共享对齐缓冲 `[G_total, 2304]` BF16（`24` 条路由仅 `110 KiB`）。
   - **跨路栅栏同步（`~2–4 µs`）**：8 个节点 Leader 完成原子序号 Release/Acquire 栅栏后，各节点将 `110 KiB` 完整中间向量读入本地 L1/L2。
   - **第二段（Down 无锁写回）**：输出维 `H=5120` 均分至 8 个节点（每节点固定 `640` 列），各自写回 Node 0 信箱 `cpu_partial_out` 中互不重叠的 `640` 列区间；内核内部保持权重预取与 `vdpbf16ps`（`~5.88 µs/路由`）流水重叠。
3. **CPU 侧跨层预测 + 注意力闲窗 `5–6` 专家 L3 预装（含 Victim L3 防冲刷）**：
   - 每层约 `207 µs` GPU 注意力窗口内，CPU 先花 `≤ 20 µs`（满宽 `T=6..8`）基于上一层信箱 `MXFP8` 展开激活运行 `ShadowRecurDepthAttn`，再在剩余 `~180 µs` 内将 `5–6` 个预测未命中专家读入 8×CCD L3；未预装的冷专家使用 non-temporal 流式加载或 L3 CAT 隔离，避免 Zen 4 Victim L3 冲刷预测器常驻权重。
4. **命中专家双向主动溢出（Active Load-Balancing Spill）**：
   - 当某层 HBM 命中数超过 GPU/CPU 等时平衡点时，`dispatch` 自动将多余的低路由权重命中专家划给空闲 CPU 并行计算，避免高命中层 GPU 反成瓶颈。
5. **逐 NUMA 节点内存隔离 + `(layer, 16K 子块)` 可抢占 Layer-Major Prefill**：
   - **Node 0 保护**：Node 0 仅放专家分片 `0` 与信箱（常留 `~12.5 GiB` 空闲）；`5.0 GiB` 超块锁页残差环均摊在同插槽 Node `1..3`（各 `1.67 GiB`），`36 GiB` Selene DRAM KV 与 `6 GiB` Engram 缓存均摊在 Node `1..7`（整机 `MemAvailable ≈ 51 GiB`）。
   - **PCIe 全双工与细粒度抢占**：每个 `128K` 超块 H2D 总流量约 `430 GiB`（PCIe 5.0 理论上限 `~16.3K tok/s`），Prefill 期间经 CUDA VMM 借出 `12–16` 个弹性槽作双缓冲 staging，并在每个 `(layer, 16K 子块)`（`~40 ms`）边界响应活跃 Decode 抢占（全长度最大停顿 `≤ 150–200 ms`）。

## 3. Mapped-Host 信箱与超时防护 ABI（Node 0 固定虚拟地址段）

```rust
#[repr(C, align(64))]
pub struct HybridLayerMailbox {
    pub doorbell_seq: core::sync::atomic::AtomicU64, // GPU st.release.sys 门铃
    pub done_seq: core::sync::atomic::AtomicU64,     // CPU 两段计算与跨路同步全部完成后 Release 写回
    pub abort_flag: core::sync::atomic::AtomicU32,   // 主机故障或 GPU globaltimer 超时置位，防 CUDA Graph 死锁
    pub token_count: u16,
    pub cpu_route_count: u16,                        // 未命中 + 主动溢出路由条目数
    pub layer_idx: u16,
    pub flags: u16,
    // 紧接载荷：
    // - x_mxfp8: [MAX_T, H] u8 + [MAX_T, H/32] ue8m0
    // - cpu_routes: [MAX_T * MAX_K] CpuRouteEntry
    // - all_topk_ids: [MAX_T, MAX_K] u16            // 供下一层注意力闲窗 CPU 预测器读取
    // - cpu_partial_out: [MAX_T, H] f32             // 第二段 Down 后 8 节点各自写互不重叠的 H/8 列
}
```
