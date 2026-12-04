# XFlare 架构设计说明（v0.3 · 审计修订版）

## 1. 为什么采用「通用混合底座 + 模型配方隔离」

在 `Ignition`（编译期 Python）+ `Helios`（运行期 100% 纯 Rust）分工下：
- **运行期底座完全与模型解耦**：CPU 专家线程池、大页分片、Node 0 Mapped-Host 信箱、SM120 原地 `b12x` 热槽执行核、跨层预测 L3 预装以及超块 Layer-Major 预填状态机，仅接收编译期导出的张量维度 `(H, I, E, top_k)` 与量化/激活枚举。
- **模型专属结构收敛在 `recipes/<model>/`**：DeepSeek V4.1 的 MLA（`890 B/tok` 压缩潜变量 + MXFP4 索引器 + FP8 SWA）、`mHC`、傲腾 `Engram` 与 3 层 `DSpark` 全部在编译期固化进静态 CUDA Graph Core；日后扩展 Inkling-2-Small（上游 `hyperflare_recipes/recipes/inkling2`）或 GLM-5.3 时无需改动 Rust 运行时。

## 2. 核心加速与显存安全机制

1. **原生 `b12x` `MXFP4` 定长热槽（免 Gather、零 CSF 自研风险）**：
   - 去掉全局 CSF 压缩表，热槽直接存放 `b12x` 原生 `w4a8_mx` 格式（`17.93 MiB`/专家，含原始 `ue8m0` scale），仅比压缩表方案多占约 `0.4 GiB` 显存，但可直接与上游 `b12x` 参考核做逐位 `torch.equal` 校验，并省去上游 `tiered_moe_gather_kernel` 每层每 token `113 MB` 的 HBM 拷贝。
2. **CPU 两段执行与跨路中间态同步（Two-Phase NUMA Execution）**：
   - **第一段（Gate/Up + Clamped SwiGLU）**：每个专家的中间维 `I=2304` 均分至 8 个 NPS4 节点（每节点 `288` 列），各节点读取本地单流交织 `[32B gate | 32B up]` 大页分片计算局部激活，写入共享缓存对齐的中间缓冲 `[G_total, 2304]` BF16（`24` 条路由仅 `110 KiB`）。
   - **跨路栅栏同步（`~2–4 µs`）**：8 个节点 Leader 完成原子序号 Release/Acquire 栅栏后，各节点将 `110 KiB` 完整中间向量读入本地 L1/L2。
   - **第二段（Down 无锁写回）**：输出维 `H=5120` 均分至 8 个节点（每节点固定 `640` 列），计算完成后各自写回 Node 0 信箱 `cpu_partial_out` 中互不重叠的 `640` 列区间，零原子加、零伪共享。
3. **CPU 侧零 GPU 开销预测 + 注意力闲窗 `5–6` 专家 L3 预装**：
   - 利用每层约 `207 µs` 的 GPU 注意力窗口，CPU 先花 `~18 µs` 基于上一层信箱数据跑完 `ShadowRecurDepthAttn`（`48 MiB` 共享层常驻 8×CCD L3），再在剩余 `~180 µs` 内以 `~650 GB/s` 将 `5–6` 个预测未命中专家（`~94–113 MB`，每 CCD `12–14 MiB`）流式预读入 `32 MiB` L3。
4. **命中专家双向主动溢出（Active Load-Balancing Spill）**：
   - 因 DDR5 持有全量专家副本，当某层 HBM 命中数超过 GPU/CPU 等时平衡点时，`dispatch` 自动将多余的低路由权重命中专家划给空闲 CPU 并行计算，避免高命中层 GPU 反成瓶颈。
5. **Node 0 锁页残差环 + `(layer, 16K 子块)` 可抢占 Layer-Major Prefill**：
   - `128K` 超块的 `[128K, 4, 5120]` BF16 `mHC` 残差（`5.0 GiB`）驻留在 Node 0 锁页主机内存，GPU 仅用 `2 × 640 MiB` 双缓冲按 `16K` 子块流式换入换出；Prefill 期间经 CUDA VMM 临时借出 `12–16` 个弹性热槽作专家双缓冲 staging（保留 `44–50` 个基础热槽），并在每个 `16K` 单层子块（`~40 ms`）边界响应活跃 Decode 抢占（最大停顿 `≤ 150–200 ms`）。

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
