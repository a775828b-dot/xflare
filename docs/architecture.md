# XFlare 架构设计说明

## 1. 为什么采用「通用混合底座 + 模型配方隔离」

在 `Ignition`（编译期 Python）+ `Helios`（运行期 100% 纯 Rust）分工下：
- **运行期底座完全与模型解耦**：CPU 专家线程池、动态 `2 MiB` 大页分片、Node 0 Mapped-Host 信箱、SM120 原地热槽 + 静态 1-bit CSF 执行核、跨层预测 L3 预装以及超块 Layer-Major 预填状态机，只接收编译期导出的张量维度 `(H, I, E, top_k)` 与量化/激活枚举。
- **模型专属结构收敛在 `recipes/<model>/`**：DeepSeek V4.1 的 MLA（`890 B/tok` 压缩潜变量 + MXFP4 索引器 + FP8 SWA）、`mHC`、傲腾 `Engram` 与 3 层 `DSpark` 全部在编译期固化进静态 CUDA Graph Core；日后扩展 Inkling-2-Small（SiTU 门控 + 混合 NVFP4/MXFP8 专家）或 GLM-5.3 时无需改动 Rust 运行时。

## 2. 五项核心加速机制

1. **静态全量 1-bit CSF 表 + 纯 FP4 定长热槽**：全部专家的压缩 scale（DS4.1 共 `2.40 GiB`）常驻 HBM，热槽与后台换入只搬运定长纯 FP4 权重（`16.875 MiB`/专家），消灭变长碎片且主机 CPU 侧免除 CSF 解码开销。
2. **CPU 侧零 GPU 开销预测 + 注意力闲窗 L3 预装**：利用每层约 `207 µs` 的 GPU 注意力窗口，在 CPU 侧根据上一层信箱激活运行 `ShadowRecurDepthAttn`（`~18 µs`），并在剩余 `~180 µs` 内将预测的 `5–8` 个未命中专家从 DDR5 预读入 8 个 Zen 4 CCD 的 `256 MiB` L3 缓存。
3. **命中专家双向主动溢出（Active Load-Balancing Spill）**：因 DDR5 持有全量专家副本，当某层 HBM 命中数超过 GPU/CPU 等时平衡点时，`dispatch` 自动将多余的低权重命中专家划给空闲 CPU 并行计算，避免高命中层 GPU 反成瓶颈。
4. **单流交织布局 + 双端 `MXFP8 × MXFP4` 数值等价**：将 `gate` 与 `up` 按 64B cacheline 单流交织存放于 `2 MiB` 大页，每核仅扫 1 条硬件预取流；GPU 与 CPU 统一计算相同的 block-32 `MXFP8` 量化激活。
5. **超块 Layer-Major + 逐层可抢占 Prefill**：外层按层循环使每层未驻留专家在一个 `128K` 超块内只经 PCIe 上传 1 次，且每跑完 1 层（`~150 ms`）即可响应活跃 Decode 抢占。

## 3. Mapped-Host 信箱 ABI（Node 0 固定虚拟地址段）

```rust
#[repr(C, align(64))]
pub struct HybridLayerMailbox {
    pub doorbell_seq: core::sync::atomic::AtomicU64, // GPU st.release.sys 门铃
    pub done_seq: core::sync::atomic::AtomicU64,     // CPU 8-CCD 汇聚完成后 Release 写回
    pub token_count: u16,
    pub cpu_route_count: u16,                        // 未命中 + 主动溢出路由条目数
    pub layer_idx: u16,
    pub flags: u16,
    // 紧接载荷：
    // - x_mxfp8: [MAX_T, H] u8 + [MAX_T, H/32] ue8m0
    // - cpu_routes: [MAX_T * MAX_K] CpuRouteEntry
    // - all_topk_ids: [MAX_T, MAX_K] u16            // 供下一层注意力闲窗 CPU 预测器读取
    // - cpu_partial_out: [MAX_T, H] f32             // 8 个 NUMA 节点各自写互不重叠的 H/8 列
}
```
