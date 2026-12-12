//! Model-agnostic `XFW` (v1 & v2) 8-NUMA striped multi-precision weight shard binary format & tiered loader.
//!
//! Supports:
//! - Full RAM residency (`vram_exclusive = false, cold_tail_experts = 0`, legacy DS4.1 mode).
//! - **Scheme A (VRAM-Exclusive Tiering)**: skips loading GPU-resident `hot_slots` experts into RAM
//!   (`~43.8 GiB` saved!), reserving `spare_swap_slots_per_layer` extra slots per layer for race-free
//!   bidirectional PCIe 5.0 D2H eviction / H2D promotion.
//! - **Stage 1.5 (NVMe Cold-Expert Tail Pool)**: skips loading bottom `cold_tail_experts` per layer into
//!   RAM, reserving `spare_cold_slots_per_layer` cache slots per layer for in-place `io_uring + O_DIRECT` reads.

use crate::{ExpertFormat, GatedAct, MoeGeometry, NodeWeightShard, NumaBuffer, NumaTopology};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::AtomicUsize;
use std::thread;

pub const XFW_MAGIC: [u8; 8] = *b"XFLRWT01";
pub const XFW_VERSION: u32 = 1;
pub const XFW_VERSION_V2: u32 = 2;
pub const XFW_HEADER_BYTES: usize = 4096;
pub const XFW_V2_EXT_OFFSET: usize = 128;
pub const MAX_XFW_LAYERS: usize = 128;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XfwHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub num_layers: u32,
    pub num_experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub num_nodes: u32,
    pub node_id: u32,
    pub act_kind: u32, // 0 = SwiGlu, 1 = ClampedSwiGlu, 2 = SiTU
    pub act_limit: f32,
    pub expert_stride: u64,
    pub gu_bytes: u64,
    pub dn_bytes: u64,
    pub payload_offset: u64,
    pub total_payload_bytes: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XfwHeaderV2Ext {
    pub act_up_cap: f32,
    pub inter_col_offset: u32,
    pub inter_per_node: u32,
    pub hidden_col_offset: u32,
    pub hidden_per_node: u32,
    pub _pad0: u32,
    pub layer_formats: [u8; MAX_XFW_LAYERS],
    pub layer_expert_stride: [u32; MAX_XFW_LAYERS],
    pub layer_gu_bytes: [u32; MAX_XFW_LAYERS],
    pub layer_dn_bytes: [u32; MAX_XFW_LAYERS],
    pub layer_file_offset: [u64; MAX_XFW_LAYERS],
}

impl Default for XfwHeaderV2Ext {
    fn default() -> Self {
        Self {
            act_up_cap: 0.0,
            inter_col_offset: 0,
            inter_per_node: 0,
            hidden_col_offset: 0,
            hidden_per_node: 0,
            _pad0: 0,
            layer_formats: [0u8; MAX_XFW_LAYERS],
            layer_expert_stride: [0u32; MAX_XFW_LAYERS],
            layer_gu_bytes: [0u32; MAX_XFW_LAYERS],
            layer_dn_bytes: [0u32; MAX_XFW_LAYERS],
            layer_file_offset: [0u64; MAX_XFW_LAYERS],
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<XfwHeader>() <= XFW_V2_EXT_OFFSET);
    assert!(XFW_V2_EXT_OFFSET + std::mem::size_of::<XfwHeaderV2Ext>() <= XFW_HEADER_BYTES);
};

impl XfwHeader {
    pub fn to_page_bytes(&self) -> [u8; XFW_HEADER_BYTES] {
        let mut page = [0u8; XFW_HEADER_BYTES];
        let src = unsafe {
            std::slice::from_raw_parts(self as *const Self as *const u8, std::mem::size_of::<Self>())
        };
        page[..src.len()].copy_from_slice(src);
        page
    }

    pub fn to_page_bytes_v2(&self, ext: &XfwHeaderV2Ext) -> [u8; XFW_HEADER_BYTES] {
        let mut page = self.to_page_bytes();
        let ext_src = unsafe {
            std::slice::from_raw_parts(
                ext as *const XfwHeaderV2Ext as *const u8,
                std::mem::size_of::<XfwHeaderV2Ext>(),
            )
        };
        page[XFW_V2_EXT_OFFSET..XFW_V2_EXT_OFFSET + ext_src.len()].copy_from_slice(ext_src);
        page
    }

    pub fn from_page_bytes(page: &[u8]) -> io::Result<(Self, Option<XfwHeaderV2Ext>)> {
        if page.len() < XFW_HEADER_BYTES {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "XFW header page < 4096 B"));
        }
        let hdr: Self = unsafe { std::ptr::read_unaligned(page.as_ptr() as *const Self) };
        if hdr.magic != XFW_MAGIC || (hdr.version != XFW_VERSION && hdr.version != XFW_VERSION_V2) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid XFW header magic={:?} version={}", hdr.magic, hdr.version),
            ));
        }
        let ext = if hdr.version == XFW_VERSION_V2 {
            let e: XfwHeaderV2Ext = unsafe {
                std::ptr::read_unaligned(page.as_ptr().add(XFW_V2_EXT_OFFSET) as *const XfwHeaderV2Ext)
            };
            Some(e)
        } else {
            None
        };
        Ok((hdr, ext))
    }

    pub fn geometry_with_ext(&self, ext: Option<&XfwHeaderV2Ext>) -> MoeGeometry {
        let act = match self.act_kind {
            1 => GatedAct::ClampedSwiGlu { limit: self.act_limit },
            2 => GatedAct::SiTU {
                gate_cap: self.act_limit,
                up_cap: ext.map(|e| e.act_up_cap).unwrap_or(25.0),
            },
            _ => GatedAct::SwiGlu,
        };
        MoeGeometry {
            hidden: self.hidden as usize,
            inter: self.inter as usize,
            num_experts: self.num_experts as usize,
            act,
        }
    }

    pub fn geometry(&self) -> MoeGeometry {
        self.geometry_with_ext(None)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct XfwPoolManifest {
    pub format: String,
    pub model_name: String,
    pub source_checkpoint: String,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub num_nodes: usize,
    pub act_kind: String,
    pub act_limit: f32,
    #[serde(default)]
    pub act_up_cap: f32,
    pub expert_stride: usize,
    #[serde(default)]
    pub layer_formats: Vec<String>,
    #[serde(default)]
    pub inter_blocks_per_node: Vec<usize>,
    #[serde(default)]
    pub hidden_blocks_per_node: Vec<usize>,
    pub shard_files: Vec<String>,
}


pub const XFW_TP_FORMAT: &str = "XFW_TP";

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct XfwTpPoolManifest {
    pub format: String,
    pub model_name: String,
    pub source_checkpoint: String,
    pub tp_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub full_inter: usize,
    pub local_inter: usize,
    pub nodes_per_rank: usize,
    pub act_kind: String,
    pub act_limit: f32,
    #[serde(default)]
    pub act_up_cap: f32,
    pub rank_manifests: Vec<String>,
    #[serde(default)]
    pub default_numa_nodes: Vec<Vec<usize>>,
}

/// Partition `host_nodes` evenly across `tp_size` ranks in contiguous blocks.
pub fn default_numa_partition(host_nodes: usize, tp_size: usize) -> io::Result<Vec<Vec<usize>>> {
    if tp_size == 0 || host_nodes == 0 || host_nodes < tp_size || host_nodes % tp_size != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Cannot evenly partition {host_nodes} NUMA nodes across tp_size={tp_size}"),
        ));
    }
    let per_rank = host_nodes / tp_size;
    Ok((0..tp_size)
        .map(|r| ((r * per_rank)..((r + 1) * per_rank)).collect())
        .collect())
}

/// Return `true` when `path` is a top-level `XFW_TP` multi-rank manifest.
pub fn is_tp_pool_manifest(path: &Path) -> io::Result<bool> {
    let text = std::fs::read_to_string(path)?;
    let val: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let is_tp_fmt = val.get("format").and_then(|v| v.as_str()) == Some(XFW_TP_FORMAT);
    let has_ranks = val.get("rank_manifests").and_then(|v| v.as_array()).is_some();
    Ok(is_tp_fmt || has_ranks)
}

/// Parse a top-level `XFW_TP` manifest and resolve the sub-manifest path for `rank`.
pub fn resolve_rank_manifest_path(
    tp_manifest_path: &Path,
    rank: usize,
) -> io::Result<(XfwTpPoolManifest, PathBuf)> {
    let text = std::fs::read_to_string(tp_manifest_path)?;
    let m: XfwTpPoolManifest = serde_json::from_str(&text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if m.format != XFW_TP_FORMAT {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Expected manifest format {XFW_TP_FORMAT}, got {:?}", m.format),
        ));
    }
    if m.tp_size == 0 || m.rank_manifests.len() != m.tp_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Invalid TP manifest: tp_size={} rank_manifests={}",
                m.tp_size,
                m.rank_manifests.len()
            ),
        ));
    }
    if rank >= m.tp_size {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Rank {rank} out of bounds for tp_size={}", m.tp_size),
        ));
    }
    if m.local_inter == 0
        || m.local_inter % 32 != 0
        || m.local_inter.checked_mul(m.tp_size) != Some(m.full_inter)
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Invalid TP intermediate split: local_inter={} * tp_size={} != full_inter={}",
                m.local_inter, m.tp_size, m.full_inter
            ),
        ));
    }
    let resolved = resolve_shard_path(tp_manifest_path, &m.rank_manifests[rank]);
    Ok((m, resolved))
}

/// Resolve a shard or sub-manifest entry relative to its parent manifest directory when relative.
pub fn resolve_shard_path(manifest_path: &Path, shard_entry: &str) -> PathBuf {
    let raw = PathBuf::from(shard_entry);
    if raw.is_absolute() {
        raw
    } else {
        manifest_path
            .parent()
            .filter(|d| !d.as_os_str().is_empty())
            .map(|d| d.join(&raw))
            .unwrap_or(raw)
    }
}

/// Configuration for tiered GPU-VRAM / Host-RAM / NVMe-Cold-Tail loading.
#[derive(Clone, Debug, Default)]
pub struct PoolTierConfig {
    pub vram_exclusive: bool,
    pub hot_slots: usize,
    pub seed_profile_path: Option<PathBuf>,
    pub explicit_hot_eids: Option<Vec<Vec<u16>>>,
    pub cold_tail_experts: usize,
    pub spare_swap_slots_per_layer: usize,
    pub spare_cold_slots_per_layer: usize,
}

impl PoolTierConfig {
    pub fn is_full_ram(&self) -> bool {
        (!self.vram_exclusive || self.hot_slots == 0) && self.cold_tail_experts == 0
    }
}

/// Computed deterministic `[num_layers]` tier assignment shared across all 8 NUMA nodes.
#[derive(Clone, Debug)]
pub struct TieredPoolPlan {
    pub vram_exclusive: bool,
    pub num_layers: usize,
    pub num_experts: usize,
    /// `[layer][expert]`: initial logical RAM slot index `0..layer_ram_slots[layer]`, or `u16::MAX` if not in RAM.
    pub ram_slot_of_eid: Vec<Vec<u16>>,
    /// `[layer][ram_slot]`: initial `local_eid` occupying `ram_slot`, or `u16::MAX` if spare/free.
    pub eid_of_ram_slot: Vec<Vec<u16>>,
    /// `[layer]`: total physical RAM slots allocated for `layer` (`warm + spare_swap + spare_cold`).
    pub layer_ram_slots: Vec<u16>,
    /// `[layer]`: free logical RAM slots reserved exclusively for GPU<->RAM bidirectional swap.
    pub free_swap_slots: Vec<Vec<u16>>,
    /// `[layer]`:logical RAM slots managed by W-TinyLFU / cold-tail cache (`warm_slots` + `free_cold_slots`).
    pub free_cold_slots: Vec<Vec<u16>>,
    /// `[layer][expert]`: empirical frequency prior `[0..1]` from seed profile (used by W-TinyLFU cold tier).
    pub freq_prior: Vec<Vec<f32>>,
}

/// Parse `seed_profile.json` counts in either `{"layer_ids":[...], "counts":[[...]]}` or `{"counts":[[...]]}`
/// or `{"counts":{"0":[...]}}` schema.
pub fn parse_seed_counts(path: &Path, num_layers: usize, num_experts: usize) -> Option<Vec<Vec<f64>>> {
    let text = std::fs::read_to_string(path).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let counts_val = v.get("counts")?;
    let mut out = vec![vec![0.0f64; num_experts]; num_layers];

    if let Some(lids) = v.get("layer_ids").and_then(|x| x.as_array()) {
        let rows = counts_val.as_array()?;
        for (idx, lid_v) in lids.iter().enumerate() {
            let Some(lid) = lid_v.as_u64().map(|x| x as usize) else { continue };
            if lid < num_layers && idx < rows.len() {
                if let Some(r) = rows[idx].as_array() {
                    for (e, val) in r.iter().take(num_experts).enumerate() {
                        out[lid][e] = val.as_f64().unwrap_or(0.0);
                    }
                }
            }
        }
        return Some(out);
    }

    if let Some(rows) = counts_val.as_array() {
        for (l, r_val) in rows.iter().take(num_layers).enumerate() {
            if let Some(r) = r_val.as_array() {
                for (e, val) in r.iter().take(num_experts).enumerate() {
                    out[l][e] = val.as_f64().unwrap_or(0.0);
                }
            }
        }
        return Some(out);
    }

    if let Some(obj) = counts_val.as_object() {
        for l in 0..num_layers {
            if let Some(r) = obj.get(&l.to_string()).and_then(|x| x.as_array()) {
                for (e, val) in r.iter().take(num_experts).enumerate() {
                    out[l][e] = val.as_f64().unwrap_or(0.0);
                }
            }
        }
        return Some(out);
    }
    None
}

pub fn build_tier_plan(num_layers: usize, num_experts: usize, cfg: &PoolTierConfig) -> TieredPoolPlan {
    let counts_opt = cfg
        .seed_profile_path
        .as_deref()
        .and_then(|p| parse_seed_counts(p, num_layers, num_experts));

    let hot_excl = if cfg.vram_exclusive {
        cfg.hot_slots.min(num_experts)
    } else {
        0
    };
    let max_cold = num_experts.saturating_sub(hot_excl);
    let cold_k = cfg.cold_tail_experts.min(max_cold);
    let spare_swap = if hot_excl > 0 {
        cfg.spare_swap_slots_per_layer.max(2)
    } else {
        0
    };
    let spare_cold = if cold_k > 0 {
        cfg.spare_cold_slots_per_layer.max(4)
    } else {
        0
    };

    let mut ram_slot_of_eid = vec![vec![u16::MAX; num_experts]; num_layers];
    let mut eid_of_ram_slot = Vec::with_capacity(num_layers);
    let mut layer_ram_slots = Vec::with_capacity(num_layers);
    let mut free_swap_slots = Vec::with_capacity(num_layers);
    let mut free_cold_slots = Vec::with_capacity(num_layers);
    let mut freq_prior = vec![vec![0.0f32; num_experts]; num_layers];

    for l in 0..num_layers {
        // Deterministic frequency ranking: descending count, tie-break ascending expert_id!
        let mut order: Vec<usize> = (0..num_experts).collect();
        if let Some(ref c_all) = counts_opt {
            let row = &c_all[l];
            let max_c = row.iter().copied().fold(0.0f64, f64::max).max(1e-9);
            for e in 0..num_experts {
                freq_prior[l][e] = (row[e] / max_c) as f32;
            }
            order.sort_by(|&a, &b| row[b].total_cmp(&row[a]).then_with(|| a.cmp(&b)));
        }

        let mut is_gpu_hot = vec![false; num_experts];
        if hot_excl > 0 {
            if let Some(ref exp_hot) = cfg.explicit_hot_eids {
                if l < exp_hot.len() {
                    for &e in exp_hot[l].iter().take(hot_excl) {
                        if (e as usize) < num_experts {
                            is_gpu_hot[e as usize] = true;
                        }
                    }
                }
            } else {
                for &e in order.iter().take(hot_excl) {
                    is_gpu_hot[e] = true;
                }
            }
        }

        let mut is_nvme_cold = vec![false; num_experts];
        if cold_k > 0 {
            let mut picked = 0usize;
            for &e in order.iter().rev() {
                if picked >= cold_k {
                    break;
                }
                if !is_gpu_hot[e] {
                    is_nvme_cold[e] = true;
                    picked += 1;
                }
            }
        }

        // Assign RAM warm experts in ascending `e` order so disk reads coalesce into maximal contiguous runs!
        let mut cur_slot: u16 = 0;
        let mut slot_eids: Vec<u16> = Vec::new();
        for e in 0..num_experts {
            if !is_gpu_hot[e] && !is_nvme_cold[e] {
                ram_slot_of_eid[l][e] = cur_slot;
                slot_eids.push(e as u16);
                cur_slot += 1;
            }
        }
        let mut l_swap = Vec::with_capacity(spare_swap);
        for _ in 0..spare_swap {
            l_swap.push(cur_slot);
            slot_eids.push(u16::MAX);
            cur_slot += 1;
        }
        let mut l_cold = Vec::with_capacity(spare_cold);
        for _ in 0..spare_cold {
            l_cold.push(cur_slot);
            slot_eids.push(u16::MAX);
            cur_slot += 1;
        }

        layer_ram_slots.push(cur_slot);
        eid_of_ram_slot.push(slot_eids);
        free_swap_slots.push(l_swap);
        free_cold_slots.push(l_cold);
    }

    TieredPoolPlan {
        vram_exclusive: hot_excl > 0,
        num_layers,
        num_experts,
        ram_slot_of_eid,
        eid_of_ram_slot,
        layer_ram_slots,
        free_swap_slots,
        free_cold_slots,
        freq_prior,
    }
}

/// Load one logical shard (`expected_shard_id`) onto physical Linux NUMA node `phys_numa_node`.
pub fn load_node_shard_xfw_tiered_on_node(
    path: &Path,
    expected_shard_id: usize,
    phys_numa_node: usize,
    node_cpus: &[usize],
    plan: Option<&TieredPoolPlan>,
) -> io::Result<(XfwHeader, Option<XfwHeaderV2Ext>, NodeWeightShard)> {
    let mut f_hdr = File::open(path)?;
    let mut page = [0u8; XFW_HEADER_BYTES];
    f_hdr.read_exact(&mut page)?;
    let (hdr, ext_opt) = XfwHeader::from_page_bytes(&page)?;
    if hdr.node_id as usize != expected_shard_id {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Shard {:?} has node_id={}, expected {}", path, hdr.node_id, expected_shard_id),
        ));
    }
    drop(f_hdr);

    let num_layers = hdr.num_layers as usize;
    let num_experts = hdr.num_experts as usize;
    let total_experts = num_layers * num_experts;

    let (inter_col_offset, inter_per_node, hidden_col_offset, hidden_per_node) =
        if let Some(ref ext) = ext_opt {
            (
                ext.inter_col_offset as usize,
                ext.inter_per_node as usize,
                ext.hidden_col_offset as usize,
                ext.hidden_per_node as usize,
            )
        } else {
            let i_n = (hdr.inter / hdr.num_nodes) as usize;
            let h_n = (hdr.hidden / hdr.num_nodes) as usize;
            (expected_shard_id * i_n, i_n, expected_shard_id * h_n, h_n)
        };

    // Fast legacy full-file sequential path when no experts are skipped
    let is_tiered = plan.is_some_and(|p| {
        p.vram_exclusive || p.layer_ram_slots.iter().any(|&s| (s as usize) != num_experts)
    });

    if !is_tiered {
        let total_payload = hdr.total_payload_bytes as usize;
        let payload_off = hdr.payload_offset as i64;
        let buf = NumaBuffer::alloc_on_node_unfaulted(phys_numa_node, total_payload)?;

        let file = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .or_else(|_| File::open(path))?;
        let fd = file.as_raw_fd();

        const TWO_MB: usize = 2 << 20;
        const READERS_PER_NODE: usize = 4;
        let n_readers = READERS_PER_NODE.min(node_cpus.len().max(1));
        let raw_slice = (total_payload + n_readers - 1) / n_readers;
        let slice_bytes = ((raw_slice + TWO_MB - 1) & !(TWO_MB - 1)).max(TWO_MB);
        let base_addr = buf.ptr as usize;

        let mut handles = Vec::with_capacity(n_readers);
        for r in 0..n_readers {
            let start = r * slice_bytes;
            if start >= total_payload {
                break;
            }
            let end = (start + slice_bytes).min(total_payload);
            let pop_len = ((end - start) + TWO_MB - 1) & !(TWO_MB - 1);
            let cpu = node_cpus[r % node_cpus.len()];
            handles.push(thread::spawn(move || -> io::Result<()> {
                crate::pin_current_thread(cpu);
                let dst_base = (base_addr + start) as *mut u8;
                unsafe {
                    let _ = libc::madvise(dst_base as *mut libc::c_void, pop_len, 23);
                }
                const CHUNK: usize = 16 << 20;
                let mut off = 0usize;
                let len = end - start;
                while off < len {
                    let want = (len - off).min(CHUNK);
                    let req = (want + 4095) & !4095;
                    let rc = unsafe {
                        libc::pread(
                            fd,
                            dst_base.add(off) as *mut libc::c_void,
                            req,
                            payload_off + (start + off) as i64,
                        )
                    };
                    if rc < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                    if rc == 0 {
                        return Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            format!("Short read at slice {start}+{off}/{total_payload}"),
                        ));
                    }
                    off += (rc as usize).min(want);
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join().unwrap()?;
        }
        drop(file);

        let mut slot_byte_off = Vec::with_capacity(total_experts);
        let mut disk_byte_off = Vec::with_capacity(total_experts);
        let mut expert_fmt = Vec::with_capacity(total_experts);
        let mut gu_bytes_lut = Vec::with_capacity(total_experts);
        let mut dn_bytes_lut = Vec::with_capacity(total_experts);
        let mut stride_lut = Vec::with_capacity(total_experts);
        let mut layer_ram_base = Vec::with_capacity(num_layers);
        let mut layer_stride = Vec::with_capacity(num_layers);
        let layer_ram_slots = vec![num_experts as u16; num_layers];

        if let Some(ref ext) = ext_opt {
            for l in 0..num_layers {
                let fmt = ExpertFormat::from_code(ext.layer_formats[l]);
                let stride = ext.layer_expert_stride[l] as usize;
                let gu = ext.layer_gu_bytes[l];
                let dn = ext.layer_dn_bytes[l];
                let l_file_off = ext.layer_file_offset[l];
                layer_ram_base.push((l_file_off - hdr.payload_offset) as usize);
                layer_stride.push(stride as u32);
                for e in 0..num_experts {
                    let d_off = l_file_off + (e * stride) as u64;
                    let r_off = (d_off - hdr.payload_offset) as usize;
                    slot_byte_off.push(AtomicUsize::new(r_off));
                    disk_byte_off.push(d_off);
                    expert_fmt.push(fmt);
                    gu_bytes_lut.push(gu);
                    dn_bytes_lut.push(dn);
                    stride_lut.push(stride as u32);
                }
            }
        } else {
            let stride = hdr.expert_stride as usize;
            let gu = hdr.gu_bytes as u32;
            let dn = hdr.dn_bytes as u32;
            for l in 0..num_layers {
                layer_ram_base.push(l * num_experts * stride);
                layer_stride.push(stride as u32);
            }
            for eid in 0..total_experts {
                let r_off = eid * stride;
                slot_byte_off.push(AtomicUsize::new(r_off));
                disk_byte_off.push(hdr.payload_offset + r_off as u64);
                expert_fmt.push(ExpertFormat::Mxfp4Block32);
                gu_bytes_lut.push(gu);
                dn_bytes_lut.push(dn);
                stride_lut.push(stride as u32);
            }
        }

        let shard = NodeWeightShard {
            buf,
            expert_stride: hdr.expert_stride as usize,
            gate_up_bytes_per_expert: hdr.gu_bytes as usize,
            down_bytes_per_expert: hdr.dn_bytes as usize,
            inter_col_offset,
            inter_per_node,
            hidden_col_offset,
            hidden_per_node,
            slot_byte_off: slot_byte_off.into_boxed_slice(),
            disk_byte_off: disk_byte_off.into_boxed_slice(),
            expert_fmt: expert_fmt.into_boxed_slice(),
            gu_bytes_lut: gu_bytes_lut.into_boxed_slice(),
            dn_bytes_lut: dn_bytes_lut.into_boxed_slice(),
            stride_lut: stride_lut.into_boxed_slice(),
            layer_ram_base: layer_ram_base.into_boxed_slice(),
            layer_stride: layer_stride.into_boxed_slice(),
            layer_ram_slots: layer_ram_slots.into_boxed_slice(),
        };
        return Ok((hdr, ext_opt, shard));
    }

    // --- Tiered Compact RAM Allocation & Coalesced O_DIRECT Run Loader ---
    let plan = plan.unwrap();
    let mut slot_byte_off = Vec::with_capacity(total_experts);
    let mut disk_byte_off = Vec::with_capacity(total_experts);
    let mut expert_fmt = Vec::with_capacity(total_experts);
    let mut gu_bytes_lut = Vec::with_capacity(total_experts);
    let mut dn_bytes_lut = Vec::with_capacity(total_experts);
    let mut stride_lut = Vec::with_capacity(total_experts);
    let mut layer_ram_base = Vec::with_capacity(num_layers);
    let mut layer_stride = Vec::with_capacity(num_layers);
    let layer_ram_slots = plan.layer_ram_slots.clone();

    // Build `(disk_off, ram_off, len_bytes)` coalesced contiguous read runs (all 4096-aligned in XFW v2!)
    let mut runs: Vec<(u64, usize, usize)> = Vec::new();
    let mut cur_ram_base = 0usize;

    for l in 0..num_layers {
        let (fmt, stride, gu, dn, l_file_off) = if let Some(ref ext) = ext_opt {
            (
                ExpertFormat::from_code(ext.layer_formats[l]),
                ext.layer_expert_stride[l] as usize,
                ext.layer_gu_bytes[l],
                ext.layer_dn_bytes[l],
                ext.layer_file_offset[l],
            )
        } else {
            let s = hdr.expert_stride as usize;
            (
                ExpertFormat::Mxfp4Block32,
                s,
                hdr.gu_bytes as u32,
                hdr.dn_bytes as u32,
                hdr.payload_offset + (l * num_experts * s) as u64,
            )
        };
        layer_ram_base.push(cur_ram_base);
        layer_stride.push(stride as u32);

        for e in 0..num_experts {
            let d_off = l_file_off + (e * stride) as u64;
            let logical_slot = plan.ram_slot_of_eid[l][e];
            let r_off = if logical_slot != u16::MAX {
                let ro = cur_ram_base + (logical_slot as usize) * stride;
                if let Some(last) = runs.last_mut() {
                    if last.0 + (last.2 as u64) == d_off && last.1 + last.2 == ro && last.2 < (16 << 20) {
                        last.2 += stride;
                    } else {
                        runs.push((d_off, ro, stride));
                    }
                } else {
                    runs.push((d_off, ro, stride));
                }
                ro
            } else {
                usize::MAX
            };
            slot_byte_off.push(AtomicUsize::new(r_off));
            disk_byte_off.push(d_off);
            expert_fmt.push(fmt);
            gu_bytes_lut.push(gu);
            dn_bytes_lut.push(dn);
            stride_lut.push(stride as u32);
        }
        cur_ram_base += (plan.layer_ram_slots[l] as usize) * stride;
    }

    let total_ram_bytes = cur_ram_base.max(4096);
    let buf = NumaBuffer::alloc_on_node_unfaulted(phys_numa_node, total_ram_bytes)?;

    let can_direct = runs.iter().all(|&(d, r, len)| (d & 4095) == 0 && (r & 4095) == 0 && (len & 4095) == 0);
    let file = if can_direct {
        std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECT)
            .open(path)
            .or_else(|_| File::open(path))?
    } else {
        File::open(path)?
    };
    let fd = file.as_raw_fd();

    const TWO_MB: usize = 2 << 20;
    const READERS_PER_NODE: usize = 4;
    let n_readers = READERS_PER_NODE.min(node_cpus.len().max(1));
    let raw_slice = (total_ram_bytes + n_readers - 1) / n_readers;
    let slice_bytes = ((raw_slice + TWO_MB - 1) & !(TWO_MB - 1)).max(TWO_MB);
    let base_addr = buf.ptr as usize;
    let runs_arc = Arc::new(runs);
    let next_run = Arc::new(AtomicUsize::new(0));

    // Phase 1: Parallel 2 MiB THP fault across `total_ram_bytes` on target NUMA node
    let mut pop_handles = Vec::with_capacity(n_readers);
    for r in 0..n_readers {
        let start = r * slice_bytes;
        if start >= total_ram_bytes {
            break;
        }
        let end = (start + slice_bytes).min(total_ram_bytes);
        let pop_len = ((end - start) + TWO_MB - 1) & !(TWO_MB - 1);
        let cpu = node_cpus[r % node_cpus.len()];
        pop_handles.push(thread::spawn(move || {
            crate::pin_current_thread(cpu);
            unsafe {
                let dst = (base_addr + start) as *mut libc::c_void;
                if libc::madvise(dst, pop_len, 23) != 0 {
                    let p = dst as *mut u8;
                    for off in (0..pop_len).step_by(4096) {
                        std::ptr::write_volatile(p.add(off), 0);
                    }
                }
            }
        }));
    }
    for h in pop_handles {
        h.join().unwrap();
    }

    // Phase 2: Parallel coalesced O_DIRECT `pread` of warm expert runs
    let mut rd_handles = Vec::with_capacity(n_readers);
    for r in 0..n_readers {
        let cpu = node_cpus[r % node_cpus.len()];
        let runs_r = Arc::clone(&runs_arc);
        let next_r = Arc::clone(&next_run);
        rd_handles.push(thread::spawn(move || -> io::Result<()> {
            crate::pin_current_thread(cpu);
            loop {
                let idx = next_r.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= runs_r.len() {
                    break;
                }
                let (d_off, r_off, len) = runs_r[idx];
                let dst = (base_addr + r_off) as *mut u8;
                let mut done = 0usize;
                while done < len {
                    let rc = unsafe {
                        libc::pread(
                            fd,
                            dst.add(done) as *mut libc::c_void,
                            len - done,
                            (d_off + done as u64) as i64,
                        )
                    };
                    if rc < 0 {
                        let err = io::Error::last_os_error();
                        if err.kind() == io::ErrorKind::Interrupted {
                            continue;
                        }
                        return Err(err);
                    }
                    if rc == 0 {
                        return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Short read in tiered XFW load"));
                    }
                    done += rc as usize;
                }
            }
            Ok(())
        }));
    }
    for h in rd_handles {
        h.join().unwrap()?;
    }
    drop(file);

    let shard = NodeWeightShard {
        buf,
        expert_stride: hdr.expert_stride as usize,
        gate_up_bytes_per_expert: hdr.gu_bytes as usize,
        down_bytes_per_expert: hdr.dn_bytes as usize,
        inter_col_offset,
        inter_per_node,
        hidden_col_offset,
        hidden_per_node,
        slot_byte_off: slot_byte_off.into_boxed_slice(),
        disk_byte_off: disk_byte_off.into_boxed_slice(),
        expert_fmt: expert_fmt.into_boxed_slice(),
        gu_bytes_lut: gu_bytes_lut.into_boxed_slice(),
        dn_bytes_lut: dn_bytes_lut.into_boxed_slice(),
        stride_lut: stride_lut.into_boxed_slice(),
        layer_ram_base: layer_ram_base.into_boxed_slice(),
        layer_stride: layer_stride.into_boxed_slice(),
        layer_ram_slots: layer_ram_slots.into_boxed_slice(),
    };
    Ok((hdr, ext_opt, shard))
}

/// Load one NUMA node's `.xfw` shard (v1 or v2) onto `expected_node`.
pub fn load_node_shard_xfw_tiered(
    path: &Path,
    expected_node: usize,
    node_cpus: &[usize],
    plan: Option<&TieredPoolPlan>,
) -> io::Result<(XfwHeader, Option<XfwHeaderV2Ext>, NodeWeightShard)> {
    load_node_shard_xfw_tiered_on_node(path, expected_node, expected_node, node_cpus, plan)
}

pub fn load_node_shard_xfw(
    path: &Path,
    expected_node: usize,
    node_cpus: &[usize],
) -> io::Result<(XfwHeader, Option<XfwHeaderV2Ext>, NodeWeightShard)> {
    load_node_shard_xfw_tiered(path, expected_node, node_cpus, None)
}

/// Load pool shards in parallel onto host NUMA nodes.
pub fn load_pool_tiered(
    manifest_path: &Path,
    tier_cfg: &PoolTierConfig,
) -> io::Result<(XfwPoolManifest, MoeGeometry, TieredPoolPlan, Vec<NodeWeightShard>)> {
    let topo = NumaTopology::detect();
    load_pool_tiered_with_topology(manifest_path, tier_cfg, &topo)
}

/// Load pool shards in parallel onto an explicit `NumaTopology` (full host or subset).
pub fn load_pool_tiered_with_topology(
    manifest_path: &Path,
    tier_cfg: &PoolTierConfig,
    topo: &NumaTopology,
) -> io::Result<(XfwPoolManifest, MoeGeometry, TieredPoolPlan, Vec<NodeWeightShard>)> {
    let text = std::fs::read_to_string(manifest_path)?;
    let manifest: XfwPoolManifest = serde_json::from_str(&text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    if manifest.shard_files.len() != topo.num_nodes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "Manifest has {} shards, active NUMA topology has {} nodes (node_ids={:?})",
                manifest.shard_files.len(),
                topo.num_nodes,
                topo.node_ids
            ),
        ));
    }

    let plan = Arc::new(build_tier_plan(manifest.num_layers, manifest.num_experts, tier_cfg));
    let use_plan = !tier_cfg.is_full_ram();

    let mut handles = Vec::with_capacity(topo.num_nodes);
    for (n, p_str) in manifest.shard_files.iter().enumerate() {
        let path = resolve_shard_path(manifest_path, p_str);
        let phys_node = topo.node_ids[n];
        let cpus = topo.node_cpus[n].clone();
        let plan_n = Arc::clone(&plan);
        handles.push(thread::spawn(move || {
            crate::pin_current_thread(cpus[0]);
            load_node_shard_xfw_tiered_on_node(
                &path,
                n,
                phys_node,
                &cpus,
                if use_plan { Some(&plan_n) } else { None },
            )
        }));
    }

    let mut shards = Vec::with_capacity(topo.num_nodes);
    let mut first_geom = None;
    for h in handles {
        let (hdr, ext_opt, shard) = h.join().unwrap()?;
        if first_geom.is_none() {
            first_geom = Some(hdr.geometry_with_ext(ext_opt.as_ref()));
        }
        shards.push(shard);
    }
    let owned_plan = Arc::try_unwrap(plan).unwrap_or_else(|a| (*a).clone());
    Ok((manifest, first_geom.unwrap(), owned_plan, shards))
}

/// Legacy full-RAM parallel loader wrapper.
pub fn load_pool_parallel(manifest_path: &Path) -> io::Result<(XfwPoolManifest, MoeGeometry, Vec<NodeWeightShard>)> {
    let (manifest, geom, _plan, shards) = load_pool_tiered(manifest_path, &PoolTierConfig::default())?;
    Ok((manifest, geom, shards))
}

pub fn write_xfw_header(file: &mut File, hdr: &XfwHeader) -> io::Result<()> {
    let page = hdr.to_page_bytes();
    file.write_all(&page)
}

pub fn write_xfw_header_v2(file: &mut File, hdr: &XfwHeader, ext: &XfwHeaderV2Ext) -> io::Result<()> {
    let page = hdr.to_page_bytes_v2(ext);
    file.write_all(&page)
}


#[cfg(test)]
mod t2_tp_manifest_tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn test_default_numa_partition_valid_and_invalid() {
        assert_eq!(default_numa_partition(2, 2).unwrap(), vec![vec![0], vec![1]]);
        assert_eq!(
            default_numa_partition(8, 2).unwrap(),
            vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]
        );
        assert_eq!(default_numa_partition(2, 1).unwrap(), vec![vec![0, 1]]);
        assert!(default_numa_partition(3, 2).is_err());
        assert!(default_numa_partition(1, 2).is_err());
        assert!(default_numa_partition(2, 0).is_err());
    }

    #[test]
    fn test_tp_pool_manifest_roundtrip_and_resolution() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("xflare-tp-manifest-{nanos}"));
        std::fs::create_dir_all(dir.join("rank0")).unwrap();
        std::fs::create_dir_all(dir.join("rank1")).unwrap();
        std::fs::write(dir.join("rank0/manifest.json"), "{}").unwrap();
        std::fs::write(dir.join("rank1/manifest.json"), "{}").unwrap();

        let tp = XfwTpPoolManifest {
            format: XFW_TP_FORMAT.to_string(),
            model_name: "synthetic-moe".to_string(),
            source_checkpoint: "/tmp/ckpt".to_string(),
            tp_size: 2,
            num_layers: 2,
            num_experts: 8,
            hidden: 256,
            full_inter: 256,
            local_inter: 128,
            nodes_per_rank: 1,
            act_kind: "clamped_swiglu".to_string(),
            act_limit: 7.0,
            act_up_cap: 0.0,
            rank_manifests: vec![
                "rank0/manifest.json".to_string(),
                "rank1/manifest.json".to_string(),
            ],
            default_numa_nodes: vec![vec![0], vec![1]],
        };
        let tp_path = dir.join("manifest.json");
        std::fs::write(&tp_path, serde_json::to_string_pretty(&tp).unwrap()).unwrap();

        assert!(is_tp_pool_manifest(&tp_path).unwrap());
        let (parsed0, path0) = resolve_rank_manifest_path(&tp_path, 0).unwrap();
        let (_, path1) = resolve_rank_manifest_path(&tp_path, 1).unwrap();
        assert_eq!(parsed0, tp);
        assert_eq!(path0, dir.join("rank0/manifest.json"));
        assert_eq!(path1, dir.join("rank1/manifest.json"));
        assert!(resolve_rank_manifest_path(&tp_path, 2).is_err());

        // Reject invalid local_inter * tp_size != full_inter
        let bad = XfwTpPoolManifest { local_inter: 96, ..tp.clone() };
        let bad_path = dir.join("bad-manifest.json");
        std::fs::write(&bad_path, serde_json::to_string_pretty(&bad).unwrap()).unwrap();
        assert!(resolve_rank_manifest_path(&bad_path, 0).is_err());

        // Non-TP manifest returns false on is_tp_pool_manifest
        let v1_path = dir.join("rank0/single.json");
        std::fs::write(&v1_path, r#"{"format":"XFW2","shard_files":[]}"#).unwrap();
        assert!(!is_tp_pool_manifest(&v1_path).unwrap());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
