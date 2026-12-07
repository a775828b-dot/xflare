//! Model-agnostic `XFW` (v1 & v2) 8-NUMA striped multi-precision weight shard binary format & parallel loader.
//!
//! Layout on disk (4096-byte aligned for `O_DIRECT` zero-page-cache PCIe 5.0 NVMe streaming):
//! - Bytes `[0..4096)`:
//!   - `[0..72)`: `XfwHeader` (`magic = b"XFLRWT01"`, `version = 1 | 2`, geometry, activation, payload span).
//!   - `[128..128 + size_of::<XfwHeaderV2Ext>())` (`version == 2` only): per-node non-uniform row offsets
//!     plus per-layer `ExpertFormat`, `4096`-byte-aligned `expert_stride`, `gu_bytes`, `dn_bytes`, and
//!     exact `layer_file_offset` so Stage 1.5 `io_uring + O_DIRECT` cold-tail reads any single expert in-place!
//! - Bytes `[4096 .. 4096 + total_payload_bytes)`:
//!   Contiguous per-node shard payload `[layer][expert]`, matching `NodeWeightShard` verbatim so
//!   cold startup is a parallel `O_DIRECT` `pread()` directly into NUMA-bound 2 MiB THP RAM.

use crate::{ExpertFormat, GatedAct, MoeGeometry, NodeWeightShard, NumaBuffer, NumaTopology};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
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

/// Load one NUMA node's `.xfw` shard (v1 or v2) directly into `MPOL_BIND` + `MADV_HUGEPAGE` RAM via
/// multi-threaded `MADV_POPULATE_WRITE` + `O_DIRECT` `pread` (QD=4/shard = QD=8/drive across 4x 9100 PRO).
pub fn load_node_shard_xfw(
    path: &Path,
    expected_node: usize,
    node_cpus: &[usize],
) -> io::Result<(XfwHeader, Option<XfwHeaderV2Ext>, NodeWeightShard)> {
    let mut f_hdr = File::open(path)?;
    let mut page = [0u8; XFW_HEADER_BYTES];
    f_hdr.read_exact(&mut page)?;
    let (hdr, ext_opt) = XfwHeader::from_page_bytes(&page)?;
    if hdr.node_id as usize != expected_node {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Shard {:?} has node_id={}, expected {}", path, hdr.node_id, expected_node),
        ));
    }
    drop(f_hdr);

    let total_payload = hdr.total_payload_bytes as usize;
    let payload_off = hdr.payload_offset as i64;
    let buf = NumaBuffer::alloc_on_node_unfaulted(expected_node, total_payload)?;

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
                let _ = libc::madvise(dst_base as *mut libc::c_void, pop_len, 23); // MADV_POPULATE_WRITE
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

    let num_layers = hdr.num_layers as usize;
    let num_experts = hdr.num_experts as usize;
    let total_experts = num_layers * num_experts;
    let mut slot_byte_off = Vec::with_capacity(total_experts);
    let mut disk_byte_off = Vec::with_capacity(total_experts);
    let mut expert_fmt = Vec::with_capacity(total_experts);
    let mut gu_bytes_lut = Vec::with_capacity(total_experts);
    let mut dn_bytes_lut = Vec::with_capacity(total_experts);
    let mut stride_lut = Vec::with_capacity(total_experts);

    let (inter_col_offset, inter_per_node, hidden_col_offset, hidden_per_node) =
        if let Some(ref ext) = ext_opt {
            for l in 0..num_layers {
                let fmt = ExpertFormat::from_code(ext.layer_formats[l]);
                let stride = ext.layer_expert_stride[l] as usize;
                let gu = ext.layer_gu_bytes[l];
                let dn = ext.layer_dn_bytes[l];
                let l_file_off = ext.layer_file_offset[l];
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
            (
                ext.inter_col_offset as usize,
                ext.inter_per_node as usize,
                ext.hidden_col_offset as usize,
                ext.hidden_per_node as usize,
            )
        } else {
            let stride = hdr.expert_stride as usize;
            let gu = hdr.gu_bytes as u32;
            let dn = hdr.dn_bytes as u32;
            for eid in 0..total_experts {
                let r_off = eid * stride;
                slot_byte_off.push(AtomicUsize::new(r_off));
                disk_byte_off.push(hdr.payload_offset + r_off as u64);
                expert_fmt.push(ExpertFormat::Mxfp4Block32);
                gu_bytes_lut.push(gu);
                dn_bytes_lut.push(dn);
                stride_lut.push(stride as u32);
            }
            let i_n = (hdr.inter / hdr.num_nodes) as usize;
            let h_n = (hdr.hidden / hdr.num_nodes) as usize;
            (expected_node * i_n, i_n, expected_node * h_n, h_n)
        };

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
    };
    Ok((hdr, ext_opt, shard))
}

/// Load all 8 NUMA shards in parallel from an `XfwPoolManifest` (v1 or v2, target: < 8s on 4x 9100 PRO).
pub fn load_pool_parallel(manifest_path: &Path) -> io::Result<(XfwPoolManifest, MoeGeometry, Vec<NodeWeightShard>)> {
    let text = std::fs::read_to_string(manifest_path)?;
    let manifest: XfwPoolManifest = serde_json::from_str(&text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let topo = NumaTopology::detect();
    if manifest.shard_files.len() != topo.num_nodes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Manifest has {} shards, host has {} NUMA nodes", manifest.shard_files.len(), topo.num_nodes),
        ));
    }

    let mut handles = Vec::with_capacity(topo.num_nodes);
    for (n, p_str) in manifest.shard_files.iter().enumerate() {
        let path = PathBuf::from(p_str);
        let cpus = topo.node_cpus[n].clone();
        handles.push(thread::spawn(move || {
            crate::pin_current_thread(cpus[0]);
            load_node_shard_xfw(&path, n, &cpus)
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
    Ok((manifest, first_geom.unwrap(), shards))
}

pub fn write_xfw_header(file: &mut File, hdr: &XfwHeader) -> io::Result<()> {
    let page = hdr.to_page_bytes();
    file.write_all(&page)
}

pub fn write_xfw_header_v2(file: &mut File, hdr: &XfwHeader, ext: &XfwHeaderV2Ext) -> io::Result<()> {
    let page = hdr.to_page_bytes_v2(ext);
    file.write_all(&page)
}
