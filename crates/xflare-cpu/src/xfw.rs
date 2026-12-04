//! Model-agnostic `XFW1` 8-NUMA striped MXFP4 weight shard binary format & parallel loader (T1.1).
//!
//! Layout on disk (4096-byte aligned for `O_DIRECT` zero-page-cache PCIe 5.0 NVMe streaming):
//! - Bytes `[0..4096)`: `XfwHeader` (`magic = b"XFLRWT01"`, geometry, activation, stride) zero-padded to 4096 B.
//! - Bytes `[4096 .. 4096 + num_layers * num_experts * expert_stride)`:
//!   Contiguous per-node shard payload `[layer][expert]`, matching `NodeWeightShard` verbatim so
//!   cold startup is a single sequential `pread()` directly into NUMA-bound 2 MiB THP RAM (`< 8s` for 269 GiB).

use crate::{GatedAct, MoeGeometry, NodeWeightShard, NumaBuffer, NumaTopology};
use serde::{Deserialize, Serialize};
use std::fs::File;
use std::io::{self, Read, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::thread;

pub const XFW_MAGIC: [u8; 8] = *b"XFLRWT01";
pub const XFW_VERSION: u32 = 1;
pub const XFW_HEADER_BYTES: usize = 4096;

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
    pub act_kind: u32,     // 0 = SwiGlu, 1 = ClampedSwiGlu
    pub act_limit: f32,
    pub expert_stride: u64,
    pub gu_bytes: u64,
    pub dn_bytes: u64,
    pub payload_offset: u64,
    pub total_payload_bytes: u64,
}

impl XfwHeader {
    pub fn to_page_bytes(&self) -> [u8; XFW_HEADER_BYTES] {
        let mut page = [0u8; XFW_HEADER_BYTES];
        let src = unsafe {
            std::slice::from_raw_parts(self as *const Self as *const u8, std::mem::size_of::<Self>())
        };
        page[..src.len()].copy_from_slice(src);
        page
    }

    pub fn from_page_bytes(page: &[u8]) -> io::Result<Self> {
        if page.len() < std::mem::size_of::<Self>() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "XFW header truncated"));
        }
        let hdr: Self = unsafe { std::ptr::read_unaligned(page.as_ptr() as *const Self) };
        if hdr.magic != XFW_MAGIC || hdr.version != XFW_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Invalid XFW header magic={:?} version={}", hdr.magic, hdr.version),
            ));
        }
        Ok(hdr)
    }

    pub fn geometry(&self) -> MoeGeometry {
        let act = if self.act_kind == 1 {
            GatedAct::ClampedSwiGlu { limit: self.act_limit }
        } else {
            GatedAct::SwiGlu
        };
        MoeGeometry {
            hidden: self.hidden as usize,
            inter: self.inter as usize,
            num_experts: self.num_experts as usize,
            act,
        }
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
    pub expert_stride: usize,
    pub shard_files: Vec<String>,
}

/// Load one NUMA node's `.xfw` shard directly into `MPOL_BIND` + `MADV_HUGEPAGE` RAM via
/// multi-threaded `MADV_POPULATE_WRITE` + `O_DIRECT` `pread` (QD=4/shard = QD=8/drive across 4x 9100 PRO).
pub fn load_node_shard_xfw(path: &Path, expected_node: usize, node_cpus: &[usize]) -> io::Result<(XfwHeader, NodeWeightShard)> {
    // Read 4096B header first (ordinary open)
    let mut f_hdr = File::open(path)?;
    let mut page = [0u8; XFW_HEADER_BYTES];
    f_hdr.read_exact(&mut page)?;
    let hdr = XfwHeader::from_page_bytes(&page)?;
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

    // Open with O_DIRECT so 269 GiB of sequential weight reads never pollute Linux page cache!
    let file = std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
        .or_else(|_| File::open(path))?;
    let fd = file.as_raw_fd();

    // Split payload into 2 MiB-aligned slices across 4 reader threads pinned to this NUMA node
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
            // Parallel 2 MiB THP fault for this sub-slice
            unsafe {
                let _ = libc::madvise(dst_base as *mut libc::c_void, pop_len, 23); // MADV_POPULATE_WRITE
            }
            // Stream in 16 MiB 4096-aligned O_DIRECT chunks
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

    let shard = NodeWeightShard {
        buf,
        expert_stride: hdr.expert_stride as usize,
        gate_up_bytes_per_expert: hdr.gu_bytes as usize,
        down_bytes_per_expert: hdr.dn_bytes as usize,
        inter_per_node: (hdr.inter / hdr.num_nodes) as usize,
        hidden_per_node: (hdr.hidden / hdr.num_nodes) as usize,
    };
    Ok((hdr, shard))
}

/// Load all 8 NUMA shards in parallel from an `XfwPoolManifest` (target: < 8s on 4x 9100 PRO).
pub fn load_pool_parallel(manifest_path: &Path) -> io::Result<(XfwPoolManifest, XfwHeader, Vec<NodeWeightShard>)> {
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
    let mut first_hdr = None;
    for h in handles {
        let (hdr, shard) = h.join().unwrap()?;
        if first_hdr.is_none() {
            first_hdr = Some(hdr);
        }
        shards.push(shard);
    }
    Ok((manifest, first_hdr.unwrap(), shards))
}

pub fn write_xfw_header(file: &mut File, hdr: &XfwHeader) -> io::Result<()> {
    let page = hdr.to_page_bytes();
    file.write_all(&page)
}
