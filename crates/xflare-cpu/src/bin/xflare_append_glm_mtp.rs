//! Append GLM-5.3 Layer 78 (MTP / NextN) BF16 routed experts to an existing
//! 78-layer 4-NUMA XFW1 pool, upgrading it in-place to 79 layers.
//!
//! Usage:
//!   xflare_append_glm_mtp --model-dir <ckpt> --pool-dir <dir> [--layer 78] [--verify-only]
//!
//! The existing layers 0..77 are never rewritten.  Only the new layer's
//! `256 * expert_stride` bytes are appended to each node file, then the header
//! and manifest are updated.

use serde::Deserialize;
use serde_json::Value;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;
use xflare_cpu::xfw::{XfwHeader, XFW_HEADER_BYTES, XFW_MAGIC, XFW_VERSION};

const NUM_NODES: usize = 4;
const NUM_EXPERTS: usize = 256;
const HIDDEN: usize = 6144;
const INTER: usize = 2048;
const EXPECTED_STRIDE: u64 = 5_013_504;
const EXPECTED_LAYERS_BEFORE: u32 = 78;
const EXPECTED_LAYERS_AFTER: u32 = 79;

const H_BLKS: usize = HIDDEN / 32;
const I_BLKS: usize = INTER / 32;
const GU_RB: usize = H_BLKS * 2 + HIDDEN;
const DN_RB: usize = I_BLKS + INTER / 2;
const I_N: usize = INTER / NUM_NODES;
const H_N: usize = HIDDEN / NUM_NODES;
const GU_BYTES: usize = I_N * GU_RB;
const DN_BYTES: usize = H_N * DN_RB;

const E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize, Clone, Debug)]
struct TensorEntry {
    #[allow(dead_code)]
    dtype: String,
    #[allow(dead_code)]
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

/// Read-only mmap of a safetensors shard.  The mapping is shared by worker
/// threads; it is immutable for the whole run.
struct MappedShard {
    _file: File,
    ptr: *const u8,
    len: usize,
    data_start: u64,
    tensors: HashMap<String, TensorEntry>,
}

unsafe impl Send for MappedShard {}
unsafe impl Sync for MappedShard {}

impl MappedShard {
    fn open(path: &Path) -> io::Result<Self> {
        let mut f = File::open(path)?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)?;
        let hlen = u64::from_le_bytes(len_buf);
        let mut hdr_buf = vec![0u8; hlen as usize];
        f.read_exact(&mut hdr_buf)?;
        let raw: HashMap<String, serde_json::Value> = serde_json::from_slice(&hdr_buf)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        let mut tensors = HashMap::with_capacity(raw.len());
        for (k, v) in raw {
            if k == "__metadata__" {
                continue;
            }
            if let Ok(entry) = serde_json::from_value::<TensorEntry>(v) {
                tensors.insert(k, entry);
            }
        }

        let file_len = f.metadata()?.len() as usize;
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                file_len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                f.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(io::Error::last_os_error());
        }
        Ok(Self {
            _file: f,
            ptr: ptr as *const u8,
            len: file_len,
            data_start: 8 + hlen,
            tensors,
        })
    }

    fn tensor_bytes(&self, name: &str) -> io::Result<&[u8]> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor {name}")))?;
        let start = self.data_start + entry.data_offsets[0];
        let end = self.data_start + entry.data_offsets[1];
        if end > self.len as u64 || start > end {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Bad tensor offsets for {name}"),
            ));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.ptr.add(start as usize), (end - start) as usize) })
    }
}

impl Drop for MappedShard {
    fn drop(&mut self) {
        unsafe {
            libc::munmap(self.ptr as *mut libc::c_void, self.len);
        }
    }
}

fn e2m1_from_nibble(n: u8) -> f32 {
    let magnitude = E2M1[(n & 0x7) as usize];
    if n & 0x8 != 0 {
        -magnitude
    } else {
        magnitude
    }
}

fn encode_e2m1(value: f32, scale: f32) -> u8 {
    let x = if scale > 0.0 { value / scale } else { 0.0 };
    let magnitude = x.abs();
    let code = if magnitude < 0.25 {
        0
    } else if magnitude < 0.75 {
        1
    } else if magnitude < 1.25 {
        2
    } else if magnitude < 1.75 {
        3
    } else if magnitude < 2.5 {
        4
    } else if magnitude < 3.5 {
        5
    } else if magnitude < 5.0 {
        6
    } else {
        7
    };
    if x < 0.0 && code != 0 {
        code | 0x8
    } else {
        code
    }
}

fn ue8m0_scale(max_abs: f32) -> (u8, f32) {
    if !(max_abs > 0.0) {
        return (0, 0.0);
    }
    let exponent = (max_abs / E2M1[7]).log2().ceil() as i32;
    let byte = (exponent + 127).clamp(0, 254) as u8;
    (byte, 2f32.powi(byte as i32 - 127))
}

/// Exact MXFP4 block-32 quantization matching `xflare_pack_glm.rs`.
/// Returns `(packed 16 bytes, ue8m0 scale byte)`.
fn quantize_mxfp4_block32(vals: &[f32; 32]) -> ([u8; 16], u8) {
    let max_abs = vals.iter().fold(0f32, |m, v| m.max(v.abs()));
    let (scale_byte, scale) = ue8m0_scale(max_abs);
    let mut out = [0u8; 16];
    for j in 0..16 {
        let c0 = encode_e2m1(vals[2 * j], scale);
        let c1 = encode_e2m1(vals[2 * j + 1], scale);
        out[j] = c0 | (c1 << 4);
    }
    (out, scale_byte)
}

fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn read_bf16_row(bytes: &[u8], row: usize, cols: usize) -> Vec<f32> {
    let start = row * cols * 2;
    let end = start + cols * 2;
    let src = &bytes[start..end];
    let mut out = Vec::with_capacity(cols);
    for i in 0..cols {
        let bits = u16::from_le_bytes([src[2 * i], src[2 * i + 1]]);
        out.push(bf16_to_f32(bits));
    }
    out
}

fn read_xfw_header(f: &mut File) -> io::Result<XfwHeader> {
    f.seek(SeekFrom::Start(0))?;
    let mut buf = vec![0u8; XFW_HEADER_BYTES];
    f.read_exact(&mut buf)?;
    XfwHeader::from_page_bytes(&buf).map(|(hdr, _)| hdr)
}

fn write_header(f: &mut File, hdr: &XfwHeader) -> io::Result<()> {
    f.seek(SeekFrom::Start(0))?;
    let page = hdr.to_page_bytes();
    f.write_all(&page)?;
    f.sync_all()
}

fn verify_pool_header(hdr: &XfwHeader, node: usize) -> io::Result<()> {
    if hdr.magic != XFW_MAGIC {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: bad XFW magic {:?}", hdr.magic),
        ));
    }
    if hdr.version != XFW_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: unsupported XFW version {}", hdr.version),
        ));
    }
    if hdr.num_experts != NUM_EXPERTS as u32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: expected {NUM_EXPERTS} experts, got {}", hdr.num_experts),
        ));
    }
    if hdr.hidden != HIDDEN as u32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: expected hidden {HIDDEN}, got {}", hdr.hidden),
        ));
    }
    if hdr.inter != INTER as u32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: expected inter {INTER}, got {}", hdr.inter),
        ));
    }
    if hdr.num_nodes != NUM_NODES as u32 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("node{node}: expected {NUM_NODES} nodes, got {}", hdr.num_nodes),
        ));
    }
    if hdr.expert_stride != EXPECTED_STRIDE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "node{node}: expected expert_stride {EXPECTED_STRIDE}, got {}",
                hdr.expert_stride
            ),
        ));
    }
    Ok(())
}

fn expected_file_len(layers: u32) -> u64 {
    XFW_HEADER_BYTES as u64 + layers as u64 * NUM_EXPERTS as u64 * EXPECTED_STRIDE
}

fn load_index(model_dir: &Path) -> io::Result<SafetensorsIndex> {
    let idx_path = model_dir.join("model.safetensors.index.json");
    let s = fs::read_to_string(&idx_path)?;
    serde_json::from_str(&s)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn layer78_shard_names(index: &SafetensorsIndex, layer: usize) -> HashSet<String> {
    let prefix = format!("model.layers.{layer}.mlp.experts.");
    index
        .weight_map
        .keys()
        .filter(|k| k.starts_with(&prefix))
        .filter_map(|k| index.weight_map.get(k).cloned())
        .collect()
}

fn open_layer_shards(
    model_dir: &Path,
    index: &SafetensorsIndex,
    layer: usize,
) -> io::Result<HashMap<String, Arc<MappedShard>>> {
    let names = layer78_shard_names(index, layer);
    let mut out = HashMap::with_capacity(names.len());
    for name in names {
        let path = model_dir.join(&name);
        let shard = MappedShard::open(&path)?;
        out.insert(name, Arc::new(shard));
    }
    Ok(out)
}

fn tensor_for<'a>(
    index: &SafetensorsIndex,
    shards: &'a HashMap<String, Arc<MappedShard>>,
    key: &str,
) -> io::Result<&'a [u8]> {
    let shard_name = index
        .weight_map
        .get(key)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing index key {key}")))?;
    let shard = shards
        .get(shard_name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing shard {shard_name}")))?;
    shard.tensor_bytes(key)
}

fn check_bf16_tensor(
    index: &SafetensorsIndex,
    shards: &HashMap<String, Arc<MappedShard>>,
    key: &str,
    shape: &[usize],
) -> io::Result<()> {
    let shard_name = index
        .weight_map
        .get(key)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing index key {key}")))?;
    let shard = shards
        .get(shard_name)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing shard {shard_name}")))?;
    let entry = shard
        .tensors
        .get(key)
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor {key}")))?;
    if entry.dtype != "BF16" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key}: expected BF16, got {}", entry.dtype),
        ));
    }
    if entry.shape != shape {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key}: expected shape {shape:?}, got {:?}", entry.shape),
        ));
    }
    let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
    let expected = shape.iter().product::<usize>() * 2;
    if nbytes != expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{key}: expected {expected} bytes, got {nbytes}"),
        ));
    }
    Ok(())
}

/// Build one node's expert payload for a single expert.
fn build_expert_payload_for_node(
    index: &SafetensorsIndex,
    shards: &HashMap<String, Arc<MappedShard>>,
    layer: usize,
    expert: usize,
    node: usize,
) -> io::Result<Vec<u8>> {
    let base = format!("model.layers.{layer}.mlp.experts.{expert}");
    let gate_key = format!("{base}.gate_proj.weight");
    let up_key = format!("{base}.up_proj.weight");
    let down_key = format!("{base}.down_proj.weight");

    let gate = tensor_for(index, shards, &gate_key)?;
    let up = tensor_for(index, shards, &up_key)?;
    let down = tensor_for(index, shards, &down_key)?;

    let mut out = vec![0u8; EXPECTED_STRIDE as usize];
    let gu_end = GU_BYTES;
    let dn_start = GU_BYTES;

    // gate/up: each node owns 512 intermediate rows.
    for r in 0..I_N {
        let gr = node * I_N + r;
        let gate_row = read_bf16_row(gate, gr, HIDDEN);
        let up_row = read_bf16_row(up, gr, HIDDEN);

        let row_off = r * GU_RB;
        let row = &mut out[row_off..row_off + GU_RB];
        let (scales, weights) = row.split_at_mut(2 * H_BLKS);

        // scales: [gate 192][up 192]
        for b in 0..H_BLKS {
            let mut gvals = [0f32; 32];
            let mut uvals = [0f32; 32];
            gvals.copy_from_slice(&gate_row[b * 32..(b + 1) * 32]);
            uvals.copy_from_slice(&up_row[b * 32..(b + 1) * 32]);
            let (gpacked, gscale) = quantize_mxfp4_block32(&gvals);
            let (upacked, uscale) = quantize_mxfp4_block32(&uvals);
            scales[b] = gscale;
            scales[H_BLKS + b] = uscale;
            // interleaved: 16 B gate, then 16 B up, per 32-element block
            weights[b * 32..b * 32 + 16].copy_from_slice(&gpacked);
            weights[b * 32 + 16..b * 32 + 32].copy_from_slice(&upacked);
        }
    }

    // down: each node owns 1536 hidden rows.
    for r in 0..H_N {
        let gr = node * H_N + r;
        let down_row = read_bf16_row(down, gr, INTER);

        let row_off = dn_start + r * DN_RB;
        let row = &mut out[row_off..row_off + DN_RB];
        let (scales, weights) = row.split_at_mut(I_BLKS);

        for b in 0..I_BLKS {
            let mut vals = [0f32; 32];
            vals.copy_from_slice(&down_row[b * 32..(b + 1) * 32]);
            let (packed, scale) = quantize_mxfp4_block32(&vals);
            scales[b] = scale;
            weights[b * 16..(b + 1) * 16].copy_from_slice(&packed);
        }
    }

    debug_assert_eq!(gu_end + DN_BYTES, out.len());
    Ok(out)
}

fn pwrite_all(fd: libc::c_int, mut buf: &[u8], mut offset: u64) -> io::Result<()> {
    while !buf.is_empty() {
        let rc = unsafe {
            libc::pwrite(
                fd,
                buf.as_ptr() as *const libc::c_void,
                buf.len(),
                offset as libc::off_t,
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
                io::ErrorKind::WriteZero,
                "pwrite returned zero",
            ));
        }
        let n = rc as usize;
        buf = &buf[n..];
        offset += n as u64;
    }
    Ok(())
}

fn append_layer(
    node_files: &mut [File],
    index: &SafetensorsIndex,
    shards: &HashMap<String, Arc<MappedShard>>,
    layer: usize,
) -> io::Result<()> {
    let append_off = expected_file_len(EXPECTED_LAYERS_BEFORE);
    let fds: Vec<libc::c_int> = node_files.iter().map(|f| f.as_raw_fd()).collect();

    let next_expert = AtomicUsize::new(0);
    let worker_count = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(32)
        .max(1);

    let mut first_err: Option<io::Error> = None;
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for _ in 0..worker_count {
            let next_expert = &next_expert;
            let fds = &fds;
            handles.push(scope.spawn(move || -> io::Result<()> {
                loop {
                    let expert = next_expert.fetch_add(1, Ordering::Relaxed);
                    if expert >= NUM_EXPERTS {
                        break;
                    }

                    let expert_off = append_off + expert as u64 * EXPECTED_STRIDE;
                    for node in 0..NUM_NODES {
                        let bytes =
                            build_expert_payload_for_node(index, shards, layer, expert, node)?;
                        if bytes.len() != EXPECTED_STRIDE as usize {
                            return Err(io::Error::new(
                                io::ErrorKind::InvalidData,
                                format!(
                                    "node{node} expert {expert}: bad payload length {}",
                                    bytes.len()
                                ),
                            ));
                        }
                        pwrite_all(fds[node], &bytes, expert_off)?;
                    }
                }
                Ok(())
            }));
        }

        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    if first_err.is_none() {
                        first_err = Some(io::Error::new(
                            io::ErrorKind::Other,
                            "worker thread panicked while appending layer",
                        ));
                    }
                }
            }
        }
    });
    if let Some(e) = first_err {
        return Err(e);
    }

    for (node, f) in node_files.iter_mut().enumerate() {
        f.flush()?;
        f.sync_all().map_err(|e| {
            io::Error::new(
                e.kind(),
                format!("node{node}: sync after append failed: {e}"),
            )
        })?;
    }
    Ok(())
}

fn dequantize_mxfp4_row(
    scales: &[u8],
    weights: &[u8],
    cols: usize,
    out: &mut [f32],
) {
    debug_assert_eq!(scales.len(), cols / 32);
    debug_assert_eq!(weights.len(), cols / 2);
    for b in 0..cols / 32 {
        let scale = if scales[b] == 0 {
            0.0
        } else {
            2f32.powi(scales[b] as i32 - 127)
        };
        for j in 0..16 {
            let byte = weights[b * 16 + j];
            out[b * 32 + 2 * j] = e2m1_from_nibble(byte & 0x0f) * scale;
            out[b * 32 + 2 * j + 1] = e2m1_from_nibble(byte >> 4) * scale;
        }
    }
}

fn read_exact_at(f: &mut File, offset: u64, dst: &mut [u8]) -> io::Result<()> {
    f.seek(SeekFrom::Start(offset))?;
    f.read_exact(dst)
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut dot = 0f64;
    let mut na = 0f64;
    let mut nb = 0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let x = x as f64;
        let y = y as f64;
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn verify_layer_expert(
    node_files: &mut [File],
    index: &SafetensorsIndex,
    shards: &HashMap<String, Arc<MappedShard>>,
    layer: usize,
    expert: usize,
) -> io::Result<()> {
    let base = format!("model.layers.{layer}.mlp.experts.{expert}");
    let gate_key = format!("{base}.gate_proj.weight");
    let up_key = format!("{base}.up_proj.weight");
    let down_key = format!("{base}.down_proj.weight");

    let gate_src = tensor_for(index, shards, &gate_key)?;
    let up_src = tensor_for(index, shards, &up_key)?;
    let down_src = tensor_for(index, shards, &down_key)?;

    let expert_global = layer as u64 * NUM_EXPERTS as u64 + expert as u64;
    let expert_off = XFW_HEADER_BYTES as u64 + expert_global * EXPECTED_STRIDE;

    let mut gate_deq = vec![0f32; INTER * HIDDEN];
    let mut up_deq = vec![0f32; INTER * HIDDEN];
    let mut down_deq = vec![0f32; HIDDEN * INTER];

    for node in 0..NUM_NODES {
        let f = &mut node_files[node];
        let mut node_buf = vec![0u8; EXPECTED_STRIDE as usize];
        read_exact_at(f, expert_off, &mut node_buf)?;

        // gate/up rows for this node
        for r in 0..I_N {
            let gr = node * I_N + r;
            let row = &node_buf[r * GU_RB..(r + 1) * GU_RB];
            let (scales, weights) = row.split_at(2 * H_BLKS);
            let g_scales = &scales[..H_BLKS];
            let u_scales = &scales[H_BLKS..];

            let mut g_row = vec![0f32; HIDDEN];
            let mut u_row = vec![0f32; HIDDEN];
            // gate weights are the first 16 B of each 32 B block
            let mut g_packed = vec![0u8; HIDDEN / 2];
            let mut u_packed = vec![0u8; HIDDEN / 2];
            for b in 0..H_BLKS {
                g_packed[b * 16..(b + 1) * 16]
                    .copy_from_slice(&weights[b * 32..b * 32 + 16]);
                u_packed[b * 16..(b + 1) * 16]
                    .copy_from_slice(&weights[b * 32 + 16..b * 32 + 32]);
            }
            dequantize_mxfp4_row(g_scales, &g_packed, HIDDEN, &mut g_row);
            dequantize_mxfp4_row(u_scales, &u_packed, HIDDEN, &mut u_row);
            gate_deq[gr * HIDDEN..(gr + 1) * HIDDEN].copy_from_slice(&g_row);
            up_deq[gr * HIDDEN..(gr + 1) * HIDDEN].copy_from_slice(&u_row);
        }

        // down rows for this node
        for r in 0..H_N {
            let gr = node * H_N + r;
            let row_off = GU_BYTES + r * DN_RB;
            let row = &node_buf[row_off..row_off + DN_RB];
            let (scales, weights) = row.split_at(I_BLKS);
            let mut d_row = vec![0f32; INTER];
            dequantize_mxfp4_row(scales, weights, INTER, &mut d_row);
            down_deq[gr * INTER..(gr + 1) * INTER].copy_from_slice(&d_row);
        }
    }

    let gate_orig: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| {
            let bits = u16::from_le_bytes([gate_src[2 * i], gate_src[2 * i + 1]]);
            bf16_to_f32(bits)
        })
        .collect();
    let up_orig: Vec<f32> = (0..INTER * HIDDEN)
        .map(|i| {
            let bits = u16::from_le_bytes([up_src[2 * i], up_src[2 * i + 1]]);
            bf16_to_f32(bits)
        })
        .collect();
    let down_orig: Vec<f32> = (0..HIDDEN * INTER)
        .map(|i| {
            let bits = u16::from_le_bytes([down_src[2 * i], down_src[2 * i + 1]]);
            bf16_to_f32(bits)
        })
        .collect();

    let gate_cos = cosine_similarity(&gate_deq, &gate_orig);
    let up_cos = cosine_similarity(&up_deq, &up_orig);
    let down_cos = cosine_similarity(&down_deq, &down_orig);

    println!(
        "[verify] layer {layer} expert {expert}: gate={gate_cos:.6} up={up_cos:.6} down={down_cos:.6}"
    );

    if gate_cos < 0.990 || up_cos < 0.990 || down_cos < 0.990 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "layer {layer} expert {expert}: cosine below threshold \
                 (gate={gate_cos:.6}, up={up_cos:.6}, down={down_cos:.6})"
            ),
        ));
    }
    Ok(())
}

fn verify_layer3_expert0(node_files: &mut [File]) -> io::Result<()> {
    let expert_global = 3u64 * NUM_EXPERTS as u64;
    let expert_off = XFW_HEADER_BYTES as u64 + expert_global * EXPECTED_STRIDE;
    let mut any_nonzero = false;
    for (node, f) in node_files.iter_mut().enumerate() {
        let mut buf = vec![0u8; EXPECTED_STRIDE as usize];
        read_exact_at(f, expert_off, &mut buf)?;
        if buf.iter().any(|&b| b != 0) {
            any_nonzero = true;
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("node{node}: layer 3 expert 0 payload is all zero"),
            ));
        }
    }
    if !any_nonzero {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "layer 3 expert 0 payload is all zero",
        ));
    }
    println!("[verify] layer 3 expert 0 payload non-zero on all nodes");
    Ok(())
}

fn update_manifest(pool_dir: &Path) -> io::Result<()> {
    let path = pool_dir.join("manifest.json");
    let s = fs::read_to_string(&path)?;
    let mut v: Value = serde_json::from_str(&s)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let obj = v
        .as_object_mut()
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "manifest root is not an object"))?;
    obj.insert("num_layers".to_string(), Value::from(EXPECTED_LAYERS_AFTER));
    let pretty = serde_json::to_string_pretty(&v).unwrap() + "\n";
    fs::write(&path, pretty)?;
    Ok(())
}

fn main() -> io::Result<()> {
    let mut model_dir: Option<PathBuf> = None;
    let mut pool_dir: Option<PathBuf> = None;
    let mut layer: usize = 78;
    let mut verify_only = false;

    let args: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => {
                i += 1;
                model_dir = Some(PathBuf::from(&args[i]));
            }
            "--pool-dir" => {
                i += 1;
                pool_dir = Some(PathBuf::from(&args[i]));
            }
            "--layer" => {
                i += 1;
                layer = args[i].parse().unwrap();
            }
            "--verify-only" => {
                verify_only = true;
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| {
        eprintln!("Usage: xflare_append_glm_mtp --model-dir <model_dir> --pool-dir <pool_dir> [--layer 78] [--verify-only]");
        std::process::exit(2);
    });
    let pool_dir = pool_dir.unwrap_or_else(|| {
        eprintln!("Usage: xflare_append_glm_mtp --model-dir <model_dir> --pool-dir <pool_dir> [--layer 78] [--verify-only]");
        std::process::exit(2);
    });

    if layer != 78 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("this tool only appends GLM-5.3 MTP layer 78, got --layer {layer}"),
        ));
    }

    let t0 = Instant::now();
    let node_paths: Vec<PathBuf> = (0..NUM_NODES)
        .map(|n| pool_dir.join(format!("node{n}.xfw")))
        .collect();

    let mut node_files: Vec<File> = Vec::with_capacity(NUM_NODES);
    let mut headers: Vec<XfwHeader> = Vec::with_capacity(NUM_NODES);

    for (node, path) in node_paths.iter().enumerate() {
        let mut f = OpenOptions::new().read(true).write(true).open(path)?;
        let hdr = read_xfw_header(&mut f)?;
        verify_pool_header(&hdr, node)?;
        let actual_len = f.metadata()?.len();
        let expected = expected_file_len(hdr.num_layers);
        if actual_len != expected {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "node{node}: expected length {expected} for {} layers, got {actual_len}",
                    hdr.num_layers
                ),
            ));
        }
        headers.push(hdr);
        node_files.push(f);
    }

    let index = load_index(&model_dir)?;
    let shards = open_layer_shards(&model_dir, &index, layer)?;

    // Validate all layer-78 BF16 tensors up front.
    for expert in 0..NUM_EXPERTS {
        let base = format!("model.layers.{layer}.mlp.experts.{expert}");
        check_bf16_tensor(
            &index,
            &shards,
            &format!("{base}.gate_proj.weight"),
            &[INTER, HIDDEN],
        )?;
        check_bf16_tensor(
            &index,
            &shards,
            &format!("{base}.up_proj.weight"),
            &[INTER, HIDDEN],
        )?;
        check_bf16_tensor(
            &index,
            &shards,
            &format!("{base}.down_proj.weight"),
            &[HIDDEN, INTER],
        )?;
    }

    let already_79 = headers.iter().all(|h| h.num_layers == EXPECTED_LAYERS_AFTER);
    let all_78 = headers.iter().all(|h| h.num_layers == EXPECTED_LAYERS_BEFORE);
    if !already_79 && !all_78 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "node headers disagree or are neither 78 nor 79 layers",
        ));
    }

    if already_79 {
        if !verify_only {
            println!("ALREADY_79");
        }
        // Verify the appended layer and the untouched layer 3.
        verify_layer_expert(&mut node_files, &index, &shards, layer, 0)?;
        verify_layer_expert(&mut node_files, &index, &shards, layer, 7)?;
        verify_layer3_expert0(&mut node_files)?;
        println!("APPEND_MTP_OK");
        return Ok(());
    }

    if verify_only {
        // Verify-only on a 78-layer pool cannot verify layer 78 yet, but the
        // task requires checking layer 78 and layer 3.  Return a clear error.
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "pool is still 78 layers; run without --verify-only to append layer 78 first",
        ));
    }

    append_layer(&mut node_files, &index, &shards, layer)?;

    // Update headers only after the full append has been synced.
    for (node, f) in node_files.iter_mut().enumerate() {
        let mut hdr = headers[node].clone();
        hdr.num_layers = EXPECTED_LAYERS_AFTER;
        hdr.total_payload_bytes = EXPECTED_LAYERS_AFTER as u64
            * NUM_EXPERTS as u64
            * EXPECTED_STRIDE;
        write_header(f, &hdr)?;
    }

    update_manifest(&pool_dir)?;

    // Built-in numerical self-verification.
    verify_layer_expert(&mut node_files, &index, &shards, layer, 0)?;
    verify_layer_expert(&mut node_files, &index, &shards, layer, 7)?;
    verify_layer3_expert0(&mut node_files)?;

    println!(
        "[append_mtp] DONE in {:.2}s -> {}",
        t0.elapsed().as_secs_f64(),
        pool_dir.display()
    );
    println!("APPEND_MTP_OK");
    Ok(())
}
