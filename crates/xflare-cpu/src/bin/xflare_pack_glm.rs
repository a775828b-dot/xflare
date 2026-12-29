//! GLM-5.3 (`glm_moe_dsa`) NVFP4 (+ optional BF16 Layer 78 MTP) -> XFW1 / XFW2 MXFP4 packer.
//!
//! Supports:
//! - Multi-drive striping across `--out-dirs d0,d1,d2,d3` (or legacy single `--out-dir`)
//! - 8-NUMA (or any power-of-2 divider of `inter` and `hidden`) sharding
//! - `XFW v2` (`--xfw-v2`): 4096-byte aligned records for in-place `io_uring + O_DIRECT`
//!   cold-tail reads, with zero-stride placeholder entries for dense layers `0..first_routed`
//!   (saving 14.34 GiB of disk and host RAM!)
//! - `--include-mtp`: automatically packs Layer 78 BF16 routed experts into the same pool
//!   in a single pass (producing a 79-layer pool without a separate append step).
//!
//! Usage:
//!   xflare_pack_glm --model-dir <ckpt> --out-dirs <d0,d1,d2,d3> \
//!                   --num-nodes 8 --include-mtp --xfw-v2 --workers 64

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;
use xflare_cpu::xfw::{
    write_xfw_header, write_xfw_header_v2, XfwHeader, XfwHeaderV2Ext, XfwPoolManifest,
    MAX_XFW_LAYERS, XFW_HEADER_BYTES, XFW_MAGIC, XFW_VERSION, XFW_VERSION_V2,
};
use xflare_cpu::{ExpertFormat, Nvfp4ExpertMeta};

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

struct ShardFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, TensorEntry>,
}

impl ShardFile {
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
        Ok(Self { file: f, data_start: 8 + hlen, tensors })
    }

    fn entry(&self, name: &str) -> io::Result<&TensorEntry> {
        self.tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor {name}")))
    }

    fn read_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let entry = self.entry(name)?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if dst.len() != nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Size mismatch for {name}: expected {nbytes} B, got {} B", dst.len()),
            ));
        }
        let off = (self.data_start + entry.data_offsets[0]) as i64;
        let fd = self.file.as_raw_fd();
        let mut done = 0usize;
        while done < nbytes {
            let rc = unsafe {
                libc::pread(
                    fd,
                    dst.as_mut_ptr().add(done) as *mut libc::c_void,
                    nbytes - done,
                    off + done as i64,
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
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, format!("EOF reading {name}")));
            }
            done += rc as usize;
        }
        Ok(())
    }
}

/// Signed E2M1 lookup table (16 nibble codes).
const E2M1_LUT: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn build_e4m3_lut() -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    for b in 0..256usize {
        let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0f32 };
        let exponent = ((b >> 3) & 0x0f) as i32;
        let mantissa = (b & 0x07) as f32;
        let value = if exponent == 0 {
            (mantissa / 8.0) * 2f32.powi(-6)
        } else {
            (1.0 + mantissa / 8.0) * 2f32.powi(exponent - 7)
        };
        lut[b] = sign * value;
    }
    lut
}

/// Fast bit-exact `ue8m0` scale byte and power-of-two `inv_scale = 1.0 / scale`.
#[inline(always)]
fn ue8m0_scale_inv(max_abs: f32) -> (u8, f32) {
    if !(max_abs > 0.0) {
        return (0, 0.0);
    }
    let x = max_abs / 6.0f32;
    let u = x.to_bits();
    let exp_biased = ((u >> 23) & 0xFF) as i32;
    if exp_biased >= 1 && exp_biased <= 254 {
        let ceil_biased = exp_biased + if (u & 0x007F_FFFF) != 0 { 1 } else { 0 };
        let byte = ceil_biased.clamp(0, 254) as u8;
        let inv = if byte >= 1 && byte <= 253 {
            f32::from_bits(((254 - byte as i32) as u32) << 23)
        } else {
            1.0 / 2f32.powi(byte as i32 - 127)
        };
        (byte, inv)
    } else {
        let exponent = x.log2().ceil() as i32;
        let byte = (exponent + 127).clamp(0, 254) as u8;
        (byte, 1.0 / 2f32.powi(byte as i32 - 127))
    }
}

/// Nearest E2M1 nibble (with sign) for `value * inv_scale`.
#[inline(always)]
fn encode_e2m1(value: f32, inv_scale: f32) -> u8 {
    let x = value * inv_scale;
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

#[inline(always)]
fn bf16_to_f32(lo: u8, hi: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([lo, hi]) as u32) << 16)
}

/// Bit-exact IEEE-754 round-to-nearest-even `f32 -> float8_e4m3fn` for non-negative block scales `[0.0, 448.0]`.
#[inline(always)]
fn f32_to_e4m3fn_pos(v: f32, pos_lut: &[f32; 127]) -> u8 {
    if !(v > 0.0) {
        return 0;
    }
    if v >= 448.0 {
        return 0x7E;
    }
    let mut lo = 0usize;
    let mut hi = 126usize;
    while lo + 1 < hi {
        let mid = (lo + hi) >> 1;
        if pos_lut[mid] <= v {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let d_lo = v - pos_lut[lo];
    let d_hi = pos_lut[hi] - v;
    if d_lo < d_hi {
        lo as u8
    } else if d_hi < d_lo {
        hi as u8
    } else if (lo & 1) == 0 {
        lo as u8
    } else {
        hi as u8
    }
}

/// Quantize a BF16 `[rows, cols]` matrix directly into ModelOpt NVFP4:
/// packed uint8 `[rows, cols/2]`, block-16 E4M3FN scales `[rows, cols/16]`, and FP32 `weight_scale_2`.
fn quantize_bf16_matrix_to_nvfp4(
    bf16_bytes: &[u8],
    rows: usize,
    cols: usize,
    e4m3_lut: &[f32; 256],
    pos_lut: &[f32; 127],
    out_w: &mut [u8],
    out_s: &mut [u8],
) -> f32 {
    let mut max_abs = 0.0f32;
    let total_elems = rows * cols;
    for idx in 0..total_elems {
        let v = bf16_to_f32(bf16_bytes[2 * idx], bf16_bytes[2 * idx + 1]).abs();
        if v > max_abs {
            max_abs = v;
        }
    }
    let scale2 = (max_abs / (6.0f32 * 448.0f32)).max(1e-30f32);
    let inv_s2_6 = 1.0f32 / (6.0f32 * scale2);
    let blk_cols = cols / 16;
    let w_row = cols / 2;
    for r in 0..rows {
        let src_r = &bf16_bytes[r * cols * 2..(r + 1) * cols * 2];
        let dst_wr = &mut out_w[r * w_row..(r + 1) * w_row];
        let dst_sr = &mut out_s[r * blk_cols..(r + 1) * blk_cols];
        for b in 0..blk_cols {
            let mut vals = [0.0f32; 16];
            let mut blk_amax = 0.0f32;
            let off_b = b * 32;
            for j in 0..16 {
                let v = bf16_to_f32(src_r[off_b + 2 * j], src_r[off_b + 2 * j + 1]);
                vals[j] = v;
                let a = v.abs();
                if a > blk_amax {
                    blk_amax = a;
                }
            }
            let s_byte = f32_to_e4m3fn_pos(blk_amax * inv_s2_6, pos_lut);
            dst_sr[b] = s_byte;
            let eff_scale = e4m3_lut[s_byte as usize] * scale2;
            let inv = if eff_scale > 0.0 { 1.0f32 / eff_scale } else { 0.0f32 };
            let wb = b * 8;
            for j in 0..8 {
                let c0 = encode_e2m1(vals[2 * j], inv);
                let c1 = encode_e2m1(vals[2 * j + 1], inv);
                dst_wr[wb + j] = c0 | (c1 << 4);
            }
        }
    }
    scale2
}

#[inline(always)]
fn quantize_block32(vals: &[f32; 32], dst_packed: &mut [u8]) -> u8 {
    let mut max_abs = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let (s_byte, inv_scale) = ue8m0_scale_inv(max_abs);
    for j in 0..16 {
        let c0 = encode_e2m1(vals[2 * j], inv_scale);
        let c1 = encode_e2m1(vals[2 * j + 1], inv_scale);
        dst_packed[j] = c0 | (c1 << 4);
    }
    s_byte
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum LayerSrcKind {
    DenseEmpty,
    Nvfp4,
    Bf16,
}

fn pwrite_all(fd: libc::c_int, buf: &[u8], file_off: u64) -> io::Result<()> {
    let mut written = 0usize;
    while written < buf.len() {
        let rc = unsafe {
            libc::pwrite(
                fd,
                buf.as_ptr().add(written) as *const libc::c_void,
                buf.len() - written,
                (file_off + written as u64) as i64,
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
            return Err(io::Error::new(io::ErrorKind::WriteZero, "pwrite returned 0"));
        }
        written += rc as usize;
    }
    Ok(())
}

fn parse_blocks_csv(s: &str, expected_nodes: usize, total_rows: usize, label: &str) -> Vec<usize> {
    let blks: Vec<usize> = s.split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect();
    assert_eq!(blks.len(), expected_nodes, "{label} must have {expected_nodes} entries");
    let sum_rows: usize = blks.iter().map(|b| b * 32).sum();
    assert_eq!(sum_rows, total_rows, "{label} 32-row blocks sum to {sum_rows}, expected {total_rows}");
    blks
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dirs: Vec<PathBuf> = Vec::new();
    let mut num_layers: usize = 78;
    let mut num_layers_explicit = false;
    let mut first_routed: usize = 3;
    let mut num_experts: usize = 256;
    let mut hidden: usize = 6144;
    let mut inter: usize = 2048;
    let mut num_nodes: usize = 1;
    let mut workers: usize = 16;
    let mut only_layer: Option<usize> = None;
    let mut include_mtp = false;
    let mut native_nvfp4 = false;
    let mut force_v2: Option<bool> = None;
    let mut inter_blocks_arg: Option<String> = None;
    let mut hidden_blocks_arg: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = Some(PathBuf::from(&args[i])); }
            "--out-dir" => { i += 1; out_dirs = vec![PathBuf::from(&args[i])]; }
            "--out-dirs" => { i += 1; out_dirs = args[i].split(',').map(PathBuf::from).collect(); }
            "--num-layers" => { i += 1; num_layers = args[i].parse().unwrap(); num_layers_explicit = true; }
            "--first-routed" => { i += 1; first_routed = args[i].parse().unwrap(); }
            "--num-experts" => { i += 1; num_experts = args[i].parse().unwrap(); }
            "--hidden" => { i += 1; hidden = args[i].parse().unwrap(); }
            "--inter" => { i += 1; inter = args[i].parse().unwrap(); }
            "--num-nodes" => { i += 1; num_nodes = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--only-layer" => { i += 1; only_layer = Some(args[i].parse().unwrap()); }
            "--inter-blocks" => { i += 1; inter_blocks_arg = Some(args[i].clone()); }
            "--hidden-blocks" => { i += 1; hidden_blocks_arg = Some(args[i].clone()); }
            "--include-mtp" => { include_mtp = true; }
            "--native-nvfp4" => { native_nvfp4 = true; }
            "--xfw-v2" => { force_v2 = Some(true); }
            "--xfw-v1" => { force_v2 = Some(false); }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let model_dir = model_dir.unwrap_or_else(|| {
        eprintln!("Usage: xflare_pack_glm --model-dir <model_dir> (--out-dir <d> | --out-dirs <d0,d1,...>) [options]");
        std::process::exit(2);
    });
    if out_dirs.is_empty() {
        eprintln!("Usage: xflare_pack_glm --model-dir <model_dir> (--out-dir <d> | --out-dirs <d0,d1,...>) [options]");
        std::process::exit(2);
    }

    if include_mtp && !num_layers_explicit {
        num_layers = 79;
    }
    assert!(num_layers <= MAX_XFW_LAYERS, "num_layers={num_layers} exceeds MAX_XFW_LAYERS={MAX_XFW_LAYERS}");

    let inter_blocks = if let Some(ref s) = inter_blocks_arg {
        parse_blocks_csv(s, num_nodes, inter, "--inter-blocks")
    } else {
        assert_eq!(inter % (num_nodes * 32), 0, "inter={inter} not divisible by {}*32; specify --inter-blocks", num_nodes);
        vec![(inter / num_nodes) / 32; num_nodes]
    };
    let hidden_blocks = if let Some(ref s) = hidden_blocks_arg {
        parse_blocks_csv(s, num_nodes, hidden, "--hidden-blocks")
    } else {
        assert_eq!(hidden % (num_nodes * 32), 0, "hidden={hidden} not divisible by {}*32; specify --hidden-blocks", num_nodes);
        vec![(hidden / num_nodes) / 32; num_nodes]
    };
    let mut inter_off = vec![0usize; num_nodes + 1];
    let mut hidden_off = vec![0usize; num_nodes + 1];
    for n in 0..num_nodes {
        inter_off[n + 1] = inter_off[n] + inter_blocks[n] * 32;
        hidden_off[n + 1] = hidden_off[n] + hidden_blocks[n] * 32;
    }

    let is_asym = inter_blocks_arg.is_some() || hidden_blocks_arg.is_some();
    let use_v2 = force_v2.unwrap_or(out_dirs.len() > 1 || include_mtp || is_asym || native_nvfp4);
    if is_asym || native_nvfp4 {
        assert!(use_v2, "--inter-blocks / --hidden-blocks / --native-nvfp4 require XFW v2");
    }
    let align = if use_v2 { 4096usize } else { 64usize };
    let out_fmt = if native_nvfp4 {
        ExpertFormat::Nvfp4B12xBlock16
    } else {
        ExpertFormat::Mxfp4Block32
    };
    let meta_bytes = out_fmt.meta_bytes();

    let t0 = Instant::now();
    let h_blks = hidden / 32;
    let i_blks = inter / 32;
    let gu_rb = out_fmt.gate_up_row_bytes(hidden);
    let dn_rb = out_fmt.down_row_bytes(inter);

    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(cfg_text) = fs::read_to_string(&cfg_path) {
            if let Ok(cfg_val) = serde_json::from_str::<serde_json::Value>(&cfg_text) {
                let text_cfg = cfg_val.get("text_config").unwrap_or(&cfg_val);
                let cfg_h = text_cfg.get("hidden_size").and_then(|v| v.as_u64()).map(|v| v as usize);
                let cfg_i = text_cfg.get("moe_intermediate_size").and_then(|v| v.as_u64()).map(|v| v as usize);
                let cfg_e = text_cfg.get("n_routed_experts").and_then(|v| v.as_u64()).map(|v| v as usize);
                let cfg_l = text_cfg.get("num_hidden_layers").and_then(|v| v.as_u64()).map(|v| v as usize);
                if let Some(v) = cfg_h {
                    assert_eq!(v, hidden, "config hidden_size={v} != --hidden {hidden}");
                }
                if let Some(v) = cfg_i {
                    assert_eq!(v, inter, "config moe_intermediate_size={v} != --inter {inter}");
                }
                if let Some(v) = cfg_e {
                    assert_eq!(v, num_experts, "config n_routed_experts={v} != --num-experts {num_experts}");
                }
                if let Some(v) = cfg_l {
                    let expected_l = if include_mtp { v + 1 } else { v };
                    if !num_layers_explicit {
                        assert_eq!(expected_l, num_layers, "config layers={expected_l} != num_layers={num_layers}");
                    }
                }
                println!(
                    "[pack_glm] validated config.json (nested_text_config={}, L={:?}, E={:?}, H={:?}, I={:?})",
                    cfg_val.get("text_config").is_some(),
                    cfg_l,
                    cfg_e,
                    cfg_h,
                    cfg_i,
                );
            }
        }
    }

    let idx_path = model_dir.join("model.safetensors.index.json");
    let idx: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let wm = Arc::new(idx.weight_map);

    let layer_prefix: &'static str = if wm.contains_key(&format!(
        "model.language_model.layers.{first_routed}.mlp.experts.0.gate_proj.weight"
    )) {
        "model.language_model.layers."
    } else {
        "model.layers."
    };
    println!("[pack_glm] detected tensor layer prefix: {layer_prefix}");

    let active_layers: Vec<usize> = (first_routed..num_layers)
        .filter(|l| only_layer.map_or(true, |only| only == *l))
        .collect();

    // Detect per-layer dtype (NVFP4 U8 vs BF16 MTP) and collect all needed shards
    let mut layer_kinds = vec![LayerSrcKind::DenseEmpty; num_layers];
    let mut needed: HashMap<String, ()> = HashMap::new();
    for &l in &active_layers {
        let probe_key = format!("{layer_prefix}{l}.mlp.experts.0.gate_proj.weight_scale");
        let is_nvfp4 = wm.contains_key(&probe_key);
        layer_kinds[l] = if is_nvfp4 { LayerSrcKind::Nvfp4 } else { LayerSrcKind::Bf16 };
        for e in 0..num_experts {
            for p in ["gate_proj", "up_proj", "down_proj"] {
                let sufs: &[&str] = if is_nvfp4 {
                    &["weight", "weight_scale", "weight_scale_2"]
                } else {
                    &["weight"]
                };
                for suf in sufs {
                    let k = format!("{layer_prefix}{l}.mlp.experts.{e}.{p}.{suf}");
                    match wm.get(&k) {
                        Some(sh) => { needed.insert(sh.clone(), ()); }
                        None => return Err(io::Error::new(io::ErrorKind::NotFound, format!("Key {k} missing"))),
                    }
                }
            }
        }
    }

    let mut shards: HashMap<String, Arc<ShardFile>> = HashMap::new();
    for name in needed.keys() {
        shards.insert(name.clone(), Arc::new(ShardFile::open(&model_dir.join(name))?));
    }
    let shards = Arc::new(shards);
    println!(
        "[pack_glm] opened {} shards in {:.2}s (format={}, routed_layers={})",
        shards.len(),
        t0.elapsed().as_secs_f64(),
        if use_v2 { "XFW2" } else { "XFW1" },
        active_layers.len()
    );

    // Per-node geometry and per-layer file offsets (XFW2 skips dense layers 0..first_routed!)
    let mut node_exts: Vec<XfwHeaderV2Ext> = Vec::with_capacity(num_nodes);
    let mut node_strides = Vec::with_capacity(num_nodes);
    let mut node_gu = Vec::with_capacity(num_nodes);
    let mut node_dn = Vec::with_capacity(num_nodes);
    let mut total_all_nodes = 0u64;
    let mut max_stride_any = 0usize;

    for d in &out_dirs {
        fs::create_dir_all(d)?;
    }
    let mut out_paths = Vec::with_capacity(num_nodes);
    let mut out_files: Vec<Arc<File>> = Vec::with_capacity(num_nodes);
    for n in 0..num_nodes {
        let i_n = inter_off[n + 1] - inter_off[n];
        let h_n = hidden_off[n + 1] - hidden_off[n];
        let gu_b = i_n * gu_rb;
        let dn_b = h_n * dn_rb;
        let stride = (meta_bytes + gu_b + dn_b + (align - 1)) & !(align - 1);
        max_stride_any = max_stride_any.max(stride);
        node_strides.push(stride);
        node_gu.push(gu_b);
        node_dn.push(dn_b);

        let mut ext = XfwHeaderV2Ext {
            act_up_cap: 0.0,
            inter_col_offset: inter_off[n] as u32,
            inter_per_node: i_n as u32,
            hidden_col_offset: hidden_off[n] as u32,
            hidden_per_node: h_n as u32,
            ..Default::default()
        };
        let mut cur_file_off = XFW_HEADER_BYTES as u64;
        for l in 0..num_layers {
            ext.layer_formats[l] = out_fmt.code();
            let is_empty_dense = use_v2 && l < first_routed;
            if is_empty_dense {
                ext.layer_expert_stride[l] = 0;
                ext.layer_gu_bytes[l] = 0;
                ext.layer_dn_bytes[l] = 0;
                ext.layer_file_offset[l] = XFW_HEADER_BYTES as u64;
            } else {
                ext.layer_expert_stride[l] = stride as u32;
                ext.layer_gu_bytes[l] = gu_b as u32;
                ext.layer_dn_bytes[l] = dn_b as u32;
                ext.layer_file_offset[l] = cur_file_off;
                cur_file_off += (num_experts as u64) * (stride as u64);
            }
        }
        let total_per_node = cur_file_off - XFW_HEADER_BYTES as u64;
        total_all_nodes += total_per_node;

        let dir = &out_dirs[n % out_dirs.len()];
        let p = dir.join(format!("node{n}.xfw"));
        let mut f = fs::OpenOptions::new().create(true).write(true).truncate(true).open(&p)?;
        let hdr = XfwHeader {
            magic: XFW_MAGIC,
            version: if use_v2 { XFW_VERSION_V2 } else { XFW_VERSION },
            num_layers: num_layers as u32,
            num_experts: num_experts as u32,
            hidden: hidden as u32,
            inter: inter as u32,
            num_nodes: num_nodes as u32,
            node_id: n as u32,
            act_kind: 0,
            act_limit: 0.0,
            expert_stride: stride as u64,
            gu_bytes: gu_b as u64,
            dn_bytes: dn_b as u64,
            payload_offset: XFW_HEADER_BYTES as u64,
            total_payload_bytes: total_per_node,
        };
        if use_v2 {
            write_xfw_header_v2(&mut f, &hdr, &ext)?;
        } else {
            write_xfw_header(&mut f, &hdr)?;
        }
        let full_len = (cur_file_off + 4095) & !4095;
        f.set_len(full_len)?;
        out_paths.push(p.to_string_lossy().to_string());
        out_files.push(Arc::new(f));
        node_exts.push(ext);
    }

    println!(
        "[pack_glm] format={} L={num_layers} (routed {}) E={num_experts} H={hidden} I={inter} \
         nodes={num_nodes} max_stride={max_stride_any} B ({:.2} GiB total across {} dirs, inter_blks={:?}, hidden_blks={:?})",
        if use_v2 { "XFW2" } else { "XFW1" },
        active_layers.len(),
        total_all_nodes as f64 / (1u64 << 30) as f64,
        out_dirs.len(),
        inter_blocks,
        hidden_blocks,
    );

    let tasks: Vec<(usize, usize)> = active_layers
        .iter()
        .flat_map(|l| (0..num_experts).map(move |e| (*l, e)))
        .collect();
    let total_tasks = tasks.len();
    let next = Arc::new(AtomicUsize::new(0));
    let done = Arc::new(AtomicUsize::new(0));
    let bytes_written = Arc::new(AtomicU64::new(0));
    let wm2 = Arc::clone(&wm);
    let shards2 = Arc::clone(&shards);
    let outs = Arc::new(out_files);
    let kinds_arc = Arc::new(layer_kinds);
    let exts_arc = Arc::new(node_exts);
    let i_off_arc = Arc::new(inter_off);
    let h_off_arc = Arc::new(hidden_off);
    let n_strides_arc = Arc::new(node_strides);
    let n_gu_arc = Arc::new(node_gu);
    let n_dn_arc = Arc::new(node_dn);
    let err_slot: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));
    let e4m3_lut = Arc::new(build_e4m3_lut());
    let mut e4m3_pos_arr = [0.0f32; 127];
    for idx in 0..127 {
        e4m3_pos_arr[idx] = e4m3_lut[idx];
    }
    let e4m3_pos = Arc::new(e4m3_pos_arr);

    let h_bytes = hidden / 16;
    let gu_w_row = hidden / 2;
    let dn_w_row = inter / 2;
    let dn_s_row = inter / 16;

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks = tasks.clone();
        let next = Arc::clone(&next);
        let done = Arc::clone(&done);
        let bytes_written = Arc::clone(&bytes_written);
        let wm = Arc::clone(&wm2);
        let shards = Arc::clone(&shards2);
        let outs = Arc::clone(&outs);
        let kinds = Arc::clone(&kinds_arc);
        let exts = Arc::clone(&exts_arc);
        let i_off_r = Arc::clone(&i_off_arc);
        let h_off_r = Arc::clone(&h_off_arc);
        let n_strides = Arc::clone(&n_strides_arc);
        let n_gu = Arc::clone(&n_gu_arc);
        let n_dn = Arc::clone(&n_dn_arc);
        let err_slot = Arc::clone(&err_slot);
        let e4m3 = Arc::clone(&e4m3_lut);
        let pos_lut = Arc::clone(&e4m3_pos);

        handles.push(thread::spawn(move || {
            let mut gw = vec![0u8; inter * gu_w_row];
            let mut gs = vec![0u8; inter * h_bytes];
            let mut uw = vec![0u8; inter * gu_w_row];
            let mut us = vec![0u8; inter * h_bytes];
            let mut dw = vec![0u8; hidden * dn_w_row];
            let mut ds = vec![0u8; hidden * dn_s_row];
            let mut bf_g: Vec<u8> = Vec::new();
            let mut bf_u: Vec<u8> = Vec::new();
            let mut bf_d: Vec<u8> = Vec::new();
            let mut g2 = [0u8; 4];
            let mut u2 = [0u8; 4];
            let mut d2 = [0u8; 4];
            let mut buf = vec![0u8; max_stride_any];

            loop {
                if err_slot.lock().unwrap().is_some() {
                    return;
                }
                let ti = next.fetch_add(1, Ordering::Relaxed);
                if ti >= total_tasks {
                    return;
                }
                let (l, e) = tasks[ti];
                let kind = kinds[l];
                let p = format!("{layer_prefix}{l}.mlp.experts.{e}");
                let read = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                    let key = format!("{p}.{suf}");
                    let sh = &wm[&key];
                    shards[sh].read_into(&key, dst)
                };

                let mut expert_bytes = 0u64;
                match kind {
                    LayerSrcKind::Nvfp4 => {
                        let res = read("gate_proj.weight", &mut gw)
                            .and_then(|_| read("gate_proj.weight_scale", &mut gs))
                            .and_then(|_| read("gate_proj.weight_scale_2", &mut g2))
                            .and_then(|_| read("up_proj.weight", &mut uw))
                            .and_then(|_| read("up_proj.weight_scale", &mut us))
                            .and_then(|_| read("up_proj.weight_scale_2", &mut u2))
                            .and_then(|_| read("down_proj.weight", &mut dw))
                            .and_then(|_| read("down_proj.weight_scale", &mut ds))
                            .and_then(|_| read("down_proj.weight_scale_2", &mut d2));
                        if let Err(err) = res {
                            *err_slot.lock().unwrap() = Some(err);
                            return;
                        }
                        let gate_global = f32::from_le_bytes(g2);
                        let up_global = f32::from_le_bytes(u2);
                        let down_global = f32::from_le_bytes(d2);

                        if native_nvfp4 {
                            let meta = Nvfp4ExpertMeta {
                                w13_amax: 0.0,
                                w13_denom: 0.0,
                                w2_amax: 0.0,
                                w2_denom: 0.0,
                                scale_gu: gate_global,
                                scale_dn: down_global,
                                scale_up: up_global,
                                _pad: [0; 9],
                            };
                            let meta_slice = unsafe {
                                std::slice::from_raw_parts(
                                    &meta as *const Nvfp4ExpertMeta as *const u8,
                                    meta_bytes,
                                )
                            };
                            for n in 0..num_nodes {
                                let stride = n_strides[n];
                                let gu_bytes = n_gu[n];
                                let dn_bytes = n_dn[n];
                                let i_r0 = i_off_r[n];
                                let i_n = i_off_r[n + 1] - i_r0;
                                let h_r0 = h_off_r[n];
                                let h_n = h_off_r[n + 1] - h_r0;
                                let file_off = exts[n].layer_file_offset[l] + (e as u64) * (stride as u64);
                                buf[..meta_bytes].copy_from_slice(meta_slice);
                                if stride > meta_bytes + gu_bytes + dn_bytes {
                                    buf[meta_bytes + gu_bytes + dn_bytes..stride].fill(0);
                                }
                                for r in 0..i_n {
                                    let gr = i_r0 + r;
                                    let row = &mut buf[meta_bytes + r * gu_rb..meta_bytes + (r + 1) * gu_rb];
                                    let (scales, weights) = row.split_at_mut(2 * h_bytes);
                                    scales[..h_bytes].copy_from_slice(&gs[gr * h_bytes..(gr + 1) * h_bytes]);
                                    scales[h_bytes..2 * h_bytes].copy_from_slice(&us[gr * h_bytes..(gr + 1) * h_bytes]);
                                    let gw_row = &gw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    let uw_row = &uw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    for b in 0..h_blks {
                                        weights[b * 32..b * 32 + 16].copy_from_slice(&gw_row[b * 16..(b + 1) * 16]);
                                        weights[b * 32 + 16..b * 32 + 32].copy_from_slice(&uw_row[b * 16..(b + 1) * 16]);
                                    }
                                }
                                for r in 0..h_n {
                                    let gr = h_r0 + r;
                                    let off = meta_bytes + gu_bytes + r * dn_rb;
                                    let row = &mut buf[off..off + dn_rb];
                                    row[..dn_s_row].copy_from_slice(&ds[gr * dn_s_row..(gr + 1) * dn_s_row]);
                                    row[dn_s_row..dn_rb].copy_from_slice(&dw[gr * dn_w_row..(gr + 1) * dn_w_row]);
                                }
                                if let Err(err) = pwrite_all(outs[n].as_raw_fd(), &buf[..stride], file_off) {
                                    *err_slot.lock().unwrap() = Some(err);
                                    return;
                                }
                                expert_bytes += stride as u64;
                            }
                        } else {
                            for n in 0..num_nodes {
                                let stride = n_strides[n];
                                let gu_bytes = n_gu[n];
                                let dn_bytes = n_dn[n];
                                let i_r0 = i_off_r[n];
                                let i_n = i_off_r[n + 1] - i_r0;
                                let h_r0 = h_off_r[n];
                                let h_n = h_off_r[n + 1] - h_r0;
                                let file_off = exts[n].layer_file_offset[l] + (e as u64) * (stride as u64);
                                if stride > gu_bytes + dn_bytes {
                                    buf[gu_bytes + dn_bytes..stride].fill(0);
                                }
                                for r in 0..i_n {
                                    let gr = i_r0 + r;
                                    let row = &mut buf[r * gu_rb..(r + 1) * gu_rb];
                                    let (scales, weights) = row.split_at_mut(2 * h_blks);
                                    let gw_row = &gw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    let gw_s = &gs[gr * h_bytes..(gr + 1) * h_bytes];
                                    let uw_row = &uw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    let uw_s = &us[gr * h_bytes..(gr + 1) * h_bytes];
                                    for b in 0..h_blks {
                                        let mut gvals = [0f32; 32];
                                        let mut uvals = [0f32; 32];
                                        for half in 0..2 {
                                            let nb = b * 2 + half;
                                            let g_scale = e4m3[gw_s[nb] as usize] * gate_global;
                                            let u_scale = e4m3[uw_s[nb] as usize] * up_global;
                                            let base_b = nb * 8;
                                            let dst_o = half * 16;
                                            for j in 0..8 {
                                                let gb = gw_row[base_b + j];
                                                gvals[dst_o + 2 * j] = E2M1_LUT[(gb & 0x0f) as usize] * g_scale;
                                                gvals[dst_o + 2 * j + 1] = E2M1_LUT[(gb >> 4) as usize] * g_scale;
                                                let ub = uw_row[base_b + j];
                                                uvals[dst_o + 2 * j] = E2M1_LUT[(ub & 0x0f) as usize] * u_scale;
                                                uvals[dst_o + 2 * j + 1] = E2M1_LUT[(ub >> 4) as usize] * u_scale;
                                            }
                                        }
                                        scales[b] = quantize_block32(&gvals, &mut weights[b * 32..b * 32 + 16]);
                                        scales[h_blks + b] = quantize_block32(&uvals, &mut weights[b * 32 + 16..b * 32 + 32]);
                                    }
                                }
                                for r in 0..h_n {
                                    let gr = h_r0 + r;
                                    let off = gu_bytes + r * dn_rb;
                                    let row = &mut buf[off..off + dn_rb];
                                    let (scales, weights) = row.split_at_mut(i_blks);
                                    let dw_row = &dw[gr * dn_w_row..(gr + 1) * dn_w_row];
                                    let dw_s = &ds[gr * dn_s_row..(gr + 1) * dn_s_row];
                                    for b in 0..i_blks {
                                        let mut vals = [0f32; 32];
                                        for half in 0..2 {
                                            let nb = b * 2 + half;
                                            let scale = e4m3[dw_s[nb] as usize] * down_global;
                                            let base_b = nb * 8;
                                            let dst_o = half * 16;
                                            for j in 0..8 {
                                                let db = dw_row[base_b + j];
                                                vals[dst_o + 2 * j] = E2M1_LUT[(db & 0x0f) as usize] * scale;
                                                vals[dst_o + 2 * j + 1] = E2M1_LUT[(db >> 4) as usize] * scale;
                                            }
                                        }
                                        scales[b] = quantize_block32(&vals, &mut weights[b * 16..(b + 1) * 16]);
                                    }
                                }
                                if let Err(err) = pwrite_all(outs[n].as_raw_fd(), &buf[..stride], file_off) {
                                    *err_slot.lock().unwrap() = Some(err);
                                    return;
                                }
                                expert_bytes += stride as u64;
                            }
                        }
                    }
                    LayerSrcKind::Bf16 => {
                        bf_g.resize(inter * hidden * 2, 0);
                        bf_u.resize(inter * hidden * 2, 0);
                        bf_d.resize(hidden * inter * 2, 0);
                        let res = read("gate_proj.weight", &mut bf_g)
                            .and_then(|_| read("up_proj.weight", &mut bf_u))
                            .and_then(|_| read("down_proj.weight", &mut bf_d));
                        if let Err(err) = res {
                            *err_slot.lock().unwrap() = Some(err);
                            return;
                        }
                        if native_nvfp4 {
                            let gate_global = quantize_bf16_matrix_to_nvfp4(
                                &bf_g, inter, hidden, &e4m3, &pos_lut, &mut gw, &mut gs,
                            );
                            let up_global = quantize_bf16_matrix_to_nvfp4(
                                &bf_u, inter, hidden, &e4m3, &pos_lut, &mut uw, &mut us,
                            );
                            let down_global = quantize_bf16_matrix_to_nvfp4(
                                &bf_d, hidden, inter, &e4m3, &pos_lut, &mut dw, &mut ds,
                            );
                            let meta = Nvfp4ExpertMeta {
                                w13_amax: 0.0,
                                w13_denom: 0.0,
                                w2_amax: 0.0,
                                w2_denom: 0.0,
                                scale_gu: gate_global,
                                scale_dn: down_global,
                                scale_up: up_global,
                                _pad: [0; 9],
                            };
                            let meta_slice = unsafe {
                                std::slice::from_raw_parts(
                                    &meta as *const Nvfp4ExpertMeta as *const u8,
                                    meta_bytes,
                                )
                            };
                            for n in 0..num_nodes {
                                let stride = n_strides[n];
                                let gu_bytes = n_gu[n];
                                let dn_bytes = n_dn[n];
                                let i_r0 = i_off_r[n];
                                let i_n = i_off_r[n + 1] - i_r0;
                                let h_r0 = h_off_r[n];
                                let h_n = h_off_r[n + 1] - h_r0;
                                let file_off = exts[n].layer_file_offset[l] + (e as u64) * (stride as u64);
                                buf[..meta_bytes].copy_from_slice(meta_slice);
                                if stride > meta_bytes + gu_bytes + dn_bytes {
                                    buf[meta_bytes + gu_bytes + dn_bytes..stride].fill(0);
                                }
                                for r in 0..i_n {
                                    let gr = i_r0 + r;
                                    let row = &mut buf[meta_bytes + r * gu_rb..meta_bytes + (r + 1) * gu_rb];
                                    let (scales, weights) = row.split_at_mut(2 * h_bytes);
                                    scales[..h_bytes].copy_from_slice(&gs[gr * h_bytes..(gr + 1) * h_bytes]);
                                    scales[h_bytes..2 * h_bytes].copy_from_slice(&us[gr * h_bytes..(gr + 1) * h_bytes]);
                                    let gw_row = &gw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    let uw_row = &uw[gr * gu_w_row..(gr + 1) * gu_w_row];
                                    for b in 0..h_blks {
                                        weights[b * 32..b * 32 + 16].copy_from_slice(&gw_row[b * 16..(b + 1) * 16]);
                                        weights[b * 32 + 16..b * 32 + 32].copy_from_slice(&uw_row[b * 16..(b + 1) * 16]);
                                    }
                                }
                                for r in 0..h_n {
                                    let gr = h_r0 + r;
                                    let off = meta_bytes + gu_bytes + r * dn_rb;
                                    let row = &mut buf[off..off + dn_rb];
                                    row[..dn_s_row].copy_from_slice(&ds[gr * dn_s_row..(gr + 1) * dn_s_row]);
                                    row[dn_s_row..dn_rb].copy_from_slice(&dw[gr * dn_w_row..(gr + 1) * dn_w_row]);
                                }
                                if let Err(err) = pwrite_all(outs[n].as_raw_fd(), &buf[..stride], file_off) {
                                    *err_slot.lock().unwrap() = Some(err);
                                    return;
                                }
                                expert_bytes += stride as u64;
                            }
                        } else {
                            for n in 0..num_nodes {
                                let stride = n_strides[n];
                                let gu_bytes = n_gu[n];
                                let dn_bytes = n_dn[n];
                                let i_r0 = i_off_r[n];
                                let i_n = i_off_r[n + 1] - i_r0;
                                let h_r0 = h_off_r[n];
                                let h_n = h_off_r[n + 1] - h_r0;
                                let file_off = exts[n].layer_file_offset[l] + (e as u64) * (stride as u64);
                                if stride > gu_bytes + dn_bytes {
                                    buf[gu_bytes + dn_bytes..stride].fill(0);
                                }
                                for r in 0..i_n {
                                    let gr = i_r0 + r;
                                    let row = &mut buf[r * gu_rb..(r + 1) * gu_rb];
                                    let (scales, weights) = row.split_at_mut(2 * h_blks);
                                    let g_row = &bf_g[gr * hidden * 2..(gr + 1) * hidden * 2];
                                    let u_row = &bf_u[gr * hidden * 2..(gr + 1) * hidden * 2];
                                    for b in 0..h_blks {
                                        let mut gvals = [0f32; 32];
                                        let mut uvals = [0f32; 32];
                                        let off_b = b * 64;
                                        for j in 0..32 {
                                            gvals[j] = bf16_to_f32(g_row[off_b + 2 * j], g_row[off_b + 2 * j + 1]);
                                            uvals[j] = bf16_to_f32(u_row[off_b + 2 * j], u_row[off_b + 2 * j + 1]);
                                        }
                                        scales[b] = quantize_block32(&gvals, &mut weights[b * 32..b * 32 + 16]);
                                        scales[h_blks + b] = quantize_block32(&uvals, &mut weights[b * 32 + 16..b * 32 + 32]);
                                    }
                                }
                                for r in 0..h_n {
                                    let gr = h_r0 + r;
                                    let off = gu_bytes + r * dn_rb;
                                    let row = &mut buf[off..off + dn_rb];
                                    let (scales, weights) = row.split_at_mut(i_blks);
                                    let d_row = &bf_d[gr * inter * 2..(gr + 1) * inter * 2];
                                    for b in 0..i_blks {
                                        let mut vals = [0f32; 32];
                                        let off_b = b * 64;
                                        for j in 0..32 {
                                            vals[j] = bf16_to_f32(d_row[off_b + 2 * j], d_row[off_b + 2 * j + 1]);
                                        }
                                        scales[b] = quantize_block32(&vals, &mut weights[b * 16..(b + 1) * 16]);
                                    }
                                }
                                if let Err(err) = pwrite_all(outs[n].as_raw_fd(), &buf[..stride], file_off) {
                                    *err_slot.lock().unwrap() = Some(err);
                                    return;
                                }
                                expert_bytes += stride as u64;
                            }
                        }
                    }
                    LayerSrcKind::DenseEmpty => {}
                }

                let acc = bytes_written.fetch_add(expert_bytes, Ordering::Relaxed) + expert_bytes;
                let c = done.fetch_add(1, Ordering::Relaxed) + 1;
                if c % 512 == 0 || c == total_tasks {
                    let dt = t0.elapsed().as_secs_f64();
                    let gb = acc as f64 / 1e9;
                    println!(
                        "[pack_glm] {c}/{total_tasks} experts ({gb:.1} GB in {dt:.1}s, {:.2} GB/s)",
                        gb / dt
                    );
                }
            }
        }));
    }

    for h in handles {
        h.join().unwrap();
    }
    if let Some(err) = err_slot.lock().unwrap().take() {
        return Err(err);
    }

    let manifest = XfwPoolManifest {
        format: if use_v2 { "XFW2".to_string() } else { "XFW1".to_string() },
        model_name: model_dir.file_name().unwrap_or_default().to_string_lossy().to_string(),
        source_checkpoint: model_dir.to_string_lossy().to_string(),
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        act_kind: "swiglu".to_string(),
        act_limit: 0.0,
        act_up_cap: 0.0,
        expert_stride: max_stride_any,
        layer_formats: if use_v2 {
            vec![(if native_nvfp4 { "b12x_nvfp4" } else { "mxfp4" }).to_string(); num_layers]
        } else {
            Vec::new()
        },
        inter_blocks_per_node: if use_v2 { inter_blocks } else { Vec::new() },
        hidden_blocks_per_node: if use_v2 { hidden_blocks } else { Vec::new() },
        shard_files: out_paths,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
    for d in &out_dirs {
        fs::write(d.join("manifest.json"), &manifest_json)?;
    }
    println!(
        "[pack_glm] DONE in {:.2}s -> {:?}",
        t0.elapsed().as_secs_f64(),
        out_dirs[0].join("manifest.json")
    );
    Ok(())
}
