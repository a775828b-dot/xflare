//! Offline Striped Multi-Precision Weight Packer (`xflare_pack`, XFW v1 & v2).
//!
//! Reads a safetensors MoE checkpoint directly (zero Python, zero float conversion, 100% lossless
//! byte-level interleaving) supporting:
//! - Per-expert split MXFP4 tensors (`{prefix}layers.{l}.ffn.experts.{e}.{w1,w2,w3}.{weight,scale}`)
//! - Per-layer fused `[E, ...]` NVFP4 / MXFP8 / MXFP4 tensors (`{prefix}layers.{l}.mlp.experts.{w13,w2}_*`)
//! - Mixed per-layer precision within one checkpoint (auto-detected from tensor shapes & `hf_quant_config.json`)
//! - Uniform or non-uniform 32-row block NUMA splits (`--inter-blocks`, `--hidden-blocks`)
//! - 4096-byte aligned expert records (`XFW v2`) for in-place `io_uring + O_DIRECT` NVMe cold-tail reads.

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;
use xflare_cpu::xfw::{
    MAX_XFW_LAYERS, XFW_HEADER_BYTES, XFW_MAGIC, XFW_VERSION, XFW_VERSION_V2, XfwHeader,
    XfwHeaderV2Ext, XfwPoolManifest, write_v2_escape_meta, write_xfw_header, write_xfw_header_v2,
};
use xflare_cpu::{ExpertFormat, Nvfp4ExpertMeta, encode_ue8m0_s2b_vec};

fn convert_from_xfw_pool_to_s2b(src_manifest_path: &Path, out_dirs: &[PathBuf]) -> io::Result<()> {
    let t0 = Instant::now();
    let manifest: XfwPoolManifest = serde_json::from_str(&fs::read_to_string(src_manifest_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    assert!(!out_dirs.is_empty(), "--out-dirs is required");
    for d in out_dirs {
        fs::create_dir_all(d)?;
    }
    let num_layers = manifest.num_layers;
    let num_experts = manifest.num_experts;
    let hidden = manifest.hidden;
    let inter = manifest.inter;
    let num_nodes = manifest.num_nodes;
    let h_b32 = hidden / 32;
    let i_b32 = inter / 32;
    let s2b_gu_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(h_b32);
    let s2b_dn_vec_b = ExpertFormat::mxfp4_s2b_scale_vec_bytes(i_b32);
    let gu_w_off_s2b = ExpertFormat::mxfp4_s2b_gu_scale_header_bytes(hidden);
    let dn_w_off_s2b = ExpertFormat::mxfp4_s2b_dn_scale_header_bytes(inter);
    let gu_rb_raw = ExpertFormat::Mxfp4Block32.gate_up_row_bytes(hidden);
    let dn_rb_raw = ExpertFormat::Mxfp4Block32.down_row_bytes(inter);
    let gu_rb_s2b = ExpertFormat::Mxfp4Scale2b.gate_up_row_bytes(hidden);
    let dn_rb_s2b = ExpertFormat::Mxfp4Scale2b.down_row_bytes(inter);

    let out_paths: Vec<String> = (0..num_nodes)
        .map(|n| {
            out_dirs[n % out_dirs.len()]
                .join(format!("node{n}.xfw"))
                .to_string_lossy()
                .to_string()
        })
        .collect();

    let total_saved = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let total_esc_bytes = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let max_stride_node0 = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let mut handles = Vec::with_capacity(num_nodes);
    for n in 0..num_nodes {
        let src_p = PathBuf::from(&manifest.shard_files[n]);
        let dst_p = PathBuf::from(&out_paths[n]);
        let saved_ref = Arc::clone(&total_saved);
        let esc_ref = Arc::clone(&total_esc_bytes);
        let stride0_ref = Arc::clone(&max_stride_node0);

        handles.push(thread::spawn(move || -> io::Result<()> {
            let mut src_f = File::open(&src_p)?;
            let mut hdr_page = [0u8; XFW_HEADER_BYTES];
            src_f.read_exact(&mut hdr_page)?;
            let (src_hdr, src_ext_opt) = XfwHeader::from_page_bytes(&hdr_page)?;
            let (i_col_off, i_n, h_col_off, h_n) = if let Some(ref ex) = src_ext_opt {
                (
                    ex.inter_col_offset as usize,
                    ex.inter_per_node as usize,
                    ex.hidden_col_offset as usize,
                    ex.hidden_per_node as usize,
                )
            } else {
                let i_per = inter / num_nodes;
                let h_per = hidden / num_nodes;
                (n * i_per, i_per, n * h_per, h_per)
            };

            let gu_bytes_s2b = i_n * gu_rb_s2b;
            let dn_bytes_s2b = h_n * dn_rb_s2b;
            let stride_s2b = (gu_bytes_s2b + dn_bytes_s2b + 4095) & !4095;
            if n == 0 {
                stride0_ref.store(stride_s2b, std::sync::atomic::Ordering::Relaxed);
            }

            let mut dst_ext = XfwHeaderV2Ext {
                act_up_cap: src_ext_opt.as_ref().map(|e| e.act_up_cap).unwrap_or(0.0),
                inter_col_offset: i_col_off as u32,
                inter_per_node: i_n as u32,
                hidden_col_offset: h_col_off as u32,
                hidden_per_node: h_n as u32,
                ..Default::default()
            };
            let mut cur_off = XFW_HEADER_BYTES as u64;
            for l in 0..num_layers {
                dst_ext.layer_formats[l] = ExpertFormat::Mxfp4Scale2b.code();
                dst_ext.layer_expert_stride[l] = stride_s2b as u32;
                dst_ext.layer_gu_bytes[l] = gu_bytes_s2b as u32;
                dst_ext.layer_dn_bytes[l] = dn_bytes_s2b as u32;
                dst_ext.layer_file_offset[l] = cur_off;
                cur_off += (num_experts * stride_s2b) as u64;
            }
            let total_payload_s2b = cur_off - (XFW_HEADER_BYTES as u64);
            let dst_hdr = XfwHeader {
                magic: XFW_MAGIC,
                version: XFW_VERSION_V2,
                num_layers: num_layers as u32,
                num_experts: num_experts as u32,
                hidden: hidden as u32,
                inter: inter as u32,
                num_nodes: num_nodes as u32,
                node_id: n as u32,
                act_kind: src_hdr.act_kind,
                act_limit: src_hdr.act_limit,
                expert_stride: stride_s2b as u64,
                gu_bytes: gu_bytes_s2b as u64,
                dn_bytes: dn_bytes_s2b as u64,
                payload_offset: XFW_HEADER_BYTES as u64,
                total_payload_bytes: total_payload_s2b,
            };

            let mut dst_f = File::create(&dst_p)?;
            write_xfw_header_v2(&mut dst_f, &dst_hdr, &dst_ext)?;

            let mut escape_sidecar: Vec<u8> = Vec::new();
            let src_stride_default = src_hdr.expert_stride as usize;
            let mut src_buf = vec![0u8; src_stride_default.max(4096)];
            let mut dst_buf = vec![0u8; stride_s2b];

            for l in 0..num_layers {
                let (s_fmt, s_stride, s_l_off) = if let Some(ref ex) = src_ext_opt {
                    (
                        ExpertFormat::from_code(ex.layer_formats[l]),
                        ex.layer_expert_stride[l] as usize,
                        ex.layer_file_offset[l],
                    )
                } else {
                    (
                        ExpertFormat::Mxfp4Block32,
                        src_stride_default,
                        src_hdr.payload_offset + (l * num_experts * src_stride_default) as u64,
                    )
                };
                assert_eq!(s_fmt, ExpertFormat::Mxfp4Block32, "convert_from_xfw_pool_to_s2b expects Mxfp4Block32 source");
                if src_buf.len() < s_stride {
                    src_buf.resize(s_stride, 0);
                }
                src_f.seek(SeekFrom::Start(s_l_off))?;

                for _e in 0..num_experts {
                    src_f.read_exact(&mut src_buf[..s_stride])?;
                    dst_buf.fill(0);

                    for r in 0..i_n {
                        let sr = &src_buf[r * gu_rb_raw..(r + 1) * gu_rb_raw];
                        let dr = &mut dst_buf[r * gu_rb_s2b..(r + 1) * gu_rb_s2b];
                        encode_ue8m0_s2b_vec(&sr[..h_b32], &mut dr[..s2b_gu_vec_b], |esc| {
                            let off = escape_sidecar.len() as u32;
                            escape_sidecar.extend_from_slice(esc);
                            off
                        });
                        encode_ue8m0_s2b_vec(&sr[h_b32..2 * h_b32], &mut dr[s2b_gu_vec_b..2 * s2b_gu_vec_b], |esc| {
                            let off = escape_sidecar.len() as u32;
                            escape_sidecar.extend_from_slice(esc);
                            off
                        });
                        dr[gu_w_off_s2b..].copy_from_slice(&sr[2 * h_b32..]);
                    }

                    let src_dn_base = i_n * gu_rb_raw;
                    let dst_dn_base = gu_bytes_s2b;
                    for r in 0..h_n {
                        let sr = &src_buf[src_dn_base + r * dn_rb_raw..src_dn_base + (r + 1) * dn_rb_raw];
                        let dr = &mut dst_buf[dst_dn_base + r * dn_rb_s2b..dst_dn_base + (r + 1) * dn_rb_s2b];
                        encode_ue8m0_s2b_vec(&sr[..i_b32], &mut dr[..s2b_dn_vec_b], |esc| {
                            let off = escape_sidecar.len() as u32;
                            escape_sidecar.extend_from_slice(esc);
                            off
                        });
                        dr[dn_w_off_s2b..].copy_from_slice(&sr[i_b32..]);
                    }

                    dst_f.write_all(&dst_buf)?;
                }
            }

            let esc_off = (cur_off + 4095) & !4095;
            let esc_len = escape_sidecar.len() as u64;
            if esc_len > 0 {
                dst_f.seek(SeekFrom::Start(esc_off))?;
                dst_f.write_all(&escape_sidecar)?;
            }
            let final_len = ((esc_off + esc_len) + 4095) & !4095;
            dst_f.set_len(final_len)?;

            let mut final_hdr_page = dst_hdr.to_page_bytes_v2(&dst_ext);
            write_v2_escape_meta(&mut final_hdr_page, esc_off, esc_len);
            dst_f.seek(SeekFrom::Start(0))?;
            dst_f.write_all(&final_hdr_page)?;
            dst_f.sync_data()?;

            let saved = src_hdr.total_payload_bytes.saturating_sub(total_payload_s2b + esc_len);
            saved_ref.fetch_add(saved, std::sync::atomic::Ordering::Relaxed);
            esc_ref.fetch_add(esc_len, std::sync::atomic::Ordering::Relaxed);
            Ok(())
        }));
    }

    for h in handles {
        h.join().unwrap()?;
    }

    let out_manifest = XfwPoolManifest {
        format: "XFW2".to_string(),
        model_name: manifest.model_name.clone(),
        source_checkpoint: manifest.source_checkpoint.clone(),
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        act_kind: manifest.act_kind.clone(),
        act_limit: manifest.act_limit,
        act_up_cap: manifest.act_up_cap,
        expert_stride: max_stride_node0.load(std::sync::atomic::Ordering::Relaxed),
        layer_formats: vec!["mxfp4_s2b".to_string(); num_layers],
        inter_blocks_per_node: if manifest.inter_blocks_per_node.is_empty() {
            vec![(inter / num_nodes) / 32; num_nodes]
        } else {
            manifest.inter_blocks_per_node.clone()
        },
        hidden_blocks_per_node: if manifest.hidden_blocks_per_node.is_empty() {
            vec![(hidden / num_nodes) / 32; num_nodes]
        } else {
            manifest.hidden_blocks_per_node.clone()
        },
        shard_files: out_paths,
    };
    let manifest_json = serde_json::to_string_pretty(&out_manifest).unwrap();
    for d in out_dirs {
        fs::write(d.join("manifest.json"), &manifest_json)?;
    }
    println!(
        "[xflare_pack] Converted XFW -> Mxfp4Scale2b (XFW2) in {:.2}s | RAM saved = {:.2} GiB | total escape sidecar = {:.2} MiB -> {:?}",
        t0.elapsed().as_secs_f64(),
        total_saved.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 30) as f64,
        total_esc_bytes.load(std::sync::atomic::Ordering::Relaxed) as f64 / (1u64 << 20) as f64,
        out_dirs[0].join("manifest.json"),
    );
    Ok(())
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

#[derive(Deserialize, Clone, Debug)]
struct TensorEntry {
    #[allow(dead_code)]
    dtype: String,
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

    fn pread_exact(&self, off: u64, dst: &mut [u8]) -> io::Result<()> {
        let fd = self.file.as_raw_fd();
        let nbytes = dst.len();
        let mut done = 0usize;
        while done < nbytes {
            let rc = unsafe {
                libc::pread(
                    fd,
                    dst.as_mut_ptr().add(done) as *mut libc::c_void,
                    nbytes - done,
                    (off + done as u64) as i64,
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
                return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Unexpected EOF in safetensors pread"));
            }
            done += rc as usize;
        }
        Ok(())
    }

    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let entry = self.entry(name)?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if dst.len() != nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Size mismatch for {name}: expected {} B, got {} B", dst.len(), nbytes),
            ));
        }
        self.pread_exact(self.data_start + entry.data_offsets[0], dst)
    }

    fn read_expert_slice_into(&self, name: &str, expert_idx: usize, num_experts: usize, dst: &mut [u8]) -> io::Result<()> {
        let entry = self.entry(name)?;
        let total_bytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if total_bytes % num_experts != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Tensor {name} size {total_bytes} not divisible by num_experts {num_experts}"),
            ));
        }
        let slice_bytes = total_bytes / num_experts;
        if dst.len() != slice_bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Slice size mismatch for {name}[{expert_idx}]: expected {} B, got {} B", dst.len(), slice_bytes),
            ));
        }
        let off = self.data_start + entry.data_offsets[0] + (expert_idx * slice_bytes) as u64;
        self.pread_exact(off, dst)
    }

    fn read_f32_vec(&self, name: &str) -> io::Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if nbytes % 4 != 0 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, format!("{name} not F32 byte multiple")));
        }
        let mut raw = vec![0u8; nbytes];
        self.pread_exact(self.data_start + entry.data_offsets[0], &mut raw)?;
        let out = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok(out)
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum W13RowOrder {
    /// Even rows `2*r` = gate, odd rows `2*r+1` = up (standard fused SiTU/MLP layout).
    Interleaved,
    /// Rows `0..I` = gate, rows `I..2*I` = up.
    ConcatGateUp,
}

#[derive(Clone)]
enum LayerSource {
    SplitPerExpertMxfp4 {
        layer_prefix: String,
    },
    FusedPerLayer {
        layer_prefix: String,
        fmt: ExpertFormat,
        w13_order: W13RowOrder,
        w13_amax: Vec<f32>,
        w13_denom: Vec<f32>,
        w2_amax: Vec<f32>,
        w2_denom: Vec<f32>,
    },
}

impl LayerSource {
    fn format(&self) -> ExpertFormat {
        match self {
            Self::SplitPerExpertMxfp4 { .. } => ExpertFormat::Mxfp4Block32,
            Self::FusedPerLayer { fmt, .. } => *fmt,
        }
    }
}

fn parse_blocks_csv(s: &str, expected_nodes: usize, total_rows: usize, label: &str) -> Vec<usize> {
    let blks: Vec<usize> = s.split(',').map(|x| x.trim().parse::<usize>().unwrap()).collect();
    assert_eq!(blks.len(), expected_nodes, "{label} must have {expected_nodes} entries");
    let sum_rows: usize = blks.iter().map(|b| b * 32).sum();
    assert_eq!(sum_rows, total_rows, "{label} 32-row blocks sum to {sum_rows}, expected {total_rows}");
    blks
}

fn discover_prefix(wm: &HashMap<String, String>) -> (bool, String) {
    for k in wm.keys() {
        if let Some(pref) = k.strip_suffix("layers.0.ffn.experts.0.w1.weight") {
            return (false, pref.to_string());
        }
        if let Some(pref) = k.strip_suffix("layers.0.mlp.experts.w13_weight") {
            return (true, pref.to_string());
        }
    }
    panic!("Could not auto-discover routed expert tensor prefix in model.safetensors.index.json");
}

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir: Option<PathBuf> = None;
    let mut out_dirs: Vec<PathBuf> = Vec::new();
    let mut layer_offset: usize = 0;
    let mut num_layers: usize = 0;
    let mut num_experts: usize = 0;
    let mut hidden: usize = 0;
    let mut inter: usize = 0;
    let mut num_nodes: usize = 8;
    let mut workers: usize = 16;
    let mut act_mode: String = String::new();
    let mut swiglu_limit: f32 = 10.0;
    let mut situ_gate_cap: f32 = 4.0;
    let mut situ_up_cap: f32 = 25.0;
    let mut inter_blocks_arg: Option<String> = None;
    let mut hidden_blocks_arg: Option<String> = None;
    let mut w13_layout_arg: Option<String> = None;
    let mut force_v1 = false;
    let mut from_xfw_pool: Option<PathBuf> = None;
    let mut scale_2b = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--from-xfw-pool" => { i += 1; from_xfw_pool = Some(PathBuf::from(&args[i])); }
            "--scale-2b" => { scale_2b = true; }
            "--model-dir" => { i += 1; model_dir = Some(PathBuf::from(&args[i])); }
            "--out-dirs" => { i += 1; out_dirs = args[i].split(',').map(PathBuf::from).collect(); }
            "--layer-offset" => { i += 1; layer_offset = args[i].parse().unwrap(); }
            "--num-layers" => { i += 1; num_layers = args[i].parse().unwrap(); }
            "--num-experts" => { i += 1; num_experts = args[i].parse().unwrap(); }
            "--hidden" => { i += 1; hidden = args[i].parse().unwrap(); }
            "--inter" => { i += 1; inter = args[i].parse().unwrap(); }
            "--num-nodes" => { i += 1; num_nodes = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--act" => { i += 1; act_mode = args[i].clone(); }
            "--swiglu-limit" => { i += 1; swiglu_limit = args[i].parse().unwrap(); }
            "--situ-gate-cap" => { i += 1; situ_gate_cap = args[i].parse().unwrap(); }
            "--situ-up-cap" => { i += 1; situ_up_cap = args[i].parse().unwrap(); }
            "--inter-blocks" => { i += 1; inter_blocks_arg = Some(args[i].clone()); }
            "--hidden-blocks" => { i += 1; hidden_blocks_arg = Some(args[i].clone()); }
            "--w13-layout" => { i += 1; w13_layout_arg = Some(args[i].clone()); }
            "--xfw-v1" => { force_v1 = true; }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    if let Some(ref src_manifest) = from_xfw_pool {
        assert!(scale_2b, "--from-xfw-pool currently requires --scale-2b");
        return convert_from_xfw_pool_to_s2b(src_manifest, &out_dirs);
    }

    let model_dir = model_dir.expect("--model-dir is required");
    assert!(!out_dirs.is_empty(), "--out-dirs is required");

    // Auto-populate geometry from config.json if omitted on CLI
    let cfg_path = model_dir.join("config.json");
    if cfg_path.is_file() {
        if let Ok(cfg_val) = serde_json::from_str::<serde_json::Value>(&fs::read_to_string(&cfg_path)?) {
            let tc = cfg_val.get("text_config").unwrap_or(&cfg_val);
            if num_layers == 0 {
                num_layers = tc.get("num_hidden_layers").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            }
            if num_experts == 0 {
                num_experts = tc
                    .get("n_routed_experts")
                    .or_else(|| tc.get("num_experts"))
                    .or_else(|| tc.get("num_local_experts"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
            }
            if hidden == 0 {
                hidden = tc.get("hidden_size").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
            }
            if inter == 0 {
                inter = tc
                    .get("moe_intermediate_size")
                    .or_else(|| tc.get("intermediate_size"))
                    .and_then(|v| v.as_u64())
                    .unwrap_or(0) as usize;
            }
            if act_mode.is_empty() {
                if let Some(ha) = tc.get("hidden_act").and_then(|v| v.as_str()) {
                    if ha.eq_ignore_ascii_case("situ") {
                        act_mode = "situ".to_string();
                    }
                }
            }
        }
    }
    assert!(num_layers > 0 && num_layers <= MAX_XFW_LAYERS, "Invalid num_layers={num_layers}");
    assert!(num_experts > 0 && hidden % 32 == 0 && inter % 32 == 0);

    let t0 = Instant::now();
    let idx_path = model_dir.join("model.safetensors.index.json");
    let idx: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let (is_fused, base_prefix) = discover_prefix(&idx.weight_map);

    if act_mode.is_empty() {
        act_mode = if is_fused {
            "situ".to_string()
        } else if swiglu_limit > 0.0 {
            "clamped_swiglu".to_string()
        } else {
            "swiglu".to_string()
        };
    }

    let w13_order = match w13_layout_arg.as_deref() {
        Some("concat_gate_up") => W13RowOrder::ConcatGateUp,
        Some("interleaved") => W13RowOrder::Interleaved,
        None => if act_mode == "situ" { W13RowOrder::Interleaved } else { W13RowOrder::ConcatGateUp },
        Some(other) => panic!("Unsupported --w13-layout {other}"),
    };

    // Collect and open all referenced safetensors shard files
    let mut needed_shards: HashMap<String, ()> = HashMap::new();
    for l_local in 0..num_layers {
        let l = layer_offset + l_local;
        if is_fused {
            let lp = format!("{base_prefix}layers.{l}.mlp.experts");
            for suf in &[
                "w13_weight",
                "w13_weight_scale",
                "w13_weight_amax",
                "w13_weight_outer_scale_denominator",
                "w2_weight",
                "w2_weight_scale",
                "w2_weight_amax",
                "w2_weight_outer_scale_denominator",
            ] {
                let k = format!("{lp}.{suf}");
                if let Some(sh) = idx.weight_map.get(&k) {
                    needed_shards.insert(sh.clone(), ());
                }
            }
        } else {
            for e in 0..num_experts {
                for suf in &["w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"] {
                    let k = format!("{base_prefix}layers.{l}.ffn.experts.{e}.{suf}");
                    let sh = idx.weight_map.get(&k).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Key {k} missing from index"))
                    })?;
                    needed_shards.insert(sh.clone(), ());
                }
            }
        }
    }

    let mut shard_map: HashMap<String, Arc<ShardFile>> = HashMap::new();
    for sh_name in needed_shards.keys() {
        shard_map.insert(sh_name.clone(), Arc::new(ShardFile::open(&model_dir.join(sh_name))?));
    }
    println!(
        "[xflare_pack] Opened {} safetensors shards in {:.2}s (fused={is_fused}, act={act_mode})",
        shard_map.len(),
        t0.elapsed().as_secs_f64()
    );

    // Build per-layer source & format descriptors
    let mut layer_sources: Vec<LayerSource> = Vec::with_capacity(num_layers);
    for l_local in 0..num_layers {
        let l = layer_offset + l_local;
        if !is_fused {
            layer_sources.push(LayerSource::SplitPerExpertMxfp4 {
                layer_prefix: format!("{base_prefix}layers.{l}.ffn.experts"),
            });
        } else {
            let lp = format!("{base_prefix}layers.{l}.mlp.experts");
            let k_w13 = format!("{lp}.w13_weight");
            let k_s13 = format!("{lp}.w13_weight_scale");
            let e_w13 = shard_map[&idx.weight_map[&k_w13]].entry(&k_w13)?;
            let e_s13 = shard_map[&idx.weight_map[&k_s13]].entry(&k_s13)?;
            let k_amax13 = format!("{lp}.w13_weight_amax");
            let has_amax = idx.weight_map.contains_key(&k_amax13);

            let fmt = if has_amax && e_w13.shape == vec![num_experts, 2 * inter, hidden / 2] && e_s13.shape == vec![num_experts, 2 * inter, hidden / 16] {
                ExpertFormat::Nvfp4Block16
            } else if e_w13.shape == vec![num_experts, 2 * inter, hidden] && e_s13.shape == vec![num_experts, 2 * inter, hidden / 32] {
                ExpertFormat::Mxfp8Block32
            } else if e_w13.shape == vec![num_experts, 2 * inter, hidden / 2] && e_s13.shape == vec![num_experts, 2 * inter, hidden / 32] {
                ExpertFormat::Mxfp4Block32
            } else {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unrecognized layer {l} shapes w13={:?} s13={:?}", e_w13.shape, e_s13.shape),
                ));
            };

            let (w13_amax, w13_denom, w2_amax, w2_denom) = if fmt == ExpertFormat::Nvfp4Block16 {
                let read_vec = |suf: &str| -> io::Result<Vec<f32>> {
                    let key = format!("{lp}.{suf}");
                    let sh = &idx.weight_map[&key];
                    shard_map[sh].read_f32_vec(&key)
                };
                (
                    read_vec("w13_weight_amax")?,
                    read_vec("w13_weight_outer_scale_denominator")?,
                    read_vec("w2_weight_amax")?,
                    read_vec("w2_weight_outer_scale_denominator")?,
                )
            } else {
                (Vec::new(), Vec::new(), Vec::new(), Vec::new())
            };

            layer_sources.push(LayerSource::FusedPerLayer {
                layer_prefix: lp,
                fmt,
                w13_order,
                w13_amax,
                w13_denom,
                w2_amax,
                w2_denom,
            });
        }
    }

    // NUMA 32-row block partition
    let inter_blocks = if let Some(ref s) = inter_blocks_arg {
        parse_blocks_csv(s, num_nodes, inter, "--inter-blocks")
    } else {
        assert_eq!(inter % num_nodes, 0, "inter={inter} not divisible by {num_nodes}; specify --inter-blocks");
        vec![(inter / num_nodes) / 32; num_nodes]
    };
    let hidden_blocks = if let Some(ref s) = hidden_blocks_arg {
        parse_blocks_csv(s, num_nodes, hidden, "--hidden-blocks")
    } else {
        assert_eq!(hidden % num_nodes, 0, "hidden={hidden} not divisible by {num_nodes}; specify --hidden-blocks");
        vec![(hidden / num_nodes) / 32; num_nodes]
    };

    let mut inter_off = vec![0usize; num_nodes + 1];
    let mut hidden_off = vec![0usize; num_nodes + 1];
    for n in 0..num_nodes {
        inter_off[n + 1] = inter_off[n] + inter_blocks[n] * 32;
        hidden_off[n + 1] = hidden_off[n] + hidden_blocks[n] * 32;
    }

    let use_v2 = !force_v1 && (is_fused || act_mode == "situ" || inter_blocks_arg.is_some() || hidden_blocks_arg.is_some());
    let (act_kind_u32, act_limit_hdr) = match act_mode.as_str() {
        "situ" => (2u32, situ_gate_cap),
        "clamped_swiglu" => (1u32, swiglu_limit),
        "swiglu" => (0u32, 0.0f32),
        other => panic!("Unsupported --act {other}"),
    };

    // Compute per-node, per-layer strides and file offsets
    for d in &out_dirs {
        fs::create_dir_all(d)?;
    }
    let mut out_paths = Vec::with_capacity(num_nodes);
    let mut out_files: Vec<Arc<File>> = Vec::with_capacity(num_nodes);
    let mut node_exts: Vec<XfwHeaderV2Ext> = Vec::with_capacity(num_nodes);
    let mut total_bytes_all_nodes: u64 = 0;
    let mut max_stride_node0: usize = 0;

    for n in 0..num_nodes {
        let i_n = inter_off[n + 1] - inter_off[n];
        let h_n = hidden_off[n + 1] - hidden_off[n];
        let mut ext = XfwHeaderV2Ext {
            act_up_cap: if act_mode == "situ" { situ_up_cap } else { 0.0 },
            inter_col_offset: inter_off[n] as u32,
            inter_per_node: i_n as u32,
            hidden_col_offset: hidden_off[n] as u32,
            hidden_per_node: h_n as u32,
            ..Default::default()
        };
        let align = if use_v2 { 4096usize } else { 64usize };
        let mut cur_file_off = XFW_HEADER_BYTES as u64;
        let mut max_stride = 0usize;
        let mut first_gu = 0usize;
        let mut first_dn = 0usize;

        for (l, src) in layer_sources.iter().enumerate() {
            let fmt = src.format();
            let meta = fmt.meta_bytes();
            let gu = i_n * fmt.gate_up_row_bytes(hidden);
            let dn = h_n * fmt.down_row_bytes(inter);
            let stride = (meta + gu + dn + (align - 1)) & !(align - 1);
            if l == 0 {
                first_gu = gu;
                first_dn = dn;
            }
            if stride > max_stride {
                max_stride = stride;
            }
            ext.layer_formats[l] = fmt.code();
            ext.layer_expert_stride[l] = stride as u32;
            ext.layer_gu_bytes[l] = gu as u32;
            ext.layer_dn_bytes[l] = dn as u32;
            ext.layer_file_offset[l] = cur_file_off;
            cur_file_off += (stride as u64) * (num_experts as u64);
        }
        if n == 0 {
            max_stride_node0 = max_stride;
        }
        let total_payload = cur_file_off - (XFW_HEADER_BYTES as u64);
        total_bytes_all_nodes += total_payload;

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
            act_kind: act_kind_u32,
            act_limit: act_limit_hdr,
            expert_stride: max_stride as u64,
            gu_bytes: first_gu as u64,
            dn_bytes: first_dn as u64,
            payload_offset: XFW_HEADER_BYTES as u64,
            total_payload_bytes: total_payload,
        };
        if use_v2 {
            write_xfw_header_v2(&mut f, &hdr, &ext)?;
        } else {
            write_xfw_header(&mut f, &hdr)?;
        }
        let full_len = (cur_file_off + 4095) & !4095;
        f.set_len(full_len)?;
        f.seek(SeekFrom::Start(0))?;
        out_paths.push(p.to_string_lossy().to_string());
        out_files.push(Arc::new(f));
        node_exts.push(ext);
    }

    println!(
        "[xflare_pack] format={} L={} E={} H={} I={} nodes={} total={:.2} GiB ({:.2} GiB/drive across {} dirs)",
        if use_v2 { "XFW2" } else { "XFW1" },
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        total_bytes_all_nodes as f64 / (1u64 << 30) as f64,
        total_bytes_all_nodes as f64 / ((out_dirs.len() as f64) * (1u64 << 30) as f64),
        out_dirs.len(),
    );

    let tasks: Vec<(usize, usize)> = (0..num_layers)
        .flat_map(|l| (0..num_experts).map(move |e| (l, e)))
        .collect();
    let total_tasks = tasks.len();
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let bytes_done = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let wm_arc = Arc::new(idx.weight_map);
    let shards_arc = Arc::new(shard_map);
    let sources_arc = Arc::new(layer_sources);
    let exts_arc = Arc::new(node_exts);
    let inter_off_arc = Arc::new(inter_off);
    let hidden_off_arc = Arc::new(hidden_off);
    let out_files_arc = Arc::new(out_files);
    let err_slot: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));

    let max_node_stride = exts_arc
        .iter()
        .flat_map(|ex| ex.layer_expert_stride[..num_layers].iter().copied())
        .max()
        .unwrap_or(4096) as usize;

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks_ref = tasks.clone();
        let next_ref = Arc::clone(&next_idx);
        let done_ref = Arc::clone(&done_cnt);
        let bytes_ref = Arc::clone(&bytes_done);
        let wm_ref = Arc::clone(&wm_arc);
        let shards_ref = Arc::clone(&shards_arc);
        let src_ref = Arc::clone(&sources_arc);
        let exts_ref = Arc::clone(&exts_arc);
        let i_off_ref = Arc::clone(&inter_off_arc);
        let h_off_ref = Arc::clone(&hidden_off_arc);
        let out_ref = Arc::clone(&out_files_arc);
        let err_ref = Arc::clone(&err_slot);

        handles.push(thread::spawn(move || {
            let mut w13_w: Vec<u8> = Vec::new();
            let mut w13_s: Vec<u8> = Vec::new();
            let mut w1_w: Vec<u8> = Vec::new();
            let mut w1_s: Vec<u8> = Vec::new();
            let mut w3_w: Vec<u8> = Vec::new();
            let mut w3_s: Vec<u8> = Vec::new();
            let mut w2_w: Vec<u8> = Vec::new();
            let mut w2_s: Vec<u8> = Vec::new();
            let mut node_buf = vec![0u8; max_node_stride];

            let h_b32 = hidden / 32;
            let h_b16 = hidden / 16;
            let i_b32 = inter / 32;
            let i_b16 = inter / 16;

            loop {
                if err_ref.lock().unwrap().is_some() {
                    return;
                }
                let ti = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ti >= total_tasks {
                    return;
                }
                let (l, e) = tasks_ref[ti];
                let layer_src = &src_ref[l];
                let fmt = layer_src.format();
                let mut nv_meta = Nvfp4ExpertMeta::default();

                let read_res: io::Result<()> = match layer_src {
                    LayerSource::SplitPerExpertMxfp4 { layer_prefix } => {
                        w1_w.resize(inter * (hidden / 2), 0);
                        w1_s.resize(inter * h_b32, 0);
                        w3_w.resize(inter * (hidden / 2), 0);
                        w3_s.resize(inter * h_b32, 0);
                        w2_w.resize(hidden * (inter / 2), 0);
                        w2_s.resize(hidden * i_b32, 0);
                        let pref = format!("{layer_prefix}.{e}");
                        let read_one = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                            let key = format!("{pref}.{suf}");
                            shards_ref[&wm_ref[&key]].read_tensor_into(&key, dst)
                        };
                        read_one("w1.weight", &mut w1_w)
                            .and_then(|_| read_one("w1.scale", &mut w1_s))
                            .and_then(|_| read_one("w3.weight", &mut w3_w))
                            .and_then(|_| read_one("w3.scale", &mut w3_s))
                            .and_then(|_| read_one("w2.weight", &mut w2_w))
                            .and_then(|_| read_one("w2.scale", &mut w2_s))
                    }
                    LayerSource::FusedPerLayer {
                        layer_prefix,
                        fmt,
                        w13_amax,
                        w13_denom,
                        w2_amax,
                        w2_denom,
                        ..
                    } => {
                        match fmt {
                            ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                                w13_w.resize((2 * inter) * (hidden / 2), 0);
                                w13_s.resize((2 * inter) * h_b16, 0);
                                w2_w.resize(hidden * (inter / 2), 0);
                                w2_s.resize(hidden * i_b16, 0);
                                let a13 = w13_amax[e];
                                let d13 = w13_denom[if w13_denom.len() == 1 { 0 } else { e }];
                                let a2 = w2_amax[e];
                                let d2 = w2_denom[if w2_denom.len() == 1 { 0 } else { e }];
                                nv_meta = Nvfp4ExpertMeta {
                                    w13_amax: a13,
                                    w13_denom: d13,
                                    w2_amax: a2,
                                    w2_denom: d2,
                                    scale_gu: a13 / d13,
                                    scale_dn: a2 / d2,
                                    scale_up: 0.0,
                                    _pad: [0; 9],
                                };
                            }
                            ExpertFormat::Mxfp8Block32 => {
                                w13_w.resize((2 * inter) * hidden, 0);
                                w13_s.resize((2 * inter) * h_b32, 0);
                                w2_w.resize(hidden * inter, 0);
                                w2_s.resize(hidden * i_b32, 0);
                            }
                            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                                w13_w.resize((2 * inter) * (hidden / 2), 0);
                                w13_s.resize((2 * inter) * h_b32, 0);
                                w2_w.resize(hidden * (inter / 2), 0);
                                w2_s.resize(hidden * i_b32, 0);
                            }
                        }
                        let read_slice = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                            let key = format!("{layer_prefix}.{suf}");
                            shards_ref[&wm_ref[&key]].read_expert_slice_into(&key, e, num_experts, dst)
                        };
                        read_slice("w13_weight", &mut w13_w)
                            .and_then(|_| read_slice("w13_weight_scale", &mut w13_s))
                            .and_then(|_| read_slice("w2_weight", &mut w2_w))
                            .and_then(|_| read_slice("w2_weight_scale", &mut w2_s))
                    }
                };

                if let Err(err) = read_res {
                    *err_ref.lock().unwrap() = Some(err);
                    return;
                }

                let mut expert_total_written = 0u64;
                for n in 0..num_nodes {
                    let ext = &exts_ref[n];
                    let stride = ext.layer_expert_stride[l] as usize;
                    let gu_bytes = ext.layer_gu_bytes[l] as usize;
                    let meta_bytes = fmt.meta_bytes();
                    let gu_rb = fmt.gate_up_row_bytes(hidden);
                    let dn_rb = fmt.down_row_bytes(inter);
                    let i_r0 = i_off_ref[n];
                    let i_n = i_off_ref[n + 1] - i_r0;
                    let h_r0 = h_off_ref[n];
                    let h_n = h_off_ref[n + 1] - h_r0;

                    node_buf[..stride].fill(0);
                    if fmt == ExpertFormat::Nvfp4Block16 {
                        let meta_src = unsafe {
                            std::slice::from_raw_parts(
                                &nv_meta as *const Nvfp4ExpertMeta as *const u8,
                                std::mem::size_of::<Nvfp4ExpertMeta>(),
                            )
                        };
                        node_buf[..meta_bytes].copy_from_slice(meta_src);
                    }

                    // Pack Gate + Up rows for node `n`
                    for r in 0..i_n {
                        let gr = i_r0 + r;
                        let dst_row = &mut node_buf[meta_bytes + r * gu_rb..meta_bytes + (r + 1) * gu_rb];
                        match layer_src {
                            LayerSource::SplitPerExpertMxfp4 { .. } => {
                                dst_row[0..h_b32].copy_from_slice(&w1_s[gr * h_b32..(gr + 1) * h_b32]);
                                dst_row[h_b32..2 * h_b32].copy_from_slice(&w3_s[gr * h_b32..(gr + 1) * h_b32]);
                                let dst_w = &mut dst_row[2 * h_b32..];
                                let src_g = &w1_w[gr * (hidden / 2)..(gr + 1) * (hidden / 2)];
                                let src_u = &w3_w[gr * (hidden / 2)..(gr + 1) * (hidden / 2)];
                                for b in 0..h_b32 {
                                    dst_w[b * 32..b * 32 + 16].copy_from_slice(&src_g[b * 16..b * 16 + 16]);
                                    dst_w[b * 32 + 16..b * 32 + 32].copy_from_slice(&src_u[b * 16..b * 16 + 16]);
                                }
                            }
                            LayerSource::FusedPerLayer { w13_order, .. } => {
                                let (g_idx, u_idx) = match w13_order {
                                    W13RowOrder::Interleaved => (2 * gr, 2 * gr + 1),
                                    W13RowOrder::ConcatGateUp => (gr, inter + gr),
                                };
                                match fmt {
                                    ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                                        dst_row[0..h_b16].copy_from_slice(&w13_s[g_idx * h_b16..(g_idx + 1) * h_b16]);
                                        dst_row[h_b16..2 * h_b16].copy_from_slice(&w13_s[u_idx * h_b16..(u_idx + 1) * h_b16]);
                                        let dst_w = &mut dst_row[2 * h_b16..];
                                        let src_g = &w13_w[g_idx * (hidden / 2)..(g_idx + 1) * (hidden / 2)];
                                        let src_u = &w13_w[u_idx * (hidden / 2)..(u_idx + 1) * (hidden / 2)];
                                        for b in 0..h_b32 {
                                            dst_w[b * 32..b * 32 + 16].copy_from_slice(&src_g[b * 16..b * 16 + 16]);
                                            dst_w[b * 32 + 16..b * 32 + 32].copy_from_slice(&src_u[b * 16..b * 16 + 16]);
                                        }
                                    }
                                    ExpertFormat::Mxfp8Block32 => {
                                        dst_row[0..h_b32].copy_from_slice(&w13_s[g_idx * h_b32..(g_idx + 1) * h_b32]);
                                        dst_row[h_b32..2 * h_b32].copy_from_slice(&w13_s[u_idx * h_b32..(u_idx + 1) * h_b32]);
                                        let dst_w = &mut dst_row[2 * h_b32..];
                                        let src_g = &w13_w[g_idx * hidden..(g_idx + 1) * hidden];
                                        let src_u = &w13_w[u_idx * hidden..(u_idx + 1) * hidden];
                                        for b in 0..h_b32 {
                                            dst_w[b * 64..b * 64 + 32].copy_from_slice(&src_g[b * 32..b * 32 + 32]);
                                            dst_w[b * 64 + 32..b * 64 + 64].copy_from_slice(&src_u[b * 32..b * 32 + 32]);
                                        }
                                    }
                                    ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                                        dst_row[0..h_b32].copy_from_slice(&w13_s[g_idx * h_b32..(g_idx + 1) * h_b32]);
                                        dst_row[h_b32..2 * h_b32].copy_from_slice(&w13_s[u_idx * h_b32..(u_idx + 1) * h_b32]);
                                        let dst_w = &mut dst_row[2 * h_b32..];
                                        let src_g = &w13_w[g_idx * (hidden / 2)..(g_idx + 1) * (hidden / 2)];
                                        let src_u = &w13_w[u_idx * (hidden / 2)..(u_idx + 1) * (hidden / 2)];
                                        for b in 0..h_b32 {
                                            dst_w[b * 32..b * 32 + 16].copy_from_slice(&src_g[b * 16..b * 16 + 16]);
                                            dst_w[b * 32 + 16..b * 32 + 32].copy_from_slice(&src_u[b * 16..b * 16 + 16]);
                                        }
                                    }
                                }
                            }
                        }
                    }

                    // Pack Down rows for node `n`
                    let dn_base = meta_bytes + gu_bytes;
                    for r in 0..h_n {
                        let gr = h_r0 + r;
                        let dst_row = &mut node_buf[dn_base + r * dn_rb..dn_base + (r + 1) * dn_rb];
                        match fmt {
                            ExpertFormat::Mxfp4Block32 | ExpertFormat::Mxfp4Scale2b => {
                                dst_row[0..i_b32].copy_from_slice(&w2_s[gr * i_b32..(gr + 1) * i_b32]);
                                dst_row[i_b32..i_b32 + inter / 2]
                                    .copy_from_slice(&w2_w[gr * (inter / 2)..(gr + 1) * (inter / 2)]);
                            }
                            ExpertFormat::Nvfp4Block16 | ExpertFormat::Nvfp4B12xBlock16 => {
                                dst_row[0..i_b16].copy_from_slice(&w2_s[gr * i_b16..(gr + 1) * i_b16]);
                                dst_row[i_b16..i_b16 + inter / 2]
                                    .copy_from_slice(&w2_w[gr * (inter / 2)..(gr + 1) * (inter / 2)]);
                            }
                            ExpertFormat::Mxfp8Block32 => {
                                dst_row[0..i_b32].copy_from_slice(&w2_s[gr * i_b32..(gr + 1) * i_b32]);
                                dst_row[i_b32..i_b32 + inter]
                                    .copy_from_slice(&w2_w[gr * inter..(gr + 1) * inter]);
                            }
                        }
                    }

                    let file_off = ext.layer_file_offset[l] + (e as u64) * (stride as u64);
                    let fd = out_ref[n].as_raw_fd();
                    let mut written = 0usize;
                    while written < stride {
                        let rc = unsafe {
                            libc::pwrite(
                                fd,
                                node_buf.as_ptr().add(written) as *const libc::c_void,
                                stride - written,
                                (file_off + written as u64) as i64,
                            )
                        };
                        if rc < 0 {
                            let err = io::Error::last_os_error();
                            if err.kind() == io::ErrorKind::Interrupted {
                                continue;
                            }
                            *err_ref.lock().unwrap() = Some(err);
                            return;
                        }
                        written += rc as usize;
                    }
                    expert_total_written += stride as u64;
                }

                let acc_b = bytes_ref.fetch_add(expert_total_written, std::sync::atomic::Ordering::Relaxed) + expert_total_written;
                let c = done_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if c % 1024 == 0 || c == total_tasks {
                    let dt = t0.elapsed().as_secs_f64();
                    let gb = (acc_b as f64) / 1e9;
                    println!("[xflare_pack] {c}/{total_tasks} experts packed ({gb:.1} GB in {dt:.1}s, {:.2} GB/s)", gb / dt);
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

    let fmt_names: Vec<String> = sources_arc
        .iter()
        .map(|s| match s.format() {
            ExpertFormat::Mxfp4Block32 => "mxfp4".to_string(),
            ExpertFormat::Mxfp4Scale2b => "mxfp4_s2b".to_string(),
            ExpertFormat::Nvfp4Block16 => "nvfp4".to_string(),
            ExpertFormat::Mxfp8Block32 => "mxfp8".to_string(),
            ExpertFormat::Nvfp4B12xBlock16 => "b12x_nvfp4".to_string(),
        })
        .collect();

    let manifest = XfwPoolManifest {
        format: if use_v2 { "XFW2".to_string() } else { "XFW1".to_string() },
        model_name: model_dir.file_name().unwrap_or_default().to_string_lossy().to_string(),
        source_checkpoint: model_dir.to_string_lossy().to_string(),
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        act_kind: act_mode.clone(),
        act_limit: act_limit_hdr,
        act_up_cap: if act_mode == "situ" { situ_up_cap } else { 0.0 },
        expert_stride: max_stride_node0,
        layer_formats: fmt_names,
        inter_blocks_per_node: inter_blocks,
        hidden_blocks_per_node: hidden_blocks,
        shard_files: out_paths,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap();
    for d in &out_dirs {
        fs::write(d.join("manifest.json"), &manifest_json)?;
    }
    println!(
        "[xflare_pack] DONE in {:.2}s -> manifest written to {:?}",
        t0.elapsed().as_secs_f64(),
        out_dirs[0].join("manifest.json")
    );
    Ok(())
}
