//! Lossless safetensors -> XFW (v1/v2) and `TP=2` multi-rank weight pool packer.

use crate::xfw::{
    self, MAX_XFW_LAYERS, XFW_HEADER_BYTES, XFW_MAGIC, XFW_TP_FORMAT, XFW_VERSION, XFW_VERSION_V2,
    XfwHeader, XfwHeaderV2Ext, XfwPoolManifest, XfwTpPoolManifest, write_xfw_header,
    write_xfw_header_v2,
};
use crate::{ExpertFormat, Nvfp4ExpertMeta};
use serde::Deserialize;
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

/// Configuration for [`pack_checkpoint`].
#[derive(Clone, Debug)]
pub struct PackConfig {
    pub model_dir: PathBuf,
    pub out_dirs: Vec<PathBuf>,
    pub layer_offset: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hidden: usize,
    pub inter: usize,
    pub tp_size: usize,
    pub num_nodes: usize,
    pub workers: usize,
    pub act_mode: String,
    pub swiglu_limit: f32,
    pub situ_gate_cap: f32,
    pub situ_up_cap: f32,
    pub inter_blocks: Option<Vec<usize>>,
    pub hidden_blocks: Option<Vec<usize>>,
    pub w13_layout: Option<String>,
    pub force_v1: bool,
}

impl Default for PackConfig {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            out_dirs: Vec::new(),
            layer_offset: 0,
            num_layers: 0,
            num_experts: 0,
            hidden: 0,
            inter: 0,
            tp_size: 1,
            num_nodes: 8,
            workers: 16,
            act_mode: String::new(),
            swiglu_limit: 10.0,
            situ_gate_cap: 4.0,
            situ_up_cap: 25.0,
            inter_blocks: None,
            hidden_blocks: None,
            w13_layout: None,
            force_v1: false,
        }
    }
}

/// Parses a comma-separated list of 32-row NUMA block counts matching `expected_nodes` and `total_rows`.
pub fn parse_blocks_csv(
    s: &str,
    expected_nodes: usize,
    total_rows: usize,
    label: &str,
) -> io::Result<Vec<usize>> {
    let mut blks = Vec::new();
    for tok in s.split(',') {
        let v = tok.trim().parse::<usize>().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid integer in {label}: {tok:?} ({e})"),
            )
        })?;
        blks.push(v);
    }
    if blks.len() != expected_nodes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} must have {expected_nodes} entries, got {}", blks.len()),
        ));
    }
    let sum_rows: usize = blks.iter().map(|b| b * 32).sum();
    if sum_rows != total_rows {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{label} 32-row blocks sum to {sum_rows}, expected {total_rows}"),
        ));
    }
    Ok(blks)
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
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "Unexpected EOF in safetensors pread",
                ));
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

    fn read_expert_slice_into(
        &self,
        name: &str,
        expert_idx: usize,
        num_experts: usize,
        dst: &mut [u8],
    ) -> io::Result<()> {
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
                format!(
                    "Slice size mismatch for {name}[{expert_idx}]: expected {} B, got {} B",
                    dst.len(),
                    slice_bytes
                ),
            ));
        }
        let off = self.data_start + entry.data_offsets[0] + (expert_idx * slice_bytes) as u64;
        self.pread_exact(off, dst)
    }

    fn read_f32_vec(&self, name: &str) -> io::Result<Vec<f32>> {
        let entry = self.entry(name)?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if nbytes % 4 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("{name} not F32 byte multiple"),
            ));
        }
        let mut raw = vec![0u8; nbytes];
        self.pread_exact(self.data_start + entry.data_offsets[0], &mut raw)?;
        Ok(raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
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

struct ExpertRawBuffers {
    w13_w: Vec<u8>,
    w13_s: Vec<u8>,
    w1_w: Vec<u8>,
    w1_s: Vec<u8>,
    w3_w: Vec<u8>,
    w3_s: Vec<u8>,
    w2_w: Vec<u8>,
    w2_s: Vec<u8>,
    nv_meta: Nvfp4ExpertMeta,
}

impl ExpertRawBuffers {
    fn new() -> Self {
        Self {
            w13_w: Vec::new(),
            w13_s: Vec::new(),
            w1_w: Vec::new(),
            w1_s: Vec::new(),
            w3_w: Vec::new(),
            w3_s: Vec::new(),
            w2_w: Vec::new(),
            w2_s: Vec::new(),
            nv_meta: Nvfp4ExpertMeta::default(),
        }
    }

    fn load_expert(
        &mut self,
        layer_src: &LayerSource,
        expert_idx: usize,
        num_experts: usize,
        hidden: usize,
        full_inter: usize,
        wm: &HashMap<String, String>,
        shards: &HashMap<String, Arc<ShardFile>>,
    ) -> io::Result<()> {
        let h_b32 = hidden / 32;
        let h_b16 = hidden / 16;
        let i_b32 = full_inter / 32;
        let i_b16 = full_inter / 16;
        self.nv_meta = Nvfp4ExpertMeta::default();

        match layer_src {
            LayerSource::SplitPerExpertMxfp4 { layer_prefix } => {
                self.w1_w.resize(full_inter * (hidden / 2), 0);
                self.w1_s.resize(full_inter * h_b32, 0);
                self.w3_w.resize(full_inter * (hidden / 2), 0);
                self.w3_s.resize(full_inter * h_b32, 0);
                self.w2_w.resize(hidden * (full_inter / 2), 0);
                self.w2_s.resize(hidden * i_b32, 0);
                let pref = format!("{layer_prefix}.{expert_idx}");
                let read_one = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                    let key = format!("{pref}.{suf}");
                    let shard_name = wm.get(&key).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Missing weight_map key {key}"))
                    })?;
                    shards[shard_name].read_tensor_into(&key, dst)
                };
                read_one("w1.weight", &mut self.w1_w)?;
                read_one("w1.scale", &mut self.w1_s)?;
                read_one("w3.weight", &mut self.w3_w)?;
                read_one("w3.scale", &mut self.w3_s)?;
                read_one("w2.weight", &mut self.w2_w)?;
                read_one("w2.scale", &mut self.w2_s)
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
                    ExpertFormat::Nvfp4Block16 => {
                        self.w13_w.resize((2 * full_inter) * (hidden / 2), 0);
                        self.w13_s.resize((2 * full_inter) * h_b16, 0);
                        self.w2_w.resize(hidden * (full_inter / 2), 0);
                        self.w2_s.resize(hidden * i_b16, 0);
                        let a13 = w13_amax[expert_idx];
                        let d13 = w13_denom[if w13_denom.len() == 1 { 0 } else { expert_idx }];
                        let a2 = w2_amax[expert_idx];
                        let d2 = w2_denom[if w2_denom.len() == 1 { 0 } else { expert_idx }];
                        self.nv_meta = Nvfp4ExpertMeta {
                            w13_amax: a13,
                            w13_denom: d13,
                            w2_amax: a2,
                            w2_denom: d2,
                            scale_gu: a13 / d13,
                            scale_dn: a2 / d2,
                            _pad: [0; 10],
                        };
                    }
                    ExpertFormat::Mxfp8Block32 => {
                        self.w13_w.resize((2 * full_inter) * hidden, 0);
                        self.w13_s.resize((2 * full_inter) * h_b32, 0);
                        self.w2_w.resize(hidden * full_inter, 0);
                        self.w2_s.resize(hidden * i_b32, 0);
                    }
                    ExpertFormat::Mxfp4Block32 => {
                        self.w13_w.resize((2 * full_inter) * (hidden / 2), 0);
                        self.w13_s.resize((2 * full_inter) * h_b32, 0);
                        self.w2_w.resize(hidden * (full_inter / 2), 0);
                        self.w2_s.resize(hidden * i_b32, 0);
                    }
                }
                let read_slice = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                    let key = format!("{layer_prefix}.{suf}");
                    let shard_name = wm.get(&key).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Missing weight_map key {key}"))
                    })?;
                    shards[shard_name].read_expert_slice_into(&key, expert_idx, num_experts, dst)
                };
                read_slice("w13_weight", &mut self.w13_w)?;
                read_slice("w13_weight_scale", &mut self.w13_s)?;
                read_slice("w2_weight", &mut self.w2_w)?;
                read_slice("w2_weight_scale", &mut self.w2_s)
            }
        }
    }
}

struct NodeShardTarget {
    rank: usize,
    ext: XfwHeaderV2Ext,
    file: Arc<File>,
    i_r0: usize,
    i_n: usize,
    h_r0: usize,
    h_n: usize,
}

fn discover_prefix(wm: &HashMap<String, String>) -> io::Result<(bool, String)> {
    for k in wm.keys() {
        if let Some(pref) = k.strip_suffix("layers.0.ffn.experts.0.w1.weight") {
            return Ok((false, pref.to_string()));
        }
        if let Some(pref) = k.strip_suffix("layers.0.mlp.experts.w13_weight") {
            return Ok((true, pref.to_string()));
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidData,
        "Could not auto-discover routed expert tensor prefix in model.safetensors.index.json",
    ))
}

struct ResolvedGeom {
    num_layers: usize,
    num_experts: usize,
    hidden: usize,
    full_inter: usize,
    act_mode: String,
}

fn resolve_geom_from_config(cfg: &PackConfig) -> io::Result<ResolvedGeom> {
    let mut num_layers = cfg.num_layers;
    let mut num_experts = cfg.num_experts;
    let mut hidden = cfg.hidden;
    let mut full_inter = cfg.inter;
    let mut act_mode = cfg.act_mode.clone();

    let cfg_path = cfg.model_dir.join("config.json");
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
            if full_inter == 0 {
                full_inter = tc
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

    if num_layers == 0 || num_layers > MAX_XFW_LAYERS {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid num_layers={num_layers} (max {MAX_XFW_LAYERS})"),
        ));
    }
    if num_experts == 0 || hidden == 0 || hidden % 32 != 0 || full_inter == 0 || full_inter % 32 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid MoE geometry: E={num_experts} H={hidden} I={full_inter}"),
        ));
    }

    Ok(ResolvedGeom { num_layers, num_experts, hidden, full_inter, act_mode })
}

fn resolve_block_partition(
    explicit: Option<&Vec<usize>>,
    num_nodes: usize,
    total_rows: usize,
    label: &str,
) -> io::Result<(Vec<usize>, Vec<usize>)> {
    let blocks = if let Some(b) = explicit {
        if b.len() != num_nodes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label} must have {num_nodes} entries, got {}", b.len()),
            ));
        }
        let sum_rows: usize = b.iter().map(|v| v * 32).sum();
        if sum_rows != total_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label} 32-row blocks sum to {sum_rows}, expected {total_rows}"),
            ));
        }
        b.clone()
    } else {
        if total_rows % num_nodes != 0 || (total_rows / num_nodes) % 32 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("{label}={total_rows} cannot evenly split into {num_nodes} 32-row NUMA shards"),
            ));
        }
        vec![(total_rows / num_nodes) / 32; num_nodes]
    };

    let mut offsets = vec![0usize; num_nodes + 1];
    for n in 0..num_nodes {
        offsets[n + 1] = offsets[n] + blocks[n] * 32;
    }
    Ok((blocks, offsets))
}

fn open_needed_shards(
    model_dir: &Path,
    idx: &SafetensorsIndex,
    is_fused: bool,
    base_prefix: &str,
    layer_offset: usize,
    num_layers: usize,
    num_experts: usize,
) -> io::Result<HashMap<String, Arc<ShardFile>>> {
    let mut needed = HashSet::new();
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
                    needed.insert(sh.clone());
                }
            }
        } else {
            for e in 0..num_experts {
                for suf in &["w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"] {
                    let k = format!("{base_prefix}layers.{l}.ffn.experts.{e}.{suf}");
                    let sh = idx.weight_map.get(&k).ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound, format!("Key {k} missing from index"))
                    })?;
                    needed.insert(sh.clone());
                }
            }
        }
    }

    let mut shard_map = HashMap::with_capacity(needed.len());
    for sh_name in needed {
        shard_map.insert(sh_name.clone(), Arc::new(ShardFile::open(&model_dir.join(&sh_name))?));
    }
    Ok(shard_map)
}

fn discover_layer_sources(
    idx: &SafetensorsIndex,
    shard_map: &HashMap<String, Arc<ShardFile>>,
    is_fused: bool,
    base_prefix: &str,
    layer_offset: usize,
    num_layers: usize,
    num_experts: usize,
    hidden: usize,
    full_inter: usize,
    w13_order: W13RowOrder,
) -> io::Result<Vec<LayerSource>> {
    let mut layer_sources = Vec::with_capacity(num_layers);
    for l_local in 0..num_layers {
        let l = layer_offset + l_local;
        if !is_fused {
            layer_sources.push(LayerSource::SplitPerExpertMxfp4 {
                layer_prefix: format!("{base_prefix}layers.{l}.ffn.experts"),
            });
            continue;
        }
        let lp = format!("{base_prefix}layers.{l}.mlp.experts");
        let k_w13 = format!("{lp}.w13_weight");
        let k_s13 = format!("{lp}.w13_weight_scale");
        let e_w13 = shard_map[&idx.weight_map[&k_w13]].entry(&k_w13)?;
        let e_s13 = shard_map[&idx.weight_map[&k_s13]].entry(&k_s13)?;
        let has_amax = idx.weight_map.contains_key(&format!("{lp}.w13_weight_amax"));

        let fmt = if has_amax
            && e_w13.shape == vec![num_experts, 2 * full_inter, hidden / 2]
            && e_s13.shape == vec![num_experts, 2 * full_inter, hidden / 16]
        {
            ExpertFormat::Nvfp4Block16
        } else if e_w13.shape == vec![num_experts, 2 * full_inter, hidden]
            && e_s13.shape == vec![num_experts, 2 * full_inter, hidden / 32]
        {
            ExpertFormat::Mxfp8Block32
        } else if e_w13.shape == vec![num_experts, 2 * full_inter, hidden / 2]
            && e_s13.shape == vec![num_experts, 2 * full_inter, hidden / 32]
        {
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
                let sh = idx.weight_map.get(&key).ok_or_else(|| {
                    io::Error::new(io::ErrorKind::NotFound, format!("Missing key {key}"))
                })?;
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
    Ok(layer_sources)
}

#[inline]
fn interleave_packed_pair(dst_w: &mut [u8], src_g: &[u8], src_u: &[u8], blocks: usize, half_bytes: usize) {
    let full_bytes = half_bytes * 2;
    for b in 0..blocks {
        dst_w[b * full_bytes..b * full_bytes + half_bytes]
            .copy_from_slice(&src_g[b * half_bytes..b * half_bytes + half_bytes]);
        dst_w[b * full_bytes + half_bytes..b * full_bytes + full_bytes]
            .copy_from_slice(&src_u[b * half_bytes..b * half_bytes + half_bytes]);
    }
}

fn pack_expert_node_slice(
    layer_src: &LayerSource,
    raw: &ExpertRawBuffers,
    target: &NodeShardTarget,
    layer_idx: usize,
    hidden: usize,
    full_inter: usize,
    local_inter: usize,
    node_buf: &mut [u8],
) -> usize {
    let fmt = layer_src.format();
    let stride = target.ext.layer_expert_stride[layer_idx] as usize;
    let gu_bytes = target.ext.layer_gu_bytes[layer_idx] as usize;
    let meta_bytes = fmt.meta_bytes();
    let gu_rb = fmt.gate_up_row_bytes(hidden);
    let local_dn_rb = fmt.down_row_bytes(local_inter);

    let h_b32 = hidden / 32;
    let h_b16 = hidden / 16;
    let full_i_b32 = full_inter / 32;
    let full_i_b16 = full_inter / 16;
    let local_i_b32 = local_inter / 32;
    let local_i_b16 = local_inter / 16;

    node_buf[..stride].fill(0);
    if fmt == ExpertFormat::Nvfp4Block16 {
        let meta_src = unsafe {
            std::slice::from_raw_parts(
                &raw.nv_meta as *const Nvfp4ExpertMeta as *const u8,
                std::mem::size_of::<Nvfp4ExpertMeta>(),
            )
        };
        node_buf[..meta_bytes].copy_from_slice(meta_src);
    }

    let global_i_r0 = target.rank * local_inter + target.i_r0;
    for r in 0..target.i_n {
        let gr_global = global_i_r0 + r;
        let dst_row = &mut node_buf[meta_bytes + r * gu_rb..meta_bytes + (r + 1) * gu_rb];
        match layer_src {
            LayerSource::SplitPerExpertMxfp4 { .. } => {
                dst_row[0..h_b32].copy_from_slice(&raw.w1_s[gr_global * h_b32..(gr_global + 1) * h_b32]);
                dst_row[h_b32..2 * h_b32]
                    .copy_from_slice(&raw.w3_s[gr_global * h_b32..(gr_global + 1) * h_b32]);
                interleave_packed_pair(
                    &mut dst_row[2 * h_b32..],
                    &raw.w1_w[gr_global * (hidden / 2)..(gr_global + 1) * (hidden / 2)],
                    &raw.w3_w[gr_global * (hidden / 2)..(gr_global + 1) * (hidden / 2)],
                    h_b32,
                    16,
                );
            }
            LayerSource::FusedPerLayer { w13_order, .. } => {
                let (g_idx, u_idx) = match w13_order {
                    W13RowOrder::Interleaved => (2 * gr_global, 2 * gr_global + 1),
                    W13RowOrder::ConcatGateUp => (gr_global, full_inter + gr_global),
                };
                match fmt {
                    ExpertFormat::Nvfp4Block16 => {
                        dst_row[0..h_b16].copy_from_slice(&raw.w13_s[g_idx * h_b16..(g_idx + 1) * h_b16]);
                        dst_row[h_b16..2 * h_b16]
                            .copy_from_slice(&raw.w13_s[u_idx * h_b16..(u_idx + 1) * h_b16]);
                        interleave_packed_pair(
                            &mut dst_row[2 * h_b16..],
                            &raw.w13_w[g_idx * (hidden / 2)..(g_idx + 1) * (hidden / 2)],
                            &raw.w13_w[u_idx * (hidden / 2)..(u_idx + 1) * (hidden / 2)],
                            h_b32,
                            16,
                        );
                    }
                    ExpertFormat::Mxfp8Block32 => {
                        dst_row[0..h_b32].copy_from_slice(&raw.w13_s[g_idx * h_b32..(g_idx + 1) * h_b32]);
                        dst_row[h_b32..2 * h_b32]
                            .copy_from_slice(&raw.w13_s[u_idx * h_b32..(u_idx + 1) * h_b32]);
                        interleave_packed_pair(
                            &mut dst_row[2 * h_b32..],
                            &raw.w13_w[g_idx * hidden..(g_idx + 1) * hidden],
                            &raw.w13_w[u_idx * hidden..(u_idx + 1) * hidden],
                            h_b32,
                            32,
                        );
                    }
                    ExpertFormat::Mxfp4Block32 => {
                        dst_row[0..h_b32].copy_from_slice(&raw.w13_s[g_idx * h_b32..(g_idx + 1) * h_b32]);
                        dst_row[h_b32..2 * h_b32]
                            .copy_from_slice(&raw.w13_s[u_idx * h_b32..(u_idx + 1) * h_b32]);
                        interleave_packed_pair(
                            &mut dst_row[2 * h_b32..],
                            &raw.w13_w[g_idx * (hidden / 2)..(g_idx + 1) * (hidden / 2)],
                            &raw.w13_w[u_idx * (hidden / 2)..(u_idx + 1) * (hidden / 2)],
                            h_b32,
                            16,
                        );
                    }
                }
            }
        }
    }

    let dn_base = meta_bytes + gu_bytes;
    for r in 0..target.h_n {
        let hr = target.h_r0 + r;
        let dst_row = &mut node_buf[dn_base + r * local_dn_rb..dn_base + (r + 1) * local_dn_rb];
        match fmt {
            ExpertFormat::Mxfp4Block32 => {
                let s_off = hr * full_i_b32 + target.rank * local_i_b32;
                let w_off = hr * (full_inter / 2) + target.rank * (local_inter / 2);
                dst_row[0..local_i_b32].copy_from_slice(&raw.w2_s[s_off..s_off + local_i_b32]);
                dst_row[local_i_b32..local_i_b32 + local_inter / 2]
                    .copy_from_slice(&raw.w2_w[w_off..w_off + local_inter / 2]);
            }
            ExpertFormat::Nvfp4Block16 => {
                let s_off = hr * full_i_b16 + target.rank * local_i_b16;
                let w_off = hr * (full_inter / 2) + target.rank * (local_inter / 2);
                dst_row[0..local_i_b16].copy_from_slice(&raw.w2_s[s_off..s_off + local_i_b16]);
                dst_row[local_i_b16..local_i_b16 + local_inter / 2]
                    .copy_from_slice(&raw.w2_w[w_off..w_off + local_inter / 2]);
            }
            ExpertFormat::Mxfp8Block32 => {
                let s_off = hr * full_i_b32 + target.rank * local_i_b32;
                let w_off = hr * full_inter + target.rank * local_inter;
                dst_row[0..local_i_b32].copy_from_slice(&raw.w2_s[s_off..s_off + local_i_b32]);
                dst_row[local_i_b32..local_i_b32 + local_inter]
                    .copy_from_slice(&raw.w2_w[w_off..w_off + local_inter]);
            }
        }
    }

    stride
}

fn pwrite_all(file: &File, file_off: u64, buf: &[u8]) -> io::Result<()> {
    let fd = file.as_raw_fd();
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
        written += rc as usize;
    }
    Ok(())
}

/// Pack a safetensors MoE checkpoint into XFW (v1/v2) shards for `tp_size == 1` or `tp_size > 1`.
pub fn pack_checkpoint(cfg: &PackConfig) -> io::Result<()> {
    if cfg.out_dirs.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "--out-dirs is required"));
    }
    if cfg.tp_size == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "tp_size must be >= 1"));
    }
    if cfg.num_nodes == 0 {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "num_nodes must be >= 1"));
    }
    let workers = cfg.workers.max(1);

    let mut geom = resolve_geom_from_config(cfg)?;
    if geom.full_inter % cfg.tp_size != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("inter={} not divisible by tp_size={}", geom.full_inter, cfg.tp_size),
        ));
    }
    let local_inter = geom.full_inter / cfg.tp_size;
    if local_inter == 0 || local_inter % 32 != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("local_inter={local_inter} must be a positive multiple of 32"),
        ));
    }

    let t0 = Instant::now();
    let idx_path = cfg.model_dir.join("model.safetensors.index.json");
    let idx: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    let (is_fused, base_prefix) = discover_prefix(&idx.weight_map)?;

    if geom.act_mode.is_empty() {
        geom.act_mode = if is_fused {
            "situ".to_string()
        } else if cfg.swiglu_limit > 0.0 {
            "clamped_swiglu".to_string()
        } else {
            "swiglu".to_string()
        };
    }

    let w13_order = match cfg.w13_layout.as_deref() {
        Some("concat_gate_up") => W13RowOrder::ConcatGateUp,
        Some("interleaved") => W13RowOrder::Interleaved,
        None => {
            if geom.act_mode == "situ" {
                W13RowOrder::Interleaved
            } else {
                W13RowOrder::ConcatGateUp
            }
        }
        Some(other) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unsupported --w13-layout {other}"),
            ));
        }
    };

    let (act_kind_u32, act_limit_hdr) = match geom.act_mode.as_str() {
        "situ" => (2u32, cfg.situ_gate_cap),
        "clamped_swiglu" => (1u32, cfg.swiglu_limit),
        "swiglu" => (0u32, 0.0f32),
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Unsupported --act {other}"),
            ));
        }
    };

    let shard_map = open_needed_shards(
        &cfg.model_dir,
        &idx,
        is_fused,
        &base_prefix,
        cfg.layer_offset,
        geom.num_layers,
        geom.num_experts,
    )?;
    println!(
        "[xflare_pack] Opened {} safetensors shards in {:.2}s (fused={is_fused}, act={}, tp={})",
        shard_map.len(),
        t0.elapsed().as_secs_f64(),
        geom.act_mode,
        cfg.tp_size,
    );

    let layer_sources = discover_layer_sources(
        &idx,
        &shard_map,
        is_fused,
        &base_prefix,
        cfg.layer_offset,
        geom.num_layers,
        geom.num_experts,
        geom.hidden,
        geom.full_inter,
        w13_order,
    )?;

    let (inter_blocks, inter_off) = resolve_block_partition(
        cfg.inter_blocks.as_ref(),
        cfg.num_nodes,
        local_inter,
        "--inter-blocks",
    )?;
    let (hidden_blocks, hidden_off) = resolve_block_partition(
        cfg.hidden_blocks.as_ref(),
        cfg.num_nodes,
        geom.hidden,
        "--hidden-blocks",
    )?;

    let use_v2 = !cfg.force_v1
        && (cfg.tp_size > 1
            || is_fused
            || geom.act_mode == "situ"
            || cfg.inter_blocks.is_some()
            || cfg.hidden_blocks.is_some());
    let align = if use_v2 { 4096usize } else { 64usize };
    let act_up_cap = if geom.act_mode == "situ" { cfg.situ_up_cap } else { 0.0 };

    for d in &cfg.out_dirs {
        fs::create_dir_all(d)?;
    }

    let mut targets: Vec<NodeShardTarget> = Vec::with_capacity(cfg.tp_size * cfg.num_nodes);
    let mut rank_shard_paths: Vec<Vec<String>> = vec![Vec::with_capacity(cfg.num_nodes); cfg.tp_size];
    let mut rank_max_stride_node0: Vec<usize> = vec![0usize; cfg.tp_size];
    let mut total_bytes_all_shards: u64 = 0;

    for r in 0..cfg.tp_size {
        if cfg.tp_size > 1 {
            fs::create_dir_all(cfg.out_dirs[0].join(format!("rank{r}")))?;
        }
        for n in 0..cfg.num_nodes {
            let i_n = inter_off[n + 1] - inter_off[n];
            let h_n = hidden_off[n + 1] - hidden_off[n];
            let mut ext = XfwHeaderV2Ext {
                act_up_cap,
                inter_col_offset: inter_off[n] as u32,
                inter_per_node: i_n as u32,
                hidden_col_offset: hidden_off[n] as u32,
                hidden_per_node: h_n as u32,
                ..Default::default()
            };
            let mut cur_file_off = XFW_HEADER_BYTES as u64;
            let mut max_stride = 0usize;
            let mut first_gu = 0usize;
            let mut first_dn = 0usize;

            for (l, src) in layer_sources.iter().enumerate() {
                let fmt = src.format();
                let meta = fmt.meta_bytes();
                let gu = i_n * fmt.gate_up_row_bytes(geom.hidden);
                let dn = h_n * fmt.down_row_bytes(local_inter);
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
                cur_file_off += (stride as u64) * (geom.num_experts as u64);
            }
            if n == 0 {
                rank_max_stride_node0[r] = max_stride;
            }
            let total_payload = cur_file_off - (XFW_HEADER_BYTES as u64);
            total_bytes_all_shards += total_payload;

            let (p, shard_manifest_entry) = if cfg.tp_size == 1 {
                if cfg.out_dirs.len() == 1 {
                    let fname = format!("node{n}.xfw");
                    (cfg.out_dirs[0].join(&fname), fname)
                } else {
                    let dir = &cfg.out_dirs[n % cfg.out_dirs.len()];
                    let abs_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.clone());
                    let p = abs_dir.join(format!("node{n}.xfw"));
                    let s = p.to_string_lossy().to_string();
                    (p, s)
                }
            } else {
                let rank_dir = cfg.out_dirs[0].join(format!("rank{r}"));
                if cfg.out_dirs.len() == 1 {
                    let fname = format!("node{n}.xfw");
                    (rank_dir.join(&fname), fname)
                } else {
                    let shard_idx = r * cfg.num_nodes + n;
                    let dir = &cfg.out_dirs[shard_idx % cfg.out_dirs.len()];
                    let r_sub = dir.join(format!("rank{r}"));
                    fs::create_dir_all(&r_sub)?;
                    let abs_r_sub = fs::canonicalize(&r_sub).unwrap_or(r_sub);
                    let p = abs_r_sub.join(format!("node{n}.xfw"));
                    let s = p.to_string_lossy().to_string();
                    (p, s)
                }
            };

            let mut f = fs::OpenOptions::new().create(true).write(true).truncate(true).open(&p)?;
            let hdr = XfwHeader {
                magic: XFW_MAGIC,
                version: if use_v2 { XFW_VERSION_V2 } else { XFW_VERSION },
                num_layers: geom.num_layers as u32,
                num_experts: geom.num_experts as u32,
                hidden: geom.hidden as u32,
                inter: local_inter as u32,
                num_nodes: cfg.num_nodes as u32,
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

            rank_shard_paths[r].push(shard_manifest_entry);
            targets.push(NodeShardTarget {
                rank: r,
                ext,
                file: Arc::new(f),
                i_r0: inter_off[n],
                i_n,
                h_r0: hidden_off[n],
                h_n,
            });
        }
    }

    println!(
        "[xflare_pack] format={} tp={} L={} E={} H={} full_I={} local_I={} nodes/rank={} total={:.2} GiB",
        if use_v2 { "XFW2" } else { "XFW1" },
        cfg.tp_size,
        geom.num_layers,
        geom.num_experts,
        geom.hidden,
        geom.full_inter,
        local_inter,
        cfg.num_nodes,
        total_bytes_all_shards as f64 / (1u64 << 30) as f64,
    );

    let max_node_stride = targets
        .iter()
        .flat_map(|t| t.ext.layer_expert_stride[..geom.num_layers].iter().copied())
        .max()
        .unwrap_or(4096) as usize;

    let tasks: Vec<(usize, usize)> = (0..geom.num_layers)
        .flat_map(|l| (0..geom.num_experts).map(move |e| (l, e)))
        .collect();
    let total_tasks = tasks.len();
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let bytes_done = Arc::new(std::sync::atomic::AtomicU64::new(0));
    let tasks_arc = Arc::new(tasks);
    let wm_arc = Arc::new(idx.weight_map);
    let shards_arc = Arc::new(shard_map);
    let sources_arc = Arc::new(layer_sources);
    let targets_arc = Arc::new(targets);
    let err_slot: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));

    let num_experts = geom.num_experts;
    let hidden = geom.hidden;
    let full_inter = geom.full_inter;

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks_ref = Arc::clone(&tasks_arc);
        let next_ref = Arc::clone(&next_idx);
        let done_ref = Arc::clone(&done_cnt);
        let bytes_ref = Arc::clone(&bytes_done);
        let wm_ref = Arc::clone(&wm_arc);
        let shards_ref = Arc::clone(&shards_arc);
        let src_ref = Arc::clone(&sources_arc);
        let targets_ref = Arc::clone(&targets_arc);
        let err_ref = Arc::clone(&err_slot);

        handles.push(thread::spawn(move || {
            let mut raw = ExpertRawBuffers::new();
            let mut node_buf = vec![0u8; max_node_stride];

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
                if let Err(err) = raw.load_expert(
                    layer_src,
                    e,
                    num_experts,
                    hidden,
                    full_inter,
                    &wm_ref,
                    &shards_ref,
                ) {
                    *err_ref.lock().unwrap() = Some(err);
                    return;
                }

                let mut expert_total_written = 0u64;
                for t in targets_ref.iter() {
                    let stride = pack_expert_node_slice(
                        layer_src,
                        &raw,
                        t,
                        l,
                        hidden,
                        full_inter,
                        local_inter,
                        &mut node_buf,
                    );
                    let file_off = t.ext.layer_file_offset[l] + (e as u64) * (stride as u64);
                    if let Err(err) = pwrite_all(&t.file, file_off, &node_buf[..stride]) {
                        *err_ref.lock().unwrap() = Some(err);
                        return;
                    }
                    expert_total_written += stride as u64;
                }

                let acc_b = bytes_ref.fetch_add(expert_total_written, std::sync::atomic::Ordering::Relaxed)
                    + expert_total_written;
                let c = done_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if c % 1024 == 0 || c == total_tasks {
                    let dt = t0.elapsed().as_secs_f64().max(1e-6);
                    let gb = (acc_b as f64) / 1e9;
                    println!(
                        "[xflare_pack] {c}/{total_tasks} experts packed ({gb:.1} GB in {dt:.1}s, {:.2} GB/s)",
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

    let fmt_names: Vec<String> = sources_arc
        .iter()
        .map(|s| match s.format() {
            ExpertFormat::Mxfp4Block32 => "mxfp4".to_string(),
            ExpertFormat::Nvfp4Block16 => "nvfp4".to_string(),
            ExpertFormat::Mxfp8Block32 => "mxfp8".to_string(),
        })
        .collect();
    let model_name = cfg.model_dir.file_name().unwrap_or_default().to_string_lossy().to_string();
    let source_checkpoint = cfg.model_dir.to_string_lossy().to_string();
    let pool_fmt_str = if use_v2 { "XFW2".to_string() } else { "XFW1".to_string() };

    if cfg.tp_size == 1 {
        let manifest = XfwPoolManifest {
            format: pool_fmt_str,
            model_name,
            source_checkpoint,
            num_layers: geom.num_layers,
            num_experts: geom.num_experts,
            hidden: geom.hidden,
            inter: local_inter,
            num_nodes: cfg.num_nodes,
            act_kind: geom.act_mode.clone(),
            act_limit: act_limit_hdr,
            act_up_cap,
            expert_stride: rank_max_stride_node0[0],
            layer_formats: fmt_names,
            inter_blocks_per_node: inter_blocks,
            hidden_blocks_per_node: hidden_blocks,
            shard_files: rank_shard_paths.swap_remove(0),
        };
        let manifest_json = serde_json::to_string_pretty(&manifest).unwrap();
        for d in &cfg.out_dirs {
            fs::write(d.join("manifest.json"), &manifest_json)?;
        }
        println!(
            "[xflare_pack] DONE in {:.2}s -> manifest written to {:?}",
            t0.elapsed().as_secs_f64(),
            cfg.out_dirs[0].join("manifest.json")
        );
    } else {
        let mut rank_manifest_rel = Vec::with_capacity(cfg.tp_size);
        for r in 0..cfg.tp_size {
            let manifest = XfwPoolManifest {
                format: pool_fmt_str.clone(),
                model_name: model_name.clone(),
                source_checkpoint: source_checkpoint.clone(),
                num_layers: geom.num_layers,
                num_experts: geom.num_experts,
                hidden: geom.hidden,
                inter: local_inter,
                num_nodes: cfg.num_nodes,
                act_kind: geom.act_mode.clone(),
                act_limit: act_limit_hdr,
                act_up_cap,
                expert_stride: rank_max_stride_node0[r],
                layer_formats: fmt_names.clone(),
                inter_blocks_per_node: inter_blocks.clone(),
                hidden_blocks_per_node: hidden_blocks.clone(),
                shard_files: std::mem::take(&mut rank_shard_paths[r]),
            };
            let rel = format!("rank{r}/manifest.json");
            let json = serde_json::to_string_pretty(&manifest).unwrap();
            fs::write(cfg.out_dirs[0].join(&rel), &json)?;
            rank_manifest_rel.push(rel);
        }
        let default_numa_nodes = xfw::default_numa_partition(cfg.tp_size * cfg.num_nodes, cfg.tp_size)?;
        let tp_manifest = XfwTpPoolManifest {
            format: XFW_TP_FORMAT.to_string(),
            model_name,
            source_checkpoint,
            tp_size: cfg.tp_size,
            num_layers: geom.num_layers,
            num_experts: geom.num_experts,
            hidden: geom.hidden,
            full_inter: geom.full_inter,
            local_inter,
            nodes_per_rank: cfg.num_nodes,
            act_kind: geom.act_mode,
            act_limit: act_limit_hdr,
            act_up_cap,
            rank_manifests: rank_manifest_rel,
            default_numa_nodes,
        };
        let tp_json = serde_json::to_string_pretty(&tp_manifest).unwrap();
        fs::write(cfg.out_dirs[0].join("manifest.json"), &tp_json)?;
        println!(
            "[xflare_pack] DONE in {:.2}s -> TP={tp_size} manifest written to {:?}",
            t0.elapsed().as_secs_f64(),
            cfg.out_dirs[0].join("manifest.json"),
            tp_size = cfg.tp_size,
        );
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stage;
    use crate::xfw::{self, PoolTierConfig, XfwPoolManifest, XfwTpPoolManifest};
    use crate::{CpuRoute, ExpertFormat, GatedAct, HostExpertEngine, MoeGeometry, NumaTopology};
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let d = std::env::temp_dir().join(format!("xflare-pack-test-{tag}-{nanos}"));
        fs::create_dir_all(&d).unwrap();
        d
    }

    struct TensorSpec<'a> {
        name: &'a str,
        dtype: &'a str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    fn write_safetensors_checkpoint(
        dir: &Path,
        num_layers: usize,
        num_experts: usize,
        hidden: usize,
        inter: usize,
        hidden_act: &str,
        tensors: &[TensorSpec<'_>],
    ) {
        let cfg_json = serde_json::json!({
            "hidden_size": hidden,
            "moe_intermediate_size": inter,
            "num_hidden_layers": num_layers,
            "n_routed_experts": num_experts,
            "hidden_act": hidden_act,
        });
        fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg_json).unwrap()).unwrap();

        let mut offset = 0usize;
        let mut header_map = serde_json::Map::new();
        let mut weight_map = BTreeMap::new();
        for t in tensors {
            let start = offset;
            let end = offset + t.bytes.len();
            offset = end;
            header_map.insert(
                t.name.to_string(),
                serde_json::json!({
                    "dtype": t.dtype,
                    "shape": t.shape,
                    "data_offsets": [start, end],
                }),
            );
            weight_map.insert(t.name.to_string(), "model-00001-of-00001.safetensors");
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
        let mut raw = Vec::with_capacity(8 + header_bytes.len() + offset);
        raw.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        raw.extend_from_slice(&header_bytes);
        for t in tensors {
            raw.extend_from_slice(&t.bytes);
        }
        fs::write(dir.join("model-00001-of-00001.safetensors"), raw).unwrap();

        let index_json = serde_json::json!({ "weight_map": weight_map });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string_pretty(&index_json).unwrap(),
        )
        .unwrap();
    }

    fn gen_bytes(seed: u64, len: usize, mask: u8, or_val: u8) -> Vec<u8> {
        let mut x = seed;
        let mut out = vec![0u8; len];
        for b in &mut out {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (((x >> 32) as u8) & mask) | or_val;
        }
        out
    }

    fn gen_f32_bytes(seed: u64, count: usize, val: f32) -> Vec<u8> {
        let _ = seed;
        let mut out = Vec::with_capacity(count * 4);
        for _ in 0..count {
            out.extend_from_slice(&val.to_le_bytes());
        }
        out
    }

    fn rel_l2(a: &[f32], b: &[f32]) -> f64 {
        let mut err = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = (x - y) as f64;
            err += d * d;
            ref_sq += (x as f64) * (x as f64);
        }
        (err / ref_sq.max(1e-30)).sqrt()
    }

    #[test]
    fn test_pack_tp1_regression_and_tp2_split_per_expert_parity() {
        let hidden = 256;
        let inter = 256;
        let num_layers = 2;
        let num_experts = 8;
        let root = make_temp_dir("split-mxfp4");
        let ckpt = root.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();

        let mut tensors = Vec::new();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        for l in 0..num_layers {
            for e in 0..num_experts {
                seed = seed.wrapping_add(17);
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w1.weight").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![inter, hidden / 2],
                    bytes: gen_bytes(seed + 1, inter * (hidden / 2), 0x77, 0x11),
                });
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w1.scale").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![inter, hidden / 32],
                    bytes: gen_bytes(seed + 2, inter * (hidden / 32), 0x07, 120),
                });
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w3.weight").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![inter, hidden / 2],
                    bytes: gen_bytes(seed + 3, inter * (hidden / 2), 0x77, 0x22),
                });
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w3.scale").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![inter, hidden / 32],
                    bytes: gen_bytes(seed + 4, inter * (hidden / 32), 0x07, 121),
                });
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w2.weight").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![hidden, inter / 2],
                    bytes: gen_bytes(seed + 5, hidden * (inter / 2), 0x77, 0x11),
                });
                tensors.push(TensorSpec {
                    name: Box::leak(format!("model.layers.{l}.ffn.experts.{e}.w2.scale").into_boxed_str()),
                    dtype: "U8",
                    shape: vec![hidden, inter / 32],
                    bytes: gen_bytes(seed + 6, hidden * (inter / 32), 0x07, 119),
                });
            }
        }
        write_safetensors_checkpoint(&ckpt, num_layers, num_experts, hidden, inter, "silu", &tensors);

        let host_nodes = NumaTopology::detect().num_nodes;
        let out_tp1 = root.join("pool-tp1");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![out_tp1.clone()],
            tp_size: 1,
            num_nodes: host_nodes,
            workers: 4,
            swiglu_limit: 7.0,
            ..Default::default()
        })
        .unwrap();

        let tp1_m: XfwPoolManifest =
            serde_json::from_str(&fs::read_to_string(out_tp1.join("manifest.json")).unwrap()).unwrap();
        assert_eq!(tp1_m.format, "XFW1");
        assert_eq!(tp1_m.inter, inter);
        assert_eq!(tp1_m.num_nodes, host_nodes);

        let out_tp2 = root.join("pool-tp2");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![out_tp2.clone()],
            tp_size: 2,
            num_nodes: 1,
            workers: 4,
            swiglu_limit: 7.0,
            ..Default::default()
        })
        .unwrap();

        let tp2_manifest_path = out_tp2.join("manifest.json");
        assert!(xfw::is_tp_pool_manifest(&tp2_manifest_path).unwrap());
        let tp2_m: XfwTpPoolManifest =
            serde_json::from_str(&fs::read_to_string(&tp2_manifest_path).unwrap()).unwrap();
        assert_eq!(tp2_m.format, "XFW_TP");
        assert_eq!(tp2_m.tp_size, 2);
        assert_eq!(tp2_m.full_inter, 256);
        assert_eq!(tp2_m.local_inter, 128);
        assert_eq!(tp2_m.nodes_per_rank, 1);
        assert_eq!(tp2_m.rank_manifests, vec!["rank0/manifest.json", "rank1/manifest.json"]);

        let r0_m: XfwPoolManifest = serde_json::from_str(
            &fs::read_to_string(out_tp2.join("rank0/manifest.json")).unwrap(),
        )
        .unwrap();
        let r1_m: XfwPoolManifest = serde_json::from_str(
            &fs::read_to_string(out_tp2.join("rank1/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(r0_m.format, "XFW2");
        assert_eq!(r1_m.format, "XFW2");
        assert_eq!(r0_m.inter, 128);
        assert_eq!(r1_m.inter, 128);

        let (_m1, mut eng1) = HostExpertEngine::from_xfw_pool_tiered(
            &out_tp1.join("manifest.json"),
            2,
            false,
            &PoolTierConfig::default(),
        )
        .unwrap();

        let host_topo = NumaTopology::detect();
        let n0 = [host_topo.node_ids[0]];
        let n1 = [host_topo.node_ids[1 % host_topo.num_nodes]];
        let (_m_r0, mut eng_r0) = HostExpertEngine::from_tp_pool_rank(
            &tp2_manifest_path, 0, 2, false, &PoolTierConfig::default(), Some(&n0[..]),
        )
        .unwrap();
        let (_m_r1, mut eng_r1) = HostExpertEngine::from_tp_pool_rank(
            &tp2_manifest_path, 1, 2, false, &PoolTierConfig::default(), Some(&n1[..]),
        )
        .unwrap();
        assert_eq!(eng_r0.active_node_ids(), &n0);
        assert_eq!(eng_r1.active_node_ids(), &n1);

        let num_tokens = 3;
        let x_mxfp8 = gen_bytes(0xCAFE, num_tokens * hidden, 0xBF, 0);
        let x_scales = vec![125u8; num_tokens * (hidden / 32)];
        let x_bf16: Vec<u16> = (0..num_tokens * hidden)
            .map(|i| crate::f32_to_bf16(((i % 19) as f32 - 9.0) * 0.0625))
            .collect();
        let routes = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 3, token_id: 0, flags: 0, weight: 0.6 },
            CpuRoute { expert_id: 1, token_id: 1, flags: 0, weight: 0.7 },
            CpuRoute { expert_id: 7, token_id: 2, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 10, token_id: 2, flags: 0, weight: 0.5 },
        ];

        let mut out_tp1_mxfp8 = vec![0.0f32; num_tokens * hidden];
        let mut out_r0_mxfp8 = vec![0.0f32; num_tokens * hidden];
        let mut out_r1_mxfp8 = vec![0.0f32; num_tokens * hidden];
        eng1.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut out_tp1_mxfp8);
        eng_r0.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut out_r0_mxfp8);
        eng_r1.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut out_r1_mxfp8);
        let sum_mxfp8: Vec<f32> = out_r0_mxfp8.iter().zip(&out_r1_mxfp8).map(|(a, b)| a + b).collect();
        assert!(rel_l2(&out_tp1_mxfp8, &sum_mxfp8) < 1e-5);

        let mut out_tp1_bf16 = vec![0.0f32; num_tokens * hidden];
        let mut out_r0_bf16 = vec![0.0f32; num_tokens * hidden];
        let mut out_r1_bf16 = vec![0.0f32; num_tokens * hidden];
        eng1.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_tp1_bf16);
        eng_r0.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_r0_bf16);
        eng_r1.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_r1_bf16);
        let sum_bf16: Vec<f32> = out_r0_bf16.iter().zip(&out_r1_bf16).map(|(a, b)| a + b).collect();
        assert!(rel_l2(&out_tp1_bf16, &sum_bf16) < 1e-5);

        // Stage b12x repack <-> unpack bit-exact roundtrip on TP=2 rank shard
        let geom_r0 = MoeGeometry {
            hidden,
            inter: 128,
            num_experts,
            act: GatedAct::ClampedSwiGlu { limit: 7.0 },
        };
        let layout = stage::StageSlabLayout::for_format(geom_r0, ExpertFormat::Mxfp4Block32, 1);
        let mut slab = vec![0u8; layout.slab_bytes + 64];
        let aligned_off = (64 - ((slab.as_ptr() as usize) & 63)) & 63;
        let slab_ptr = unsafe { slab.as_mut_ptr().add(aligned_off) };
        let shard0 = &eng_r0.exec_shard_for_test(0);
        let eid = 5usize;
        let stride = shard0.total_expert_bytes(eid);
        let orig = unsafe { std::slice::from_raw_parts(shard0.raw_slot_ptr(eid), stride) }.to_vec();
        unsafe {
            stage::repack_expert_node_to_b12x(shard0, geom_r0, &layout, 0, eid, 0, slab_ptr);
            std::ptr::write_bytes(shard0.raw_slot_ptr(eid) as *mut u8, 0, stride);
            let off = shard0.slot_offset_for(eid / num_experts, (eid % num_experts) as u16);
            stage::unpack_expert_node_range_from_slab(
                shard0,
                geom_r0,
                ExpertFormat::Mxfp4Block32,
                1,
                0,
                slab_ptr as *const u8,
                off,
                0,
                shard0.inter_per_node,
                0,
                shard0.hidden_per_node,
            );
        }
        let roundtrip = unsafe { std::slice::from_raw_parts(shard0.raw_slot_ptr(eid), stride) };
        assert_eq!(orig, roundtrip, "TP=2 stage repack/unpack must be bit-exact");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_pack_tp2_fused_mxfp8_and_nvfp4_parity() {
        let hidden = 256;
        let inter = 256;
        let num_layers = 2;
        let num_experts = 4;
        let root = make_temp_dir("fused-mixed");
        let ckpt = root.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();

        let mut tensors = Vec::new();
        // Layer 0: Mxfp8Block32
        tensors.push(TensorSpec {
            name: "model.layers.0.mlp.experts.w13_weight",
            dtype: "U8",
            shape: vec![num_experts, 2 * inter, hidden],
            bytes: gen_bytes(101, num_experts * 2 * inter * hidden, 0x3F, 0x08),
        });
        tensors.push(TensorSpec {
            name: "model.layers.0.mlp.experts.w13_weight_scale",
            dtype: "U8",
            shape: vec![num_experts, 2 * inter, hidden / 32],
            bytes: gen_bytes(102, num_experts * 2 * inter * (hidden / 32), 0x07, 120),
        });
        tensors.push(TensorSpec {
            name: "model.layers.0.mlp.experts.w2_weight",
            dtype: "U8",
            shape: vec![num_experts, hidden, inter],
            bytes: gen_bytes(103, num_experts * hidden * inter, 0x3F, 0x08),
        });
        tensors.push(TensorSpec {
            name: "model.layers.0.mlp.experts.w2_weight_scale",
            dtype: "U8",
            shape: vec![num_experts, hidden, inter / 32],
            bytes: gen_bytes(104, num_experts * hidden * (inter / 32), 0x07, 120),
        });
        // Layer 1: Nvfp4Block16
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w13_weight",
            dtype: "U8",
            shape: vec![num_experts, 2 * inter, hidden / 2],
            bytes: gen_bytes(201, num_experts * 2 * inter * (hidden / 2), 0x77, 0x11),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w13_weight_scale",
            dtype: "U8",
            shape: vec![num_experts, 2 * inter, hidden / 16],
            bytes: gen_bytes(202, num_experts * 2 * inter * (hidden / 16), 0x3F, 0x10),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w13_weight_amax",
            dtype: "F32",
            shape: vec![num_experts],
            bytes: gen_f32_bytes(203, num_experts, 2.5),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w13_weight_outer_scale_denominator",
            dtype: "F32",
            shape: vec![num_experts],
            bytes: gen_f32_bytes(204, num_experts, 1.5),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w2_weight",
            dtype: "U8",
            shape: vec![num_experts, hidden, inter / 2],
            bytes: gen_bytes(205, num_experts * hidden * (inter / 2), 0x77, 0x11),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w2_weight_scale",
            dtype: "U8",
            shape: vec![num_experts, hidden, inter / 16],
            bytes: gen_bytes(206, num_experts * hidden * (inter / 16), 0x3F, 0x10),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w2_weight_amax",
            dtype: "F32",
            shape: vec![num_experts],
            bytes: gen_f32_bytes(207, num_experts, 2.0),
        });
        tensors.push(TensorSpec {
            name: "model.layers.1.mlp.experts.w2_weight_outer_scale_denominator",
            dtype: "F32",
            shape: vec![num_experts],
            bytes: gen_f32_bytes(208, num_experts, 1.25),
        });

        write_safetensors_checkpoint(&ckpt, num_layers, num_experts, hidden, inter, "silu", &tensors);

        let host_nodes = NumaTopology::detect().num_nodes;
        let out_tp1 = root.join("pool-tp1");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![out_tp1.clone()],
            tp_size: 1,
            num_nodes: host_nodes,
            workers: 4,
            act_mode: "clamped_swiglu".to_string(),
            swiglu_limit: 7.0,
            w13_layout: Some("concat_gate_up".to_string()),
            ..Default::default()
        })
        .unwrap();

        let out_tp2 = root.join("pool-tp2");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![out_tp2.clone()],
            tp_size: 2,
            num_nodes: 1,
            workers: 4,
            act_mode: "clamped_swiglu".to_string(),
            swiglu_limit: 7.0,
            w13_layout: Some("concat_gate_up".to_string()),
            ..Default::default()
        })
        .unwrap();

        let (_m1, mut eng1) = HostExpertEngine::from_xfw_pool_tiered(
            &out_tp1.join("manifest.json"), 2, false, &PoolTierConfig::default(),
        )
        .unwrap();
        let host_topo = NumaTopology::detect();
        let n0 = [host_topo.node_ids[0]];
        let n1 = [host_topo.node_ids[1 % host_topo.num_nodes]];
        let (_m0, mut eng_r0) = HostExpertEngine::from_tp_pool_rank(
            &out_tp2.join("manifest.json"), 0, 2, false, &PoolTierConfig::default(), Some(&n0[..]),
        )
        .unwrap();
        let (_m2, mut eng_r1) = HostExpertEngine::from_tp_pool_rank(
            &out_tp2.join("manifest.json"), 1, 2, false, &PoolTierConfig::default(), Some(&n1[..]),
        )
        .unwrap();

        let num_tokens = 2;
        let x_bf16: Vec<u16> = (0..num_tokens * hidden)
            .map(|i| crate::f32_to_bf16(((i % 17) as f32 - 8.0) * 0.0625))
            .collect();
        let routes = vec![
            CpuRoute { expert_id: 1, token_id: 0, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 2, token_id: 1, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 5, token_id: 0, flags: 0, weight: 0.5 },
            CpuRoute { expert_id: 7, token_id: 1, flags: 0, weight: 0.5 },
        ];
        let mut o1 = vec![0.0f32; num_tokens * hidden];
        let mut or0 = vec![0.0f32; num_tokens * hidden];
        let mut or1 = vec![0.0f32; num_tokens * hidden];
        eng1.forward_bf16(num_tokens, &x_bf16, &routes, &mut o1);
        eng_r0.forward_bf16(num_tokens, &x_bf16, &routes, &mut or0);
        eng_r1.forward_bf16(num_tokens, &x_bf16, &routes, &mut or1);
        let sum: Vec<f32> = or0.iter().zip(&or1).map(|(a, b)| a + b).collect();
        assert!(rel_l2(&o1, &sum) < 1e-5);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_relative_out_dirs_and_tp2_cold_tier_open() {
        struct TempDirGuard(PathBuf);
        impl Drop for TempDirGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }

        let hidden = 256;
        let inter = 256;
        let num_layers = 1;
        let num_experts = 8;
        let root = make_temp_dir("rel-cold-tier");
        let _guard = TempDirGuard(root.clone());
        let ckpt = root.join("ckpt");
        fs::create_dir_all(&ckpt).unwrap();

        let mut tensors = Vec::new();
        let mut seed = 0x1357_9BDF_2468_ACE0u64;
        for e in 0..num_experts {
            seed = seed.wrapping_add(31);
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w1.weight").into_boxed_str()),
                dtype: "U8",
                shape: vec![inter, hidden / 2],
                bytes: gen_bytes(seed + 1, inter * (hidden / 2), 0x77, 0x11),
            });
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w1.scale").into_boxed_str()),
                dtype: "U8",
                shape: vec![inter, hidden / 32],
                bytes: gen_bytes(seed + 2, inter * (hidden / 32), 0x07, 120),
            });
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w3.weight").into_boxed_str()),
                dtype: "U8",
                shape: vec![inter, hidden / 2],
                bytes: gen_bytes(seed + 3, inter * (hidden / 2), 0x77, 0x22),
            });
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w3.scale").into_boxed_str()),
                dtype: "U8",
                shape: vec![inter, hidden / 32],
                bytes: gen_bytes(seed + 4, inter * (hidden / 32), 0x07, 121),
            });
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w2.weight").into_boxed_str()),
                dtype: "U8",
                shape: vec![hidden, inter / 2],
                bytes: gen_bytes(seed + 5, hidden * (inter / 2), 0x77, 0x11),
            });
            tensors.push(TensorSpec {
                name: Box::leak(format!("model.layers.0.ffn.experts.{e}.w2.scale").into_boxed_str()),
                dtype: "U8",
                shape: vec![hidden, inter / 32],
                bytes: gen_bytes(seed + 6, hidden * (inter / 32), 0x07, 119),
            });
        }
        write_safetensors_checkpoint(&ckpt, num_layers, num_experts, hidden, inter, "silu", &tensors);

        let cwd_canon = fs::canonicalize(std::env::current_dir().unwrap()).unwrap();
        let root_canon = fs::canonicalize(&root).unwrap();
        let up_count = cwd_canon
            .components()
            .filter(|c| !matches!(c, std::path::Component::RootDir))
            .count();
        let mut rel_root = PathBuf::new();
        for _ in 0..up_count {
            rel_root.push("..");
        }
        for c in root_canon.components() {
            if !matches!(c, std::path::Component::RootDir) {
                rel_root.push(c.as_os_str());
            }
        }
        assert!(rel_root.is_relative());

        let host_topo = NumaTopology::detect();
        let n0 = [host_topo.node_ids[0]];
        let n1 = [host_topo.node_ids[1 % host_topo.num_nodes]];
        let tp1_tier = PoolTierConfig {
            vram_exclusive: false,
            hot_slots: 0,
            cold_tail_experts: 2,
            ..Default::default()
        };

        // 1. Single relative out_dir TP=1: shard_files must be relative bare "node0.xfw" (no double-prefix).
        let rel_tp1_single = rel_root.join("tp1-single");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![rel_tp1_single.clone()],
            tp_size: 1,
            num_nodes: 1,
            workers: 2,
            swiglu_limit: 7.0,
            ..Default::default()
        })
        .unwrap();
        let tp1_single_m: XfwPoolManifest = serde_json::from_str(
            &fs::read_to_string(rel_tp1_single.join("manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(tp1_single_m.shard_files, vec!["node0.xfw"]);

        let (_m_s, mut eng_s) = HostExpertEngine::from_xfw_pool_tiered_on_nodes(
            &rel_tp1_single.join("manifest.json"),
            2,
            false,
            &tp1_tier,
            Some(&n0[..]),
        )
        .unwrap();
        assert!(eng_s.cold_tier.is_some());

        // 2. Multi-dir relative out_dirs TP=1: entries canonicalized so neither manifest double-prefixes.
        let rel_tp1_d0 = rel_root.join("tp1-multi-0");
        let rel_tp1_d1 = rel_root.join("tp1-multi-1");
        if host_topo.num_nodes >= 2 {
            pack_checkpoint(&PackConfig {
                model_dir: ckpt.clone(),
                out_dirs: vec![rel_tp1_d0.clone(), rel_tp1_d1.clone()],
                tp_size: 1,
                num_nodes: 2,
                workers: 2,
                swiglu_limit: 7.0,
                ..Default::default()
            })
            .unwrap();
            let tp1_multi_m: XfwPoolManifest = serde_json::from_str(
                &fs::read_to_string(rel_tp1_d1.join("manifest.json")).unwrap(),
            )
            .unwrap();
            assert!(Path::new(&tp1_multi_m.shard_files[0]).is_absolute());
            let (_m_m, mut _eng_m) = HostExpertEngine::from_xfw_pool_tiered_on_nodes(
                &rel_tp1_d1.join("manifest.json"),
                2,
                false,
                &tp1_tier,
                Some(&host_topo.node_ids[..2]),
            )
            .unwrap();
        }

        // 3. Relative single-dir TP=2 + cold_tail_experts > 0 opens both ranks without ENOENT!
        let rel_tp2 = rel_root.join("tp2-single");
        pack_checkpoint(&PackConfig {
            model_dir: ckpt.clone(),
            out_dirs: vec![rel_tp2.clone()],
            tp_size: 2,
            num_nodes: 1,
            workers: 2,
            swiglu_limit: 7.0,
            ..Default::default()
        })
        .unwrap();
        let tp2_r0_m: XfwPoolManifest = serde_json::from_str(
            &fs::read_to_string(rel_tp2.join("rank0/manifest.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(tp2_r0_m.shard_files, vec!["node0.xfw"]);

        let tp2_tier = PoolTierConfig {
            vram_exclusive: false,
            hot_slots: 0,
            cold_tail_experts: 2,
            ..Default::default()
        };
        let (_m_r0, mut eng_r0) = HostExpertEngine::from_tp_pool_rank(
            &rel_tp2.join("manifest.json"),
            0,
            2,
            false,
            &tp2_tier,
            Some(&n0[..]),
        )
        .unwrap();
        let (_m_r1, mut eng_r1) = HostExpertEngine::from_tp_pool_rank(
            &rel_tp2.join("manifest.json"),
            1,
            2,
            false,
            &tp2_tier,
            Some(&n1[..]),
        )
        .unwrap();
        assert!(eng_r0.cold_tier.is_some());
        assert!(eng_r1.cold_tier.is_some());

        let x_bf16: Vec<u16> = (0..hidden)
            .map(|i| crate::f32_to_bf16(((i % 13) as f32 - 6.0) * 0.05))
            .collect();
        let routes = vec![
            CpuRoute { expert_id: 0, token_id: 0, flags: 0, weight: 0.4 },
            CpuRoute { expert_id: 7, token_id: 0, flags: 0, weight: 0.6 },
        ];
        let mut o_s = vec![0.0f32; hidden];
        let mut o_r0 = vec![0.0f32; hidden];
        let mut o_r1 = vec![0.0f32; hidden];
        eng_s.forward_bf16(1, &x_bf16, &routes, &mut o_s);
        eng_r0.forward_bf16(1, &x_bf16, &routes, &mut o_r0);
        eng_r1.forward_bf16(1, &x_bf16, &routes, &mut o_r1);
        let sum: Vec<f32> = o_r0.iter().zip(&o_r1).map(|(a, b)| a + b).collect();
        assert!(rel_l2(&o_s, &sum) < 1e-5);
    }
}
