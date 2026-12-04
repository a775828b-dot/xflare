//! T1.1 Offline Striped MXFP4 Weight Packer (`xflare_pack`).
//!
//! Reads a HuggingFace/DeepSeek MXFP4 safetensors checkpoint directly (zero Python, zero float
//! conversion, 100% lossless byte-level interleaving) and writes 8 NUMA-sharded `.xfw` files
//! striped across N PCIe 5.0 NVMe mount points (e.g. 2 NUMA shards per Samsung 9100 PRO).

use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;
use xflare_cpu::xfw::{XFW_HEADER_BYTES, XFW_MAGIC, XFW_VERSION, XfwHeader, XfwPoolManifest, write_xfw_header};
use xflare_cpu::{GatedAct, MoeGeometry};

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

    fn read_tensor_into(&self, name: &str, dst: &mut [u8]) -> io::Result<()> {
        let entry = self
            .tensors
            .get(name)
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, format!("Missing tensor {name}")))?;
        let nbytes = (entry.data_offsets[1] - entry.data_offsets[0]) as usize;
        if dst.len() != nbytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Size mismatch for {name}: expected {} B, got {} B", dst.len(), nbytes),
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

fn main() -> io::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let mut model_dir = PathBuf::from("/data/fast/cold1/models/DeepSeek-V4.1-Flash-1017");
    let mut out_dirs: Vec<PathBuf> = vec![
        PathBuf::from("/data/fast/cold1/xflare-pools/DeepSeek-V4.1-Flash-1017"),
        PathBuf::from("/data/fast/cold2/xflare-pools/DeepSeek-V4.1-Flash-1017"),
        PathBuf::from("/data/fast/cold3/xflare-pools/DeepSeek-V4.1-Flash-1017"),
        PathBuf::from("/data/fast/cold4/xflare-pools/DeepSeek-V4.1-Flash-1017"),
    ];
    let mut num_layers: usize = 40;
    let mut num_experts: usize = 384;
    let mut hidden: usize = 5120;
    let mut inter: usize = 2304;
    let mut num_nodes: usize = 8;
    let mut workers: usize = 16;
    let mut swiglu_limit: f32 = 10.0;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model-dir" => { i += 1; model_dir = PathBuf::from(&args[i]); }
            "--out-dirs" => { i += 1; out_dirs = args[i].split(',').map(PathBuf::from).collect(); }
            "--num-layers" => { i += 1; num_layers = args[i].parse().unwrap(); }
            "--num-experts" => { i += 1; num_experts = args[i].parse().unwrap(); }
            "--hidden" => { i += 1; hidden = args[i].parse().unwrap(); }
            "--inter" => { i += 1; inter = args[i].parse().unwrap(); }
            "--num-nodes" => { i += 1; num_nodes = args[i].parse().unwrap(); }
            "--workers" => { i += 1; workers = args[i].parse().unwrap(); }
            "--swiglu-limit" => { i += 1; swiglu_limit = args[i].parse().unwrap(); }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let t0 = Instant::now();
    let geom = MoeGeometry {
        hidden,
        inter,
        num_experts,
        act: if swiglu_limit > 0.0 { GatedAct::ClampedSwiGlu { limit: swiglu_limit } } else { GatedAct::SwiGlu },
    };
    let i_n = inter / num_nodes;
    let h_n = hidden / num_nodes;
    let gu_rb = geom.gate_up_row_bytes();
    let dn_rb = geom.down_row_bytes();
    let gu_bytes = i_n * gu_rb;
    let dn_bytes = h_n * dn_rb;
    let expert_stride = (gu_bytes + dn_bytes + 63) & !63;
    let total_per_node = (num_layers * num_experts) as u64 * expert_stride as u64;

    println!(
        "[xflare_pack] model={:?} L={} E={} H={} I={} nodes={} stride={} B ({:.2} GiB/node, {:.2} GiB total)",
        model_dir, num_layers, num_experts, hidden, inter, num_nodes, expert_stride,
        total_per_node as f64 / (1u64 << 30) as f64,
        (total_per_node * num_nodes as u64) as f64 / (1u64 << 30) as f64,
    );

    // 1. Parse index and open all referenced safetensors shards
    let idx_path = model_dir.join("model.safetensors.index.json");
    let idx: SafetensorsIndex = serde_json::from_str(&fs::read_to_string(&idx_path)?)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let mut needed_shards: HashMap<String, ()> = HashMap::new();
    for l in 0..num_layers {
        for e in 0..num_experts {
            for suf in &["w1.weight", "w1.scale", "w3.weight", "w3.scale", "w2.weight", "w2.scale"] {
                let k = format!("layers.{l}.ffn.experts.{e}.{suf}");
                if let Some(sh) = idx.weight_map.get(&k) {
                    needed_shards.insert(sh.clone(), ());
                } else {
                    return Err(io::Error::new(io::ErrorKind::NotFound, format!("Key {k} missing from index")));
                }
            }
        }
    }
    let mut shard_map: HashMap<String, Arc<ShardFile>> = HashMap::new();
    for sh_name in needed_shards.keys() {
        let p = model_dir.join(sh_name);
        shard_map.insert(sh_name.clone(), Arc::new(ShardFile::open(&p)?));
    }
    println!("[xflare_pack] Opened {} safetensors shards in {:.2}s", shard_map.len(), t0.elapsed().as_secs_f64());

    // 2. Create 8 output `.xfw` files striped across `out_dirs` (`node n -> out_dirs[n % len]`)
    for d in &out_dirs {
        fs::create_dir_all(d)?;
    }
    let mut out_paths = Vec::with_capacity(num_nodes);
    let mut out_files: Vec<Arc<File>> = Vec::with_capacity(num_nodes);
    for n in 0..num_nodes {
        let dir = &out_dirs[n % out_dirs.len()];
        let p = dir.join(format!("node{n}.xfw"));
        let mut f = fs::OpenOptions::new().create(true).write(true).truncate(true).open(&p)?;
        let hdr = XfwHeader {
            magic: XFW_MAGIC,
            version: XFW_VERSION,
            num_layers: num_layers as u32,
            num_experts: num_experts as u32,
            hidden: hidden as u32,
            inter: inter as u32,
            num_nodes: num_nodes as u32,
            node_id: n as u32,
            act_kind: if swiglu_limit > 0.0 { 1 } else { 0 },
            act_limit: swiglu_limit,
            expert_stride: expert_stride as u64,
            gu_bytes: gu_bytes as u64,
            dn_bytes: dn_bytes as u64,
            payload_offset: XFW_HEADER_BYTES as u64,
            total_payload_bytes: total_per_node,
        };
        write_xfw_header(&mut f, &hdr)?;
        // Pre-size file to full extent (aligned to 4096 for O_DIRECT reader)
        let full_len = ((XFW_HEADER_BYTES as u64 + total_per_node + 4095) & !4095) as u64;
        f.set_len(full_len)?;
        f.seek(SeekFrom::Start(0))?;
        out_paths.push(p.to_string_lossy().to_string());
        out_files.push(Arc::new(f));
    }

    // 3. Parallel repack across (layer, expert) pairs
    let tasks: Vec<(usize, usize)> = (0..num_layers)
        .flat_map(|l| (0..num_experts).map(move |e| (l, e)))
        .collect();
    let total_tasks = tasks.len();
    let next_idx = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let done_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let wm_arc = Arc::new(idx.weight_map);
    let shards_arc = Arc::new(shard_map);
    let out_files_arc = Arc::new(out_files);
    let err_slot: Arc<Mutex<Option<io::Error>>> = Arc::new(Mutex::new(None));

    let h_blks = hidden / 32;
    let i_blks = inter / 32;

    let mut handles = Vec::with_capacity(workers);
    for _ in 0..workers {
        let tasks_ref = tasks.clone();
        let next_ref = Arc::clone(&next_idx);
        let done_ref = Arc::clone(&done_cnt);
        let wm_ref = Arc::clone(&wm_arc);
        let shards_ref = Arc::clone(&shards_arc);
        let out_ref = Arc::clone(&out_files_arc);
        let err_ref = Arc::clone(&err_slot);

        handles.push(thread::spawn(move || {
            let mut w1_w = vec![0u8; inter * (hidden / 2)];
            let mut w1_s = vec![0u8; inter * h_blks];
            let mut w3_w = vec![0u8; inter * (hidden / 2)];
            let mut w3_s = vec![0u8; inter * h_blks];
            let mut w2_w = vec![0u8; hidden * (inter / 2)];
            let mut w2_s = vec![0u8; hidden * i_blks];
            let mut node_buf = vec![0u8; expert_stride];

            loop {
                if err_ref.lock().unwrap().is_some() {
                    return;
                }
                let ti = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if ti >= total_tasks {
                    return;
                }
                let (l, e) = tasks_ref[ti];
                let pref = format!("layers.{l}.ffn.experts.{e}");
                let read_one = |suf: &str, dst: &mut [u8]| -> io::Result<()> {
                    let key = format!("{pref}.{suf}");
                    let sh_name = &wm_ref[&key];
                    shards_ref[sh_name].read_tensor_into(&key, dst)
                };
                if let Err(err) = read_one("w1.weight", &mut w1_w)
                    .and_then(|_| read_one("w1.scale", &mut w1_s))
                    .and_then(|_| read_one("w3.weight", &mut w3_w))
                    .and_then(|_| read_one("w3.scale", &mut w3_s))
                    .and_then(|_| read_one("w2.weight", &mut w2_w))
                    .and_then(|_| read_one("w2.scale", &mut w2_s))
                {
                    *err_ref.lock().unwrap() = Some(err);
                    return;
                }

                let global_eid = (l * num_experts + e) as u64;
                let file_off = XFW_HEADER_BYTES as u64 + global_eid * expert_stride as u64;

                for n in 0..num_nodes {
                    node_buf.fill(0);
                    // Pack Gate+Up rows [n*i_n .. (n+1)*i_n)
                    for r in 0..i_n {
                        let gr = n * i_n + r;
                        let dst_row = &mut node_buf[r * gu_rb..(r + 1) * gu_rb];
                        dst_row[0..h_blks].copy_from_slice(&w1_s[gr * h_blks..(gr + 1) * h_blks]);
                        dst_row[h_blks..2 * h_blks].copy_from_slice(&w3_s[gr * h_blks..(gr + 1) * h_blks]);
                        let dst_w = &mut dst_row[2 * h_blks..];
                        let src_g = &w1_w[gr * (hidden / 2)..(gr + 1) * (hidden / 2)];
                        let src_u = &w3_w[gr * (hidden / 2)..(gr + 1) * (hidden / 2)];
                        for b in 0..h_blks {
                            dst_w[b * 32..b * 32 + 16].copy_from_slice(&src_g[b * 16..b * 16 + 16]);
                            dst_w[b * 32 + 16..b * 32 + 32].copy_from_slice(&src_u[b * 16..b * 16 + 16]);
                        }
                    }
                    // Pack Down rows [n*h_n .. (n+1)*h_n)
                    for r in 0..h_n {
                        let gr = n * h_n + r;
                        let off = gu_bytes + r * dn_rb;
                        let dst_row = &mut node_buf[off..off + dn_rb];
                        dst_row[0..i_blks].copy_from_slice(&w2_s[gr * i_blks..(gr + 1) * i_blks]);
                        dst_row[i_blks..i_blks + inter / 2]
                            .copy_from_slice(&w2_w[gr * (inter / 2)..(gr + 1) * (inter / 2)]);
                    }

                    let fd = out_ref[n].as_raw_fd();
                    let mut written = 0usize;
                    while written < expert_stride {
                        let rc = unsafe {
                            libc::pwrite(
                                fd,
                                node_buf.as_ptr().add(written) as *const libc::c_void,
                                expert_stride - written,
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
                }

                let c = done_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                if c % 1024 == 0 || c == total_tasks {
                    let dt = t0.elapsed().as_secs_f64();
                    let gb = (c as f64 * (expert_stride * num_nodes) as f64) / 1e9;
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

    let manifest = XfwPoolManifest {
        format: "XFW1".to_string(),
        model_name: model_dir.file_name().unwrap_or_default().to_string_lossy().to_string(),
        source_checkpoint: model_dir.to_string_lossy().to_string(),
        num_layers,
        num_experts,
        hidden,
        inter,
        num_nodes,
        act_kind: if swiglu_limit > 0.0 { "clamped_swiglu".to_string() } else { "swiglu".to_string() },
        act_limit: swiglu_limit,
        expert_stride,
        shard_files: out_paths,
    };
    let manifest_path = out_dirs[0].join("manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap() + "\n")?;
    println!(
        "[xflare_pack] DONE in {:.2}s -> manifest at {:?}",
        t0.elapsed().as_secs_f64(),
        manifest_path
    );
    Ok(())
}
