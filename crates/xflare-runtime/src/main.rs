//! XFlare pure-Rust inference runtime (`xflare-serve`, T1.5 + Phase 2 L3 Pre-Stash).
//!
//! Zero Python runtime, zero upstream Helios fork:
//! 1. Opens and verifies a signed Ignition SM120 TP1 Core via `flare_helios::runtime_core::VerifiedCore`.
//! 2. Loads the GPU Core (`NativeModel::load`) AND the 8-NUMA striped `XFW1` weight pool
//!    (`HostExpertEngine::from_xfw_pool`, 4x PCIe 5.0 NVMe `O_DIRECT`) **IN PARALLEL** (~15 s cold boot!).
//! 3. Maps the Node-0 `xflare_mailbox` at its recorded CPU==GPU unified virtual address (`manifest.buffers`),
//!    publishes `MAILBOX_MAGIC`, and activates the pinned 8-NUMA `serve_mailbox_loop_with_config` responder.
//! 4. Starts the native Helios OpenAI-compatible HTTP server (`Server::start`) and drains cleanly
//!    on `SIGINT` / `SIGTERM`.

use flare_helios::execution::RankPeers;
use flare_helios::runtime_core::{LoadOptions, NativeModel, Publisher, VerifiedCore};
use flare_helios::server::{Bootstrap, Server};
use flare_helios::startup::StartupProgress;
use std::fs::File;
use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use xflare_cpu::mailbox::{MAILBOX_ABI_VERSION, MAILBOX_ALLOC_BYTES, XFlareMailbox};
use xflare_cpu::swap::TpPeerRankDesc;
use xflare_cpu::{HostExpertEngine, MailboxServeConfig};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
}

fn local_timestamp() -> String {
    unsafe {
        let mut t: libc::time_t = 0;
        libc::time(&mut t);
        let mut tm: libc::tm = std::mem::zeroed();
        libc::localtime_r(&t, &mut tm);
        format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02}",
            tm.tm_year + 1900,
            tm.tm_mon + 1,
            tm.tm_mday,
            tm.tm_hour,
            tm.tm_min,
            tm.tm_sec
        )
    }
}

fn fetch_metrics_json(addr: &str) -> Option<serde_json::Value> {
    let mut stream = TcpStream::connect(addr).ok()?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(500)));
    let _ = stream.set_write_timeout(Some(Duration::from_millis(500)));
    let req = format!("GET /metrics?format=json HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).ok()?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw).ok()?;
    let body = raw.split_once("\r\n\r\n")?.1;
    serde_json::from_str(body).ok()
}

fn send_warmup_chat(addr: &str, model: &str, api_key: Option<&str>, prompt: &str, max_tokens: u32) -> bool {
    let Ok(mut stream) = TcpStream::connect(addr) else {
        return false;
    };
    let _ = stream.set_read_timeout(Some(Duration::from_secs(20)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let payload = serde_json::json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": false
    })
    .to_string();
    let auth = match api_key {
        Some(k) if !k.is_empty() => format!("Authorization: Bearer {k}\r\n"),
        _ => String::new(),
    };
    let req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\n{auth}Content-Length: {}\r\nConnection: close\r\n\r\n{payload}",
        payload.len()
    );
    if stream.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut resp = String::new();
    let _ = stream.read_to_string(&mut resp);
    resp.starts_with("HTTP/1.1 200") || resp.starts_with("HTTP/1.0 200")
}

/// Issue silent `c=1`, `c=2`, and `c=4` self-warmup requests directly to the local Helios listener
/// (bypassing `:8000` usage proxy) so CUDA Graphs, Helios's `batch=1/2/4` speculative `CostModel`,
/// Engram pages, and CPU worker caches are hot and calibrated before READY.
fn run_boot_warmup(addr: &str, model: &str, api_key: Option<&str>) -> Option<f64> {
    let t0 = Instant::now();
    if !send_warmup_chat(addr, model, api_key, "Count from 1 to 40 clearly.", 48) {
        return None;
    }
    let _ = thread::scope(|s| {
        let h1 = s.spawn(|| send_warmup_chat(addr, model, api_key, "Count 1 to 35", 36));
        let h2 = s.spawn(|| send_warmup_chat(addr, model, api_key, "List A to Z and 1 to 25", 56));
        h1.join().unwrap_or(false) && h2.join().unwrap_or(false)
    });
    let _ = thread::scope(|s| {
        let h1 = s.spawn(|| send_warmup_chat(addr, model, api_key, "Count 1 to 15", 16));
        let h2 = s.spawn(|| send_warmup_chat(addr, model, api_key, "List A to J", 16));
        let h3 = s.spawn(|| send_warmup_chat(addr, model, api_key, "Count 10 to 25", 16));
        let h4 = s.spawn(|| send_warmup_chat(addr, model, api_key, "List 2 to 20 even", 16));
        h1.join().unwrap_or(false)
            && h2.join().unwrap_or(false)
            && h3.join().unwrap_or(false)
            && h4.join().unwrap_or(false)
    });
    Some(t0.elapsed().as_secs_f64())
}

fn load_publishers(paths: &[PathBuf]) -> Result<Vec<Publisher>, Box<dyn std::error::Error>> {
    let mut out = flare_helios::runtime_core::embedded_publishers().unwrap_or_default();
    let mut candidates: Vec<PathBuf> = paths.to_vec();
    if candidates.is_empty() {
        if let Ok(home) = std::env::var("HOME") {
            let dev_pub = PathBuf::from(home).join(".config/flare/development-publisher.json");
            if dev_pub.is_file() {
                candidates.push(dev_pub);
            }
        }
    }
    for p in candidates {
        let mut bytes = Vec::new();
        File::open(&p)?.read_to_end(&mut bytes)?;
        let parsed: Vec<Publisher> = serde_json::from_slice(&bytes)?;
        out.extend(parsed);
    }
    Ok(out)
}

fn find_mailbox_buffer_index(
    buffers: &[(&str, usize)],
    min_bytes: usize,
    alloc_bytes: usize,
) -> Result<(usize, bool), String> {
    for (idx, (name, _)) in buffers.iter().enumerate() {
        if *name == "xflare_mailbox" {
            return Ok((idx, false));
        }
    }
    for (idx, (name, nbytes)) in buffers.iter().enumerate() {
        if *name == "host-0" && *nbytes >= min_bytes {
            return Ok((idx, true));
        }
    }
    for (idx, (name, nbytes)) in buffers.iter().enumerate() {
        if name.starts_with("host-") && *nbytes == alloc_bytes {
            return Ok((idx, true));
        }
    }
    Err(format!(
        "Core manifest missing required `xflare_mailbox` Mapped-Host buffer and no compatible `host-0` fallback (need >= {min_bytes} B, alloc={alloc_bytes} B)"
    ))
}

fn find_stage_slab_buffer_index(
    buffers: &[(&str, usize)],
    mailbox_used_fallback: bool,
) -> Option<usize> {
    for (idx, (name, _)) in buffers.iter().enumerate() {
        if *name == "xflare_stage_slab" {
            return Some(idx);
        }
    }
    if mailbox_used_fallback {
        for (idx, (name, _)) in buffers.iter().enumerate() {
            if *name == "host-1" {
                return Some(idx);
            }
        }
    }
    None
}

fn validate_core_mailbox_abi(path: &Path) -> Result<(), String> {
    let txt = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "Missing or unreadable `{}`: {e}. This Core was exported without mailbox ABI v{} metadata; please re-export the Core.",
            path.display(),
            MAILBOX_ABI_VERSION
        )
    })?;
    let val: serde_json::Value = serde_json::from_str(&txt).map_err(|e| {
        format!("Invalid JSON in `{}`: {e}. Please re-export the Core.", path.display())
    })?;
    let abi = val
        .get("mailbox_abi_version")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| {
            format!(
                "Incompatible pre-v{} Core: `{}` is missing `mailbox_abi_version`. Please re-export the Core.",
                MAILBOX_ABI_VERSION,
                path.display()
            )
        })?;
    if abi != MAILBOX_ABI_VERSION as u64 {
        return Err(format!(
            "Incompatible Core mailbox ABI version (expected v{}): `{}` declares v{}. Please re-export the Core.",
            MAILBOX_ABI_VERSION,
            path.display(),
            abi
        ));
    }
    if let Some(bytes) = val.get("mailbox_struct_bytes").and_then(|v| v.as_u64()) {
        let expected = XFlareMailbox::byte_size() as u64;
        // ABI v10 guarantees append-only tail extensions inside the fixed 8 MiB `xflare_mailbox`
        // allocation (base v10 struct = 6,431,872 B). Existing v10 Cores remain 100% compatible!
        const ABI_V10_BASE_BYTES: u64 = 6_431_872;
        if bytes < ABI_V10_BASE_BYTES || bytes > expected {
            return Err(format!(
                "Incompatible Core XFlareMailbox struct size: `{}` declares {} B, runtime expects {}..={} B. Please re-export the Core.",
                path.display(),
                bytes,
                ABI_V10_BASE_BYTES,
                expected
            ));
        }
    }
    Ok(())
}


fn gpu_numa_node_hint(dev_id: usize, topo: &xflare_cpu::NumaTopology) -> Option<usize> {
    if topo.num_nodes <= 1 {
        return Some(topo.phys_node_ids.first().copied().unwrap_or(0));
    }
    if let Some(phys) = xflare_cpu::gpu_numa::detect_gpu_numa_node(dev_id, &topo.phys_node_ids) {
        return Some(phys);
    }
    if topo.num_nodes == 2 {
        // Dual-socket 8-GPU topology: GPUs 0..3 -> Socket 0 (Node 0), GPUs 4..7 -> Socket 1 (Node 1)
        return Some(if dev_id >= 4 { topo.phys_node_ids[1] } else { topo.phys_node_ids[0] });
    }
    if topo.num_nodes == 8 {
        return Some(if dev_id >= 4 { topo.phys_node_ids[4] } else { topo.phys_node_ids[0] });
    }
    Some(topo.phys_node_ids[dev_id % topo.num_nodes])
}

fn validate_cli_compatibility(vram_exclusive: bool, devices: &[usize]) -> Result<(), String> {
    if vram_exclusive && devices.len() > 1 {
        return Err(
            "--vram-exclusive is not supported with multi-GPU --devices (TP>1 uses online-sliced full-width RAM pools)"
                .into(),
        );
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut core_path: Option<PathBuf> = None;
    let mut pool_manifest: Option<PathBuf> = None;
    let mut bind = String::from("127.0.0.1:39504");
    let mut served_name: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut lanes_per_node: usize = 8;
    let mut hot_slots: usize = 60;
    let mut prestash_k: usize = 6;
    let mut dyn_swaps: usize = 8;
    let mut seed_profile: Option<PathBuf> = None;
    let mut dump_profile: Option<PathBuf> = None;
    let mut use_nta = true;
    let mut verify_weights = false;
    let mut inspect_only = false;
    let mut console_telemetry = false;
    let mut boot_warmup = true;
    let mut engram_cache_gib: f64 = 0.0;
    let mut engram_storage: Option<String> = None;
    let mut engram_workers: Option<usize> = None;
    let mut host_kv_gib: f64 = 0.0;
    let mut kv_compression: Option<String> = None;
    let mut prefix_cache_bg_batch_mib: Option<usize> = None;
    let mut mtp_draft_tokens: Option<usize> = None;
    let mut mtp_token_budget: Option<usize> = None;
    let mut gpu_reserve_gib: Option<f64> = None;
    let mut scheduler_policy: Option<String> = None;
    let mut spec_fixed_width: Option<usize> = None;
    let mut adaptive_alpha: Option<f64> = None;
    let mut vram_exclusive = false;
    let mut cold_tail_pct: f64 = 0.0;
    let mut publisher_keys: Vec<PathBuf> = Vec::new();
    let mut devices: Vec<usize> = vec![0];
    let mut max_concurrency_arg: Option<usize> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--core" => { i += 1; core_path = Some(PathBuf::from(&args[i])); }
            "--pool" => { i += 1; pool_manifest = Some(PathBuf::from(&args[i])); }
            "--bind" => { i += 1; bind = args[i].clone(); }
            "--served-model-name" => { i += 1; served_name = Some(args[i].clone()); }
            "--api-key" => { i += 1; api_key = Some(args[i].clone()); }
            "--api-key-file" => {
                i += 1;
                let raw = std::fs::read_to_string(&args[i])
                    .map_err(|e| format!("failed to read --api-key-file '{}': {}", args[i], e))?;
                let trimmed = raw.trim().to_string();
                if trimmed.is_empty() {
                    return Err(format!("--api-key-file '{}' is empty", args[i]).into());
                }
                api_key = Some(trimmed);
            }
            "--lanes-per-node" => { i += 1; lanes_per_node = args[i].parse()?; }
            "--hot-slots" => { i += 1; hot_slots = args[i].parse()?; }
            "--prestash-k" => { i += 1; prestash_k = args[i].parse()?; }
            "--dyn-swaps" => { i += 1; dyn_swaps = args[i].parse()?; }
            "--seed-profile" => { i += 1; seed_profile = Some(PathBuf::from(&args[i])); }
            "--dump-profile" => { i += 1; dump_profile = Some(PathBuf::from(&args[i])); }
            "--engram-cache-gib" => { i += 1; engram_cache_gib = args[i].parse()?; }
            "--engram-storage" => { i += 1; engram_storage = Some(args[i].clone()); }
            "--engram-workers" => { i += 1; engram_workers = Some(args[i].parse()?); }
            "--host-kv-gib" => { i += 1; host_kv_gib = args[i].parse()?; }
            "--kv-compression" => { i += 1; kv_compression = Some(args[i].clone()); }
            "--prefix-cache-bg-batch-mib" => { i += 1; prefix_cache_bg_batch_mib = Some(args[i].parse()?); }
            "--mtp-draft-tokens" => { i += 1; mtp_draft_tokens = Some(args[i].parse()?); }
            "--mtp-token-budget" => { i += 1; mtp_token_budget = Some(args[i].parse()?); }
            "--gpu-reserve-gib" => { i += 1; gpu_reserve_gib = Some(args[i].parse()?); }
            "--scheduler-policy" => { i += 1; scheduler_policy = Some(args[i].clone()); }
            "--spec-fixed-width" => { i += 1; spec_fixed_width = Some(args[i].parse()?); }
            "--adaptive-alpha" => { i += 1; adaptive_alpha = Some(args[i].parse()?); }
            "--vram-exclusive" => { vram_exclusive = true; }
            "--cold-tail-pct" => { i += 1; cold_tail_pct = args[i].parse()?; }
            "--publisher-keys" => { i += 1; publisher_keys.push(PathBuf::from(&args[i])); }
            "--devices" => {
                i += 1;
                devices = args[i]
                    .split(',')
                    .filter(|s| !s.trim().is_empty())
                    .map(|s| s.trim().parse::<usize>())
                    .collect::<Result<Vec<_>, _>>()?;
                if devices.is_empty() {
                    return Err("--devices must specify at least one GPU index".into());
                }
            }
            "--max-concurrency" => { i += 1; max_concurrency_arg = Some(args[i].parse()?); }
            "--no-nta" => { use_nta = false; }
            "--verify-weights" => { verify_weights = true; }
            "--inspect-only" => { inspect_only = true; }
            "--console-telemetry" => { console_telemetry = true; }
            "--no-warmup" => { boot_warmup = false; }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    validate_cli_compatibility(vram_exclusive, &devices)?;
    let core_path = core_path.ok_or("Missing required --core <PATH>")?;
    let t_boot = Instant::now();
    let publishers = load_publishers(&publisher_keys)?;
    eprintln!(
        "[xflare-serve] Opening Core {:?} ({} publisher profiles loaded)",
        core_path,
        publishers.len()
    );

    let world_size = devices.len();
    let verified = if world_size > 1 {
        VerifiedCore::open_tensor_parallel(&core_path, &publishers, world_size as u32, None)?
    } else {
        VerifiedCore::open(&core_path, &publishers, Some(0))?
    };
    let ns = verified.publisher().namespace.clone();
    eprintln!(
        "[xflare-serve] Verified Core publisher={} (fingerprint={}, ranks={})",
        ns,
        verified.publisher().fingerprint(),
        verified.rank_count()
    );
    let authorized = verified.authorize(&ns, verify_weights)?;

    // Interleave host heap allocations (`cpu_thread` + Helios Host-RAM KV Offload + Frontend/Vision)
    // across NUMA Nodes 1..7 (`0xFE` or `XFLARE_HOST_NUMA_MASK`) BEFORE spawning threads, while every
    // per-node `NumaBuffer` weight shard still binds strictly to its own node via `SYS_mbind(MPOL_BIND)`!
    let host_topo = xflare_cpu::NumaTopology::detect();
    let numa_nodes = host_topo.num_nodes;
    eprintln!(
        "[xflare-serve] Active NUMA topology: {} node(s), phys_node_ids={:?}",
        numa_nodes, host_topo.phys_node_ids
    );
    const MPOL_DEFAULT: libc::c_int = 0;
    const MPOL_INTERLEAVE: libc::c_int = 3;
    const SYS_SET_MEMPOLICY: libc::c_long = 238;
    if numa_nodes >= 2 {
        // Interleave Helios heap, Host-RAM KV, and Engram cache across all non-Node-0 NUMA nodes
        // (`0xFE` on 8-NUMA) to maximize aggregate DDR5 channel bandwidth while keeping Node 0
        // clean for CUDA driver + mapped-host mailbox (empirically beats 3-node `0x0E` on c=1/c=4).
        let default_mask: u64 = if numa_nodes == 2 { 0x03 } else { ((1u64 << numa_nodes.min(64)) - 1) & !1u64 };
        let mask: u64 = std::env::var("XFLARE_HOST_NUMA_MASK")
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok())
            .filter(|&m| m != 0)
            .unwrap_or(default_mask);
        let rc = unsafe {
            libc::syscall(
                SYS_SET_MEMPOLICY,
                MPOL_INTERLEAVE,
                &mask as *const u64,
                64usize,
            )
        };
        if rc == 0 {
            eprintln!(
                "[xflare-serve] Set Helios host-alloc NUMA policy: MPOL_INTERLEAVE mask=0x{:x} ({} nodes)",
                mask,
                mask.count_ones()
            );
        }
    }

    // Launch 4x9100 PRO O_DIRECT XFW1 pool loader IN PARALLEL with GPU Core loading!
    let cpu_stop = Arc::new(AtomicBool::new(false));
    let mb_addr_slot = Arc::new(AtomicUsize::new(0));
    let stage_addr_slot = Arc::new(AtomicUsize::new(0));
    let stage_nbytes_slot = Arc::new(AtomicUsize::new(0));
    let cuda_ctx_slot = Arc::new(AtomicUsize::new(0));
    let tp_peers_slot: Arc<std::sync::Mutex<Vec<TpPeerRankDesc>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let cuda_ready_flag = Arc::new(AtomicBool::new(false));
    let pool_ready = Arc::new(AtomicBool::new(false));
    let pool_failed = Arc::new(AtomicBool::new(false));
    let prior_fixed_ns_slot = Arc::new(AtomicUsize::new(14_000_000));
    let prior_ezeff_slot = Arc::new(AtomicUsize::new(65));
    let prior_kmiss_x100_slot = Arc::new(AtomicUsize::new(336));
    let prior_exp_layer_ns_slot = Arc::new(AtomicUsize::new(1_800_000));
    let mut cpu_thread: Option<thread::JoinHandle<()>> = None;

    if !inspect_only {
        if let Some(pool_path) = pool_manifest.clone() {
            let stop_flag = Arc::clone(&cpu_stop);
            let mb_slot = Arc::clone(&mb_addr_slot);
            let stg_addr_slot = Arc::clone(&stage_addr_slot);
            let stg_len_slot = Arc::clone(&stage_nbytes_slot);
            let ctx_slot = Arc::clone(&cuda_ctx_slot);
            let peers_slot = Arc::clone(&tp_peers_slot);
            let r0_numa = if world_size > 1 { gpu_numa_node_hint(devices[0], &host_topo) } else { None };
            let ctx_ready = Arc::clone(&cuda_ready_flag);
            let ready_flag = Arc::clone(&pool_ready);
            let fail_flag = Arc::clone(&pool_failed);
            let p_fixed_slot = Arc::clone(&prior_fixed_ns_slot);
            let p_ezeff_slot = Arc::clone(&prior_ezeff_slot);
            let p_kmiss_slot = Arc::clone(&prior_kmiss_x100_slot);
            let p_explayer_slot = Arc::clone(&prior_exp_layer_ns_slot);
            let dump_p = dump_profile.clone();
            let seed_p = seed_profile.clone();
            let core_for_tier = core_path.clone();
            cpu_thread = Some(thread::spawn(move || {
                let t_pool = Instant::now();
                let mut explicit_hot: Option<Vec<Vec<u16>>> = None;
                let mut parsed_hot_eids: Option<Vec<Vec<u16>>> = None;
                let mut stage_tile_experts_meta: usize = 32;
                let mut elastic_slots_meta: usize = 0;
                let hot_init_path = core_for_tier.join("xflare_hot_init.json");
                if hot_init_path.is_file() {
                    if let Ok(txt) = std::fs::read_to_string(&hot_init_path) {
                        if let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) {
                            elastic_slots_meta = val
                                .get("elastic_hot_slots")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(0) as usize;
                            stage_tile_experts_meta = val
                                .get("stage_tile_experts")
                                .and_then(|v| v.as_u64())
                                .unwrap_or(32) as usize;
                            if let Some(rows) = val.get("hot_eids").and_then(|v| v.as_array()) {
                                let parsed: Vec<Vec<u16>> = rows
                                    .iter()
                                    .map(|r| {
                                        r.as_array()
                                            .map(|a| {
                                                a.iter()
                                                    .filter_map(|x| x.as_u64().map(|u| u as u16))
                                                    .collect()
                                            })
                                            .unwrap_or_default()
                                    })
                                    .collect();
                                if !parsed.is_empty() {
                                    if vram_exclusive {
                                        explicit_hot = Some(parsed.clone());
                                    }
                                    parsed_hot_eids = Some(parsed);
                                }
                            }
                        }
                    }
                }
                let cold_k = if cold_tail_pct > 0.0 {
                    // Read num_experts from manifest JSON to convert pct -> count
                    std::fs::read_to_string(&pool_path)
                        .ok()
                        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                        .and_then(|v| v.get("num_experts").and_then(|e| e.as_u64()))
                        .map(|ne| ((ne as f64) * (cold_tail_pct / 100.0)).round() as usize)
                        .unwrap_or(0)
                } else {
                    0
                };
                let tier_cfg = xflare_cpu::xfw::PoolTierConfig {
                    vram_exclusive,
                    hot_slots,
                    seed_profile_path: seed_p.clone(),
                    explicit_hot_eids: explicit_hot,
                    cold_tail_experts: cold_k,
                    spare_swap_slots_per_layer: if vram_exclusive { 1 } else { 0 },
                    spare_cold_slots_per_layer: if cold_k > 0 {
                        if cold_k <= 14 { cold_k.min(2) } else { cold_k.min(3) }
                    } else {
                        0
                    },
                    // Helios `map_device_host_parts` pins GPU-0's Host-RAM KV slab on NUMA Node 0
                    // (`CU_MEM_LOCATION_TYPE_HOST_NUMA`). Reserve `host_kv + 3.0 GiB` on Node 0 so
                    // Node 0's XFW shard spills cleanly across Nodes 1..7 instead of swapping!
                    node0_reserve_bytes: if host_kv_gib > 0.0 {
                        ((host_kv_gib + 3.0) * (1u64 << 30) as f64) as usize
                    } else {
                        0
                    },
                };
                match HostExpertEngine::from_xfw_pool_tiered(&pool_path, lanes_per_node, use_nta, &tier_cfg) {
                    Ok((xfw_manifest, mut engine)) => {
                        let ram_slots_l0 = engine
                            .tier_plan
                            .as_ref()
                            .and_then(|p| p.layer_ram_slots.iter().copied().max())
                            .unwrap_or(xfw_manifest.num_experts as u16);
                        let nl = (xfw_manifest.num_layers.max(1)) as f64;
                        let ne = (xfw_manifest.num_experts.max(1)) as f64;
                        let eff_hot = ((hot_slots + elastic_slots_meta) as f64).min(ne);
                        let prior_v1 = std::env::var("XFLARE_PRIOR_MODEL")
                            .ok()
                            .map(|s| s.eq_ignore_ascii_case("v1"))
                            .unwrap_or(false);
                        let hi_prod = (xfw_manifest.hidden * xfw_manifest.inter) as f64;
                        let avg_exp_bytes = if !xfw_manifest.layer_formats.is_empty() {
                            let sum_b: f64 = xfw_manifest
                                .layer_formats
                                .iter()
                                .map(|f| if f.contains("fp8") { 3.10 * hi_prod } else { 1.68 * hi_prod })
                                .sum();
                            sum_b / (xfw_manifest.layer_formats.len() as f64)
                        } else {
                            (xfw_manifest.expert_stride * xfw_manifest.num_nodes.max(1)) as f64
                        };
                        let (t_exp_ns, fixed_ns, e_eff, k_miss_x100) = if prior_v1 {
                            let miss_frac = ((ne - eff_hot) / ne).clamp(0.05, 1.0);
                            (
                                3_000.0 + avg_exp_bytes / 500.0,
                                (nl * 290_000.0) as usize,
                                ((ne - eff_hot) * 0.20).clamp(24.0, 96.0) as usize,
                                ((3.8 * miss_frac) * 100.0).clamp(50.0, 800.0) as usize,
                            )
                        } else {
                            // Model-agnostic Zipf hot-slot hit-rate + 64->112 elastic-SMT pure-YMM bandwidth model:
                            // At hot_ratio = eff_hot / ne, empirical Zipf coverage ~ hot_ratio^0.22 (e.g. ~67% at 16%).
                            let hot_ratio = (eff_hot / ne).clamp(0.0, 1.0);
                            let est_hit = if hot_ratio <= 0.0 {
                                0.0
                            } else {
                                hot_ratio.powf(0.22).clamp(0.0, 0.98)
                            };
                            let miss_frac = (1.0 - est_hit).clamp(0.02, 1.0);
                            (
                                1_800.0 + avg_exp_bytes / 620.0,
                                (nl * 290_000.0) as usize,
                                ((ne - eff_hot) * 0.14).clamp(20.0, 64.0) as usize,
                                ((6.0 * miss_frac) * 100.0).clamp(40.0, 600.0) as usize,
                            )
                        };
                        let exp_layer_ns = (nl * t_exp_ns) as usize;
                        p_fixed_slot.store(fixed_ns.max(6_000_000), Ordering::Relaxed);
                        p_ezeff_slot.store(e_eff.max(16), Ordering::Relaxed);
                        p_kmiss_slot.store(k_miss_x100.max(40), Ordering::Relaxed);
                        p_explayer_slot.store(exp_layer_ns.max(200_000), Ordering::Relaxed);

                        eprintln!(
                            "[xflare-serve] Loaded 8-NUMA {} pool '{}' ({}L x {}E, ram_slots/L={}, vram_excl={}, elastic_slots={}, cold_tail={}E, lanes={}/node, nta={}, prestash_k={}) in {:.2}s",
                            xfw_manifest.format,
                            xfw_manifest.model_name,
                            xfw_manifest.num_layers,
                            xfw_manifest.num_experts,
                            ram_slots_l0,
                            vram_exclusive,
                            elastic_slots_meta,
                            cold_k,
                            lanes_per_node,
                            use_nta,
                            prestash_k,
                            t_pool.elapsed().as_secs_f64()
                        );
                        ready_flag.store(true, Ordering::Release);
                        // Wait until GPU Core finishes mapping `xflare_mailbox` (and optional `xflare_stage_slab`)
                        while !stop_flag.load(Ordering::Acquire) {
                            let addr = mb_slot.load(Ordering::Acquire);
                            if addr != 0 {
                                let tp_peers = peers_slot.lock().unwrap().clone();
                                let cfg = MailboxServeConfig {
                                    num_layers: xfw_manifest.num_layers,
                                    hot_slots,
                                    prestash_k,
                                    seed_profile_path: seed_p,
                                    dump_profile_path: dump_p,
                                    stage_slab_addr: stg_addr_slot.load(Ordering::Acquire),
                                    stage_slab_nbytes: stg_len_slot.load(Ordering::Acquire),
                                    dyn_swaps_per_step: dyn_swaps,
                                    cuda_context: ctx_slot.load(Ordering::Acquire),
                                    cuda_ready: Some(ctx_ready),
                                    tp_world: world_size,
                                    tp_peers,
                                    rank0_numa_node: r0_numa,
                                    initial_hot_eids: parsed_hot_eids.clone(),
                                    stage_tile_experts: stage_tile_experts_meta,
                                };
                                let mb = unsafe { &*(addr as *const XFlareMailbox) };
                                engine.serve_mailbox_loop_with_config(mb, &stop_flag, cfg);
                                break;
                            }
                            thread::sleep(Duration::from_millis(5));
                        }
                    }
                    Err(e) => {
                        eprintln!("[xflare-serve] FATAL: failed to load XFW1 pool {:?}: {e}", pool_path);
                        fail_flag.store(true, Ordering::Release);
                    }
                }
            }));
        }
    }

    let mut load_options = LoadOptions::default();
    if let Some(ref st) = engram_storage {
        let parsed = match st.to_ascii_lowercase().as_str() {
            "ram" => flare_helios::engram::Storage::Ram,
            "disk" => flare_helios::engram::Storage::Disk,
            other => return Err(format!("invalid --engram-storage '{}', expected 'ram' or 'disk'", other).into()),
        };
        load_options.embedding_table_storage = Some(parsed);
        eprintln!("[xflare-serve] Enabled Helios Engram storage mode: {}", st);
    }
    if engram_cache_gib > 0.0 {
        load_options.embedding_table_cache_bytes = Some((engram_cache_gib * (1u64 << 30) as f64) as u64);
    }
    if let Some(w) = engram_workers {
        load_options.embedding_table_workers = Some(w);
    }
    if host_kv_gib > 0.0 {
        let bytes = (host_kv_gib * (1u64 << 30) as f64) as u64;
        load_options.prefix_cache.memory_bytes = Some(bytes);
        eprintln!(
            "[xflare-serve] Enabled Helios native Host-RAM KV Offload: {:.2} GiB ({} B)",
            host_kv_gib, bytes
        );
    }
    if let Some(ref kc) = kv_compression {
        let parsed: flare_helios::offload::KvCompression = kc.to_ascii_lowercase().parse()
            .map_err(|e: &str| format!("invalid --kv-compression '{}': {}", kc, e))?;
        load_options.prefix_cache.compression = parsed;
        eprintln!("[xflare-serve] Enabled Helios lossless KV compression: {}", parsed);
    }
    if let Some(bg_mib) = prefix_cache_bg_batch_mib {
        load_options.prefix_cache_background_batch_bytes = Some(bg_mib * (1usize << 20));
        eprintln!("[xflare-serve] Set prefix-cache background D2H batch: {} MiB", bg_mib);
    }
    if let Some(dt) = mtp_draft_tokens {
        load_options.mtp_draft_tokens = Some(dt);
    }
    if let Some(tb) = mtp_token_budget {
        load_options.mtp_verification_token_budget = Some(tb);
        eprintln!("[xflare-serve] Set MTP verification token budget: {}", tb);
    }
    if let Some(res_gib) = gpu_reserve_gib {
        let bytes = (res_gib * (1u64 << 30) as f64) as u64;
        load_options.memory_limit = Some(flare_helios::runtime_core::MemoryLimit::Reserve(bytes));
        eprintln!("[xflare-serve] Set GPU VRAM reserve: {:.2} GiB ({} B)", res_gib, bytes);
    }
    if let Some(mc) = max_concurrency_arg {
        load_options.max_concurrency = Some(mc);
    }

    if console_telemetry {
        eprintln!("[{}] [xtier] xflare-0.4.0: hooks installed (world_size={}, devices={:?})", local_timestamp(), world_size, devices);
        eprintln!("[{}] Load weight begin (GPU Core + XFW pool)", local_timestamp());
    }
    let progress = StartupProgress::stderr();
    let devices_i32: Vec<i32> = devices.iter().map(|&d| d as i32).collect();
    let owner = unsafe { NativeModel::load(authorized, &devices_i32, &load_options, &progress)? };
    if console_telemetry {
        eprintln!("[{}] Load weight begin (MTP draft + CUDA graphs ready)", local_timestamp());
        eprintln!("[{}] KV Cache is allocated (native paged KV)", local_timestamp());
        eprintln!("[{}] CUDA graph begin (static Ignition Core mapped)", local_timestamp());
    }
    struct CpuThreadGuard {
        stop: Arc<AtomicBool>,
        handle: Option<thread::JoinHandle<()>>,
    }
    impl CpuThreadGuard {
        fn stop_and_join(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }
    impl Drop for CpuThreadGuard {
        fn drop(&mut self) {
            self.stop_and_join();
        }
    }

    // Declared after `owner`, so reverse drop order stops/joins the CPU
    // responder before `owner` destroys the CUDA context and unmaps the mailbox.
    let mut cpu_guard = CpuThreadGuard {
        stop: Arc::clone(&cpu_stop),
        handle: cpu_thread.take(),
    };

    let mut manifests = owner.manifests()?;
    if manifests.len() != world_size {
        return Err(format!(
            "NativeModel::manifests() returned {} ranks, expected world_size={world_size} (devices={:?})",
            manifests.len(),
            devices
        )
        .into());
    }
    let mut manifest = manifests.remove(0);
    let peer_manifests = manifests;

    let buffer_refs: Vec<(&str, usize)> = manifest
        .buffers
        .iter()
        .map(|b| (b.name.as_str(), b.nbytes))
        .collect();
    let (mb_idx, mailbox_used_fallback) = find_mailbox_buffer_index(
        &buffer_refs,
        XFlareMailbox::byte_size(),
        MAILBOX_ALLOC_BYTES,
    )?;
    let mb_desc = &manifest.buffers[mb_idx];
    eprintln!(
        "[xflare-serve] Mapped `xflare_mailbox` (`{}`) at UVA=0x{:x} ({} B, ABI v{}, struct={} B){} · {} graphs loaded in {:.2}s",
        mb_desc.name,
        mb_desc.address,
        mb_desc.nbytes,
        MAILBOX_ABI_VERSION,
        XFlareMailbox::byte_size(),
        if mailbox_used_fallback { " [host-0 fallback]" } else { "" },
        manifest.graphs.len(),
        t_boot.elapsed().as_secs_f64()
    );

    if inspect_only {
        eprintln!("[xflare-serve] --inspect-only summary ({} graphs):", manifest.graphs.len());
        for g in &manifest.graphs {
            eprintln!("  graph: {}", g.name);
        }
        eprintln!("[xflare-serve] INSPECT_OK");
        return Ok(());
    }

    if pool_manifest.is_some() {
        validate_core_mailbox_abi(&core_path.join("xflare_hot_init.json"))?;
        if mb_desc.nbytes < XFlareMailbox::byte_size() {
            return Err(format!(
                "xflare_mailbox too small: {} B < required {} B (alloc={})",
                mb_desc.nbytes,
                XFlareMailbox::byte_size(),
                MAILBOX_ALLOC_BYTES
            )
            .into());
        }
        // Wait for parallel XFW1 pool loader to finish before exposing HTTP server
        while !pool_ready.load(Ordering::Acquire) {
            if pool_failed.load(Ordering::Acquire) {
                return Err("XFW1 CPU pool load failed".into());
            }
            thread::sleep(Duration::from_millis(20));
        }
        // Publish optional Phase 3 `xflare_stage_slab` Mapped-Host UVA before waking CPU responder
        if let Some(stg_idx) = find_stage_slab_buffer_index(&buffer_refs, mailbox_used_fallback) {
            let stg_desc = &manifest.buffers[stg_idx];
            eprintln!(
                "[xflare-serve] Mapped Phase 3 `xflare_stage_slab` (`{}`) at UVA=0x{:x} ({:.2} MiB)",
                stg_desc.name,
                stg_desc.address,
                stg_desc.nbytes as f64 / (1024.0 * 1024.0)
            );
            stage_addr_slot.store(stg_desc.address, Ordering::Release);
            stage_nbytes_slot.store(stg_desc.nbytes, Ordering::Release);
        }
        // Initialize mailbox headers (Rank 0: DECODE_CPU+STAGE_DMA; Peer ranks 1..W-1: STAGE_DMA only!)
        cuda_ctx_slot.store(manifest.context, Ordering::Release);
        if world_size > 1 {
            let mut peer_descs = Vec::with_capacity(peer_manifests.len());
            for (idx, pm) in peer_manifests.iter().enumerate() {
                let rank_id = idx + 1;
                let p_refs: Vec<(&str, usize)> = pm.buffers.iter().map(|b| (b.name.as_str(), b.nbytes)).collect();
                let (p_mb_idx, p_fb) = find_mailbox_buffer_index(&p_refs, XFlareMailbox::byte_size(), MAILBOX_ALLOC_BYTES)?;
                let p_mb_desc = &pm.buffers[p_mb_idx];
                let p_numa = gpu_numa_node_hint(devices[rank_id], &host_topo);
                eprintln!(
                    "[xflare-serve] Mapped TP{} rank {} (GPU {}, NUMA {:?}) `xflare_mailbox` (`{}`) at UVA=0x{:x} ({} B){}",
                    world_size,
                    rank_id,
                    devices[rank_id],
                    p_numa,
                    p_mb_desc.name,
                    p_mb_desc.address,
                    p_mb_desc.nbytes,
                    if p_fb { " [host-0 fallback]" } else { "" }
                );
                unsafe {
                    let pmb = &*(p_mb_desc.address as *const XFlareMailbox);
                    pmb.init_header_tp(rank_id as u32, world_size as u32, false, true);
                }
                peer_descs.push(TpPeerRankDesc {
                    rank_id,
                    mailbox_addr: p_mb_desc.address,
                    cuda_context: pm.context,
                    numa_node: p_numa,
                });
            }
            *tp_peers_slot.lock().unwrap() = peer_descs;
            unsafe {
                let mb = &*(mb_desc.address as *const XFlareMailbox);
                mb.init_header_tp(0, world_size as u32, true, true);
            }
        } else {
            unsafe {
                let mb = &*(mb_desc.address as *const XFlareMailbox);
                mb.init_header();
            }
        }
        mb_addr_slot.store(mb_desc.address, Ordering::Release);
        // Wait for eager CUDA stream + Socket-0 DMA slab registration while GPU is 100% idle!
        while !cuda_ready_flag.load(Ordering::Acquire) && !cpu_stop.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(5));
        }
        // Replace export-time GPU-stub durations (~3 ms without CPU MoE) on speculative/decode graphs
        // with physics-derived monotonic hybrid priors so Helios never starves c=2 lanes on uncalibrated
        // stub shapes; Helios automatically overwrites each shape with live hardware measurements once executed.
        let p_fixed_ns = prior_fixed_ns_slot.load(Ordering::Acquire) as f64;
        let p_e_eff = prior_ezeff_slot.load(Ordering::Acquire) as f64;
        let p_k_miss = (prior_kmiss_x100_slot.load(Ordering::Acquire) as f64) / 100.0;
        let p_exp_layer_ns = prior_exp_layer_ns_slot.load(Ordering::Acquire) as f64;
        let miss_p = (p_k_miss / p_e_eff).clamp(0.005, 0.40);
        let mut wide_spec_batches = [false; 65];
        let max_b4_packed: usize = std::env::var("XFLARE_MAX_BATCH4_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let max_b2_packed: usize = std::env::var("XFLARE_MAX_BATCH2_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let max_b1_packed: usize = std::env::var("XFLARE_MAX_BATCH1_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let min_b1_packed: usize = std::env::var("XFLARE_MIN_B1_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let min_b2_packed: usize = std::env::var("XFLARE_MIN_B2_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let min_b4_packed: usize = std::env::var("XFLARE_MIN_B4_PACKED")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        // Compute validated per-batch minimum packed floor (NEVER remove entries from `manifest.graphs`,
        // because Helios binds CUDA graph handles by descriptor order; demote via huge non-zero duration!).
        let mut active_min_floor = [0usize; 5];
        for &(b, fl) in &[(1usize, min_b1_packed), (2usize, min_b2_packed), (4usize, min_b4_packed)] {
            if fl >= 2 {
                let has_survivor = manifest.graphs.iter().any(|g| {
                    g.batch_capacity == b && g.draft_tokens > 0 && g.packed_tokens() >= fl
                });
                if has_survivor {
                    active_min_floor[b] = fl;
                } else {
                    eprintln!(
                        "[xflare-serve] WARNING: XFLARE_MIN_B{}_PACKED={} has no surviving graph; ignoring floor",
                        b, fl
                    );
                }
            }
        }
        let log_graphs = std::env::var("XFLARE_LOG_GRAPHS")
            .ok()
            .map(|s| s != "0" && !s.is_empty())
            .unwrap_or(false);
        let calibrate_packed = std::env::var("XFLARE_CALIBRATE_PACKED")
            .ok()
            .map(|s| s != "0" && !s.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        // Always scan BOTH `speculative*` and `packed-speculative*` to detect wide peers so zero-draft
        // width-1 fallbacks (`speculative{1,2,4}x1`) are ALWAYS demoted (preventing c=1/c=2/c=4 collapse),
        // without artificially inflating `packed-speculative*` (draft_tokens > 0) duration priors!
        for g in manifest.graphs.iter() {
            let is_any_spec = g.name.starts_with("speculative") || g.name.starts_with("packed-speculative");
            if is_any_spec && g.draft_tokens > 0 && g.batch_capacity <= 64 {
                wide_spec_batches[g.batch_capacity] = true;
            }
        }
        let mut calibrated_cnt = 0usize;
        let mut fallback_penalized_cnt = 0usize;
        let mut pruned_starvation_cnt = 0usize;
        let prior_v1 = std::env::var("XFLARE_PRIOR_MODEL")
            .ok()
            .map(|s| s.eq_ignore_ascii_case("v1"))
            .unwrap_or(false);
        let overlap_ns = if prior_v1 { 0.0 } else { p_fixed_ns * 0.65 };
        for g in &mut manifest.graphs {
            let is_spec = g.name.starts_with("speculative")
                || (calibrate_packed && g.name.starts_with("packed-speculative"));
            if is_spec || g.name.starts_with("decode") {
                let b = g.batch_capacity;
                let p_usz = g.packed_tokens().max(1);
                let packed = p_usz as i32;
                let uniq_cold = p_e_eff * (1.0 - (1.0 - miss_p).powi(packed));
                let raw_cpu_ns = uniq_cold * p_exp_layer_ns;
                // Smooth GPU/CPU overlap: CPU runs concurrently with GPU attention + hot-slot MoE,
                // while keeping the prior strictly monotonic in `packed` so Helios CostModel stays well-behaved.
                let cpu_moe_ns = if prior_v1 {
                    raw_cpu_ns as u64
                } else {
                    let excess = (raw_cpu_ns - overlap_ns).max(0.0);
                    let tail = raw_cpu_ns.min(overlap_ns) * 0.25;
                    (excess + tail) as u64
                };
                let has_wide_peer = b <= 64 && wide_spec_batches[b];
                let demote_sub_cap = is_spec
                    && g.draft_tokens > 0
                    && ((b == 1 && max_b1_packed >= 2 && p_usz > max_b1_packed)
                        || (b == 2 && max_b2_packed >= 4 && p_usz > max_b2_packed)
                        || (b == 4 && max_b4_packed >= 8 && p_usz > max_b4_packed)
                        || (b <= 4 && active_min_floor[b] >= 2 && p_usz < active_min_floor[b]));
                let orig_ns = g.estimated_duration_ns;
                if demote_sub_cap {
                    // Use a huge non-zero duration (10s) so Helios neither picks it nor zero-duration explores it.
                    g.estimated_duration_ns = 10_000_000_000u64;
                    pruned_starvation_cnt += 1;
                } else if is_spec && g.draft_tokens == 0 && has_wide_peer {
                    // Prevent width-1 zero-draft fallback (`speculative{B}x1`) from outpricing uncalibrated
                    // multi-token speculative rounds at cold start (which offers 0 drafts and deadlocks
                    // per-request acceptance learning at c>=2); remains 100% legal for grammar/1-tok steps.
                    let penalty_ns = (p_fixed_ns * 12.0) as u64 + cpu_moe_ns.saturating_mul(4);
                    g.estimated_duration_ns = g.estimated_duration_ns.max(p_fixed_ns as u64).saturating_add(penalty_ns);
                    fallback_penalized_cnt += 1;
                } else if (g.estimated_duration_ns as f64) < (p_fixed_ns * 0.85) {
                    let draft_ns = if g.draft_tokens > 0 {
                        if prior_v1 { 4_800_000.0 } else { 3_800_000.0 }
                    } else {
                        0.0
                    };
                    g.estimated_duration_ns = (p_fixed_ns + draft_ns) as u64 + cpu_moe_ns;
                } else {
                    g.estimated_duration_ns = g.estimated_duration_ns.saturating_add(cpu_moe_ns);
                }
                if log_graphs {
                    eprintln!(
                        "[xflare-graph] {:28} b={} dt={} packed={} orig={:.2}ms -> cal={:.2}ms{}",
                        g.name,
                        b,
                        g.draft_tokens,
                        p_usz,
                        orig_ns as f64 / 1e6,
                        g.estimated_duration_ns as f64 / 1e6,
                        if demote_sub_cap { " [DEMOTED]" } else { "" },
                    );
                }
                calibrated_cnt += 1;
            }
        }
        eprintln!(
            "[xflare-serve] Calibrated hybrid CPU+GPU priors on {} decode/speculative graphs ({} width-1 fallbacks demoted, {} asymmetric/tail shapes demoted)",
            calibrated_cnt, fallback_penalized_cnt, pruned_starvation_cnt
        );
    } else {
        eprintln!("[xflare-serve] WARNING: no --pool specified; running GPU-hot-only (dry-run mode)");
    }

    let mut config = owner.server_config().clone();
    config["bind"] = bind.clone().into();
    if let Some(ref name) = served_name {
        config["served_names"] = serde_json::json!([name]);
    }
    if let Some(ref key) = api_key {
        config["api_key"] = key.clone().into();
    }
    if let Some(pol) = scheduler_policy {
        config["scheduler_policy"] = pol.into();
    }
    if let Some(w) = spec_fixed_width {
        config["speculative_fixed_width"] = w.into();
    }
    if let Some(a) = adaptive_alpha {
        config["mtp_adaptive_verification_alpha"] = a.into();
    }

    let warmup_model = served_name.clone().unwrap_or_else(|| {
        config
            .get("served_names")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_str())
            .or_else(|| config.get("model_id").and_then(|v| v.as_str()))
            .or_else(|| core_path.file_name().and_then(|v| v.to_str()))
            .unwrap_or("default")
            .to_string()
    });
    let warmup_key = api_key.clone();
    let mut bootstrap = Bootstrap::load(&config.to_string(), &manifest)?;
    if let Ok(ttl_ms_s) = std::env::var("XFLARE_ESTIMATE_TTL_MS") {
        if let Ok(ttl_ms) = ttl_ms_s.trim().parse::<u64>() {
            if ttl_ms >= 500 {
                bootstrap.server.scheduling_policy.estimate_ttl_ns = ttl_ms.saturating_mul(1_000_000);
                eprintln!("[xflare-serve] Configured scheduler estimate_ttl_ms={} ms", ttl_ms);
            }
        }
    }
    let max_ctx = bootstrap.model.limits.max_sequence_tokens;
    let rank_peers = if peer_manifests.is_empty() {
        None
    } else {
        Some(RankPeers::Threads(peer_manifests))
    };
    let server = match unsafe {
        Server::start(
            manifest,
            bootstrap.model,
            bootstrap.frontend,
            bootstrap.images,
            bootstrap.server,
            rank_peers,
        )
    } {
        Ok(s) => {
            s.attach_async_transfers(owner.async_transfer_handles());
            s
        }
        Err(err) => {
            eprintln!("[xflare-serve] ERROR: Server::start failed (drained={}): {}", err.drained, err.message);
            cpu_guard.stop_and_join();
            if !err.drained {
                std::mem::forget(owner);
            }
            return Err(err.message.into());
        }
    };

    if boot_warmup && pool_manifest.is_some() {
        let addr_s = server.address().to_string();
        match run_boot_warmup(&addr_s, &warmup_model, warmup_key.as_deref()) {
            Some(dt) => eprintln!("[xflare-serve] Boot self-warmup complete in {:.2}s (first-request TTFT primed)", dt),
            None => eprintln!("[xflare-serve] WARNING: boot self-warmup skipped/failed (continuing)"),
        }
    }
    if numa_nodes >= 2 {
        unsafe {
            let _ = libc::syscall(SYS_SET_MEMPOLICY, MPOL_DEFAULT, std::ptr::null::<u64>(), 0usize);
        }
    }

    eprintln!(
        "[xflare-serve] READY on http://{} (max_ctx={} tok, total_boot={:.2}s)",
        server.address(),
        max_ctx,
        t_boot.elapsed().as_secs_f64()
    );
    if console_telemetry {
        eprintln!("[{}] The server is fired up and ready to roll!", local_timestamp());
    }

    // Optional lightweight WebUI launchpad telemetry bridge (zero hot-path overhead)
    let telemetry_stop = Arc::new(AtomicBool::new(false));
    let telemetry_thread = if console_telemetry {
        let t_stop = Arc::clone(&telemetry_stop);
        let addr_s = server.address().to_string();
        Some(thread::spawn(move || {
            let mut prev_gen: u64 = 0;
            let mut prev_ver_rounds: u64 = 0;
            let mut prev_prefill: u64 = 0;
            let mut prev_gpu_ns: u64 = 0;
            let mut prev_t = Instant::now();
            while !t_stop.load(Ordering::Relaxed) {
                for _ in 0..10 {
                    if t_stop.load(Ordering::Relaxed) {
                        return;
                    }
                    thread::sleep(Duration::from_millis(100));
                }
                if let Some(m) = fetch_metrics_json(&addr_s) {
                    let now = Instant::now();
                    let dt = now.duration_since(prev_t).as_secs_f64().max(0.1);
                    prev_t = now;
                    let gen_tok = m.get("generated_tokens").and_then(|v| v.as_u64()).unwrap_or(prev_gen);
                    let ver_rounds = m.get("verification_rounds").and_then(|v| v.as_u64()).unwrap_or(prev_ver_rounds);
                    let prefill = m.get("prefill_tokens").and_then(|v| v.as_u64()).unwrap_or(prev_prefill);
                    let gpu_ns = m.get("replay_gpu_ns").and_then(|v| v.as_u64()).unwrap_or(prev_gpu_ns);
                    let active = m.get("active").and_then(|v| v.as_u64()).unwrap_or(0);
                    let pending = m.get("pending").and_then(|v| v.as_u64()).unwrap_or(0);
                    let cached_pages = m.get("cached_pages").and_then(|v| v.as_u64()).unwrap_or(0);
                    let page_tok = m.get("page_tokens").and_then(|v| v.as_u64()).unwrap_or(128);
                    let d_gen = gen_tok.saturating_sub(prev_gen);
                    let d_ver = ver_rounds.saturating_sub(prev_ver_rounds);
                    let d_pre = prefill.saturating_sub(prev_prefill);
                    let d_gpu_s = (gpu_ns.saturating_sub(prev_gpu_ns) as f64) * 1e-9;
                    prev_gen = gen_tok;
                    prev_ver_rounds = ver_rounds;
                    prev_prefill = prefill;
                    prev_gpu_ns = gpu_ns;
                    if d_pre > 0 {
                        let eff_pre_dt = if active > 0 && d_gen == 0 { dt } else { d_gpu_s.clamp(0.05, dt) };
                        let ptps = (d_pre as f64) / eff_pre_dt;
                        eprintln!(
                            "[{}] Prefill batch, #new-seq: {}, #new-token: {}, #cached-token: {}, #running-req: {}, input throughput (token/s): {:.1}",
                            local_timestamp(), active.max(1), d_pre, cached_pages * page_tok, active, ptps
                        );
                    }
                    if d_gen > 0 {
                        let eff_dt = if active > 0 { dt } else { d_gpu_s.clamp(0.02, dt) };
                        let tps = (d_gen as f64) / eff_dt;
                        let acc = if d_ver > 0 { (d_gen as f64) / (d_ver as f64) } else { 1.0 };
                        eprintln!(
                            "[{}] Decode batch, #running-req: {}, #full token: {}, accept len: {:.2}, #queue-req: {}, gen throughput (token/s): {:.1}",
                            local_timestamp(), active.max(1), cached_pages * page_tok + d_gen, acc, pending, tps
                        );
                    }
                }
            }
        }))
    } else {
        None
    };

    unsafe {
        libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
    }

    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}

    eprintln!("[xflare-serve] Shutting down...");
    telemetry_stop.store(true, Ordering::SeqCst);
    if let Some(th) = telemetry_thread {
        let _ = th.join();
    }
    let shutdown = server.close();
    cpu_guard.stop_and_join();
    if !shutdown.drained {
        eprintln!("[xflare-serve] Warning: GPU drain incomplete; exiting without freeing GPU owner");
        std::mem::forget(owner);
    }
    eprintln!("[xflare-serve] Clean exit.");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_hot_init(name: &str, json: &str) -> PathBuf {
        let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let mut p = std::env::temp_dir();
        p.push(format!("xflare_hot_init_{}_{}_{}.json", name, std::process::id(), stamp));
        fs::write(&p, json).unwrap();
        p
    }

    #[test]
    fn mailbox_prefers_exact_xflare_mailbox() {
        let buffers = [("host-0", 1024usize), ("xflare_mailbox", 64usize), ("host-1", 2048usize)];
        assert_eq!(find_mailbox_buffer_index(&buffers, 128, 1024).unwrap(), (1, false));
    }

    #[test]
    fn mailbox_falls_back_to_exact_host_0() {
        let buffers = [("host-0", 1024usize), ("host-1", 2048usize)];
        assert_eq!(find_mailbox_buffer_index(&buffers, 128, 4096).unwrap(), (0, true));
    }

    #[test]
    fn mailbox_falls_back_to_exact_host_alloc_size_only() {
        let buffers = [("host-0", 64usize), ("host-2", 1024usize), ("host-3", 512usize)];
        assert_eq!(find_mailbox_buffer_index(&buffers, 128, 1024).unwrap(), (1, true));
        // Unrelated host-* buffers that do not match alloc_bytes must not be mis-bound as mailbox.
        let buffers2 = [("host-0", 64usize), ("host-3", 512usize)];
        assert!(find_mailbox_buffer_index(&buffers2, 128, 1024).is_err());
    }

    #[test]
    fn mailbox_missing_or_too_small_errors() {
        let buffers = [("host-0", 64usize), ("host-1", 128usize)];
        let err = find_mailbox_buffer_index(&buffers, 256, 1024).unwrap_err();
        assert!(err.contains("no compatible `host-0` fallback"), "{err}");
    }

    #[test]
    fn stage_slab_prefers_named_slab_then_host_1_on_fallback() {
        let buffers = [("host-1", 1024usize), ("xflare_stage_slab", 2048usize)];
        assert_eq!(find_stage_slab_buffer_index(&buffers, true), Some(1));
        let buffers2 = [("host-1", 1024usize)];
        assert_eq!(find_stage_slab_buffer_index(&buffers2, false), None);
        assert_eq!(find_stage_slab_buffer_index(&buffers2, true), Some(0));
    }

    #[test]
    fn core_abi_validation_enforces_v10_and_struct_bytes() {
        let p_ok = temp_hot_init(
            "valid_v10",
            &format!(r#"{{"mailbox_abi_version": {}, "mailbox_struct_bytes": {}}}"#, MAILBOX_ABI_VERSION, XFlareMailbox::byte_size()),
        );
        assert!(validate_core_mailbox_abi(&p_ok).is_ok());
        let _ = fs::remove_file(p_ok);

        let p_v9 = temp_hot_init(
            "stale_v9",
            &format!(r#"{{"mailbox_abi_version": 9, "mailbox_struct_bytes": {}}}"#, XFlareMailbox::byte_size()),
        );
        assert!(validate_core_mailbox_abi(&p_v9).unwrap_err().contains("expected v10"));
        let _ = fs::remove_file(p_v9);

        let p_unver = temp_hot_init(
            "missing_ver",
            &format!(r#"{{"mailbox_struct_bytes": {}}}"#, XFlareMailbox::byte_size()),
        );
        assert!(validate_core_mailbox_abi(&p_unver).unwrap_err().contains("missing `mailbox_abi_version`"));
        let _ = fs::remove_file(p_unver);

        let p_sz = temp_hot_init(
            "wrong_sz",
            &format!(r#"{{"mailbox_abi_version": {}, "mailbox_struct_bytes": {}}}"#, MAILBOX_ABI_VERSION, XFlareMailbox::byte_size() + 1),
        );
        assert!(validate_core_mailbox_abi(&p_sz).unwrap_err().contains("XFlareMailbox struct size"));
        let _ = fs::remove_file(p_sz);
    }

    #[test]
    fn test_validate_cli_compatibility_rejects_tp_vram_exclusive() {
        assert!(validate_cli_compatibility(true, &[0, 1]).is_err());
        assert!(validate_cli_compatibility(true, &[0]).is_ok());
        assert!(validate_cli_compatibility(false, &[0, 1]).is_ok());
    }
}
