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
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use xflare_cpu::mailbox::{MAILBOX_ABI_VERSION, MAILBOX_ALLOC_BYTES, SAM_MODE_FLAG_V4_GPU_SAM, XFlareMailbox};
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

/// Hard-skip guard for `POSIX_FADV_DONTNEED`: NEVER evict Optane `/data/fast/p5800x*`
/// or any Engram file/symlink so Optane page caches & read-only bind mounts stay untouched.
fn is_protected_optane_or_engram_path(path: &Path) -> bool {
    let check_str = |p: &Path| -> bool {
        let s = p.to_string_lossy();
        let lower = s.to_ascii_lowercase();
        lower.contains("engram") || lower.starts_with("/data/fast/p5800x") || lower.contains("/p5800x")
    };
    if check_str(path) {
        return true;
    }
    if let Ok(canon) = std::fs::canonicalize(path) {
        if check_str(&canon) {
            return true;
        }
    }
    false
}

#[cfg(unix)]
fn fadvise_dontneed_file(path: &Path) -> bool {
    if is_protected_optane_or_engram_path(path) {
        return false;
    }
    let Ok(meta) = std::fs::symlink_metadata(path) else {
        return false;
    };
    if !meta.file_type().is_file() {
        return false;
    }
    let Ok(f) = File::open(path) else {
        return false;
    };
    unsafe { libc::posix_fadvise(f.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED) == 0 }
}

#[cfg(unix)]
fn evict_tree_page_cache(root: &Path, extra_files: &[PathBuf]) -> usize {
    let mut evicted = 0usize;
    let mut stack: Vec<PathBuf> = vec![root.to_path_buf()];
    while let Some(cur) = stack.pop() {
        if is_protected_optane_or_engram_path(&cur) {
            continue;
        }
        let Ok(meta) = std::fs::symlink_metadata(&cur) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.file_type().is_dir() {
            if let Ok(rd) = std::fs::read_dir(&cur) {
                for ent in rd.flatten() {
                    stack.push(ent.path());
                }
            }
        } else if meta.file_type().is_file() && fadvise_dontneed_file(&cur) {
            evicted += 1;
        }
    }
    for ef in extra_files {
        if fadvise_dontneed_file(ef) {
            evicted += 1;
        }
    }
    evicted
}

fn collect_xfw_pool_shard_paths(manifest_path: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let Ok(txt) = std::fs::read_to_string(manifest_path) else {
        return out;
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return out;
    };
    if let Some(arr) = val.get("shards").and_then(|v| v.as_array()) {
        let base_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
        for entry in arr {
            let p_str = entry
                .as_str()
                .or_else(|| entry.get("path").and_then(|v| v.as_str()));
            if let Some(s) = p_str {
                let p = PathBuf::from(s);
                let full = if p.is_absolute() { p } else { base_dir.join(p) };
                if !is_protected_optane_or_engram_path(&full) {
                    out.push(full);
                }
            }
        }
    }
    out
}

/// Top-level `flock` guard held alive for the entire lifetime of `xflare-serve`.
/// Probing `LOCK_EX | LOCK_NB` guarantees `POSIX_FADV_DONTNEED` ONLY executes when this process
/// is the sole active user of `dir`, preventing cross-instance page-cache thrashing on 8-GPU 4x2!
#[cfg(unix)]
struct DirCacheLockGuard {
    file: File,
    dir: PathBuf,
    extra_files: Vec<PathBuf>,
    label: &'static str,
}

#[cfg(unix)]
impl DirCacheLockGuard {
    fn acquire_and_evict_pre(
        dir: PathBuf,
        extra_files: Vec<PathBuf>,
        label: &'static str,
        allow_evict: bool,
    ) -> Option<Self> {
        let file = File::open(&dir).ok()?;
        let fd = file.as_raw_fd();
        let ex_rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if ex_rc == 0 {
            if allow_evict {
                let n = evict_tree_page_cache(&dir, &extra_files);
                eprintln!(
                    "[xflare-serve] Pre-load exclusive flock ({label}): evicted page cache on {n} file(s)"
                );
            }
            unsafe {
                let _ = libc::flock(fd, libc::LOCK_SH);
            }
        } else {
            unsafe {
                let _ = libc::flock(fd, libc::LOCK_SH);
            }
            eprintln!(
                "[xflare-serve] Shared flock ({label}): peer instance active; skipping pre-load POSIX_FADV_DONTNEED"
            );
        }
        Some(Self {
            file,
            dir,
            extra_files,
            label,
        })
    }

    fn evict_post_load(&self, allow_evict: bool) -> usize {
        if !allow_evict {
            return 0;
        }
        let fd = self.file.as_raw_fd();
        let ex_rc = unsafe { libc::flock(fd, libc::LOCK_EX | libc::LOCK_NB) };
        if ex_rc == 0 {
            let n = evict_tree_page_cache(&self.dir, &self.extra_files);
            unsafe {
                let _ = libc::flock(fd, libc::LOCK_SH);
            }
            eprintln!(
                "[xflare-serve] Post-load exclusive flock ({}): evicted page cache on {n} file(s) (0-VmSwap guard)",
                self.label
            );
            n
        } else {
            // Re-establish LOCK_SH because a failed LOCK_SH -> LOCK_EX upgrade on Linux may drop the prior lock.
            unsafe {
                let _ = libc::flock(fd, libc::LOCK_SH);
            }
            eprintln!(
                "[xflare-serve] Shared flock ({}): peer instance active; skipping post-load POSIX_FADV_DONTNEED",
                self.label
            );
            0
        }
    }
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

#[derive(Clone, Debug)]
struct CliArgs {
    core_path: Option<PathBuf>,
    pool_manifest: Option<PathBuf>,
    bind: String,
    served_name: Option<String>,
    api_key: Option<String>,
    lanes_per_node: usize,
    hot_slots: usize,
    hot_slots_explicit: bool,
    prestash_k: usize,
    dyn_swaps: usize,
    seed_profile: Option<PathBuf>,
    dump_profile: Option<PathBuf>,
    use_nta: bool,
    verify_weights: bool,
    inspect_only: bool,
    console_telemetry: bool,
    boot_warmup: bool,
    engram_cache_gib: f64,
    engram_storage: Option<String>,
    engram_workers: Option<usize>,
    host_kv_gib: f64,
    kv_compression: Option<String>,
    prefix_cache_bg_batch_mib: Option<usize>,
    mtp_draft_tokens: Option<usize>,
    mtp_token_budget: Option<usize>,
    gpu_reserve_gib: Option<f64>,
    scheduler_policy: Option<String>,
    spec_fixed_width: Option<usize>,
    adaptive_alpha: Option<f64>,
    vram_exclusive: bool,
    cold_tail_pct: f64,
    publisher_keys: Vec<PathBuf>,
    devices: Vec<usize>,
    max_concurrency_arg: Option<usize>,
    rest_repo: Option<PathBuf>,
}

impl Default for CliArgs {
    fn default() -> Self {
        Self {
            core_path: None,
            pool_manifest: None,
            bind: String::from("127.0.0.1:39504"),
            served_name: None,
            api_key: None,
            lanes_per_node: 8,
            hot_slots: 60,
            hot_slots_explicit: false,
            prestash_k: 6,
            dyn_swaps: 8,
            seed_profile: None,
            dump_profile: None,
            use_nta: true,
            verify_weights: false,
            inspect_only: false,
            console_telemetry: false,
            boot_warmup: true,
            engram_cache_gib: 0.0,
            engram_storage: None,
            engram_workers: None,
            host_kv_gib: 0.0,
            kv_compression: None,
            prefix_cache_bg_batch_mib: None,
            mtp_draft_tokens: None,
            mtp_token_budget: None,
            gpu_reserve_gib: None,
            scheduler_policy: None,
            spec_fixed_width: None,
            adaptive_alpha: None,
            vram_exclusive: false,
            cold_tail_pct: 0.0,
            publisher_keys: Vec::new(),
            devices: vec![0],
            max_concurrency_arg: None,
            rest_repo: None,
        }
    }
}

impl CliArgs {
    fn parse(args: &[String]) -> Result<Self, String> {
        let mut out = Self::default();
        let next_arg = |i: &mut usize, flag: &str| -> Result<&str, String> {
            if *i + 1 >= args.len() {
                return Err(format!("Missing value for argument '{flag}'"));
            }
            *i += 1;
            Ok(args[*i].as_str())
        };
        let mut i = 1usize;
        while i < args.len() {
            let flag = args[i].as_str();
            match flag {
                "--core" => {
                    out.core_path = Some(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--pool" => {
                    out.pool_manifest = Some(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--bind" => {
                    out.bind = next_arg(&mut i, flag)?.to_string();
                }
                "--served-model-name" => {
                    out.served_name = Some(next_arg(&mut i, flag)?.to_string());
                }
                "--api-key" => {
                    out.api_key = Some(next_arg(&mut i, flag)?.to_string());
                }
                "--api-key-file" => {
                    let p = next_arg(&mut i, flag)?;
                    let raw = std::fs::read_to_string(p)
                        .map_err(|e| format!("failed to read --api-key-file '{p}': {e}"))?;
                    let trimmed = raw.trim().to_string();
                    if trimmed.is_empty() {
                        return Err(format!("--api-key-file '{p}' is empty"));
                    }
                    out.api_key = Some(trimmed);
                }
                "--lanes-per-node" => {
                    let v = next_arg(&mut i, flag)?;
                    out.lanes_per_node = v.parse().map_err(|e| format!("invalid --lanes-per-node '{v}': {e}"))?;
                }
                "--hot-slots" => {
                    let v = next_arg(&mut i, flag)?;
                    out.hot_slots = v.parse().map_err(|e| format!("invalid --hot-slots '{v}': {e}"))?;
                    out.hot_slots_explicit = true;
                }
                "--prestash-k" => {
                    let v = next_arg(&mut i, flag)?;
                    out.prestash_k = v.parse().map_err(|e| format!("invalid --prestash-k '{v}': {e}"))?;
                }
                "--dyn-swaps" => {
                    let v = next_arg(&mut i, flag)?;
                    out.dyn_swaps = v.parse().map_err(|e| format!("invalid --dyn-swaps '{v}': {e}"))?;
                }
                "--seed-profile" => {
                    out.seed_profile = Some(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--dump-profile" => {
                    out.dump_profile = Some(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--rest-repo" => {
                    out.rest_repo = Some(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--engram-cache-gib" => {
                    let v = next_arg(&mut i, flag)?;
                    out.engram_cache_gib = v.parse().map_err(|e| format!("invalid --engram-cache-gib '{v}': {e}"))?;
                }
                "--engram-storage" => {
                    out.engram_storage = Some(next_arg(&mut i, flag)?.to_string());
                }
                "--engram-workers" => {
                    let v = next_arg(&mut i, flag)?;
                    out.engram_workers = Some(v.parse().map_err(|e| format!("invalid --engram-workers '{v}': {e}"))?);
                }
                "--host-kv-gib" => {
                    let v = next_arg(&mut i, flag)?;
                    out.host_kv_gib = v.parse().map_err(|e| format!("invalid --host-kv-gib '{v}': {e}"))?;
                }
                "--kv-compression" => {
                    out.kv_compression = Some(next_arg(&mut i, flag)?.to_string());
                }
                "--prefix-cache-bg-batch-mib" => {
                    let v = next_arg(&mut i, flag)?;
                    out.prefix_cache_bg_batch_mib =
                        Some(v.parse().map_err(|e| format!("invalid --prefix-cache-bg-batch-mib '{v}': {e}"))?);
                }
                "--mtp-draft-tokens" => {
                    let v = next_arg(&mut i, flag)?;
                    out.mtp_draft_tokens = Some(v.parse().map_err(|e| format!("invalid --mtp-draft-tokens '{v}': {e}"))?);
                }
                "--mtp-token-budget" => {
                    let v = next_arg(&mut i, flag)?;
                    out.mtp_token_budget = Some(v.parse().map_err(|e| format!("invalid --mtp-token-budget '{v}': {e}"))?);
                }
                "--gpu-reserve-gib" => {
                    let v = next_arg(&mut i, flag)?;
                    out.gpu_reserve_gib = Some(v.parse().map_err(|e| format!("invalid --gpu-reserve-gib '{v}': {e}"))?);
                }
                "--scheduler-policy" => {
                    out.scheduler_policy = Some(next_arg(&mut i, flag)?.to_string());
                }
                "--spec-fixed-width" => {
                    let v = next_arg(&mut i, flag)?;
                    out.spec_fixed_width = Some(v.parse().map_err(|e| format!("invalid --spec-fixed-width '{v}': {e}"))?);
                }
                "--adaptive-alpha" => {
                    let v = next_arg(&mut i, flag)?;
                    out.adaptive_alpha = Some(v.parse().map_err(|e| format!("invalid --adaptive-alpha '{v}': {e}"))?);
                }
                "--vram-exclusive" => {
                    out.vram_exclusive = true;
                }
                "--cold-tail-pct" => {
                    let v = next_arg(&mut i, flag)?;
                    out.cold_tail_pct = v.parse().map_err(|e| format!("invalid --cold-tail-pct '{v}': {e}"))?;
                }
                "--publisher-keys" => {
                    out.publisher_keys.push(PathBuf::from(next_arg(&mut i, flag)?));
                }
                "--devices" => {
                    let v = next_arg(&mut i, flag)?;
                    out.devices = v
                        .split(',')
                        .filter(|s| !s.trim().is_empty())
                        .map(|s| s.trim().parse::<usize>())
                        .collect::<Result<Vec<_>, _>>()
                        .map_err(|e| format!("invalid --devices '{v}': {e}"))?;
                    if out.devices.is_empty() {
                        return Err("--devices must specify at least one GPU index".into());
                    }
                }
                "--max-concurrency" => {
                    let v = next_arg(&mut i, flag)?;
                    out.max_concurrency_arg = Some(v.parse().map_err(|e| format!("invalid --max-concurrency '{v}': {e}"))?);
                }
                "--no-nta" => {
                    out.use_nta = false;
                }
                "--verify-weights" => {
                    out.verify_weights = true;
                }
                "--inspect-only" => {
                    out.inspect_only = true;
                }
                "--console-telemetry" => {
                    out.console_telemetry = true;
                }
                "--no-warmup" => {
                    out.boot_warmup = false;
                }
                other => {
                    return Err(format!("Unknown argument: {other}"));
                }
            }
            i += 1;
        }
        Ok(out)
    }
}

#[derive(Clone, Debug)]
struct HotInitManifestMeta {
    elastic_hot_slots: usize,
    stage_tile_experts: usize,
    effective_hot_slots: usize,
    cpushare_prefill: bool,
    recall_tier: String,
    hot_eids: Option<Vec<Vec<u16>>>,
    cold_rank_order: Option<Vec<Vec<u16>>>,
}

fn parse_u16_matrix(val: &serde_json::Value, key: &str) -> Option<Vec<Vec<u16>>> {
    let rows = val.get(key)?.as_array()?;
    let parsed: Vec<Vec<u16>> = rows
        .iter()
        .map(|r| {
            r.as_array()
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|u| u as u16)).collect())
                .unwrap_or_default()
        })
        .collect();
    if parsed.is_empty() { None } else { Some(parsed) }
}

fn parse_hot_init_manifest_str(
    txt: &str,
    cli_hot_slots: usize,
    hot_slots_explicit: bool,
) -> Option<HotInitManifestMeta> {
    let val: serde_json::Value = serde_json::from_str(txt).ok()?;
    let elastic_hot_slots = val
        .get("elastic_hot_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let stage_tile_experts = val
        .get("stage_tile_experts")
        .and_then(|v| v.as_u64())
        .unwrap_or(32) as usize;
    let manifest_hot_slots = val
        .get("hot_slots")
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let hot_eids = parse_u16_matrix(&val, "hot_eids");
    let cold_rank_order = parse_u16_matrix(&val, "cold_rank_order");
    let cpushare_prefill = val
        .get("cpushare_prefill")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let recall_tier = val
        .get("recall_tier")
        .and_then(|v| v.as_str())
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| s == "v4" || s == "v3")
        .unwrap_or_else(|| String::from("v3"));

    let effective_hot_slots = if hot_slots_explicit {
        cli_hot_slots
    } else if let Some(hs) = manifest_hot_slots.filter(|&n| n > 0) {
        hs
    } else if let Some(ref rows) = hot_eids {
        let non_empty: Vec<usize> = rows.iter().map(|r| r.len()).filter(|&n| n > 0).collect();
        if !non_empty.is_empty() {
            let sum: usize = non_empty.iter().sum();
            (sum + non_empty.len() / 2) / non_empty.len()
        } else if manifest_hot_slots == Some(0) {
            0
        } else {
            cli_hot_slots
        }
    } else if let Some(hs) = manifest_hot_slots {
        hs
    } else {
        cli_hot_slots
    };

    Some(HotInitManifestMeta {
        elastic_hot_slots,
        stage_tile_experts,
        effective_hot_slots,
        cpushare_prefill,
        recall_tier,
        hot_eids,
        cold_rank_order,
    })
}

/// Authoritative cold-start Context Recall tier configuration on `XFlareMailbox::sam_ctrl`.
///
/// MUST execute strictly AFTER `mb.init_header()` / `mb.init_header_tp()` (which zeros `sam_ctrl`)
/// and strictly BEFORE `mb_addr_slot.store(mb_desc.address, Ordering::Release)` so the background
/// `HostExpertEngine` / `xflare-sam` thread observes `mode_flags` & `enabled` race-free via `Acquire`.
fn configure_mailbox_recall_tier(mb: &XFlareMailbox, recall_tier: &str, rest_repo_mounted: bool) {
    let low_override: u32 = std::env::var("XFLARE_RECALL_MODE_FLAGS")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .map(|v| v & 0xFF)
        .unwrap_or(0);
    if recall_tier.eq_ignore_ascii_case("v4") {
        let flags = SAM_MODE_FLAG_V4_GPU_SAM | low_override;
        mb.sam_ctrl.mode_flags.store(flags, Ordering::Relaxed);
        let sam_env_off = std::env::var("XFLARE_SAM_ENABLE").ok().as_deref() == Some("0");
        let eff_en = if rest_repo_mounted && !sam_env_off { 1u32 } else { 0u32 };
        mb.sam_ctrl.enabled.store(eff_en, Ordering::Release);
    } else if low_override != 0 {
        mb.sam_ctrl.mode_flags.store(low_override, Ordering::Release);
    }
}

struct NumaInterleaveGuard {
    active: bool,
}

impl NumaInterleaveGuard {
    const MPOL_DEFAULT: libc::c_int = 0;
    const MPOL_INTERLEAVE: libc::c_int = 3;
    const SYS_SET_MEMPOLICY: libc::c_long = 238;

    fn activate(phys_node_ids: &[usize]) -> Self {
        if phys_node_ids.len() < 2 {
            return Self { active: false };
        }
        let default_mask: u64 = xflare_cpu::build_phys_numa_mask(phys_node_ids, true);
        let mask: u64 = std::env::var("XFLARE_HOST_NUMA_MASK")
            .ok()
            .and_then(|s| u64::from_str_radix(s.trim().trim_start_matches("0x").trim_start_matches("0X"), 16).ok())
            .filter(|&m| m != 0)
            .unwrap_or(default_mask);
        let rc = unsafe {
            libc::syscall(
                Self::SYS_SET_MEMPOLICY,
                Self::MPOL_INTERLEAVE,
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
            Self { active: true }
        } else {
            Self { active: false }
        }
    }
}

impl Drop for NumaInterleaveGuard {
    fn drop(&mut self) {
        if self.active {
            self.active = false;
            unsafe {
                let _ = libc::syscall(
                    Self::SYS_SET_MEMPOLICY,
                    Self::MPOL_DEFAULT,
                    std::ptr::null::<u64>(),
                    0usize,
                );
            }
        }
    }
}

#[cfg(any(target_os = "linux", test))]
fn parse_stage_reserve_bytes(raw: Option<&str>) -> Option<usize> {
    let gib: f64 = raw?.trim().parse::<f64>().ok()?;
    if !(gib > 0.0 && gib.is_finite()) {
        return None;
    }
    let scaled = gib * (1u64 << 30) as f64;
    if !(scaled.is_finite() && scaled >= 1.0 && scaled < (usize::MAX - 4096) as f64) {
        return None;
    }
    let raw_bytes = scaled as usize;
    let aligned = raw_bytes.checked_add(4095)? & !4095usize;
    if aligned == 0 { None } else { Some(aligned) }
}

/// Temporary anonymous NUMA cushion held across `NativeModel::load()` when
/// `XFLARE_STAGE_RESERVE_GIB` is set.
///
/// On multi-socket hosts running `numactl --preferred=<node>` with large `--host-kv-gib`,
/// Helios populates its pinned Host-KV slab inside `NativeModel::load()` *before* `xflare-cpu`
/// allocates its per-rank pinned `Stage-DMA` slabs. Holding an anonymous preferred-node cushion
/// during `NativeModel::load()` forces excess Host-KV pages to spill cleanly to the peer NUMA
/// node, then `Drop` unmaps the cushion right before `Stage-DMA` initializes so `Stage-DMA`
/// lands 100% locally on the GPU's NUMA socket.
#[cfg(target_os = "linux")]
struct NumaStageReserve {
    ptr: *mut libc::c_void,
    len: usize,
    node: usize,
}

#[cfg(target_os = "linux")]
impl NumaStageReserve {
    fn from_env(default_node: Option<usize>) -> Option<Self> {
        const MPOL_PREFERRED: i32 = 1;
        const MADV_POPULATE_WRITE: i32 = 23;
        let raw_env = std::env::var("XFLARE_STAGE_RESERVE_GIB").ok();
        let len = parse_stage_reserve_bytes(raw_env.as_deref())?;
        let node = std::env::var("XFLARE_NUMA_NODE")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .or(default_node)
            .unwrap_or(0);
        unsafe {
            let ptr = libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            );
            if ptr == libc::MAP_FAILED {
                eprintln!(
                    "[xflare-serve] WARNING: XFLARE_STAGE_RESERVE_GIB ({:.2} GiB) mmap failed; skipping cushion",
                    len as f64 / (1u64 << 30) as f64
                );
                return None;
            }
            if node < 64 {
                let nodemask: libc::c_ulong = 1u64 << node;
                let _ = libc::syscall(
                    libc::SYS_mbind,
                    ptr,
                    len,
                    MPOL_PREFERRED,
                    &nodemask as *const libc::c_ulong,
                    64usize,
                    0u32,
                );
            }
            if std::env::var("XFLARE_STAGE_NO_THP").ok().as_deref() == Some("1") {
                let _ = libc::madvise(ptr, len, libc::MADV_NOHUGEPAGE);
            }
            let t0 = Instant::now();
            if libc::madvise(ptr, len, MADV_POPULATE_WRITE) != 0 {
                let p = ptr as *mut u8;
                for off in (0..len).step_by(4096) {
                    std::ptr::write_volatile(p.add(off), 0);
                }
            }
            eprintln!(
                "[xflare-serve] Reserved {:.2} GiB temporary NUMA-{} cushion for Stage-DMA in {:.2}s (will release after NativeModel::load)",
                len as f64 / (1u64 << 30) as f64,
                node,
                t0.elapsed().as_secs_f64(),
            );
            Some(Self { ptr, len, node })
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for NumaStageReserve {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
            eprintln!(
                "[xflare-serve] Released {:.2} GiB temporary NUMA-{} cushion for Stage-DMA",
                self.len as f64 / (1u64 << 30) as f64,
                self.node,
            );
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cli = match CliArgs::parse(&args) {
        Ok(c) => c,
        Err(err) => {
            if err.starts_with("Unknown argument:") {
                eprintln!("{err}");
                std::process::exit(2);
            }
            return Err(err.into());
        }
    };
    let CliArgs {
        core_path,
        pool_manifest,
        bind,
        served_name,
        api_key,
        lanes_per_node,
        hot_slots,
        hot_slots_explicit,
        prestash_k,
        dyn_swaps,
        seed_profile,
        dump_profile,
        use_nta,
        verify_weights,
        inspect_only,
        console_telemetry,
        boot_warmup,
        engram_cache_gib,
        engram_storage,
        engram_workers,
        host_kv_gib,
        kv_compression,
        prefix_cache_bg_batch_mib,
        mtp_draft_tokens,
        mtp_token_budget,
        gpu_reserve_gib,
        scheduler_policy,
        spec_fixed_width,
        adaptive_alpha,
        vram_exclusive,
        cold_tail_pct,
        publisher_keys,
        devices,
        max_concurrency_arg,
        rest_repo,
    } = cli;
    let effective_rest_repo = rest_repo.or_else(|| {
        std::env::var("XFLARE_REST_REPO_TOKENS_PATH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
    });
    let rest_repo_mounted = effective_rest_repo.as_ref().is_some_and(|p| p.is_file());

    validate_cli_compatibility(vram_exclusive, &devices)?;
    let core_path = core_path.ok_or("Missing required --core <PATH>")?;
    let t_boot = Instant::now();
    let allow_fadv_dontneed = std::env::var("XFLARE_FADV_DONTNEED")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    #[cfg(unix)]
    let core_cache_lock = if !inspect_only {
        DirCacheLockGuard::acquire_and_evict_pre(
            core_path.clone(),
            Vec::new(),
            "core_dir",
            allow_fadv_dontneed,
        )
    } else {
        None
    };
    #[cfg(unix)]
    let pool_cache_lock = if !inspect_only {
        pool_manifest.as_ref().and_then(|pm| {
            let pool_dir = pm.parent().unwrap_or_else(|| Path::new(".")).to_path_buf();
            let extra = collect_xfw_pool_shard_paths(pm);
            DirCacheLockGuard::acquire_and_evict_pre(
                pool_dir,
                extra,
                "cold_tier_pool",
                allow_fadv_dontneed,
            )
        })
    } else {
        None
    };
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
    let numa_interleave_guard = NumaInterleaveGuard::activate(&host_topo.phys_node_ids);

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
            let rest_p = effective_rest_repo.clone();
            let core_for_tier = core_path.clone();
            cpu_thread = Some(thread::spawn(move || {
                let t_pool = Instant::now();
                let mut explicit_hot: Option<Vec<Vec<u16>>> = None;
                let mut parsed_hot_eids: Option<Vec<Vec<u16>>> = None;
                let mut parsed_cold_rank_order: Option<Vec<Vec<u16>>> = None;
                let mut stage_tile_experts_meta: usize = 32;
                let mut elastic_slots_meta: usize = 0;
                let mut eff_hot_slots: usize = hot_slots;
                let mut cpushare_prefill_meta: bool = false;
                let hot_init_path = core_for_tier.join("xflare_hot_init.json");
                if hot_init_path.is_file() {
                    if let Ok(txt) = std::fs::read_to_string(&hot_init_path) {
                        if let Some(meta) = parse_hot_init_manifest_str(&txt, hot_slots, hot_slots_explicit) {
                            elastic_slots_meta = meta.elastic_hot_slots;
                            stage_tile_experts_meta = meta.stage_tile_experts;
                            eff_hot_slots = meta.effective_hot_slots;
                            cpushare_prefill_meta = meta.cpushare_prefill;
                            parsed_cold_rank_order = meta.cold_rank_order;
                            if let Some(parsed) = meta.hot_eids {
                                if vram_exclusive {
                                    explicit_hot = Some(parsed.clone());
                                }
                                parsed_hot_eids = Some(parsed);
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
                    hot_slots: eff_hot_slots,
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
                        ((host_kv_gib + 4.0) * (1u64 << 30) as f64) as usize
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
                        let eff_hot = ((eff_hot_slots + elastic_slots_meta) as f64).min(ne);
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
                                    hot_slots: eff_hot_slots,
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
                                    cold_rank_order: parsed_cold_rank_order.clone(),
                                    stage_tile_experts: stage_tile_experts_meta,
                                    cpushare_prefill: cpushare_prefill_meta,
                                    rest_repo_path: rest_p.clone(),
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
        eprintln!(
            "[{}] [xtier] xflare-{}: hooks installed (world_size={}, devices={:?})",
            local_timestamp(),
            env!("CARGO_PKG_VERSION"),
            world_size,
            devices
        );
        eprintln!("[{}] Load weight begin (GPU Core + XFW pool)", local_timestamp());
    }
    // Pre-resolve `XFLARE_ENGRAM_PIN_BASE=auto` BEFORE `NativeModel::load` so Helios pins
    // Engram delivery threads strictly to topology-detected spare SMT CPUs (avoiding CPU 0,
    // active MoE lanes, main poll CPU, stage-ring-r0, and xflare-sam across 128T/256T/384T hosts).
    let raw_engram_pin = std::env::var("XFLARE_ENGRAM_PIN_BASE").ok();
    if raw_engram_pin
        .as_deref()
        .map(str::trim)
        .unwrap_or("auto")
        .eq_ignore_ascii_case("auto")
    {
        let want = engram_workers
            .unwrap_or(4)
            .max(1)
            .max(world_size.saturating_mul(2));
        let spare = xflare_cpu::pick_engram_spare_cpus(&host_topo, lanes_per_node, want);
        if !spare.is_empty() {
            let csv = spare
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join(",");
            eprintln!("[xflare-serve] Auto-pinned Helios Engram readers to spare SMT CPUs: {csv}");
            unsafe {
                std::env::set_var("XFLARE_ENGRAM_PIN_BASE", &csv);
            }
        }
    }

    #[cfg(target_os = "linux")]
    let mut stage_numa_reserve = if !inspect_only && pool_manifest.is_some() {
        let default_node = if world_size > 1 {
            gpu_numa_node_hint(devices[0], &host_topo)
        } else {
            host_topo.phys_node_ids.first().copied()
        };
        NumaStageReserve::from_env(default_node)
    } else {
        None
    };

    let progress = StartupProgress::stderr();
    let devices_i32: Vec<i32> = devices.iter().map(|&d| d as i32).collect();
    let owner = unsafe { NativeModel::load(authorized, &devices_i32, &load_options, &progress)? };
    #[cfg(unix)]
    if let Some(ref lock) = core_cache_lock {
        let _ = lock.evict_post_load(allow_fadv_dontneed);
    }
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

    // P1-3: Idempotently activate SM120 Persisting L2 cache limit on Helios Native/Green context(s).
    let _ = xflare_cpu::swap::configure_persisting_l2_for_ctx(manifest.context);
    for pm in &peer_manifests {
        let _ = xflare_cpu::swap::configure_persisting_l2_for_ctx(pm.context);
    }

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
        #[cfg(unix)]
        if let Some(ref lock) = pool_cache_lock {
            let _ = lock.evict_post_load(allow_fadv_dontneed);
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
        let core_recall_tier = std::fs::read_to_string(core_path.join("xflare_hot_init.json"))
            .ok()
            .and_then(|txt| parse_hot_init_manifest_str(&txt, hot_slots, hot_slots_explicit))
            .map(|m| m.recall_tier)
            .unwrap_or_else(|| String::from("v3"));
        unsafe {
            let mb = &*(mb_desc.address as *const XFlareMailbox);
            configure_mailbox_recall_tier(mb, &core_recall_tier, rest_repo_mounted);
        }
        eprintln!(
            "[xflare-serve] Configured Context Recall tier='{}' (rest_repo_mounted={})",
            core_recall_tier, rest_repo_mounted
        );
        #[cfg(target_os = "linux")]
        drop(stage_numa_reserve.take());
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
    drop(numa_interleave_guard);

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
    #[cfg(unix)]
    {
        drop(pool_cache_lock);
        drop(core_cache_lock);
    }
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

    #[test]
    fn test_cli_args_parse_bounds_checks_missing_values() {
        for flag in [
            "--core",
            "--pool",
            "--bind",
            "--lanes-per-node",
            "--hot-slots",
            "--prestash-k",
            "--dyn-swaps",
            "--devices",
            "--max-concurrency",
        ] {
            let args = vec!["xflare-serve".to_string(), flag.to_string()];
            let err = CliArgs::parse(&args).unwrap_err();
            assert!(err.contains("Missing value"), "flag {flag} produced unexpected err: {err}");
        }

        let ok_args = vec![
            "xflare-serve".to_string(),
            "--core".to_string(),
            "/tmp/core".to_string(),
            "--hot-slots".to_string(),
            "115".to_string(),
            "--no-warmup".to_string(),
        ];
        let parsed = CliArgs::parse(&ok_args).unwrap();
        assert_eq!(parsed.hot_slots, 115);
        assert!(parsed.hot_slots_explicit);
        assert!(!parsed.boot_warmup);
    }

    #[test]
    fn test_hot_init_manifest_derives_hot_slots_and_cold_rank_order() {
        // 1. Explicit manifest `hot_slots` + `cold_rank_order` without CLI `--hot-slots`
        let json1 = r#"{
            "hot_slots": 115,
            "stage_tile_experts": 32,
            "hot_eids": [[0, 1, 2], [3, 4, 5]],
            "cold_rank_order": [[7, 6, 5, 4, 3], [2, 1, 0, 7, 6]]
        }"#;
        let m1 = parse_hot_init_manifest_str(json1, 60, false).unwrap();
        assert_eq!(m1.effective_hot_slots, 115);
        assert_eq!(m1.cold_rank_order.as_ref().unwrap()[0], vec![7, 6, 5, 4, 3]);

        // 2. CLI `--hot-slots 96` explicitly overrides manifest
        let m_cli = parse_hot_init_manifest_str(json1, 96, true).unwrap();
        assert_eq!(m_cli.effective_hot_slots, 96);

        // 3. Dense prefix (`hot_slots: 0` because L0 is `[]`, while routed layers have non-empty `hot_eids`)
        let json_dense_prefix = r#"{
            "hot_slots": 0,
            "hot_eids": [[], [], [10, 11, 12, 13], [20, 21, 22, 23]]
        }"#;
        let m_dense = parse_hot_init_manifest_str(json_dense_prefix, 60, false).unwrap();
        assert_eq!(m_dense.effective_hot_slots, 4);

        // 4. True S=0 Core (`hot_slots: 0` and all `hot_eids` empty)
        let json_s0 = r#"{"hot_slots": 0, "hot_eids": [[], []]}"#;
        let m_s0 = parse_hot_init_manifest_str(json_s0, 60, false).unwrap();
        assert_eq!(m_s0.effective_hot_slots, 0);

        // 5. Socket-1 physical NUMA mask mapping (`[4, 5, 6, 7]` -> `0xE0`)
        assert_eq!(xflare_cpu::build_phys_numa_mask(&[4, 5, 6, 7], true), 0xE0);
        assert_eq!(m_s0.recall_tier, "v3", "missing recall_tier must default to v3 for legacy Cores");
    }

    #[test]
    fn test_recall_tier_manifest_and_mailbox_configuration() {
        let json_v4 = r#"{"hot_slots": 61, "recall_tier": "v4", "hot_eids": [[0, 1]]}"#;
        let m_v4 = parse_hot_init_manifest_str(json_v4, 60, false).unwrap();
        assert_eq!(m_v4.recall_tier, "v4");

        let json_legacy = r#"{"hot_slots": 61, "hot_eids": [[0, 1]]}"#;
        let m_leg = parse_hot_init_manifest_str(json_legacy, 60, false).unwrap();
        assert_eq!(m_leg.recall_tier, "v3");

        let layout = std::alloc::Layout::new::<XFlareMailbox>();
        let raw = unsafe { std::alloc::alloc_zeroed(layout) as *mut XFlareMailbox };
        assert!(!raw.is_null());
        let mb = unsafe { &*raw };

        mb.init_header();
        configure_mailbox_recall_tier(mb, "v4", false);
        assert_eq!(mb.sam_ctrl.mode_flags.load(Ordering::Acquire) & SAM_MODE_FLAG_V4_GPU_SAM, SAM_MODE_FLAG_V4_GPU_SAM);
        assert_eq!(mb.sam_ctrl.enabled.load(Ordering::Acquire), 0);

        mb.init_header();
        configure_mailbox_recall_tier(mb, "v4", true);
        assert_eq!(mb.sam_ctrl.mode_flags.load(Ordering::Acquire) & SAM_MODE_FLAG_V4_GPU_SAM, SAM_MODE_FLAG_V4_GPU_SAM);
        assert_eq!(mb.sam_ctrl.enabled.load(Ordering::Acquire), 1);

        mb.init_header();
        configure_mailbox_recall_tier(mb, "v3", false);
        assert_eq!(mb.sam_ctrl.mode_flags.load(Ordering::Acquire) & SAM_MODE_FLAG_V4_GPU_SAM, 0);
        assert_eq!(mb.sam_ctrl.enabled.load(Ordering::Acquire), 1);

        unsafe { std::alloc::dealloc(raw as *mut u8, layout) };
    }

    #[test]
    fn test_p1_4_protected_paths_and_dual_flock_exclusivity() {
        assert!(is_protected_optane_or_engram_path(Path::new("/data/fast/p5800x1/dsv41-1214-engram/shard.safetensors")));
        assert!(is_protected_optane_or_engram_path(Path::new("/data/fast/p5800x2/anything.bin")));
        assert!(is_protected_optane_or_engram_path(Path::new("/data/fast/nvme1/core/weights/engram-0-weights.safetensors")));
        assert!(is_protected_optane_or_engram_path(Path::new("/tmp/foo/ENGRAM_scales.bin")));
        assert!(!is_protected_optane_or_engram_path(Path::new("/data/fast/cold1/xflare-pools/GLM-5.4-NVFP4/node0.xfw")));

        #[cfg(unix)]
        {
            let stamp = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
            let dir = std::env::temp_dir().join(format!("xflare_flock_test_{}_{}", std::process::id(), stamp));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("weights.bin"), vec![1u8; 4096]).unwrap();
            fs::write(dir.join("engram-0-weights.safetensors"), vec![2u8; 4096]).unwrap();

            // Sole owner: pre & post evict should touch weights.bin ONLY (skipping engram-0-weights.safetensors)
            let g1 = DirCacheLockGuard::acquire_and_evict_pre(dir.clone(), Vec::new(), "test", true).unwrap();
            assert_eq!(g1.evict_post_load(true), 1);

            // Second concurrent process/open-file-description holding LOCK_SH must block post-load eviction
            let peer_fd = File::open(&dir).unwrap();
            assert_eq!(unsafe { libc::flock(peer_fd.as_raw_fd(), libc::LOCK_SH) }, 0);
            assert_eq!(g1.evict_post_load(true), 0, "peer LOCK_SH must suppress POSIX_FADV_DONTNEED");

            // After peer drops LOCK_SH, g1 regains sole ownership and evicts cleanly
            drop(peer_fd);
            assert_eq!(g1.evict_post_load(true), 1, "sole LOCK_SH must allow POSIX_FADV_DONTNEED after peer exit");
            drop(g1);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn test_parse_stage_reserve_bytes() {
        assert_eq!(parse_stage_reserve_bytes(None), None);
        assert_eq!(parse_stage_reserve_bytes(Some("")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("0")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("-12")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("NaN")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("inf")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("abc")), None);
        assert_eq!(parse_stage_reserve_bytes(Some("73")), Some(73usize << 30));
        assert_eq!(parse_stage_reserve_bytes(Some(" 0.5 ")), Some(512usize << 20));
    }
}
