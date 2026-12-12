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
use xflare_cpu::lockstep_swap::{LockstepSwapConfig, LockstepSwapCoordinator};
use xflare_cpu::mailbox::{MAILBOX_ABI_VERSION, MAILBOX_ALLOC_BYTES, XFlareMailbox};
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

/// Issue silent `c=1` and `c=2` self-warmup requests directly to the local Helios listener (bypassing
/// `:8000` usage proxy) so CUDA Graphs, Helios's `batch=1` & `batch=2` speculative `CostModel`,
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
        if bytes != expected {
            return Err(format!(
                "Incompatible Core XFlareMailbox struct size: `{}` declares {} B, runtime expects {} B. Please re-export the Core.",
                path.display(),
                bytes,
                expected
            ));
        }
    }
    Ok(())
}

struct CliConfig {
    core_path: PathBuf,
    pool_manifest: Option<PathBuf>,
    bind: String,
    served_name: Option<String>,
    api_key: Option<String>,
    api_key_file: Option<PathBuf>,
    lanes_per_node: usize,
    hot_slots: usize,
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
    engram_workers: Option<usize>,
    engram_storage: Option<flare_helios::engram::Storage>,
    host_kv_gib: f64,
    mtp_draft_tokens: Option<usize>,
    scheduler_policy: Option<String>,
    spec_fixed_width: Option<usize>,
    adaptive_alpha: Option<f64>,
    vram_exclusive: bool,
    cold_tail_pct: f64,
    publisher_keys: Vec<PathBuf>,
    numa_nodes: Option<Vec<usize>>,
    devices: Vec<usize>,
}

impl std::fmt::Debug for CliConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CliConfig")
            .field("core_path", &self.core_path)
            .field("pool_manifest", &self.pool_manifest)
            .field("bind", &self.bind)
            .field("served_name", &self.served_name)
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .field("api_key_file", &self.api_key_file)
            .field("lanes_per_node", &self.lanes_per_node)
            .field("hot_slots", &self.hot_slots)
            .field("prestash_k", &self.prestash_k)
            .field("dyn_swaps", &self.dyn_swaps)
            .field("engram_storage", &self.engram_storage)
            .field("engram_cache_gib", &self.engram_cache_gib)
            .field("numa_nodes", &self.numa_nodes)
            .field("devices", &self.devices)
            .finish()
    }
}

fn parse_devices_csv(raw: &str) -> Result<Vec<usize>, Box<dyn std::error::Error>> {
    let mut out = Vec::new();
    for tok in raw.split(',') {
        let t = tok.trim();
        if t.is_empty() {
            continue;
        }
        let dev: usize = t
            .parse()
            .map_err(|e| format!("Invalid --devices entry '{t}': {e}"))?;
        if out.contains(&dev) {
            return Err(format!("Duplicate device ordinal {dev} in --devices '{raw}'").into());
        }
        out.push(dev);
    }
    if out.is_empty() {
        return Err("Empty --devices list".into());
    }
    Ok(out)
}

fn resolve_rank_numa_nodes(
    host_numa_nodes: usize,
    tp_size: usize,
    cli_numa_nodes: Option<&[usize]>,
) -> Result<Vec<Option<Vec<usize>>>, Box<dyn std::error::Error>> {
    if tp_size <= 1 {
        return Ok(vec![cli_numa_nodes.map(|s| s.to_vec())]);
    }
    if let Some(nodes) = cli_numa_nodes {
        if nodes.len() < tp_size || nodes.len() % tp_size != 0 {
            return Err(format!(
                "--numa-nodes count ({}) must be a positive multiple of TP world size ({tp_size})",
                nodes.len()
            )
            .into());
        }
        let per_rank = nodes.len() / tp_size;
        return Ok(nodes.chunks(per_rank).map(|c| Some(c.to_vec())).collect());
    }
    let parts = xflare_cpu::xfw::default_numa_partition(host_numa_nodes, tp_size)?;
    Ok(parts.into_iter().map(Some).collect())
}

fn parse_hot_init_meta(core_path: &Path) -> (usize, Option<Vec<Vec<u16>>>) {
    let hot_init_path = core_path.join("xflare_hot_init.json");
    let Ok(txt) = std::fs::read_to_string(&hot_init_path) else {
        return (0, None);
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&txt) else {
        return (0, None);
    };
    let elastic = val
        .get("elastic_hot_slots")
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let hot_eids = val.get("hot_eids").and_then(|v| v.as_array()).and_then(|rows| {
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
        if parsed.is_empty() { None } else { Some(parsed) }
    });
    (elastic, hot_eids)
}

fn parse_engram_storage(
    raw: &str,
) -> Result<Option<flare_helios::engram::Storage>, Box<dyn std::error::Error>> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "ram" => Ok(Some(flare_helios::engram::Storage::Ram)),
        "disk" => Ok(Some(flare_helios::engram::Storage::Disk)),
        other => Err(format!(
            "Invalid --engram-storage '{other}' (expected auto, ram, or disk)"
        )
        .into()),
    }
}

fn resolve_api_key(
    api_key: Option<String>,
    api_key_file: Option<&std::path::Path>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    if api_key.is_some() && api_key_file.is_some() {
        return Err("Conflicting --api-key and --api-key-file; specify at most one".into());
    }
    if let Some(path) = api_key_file {
        let raw = std::fs::read_to_string(path).map_err(|e| {
            format!("Failed to read --api-key-file '{}': {e}", path.display())
        })?;
        let trimmed = raw.trim().to_owned();
        if trimmed.is_empty() {
            return Err(format!(
                "--api-key-file '{}' is empty or whitespace-only; refusing fail-open auth",
                path.display()
            )
            .into());
        }
        return Ok(Some(trimmed));
    }
    if let Some(inline) = api_key {
        let trimmed = inline.trim().to_owned();
        if trimmed.is_empty() {
            return Err("--api-key must be non-empty; refusing fail-open auth".into());
        }
        return Ok(Some(trimmed));
    }
    Ok(None)
}

fn build_lockstep_swap_config(
    tp_world: usize,
    num_layers: usize,
    num_experts: usize,
    hot_slots_per_layer: Vec<usize>,
    dyn_swaps: usize,
    vram_exclusive: bool,
) -> LockstepSwapConfig {
    let capped_swaps = if vram_exclusive {
        // Under `--vram-exclusive`, Stage 1/2a share half of `MAX_SWAPS_PER_STEP` slabs for D2H
        // and Stage 2b uses the other half; keep coordinator budget aligned so ranks never desync.
        dyn_swaps.min(xflare_cpu::swap::MAX_SWAPS_PER_STEP / 2)
    } else {
        dyn_swaps.min(xflare_cpu::swap::MAX_SWAPS_PER_STEP)
    };
    let mut ls_cfg = LockstepSwapConfig::with_uniform_hot_slots(
        tp_world,
        num_layers,
        num_experts,
        0,
        capped_swaps,
    );
    ls_cfg.hot_slots_per_layer = hot_slots_per_layer;
    if vram_exclusive {
        ls_cfg.max_per_layer = ls_cfg.max_per_layer.min(2);
    }
    ls_cfg
}

fn apply_engram_load_options(
    opts: &mut LoadOptions,
    storage: Option<flare_helios::engram::Storage>,
    cache_gib: f64,
    workers: Option<usize>,
) -> Result<(), Box<dyn std::error::Error>> {
    if storage == Some(flare_helios::engram::Storage::Ram) && cache_gib > 0.0 {
        return Err(
            "--engram-storage ram cannot be combined with --engram-cache-gib > 0 (RAM storage loads full Engram tables without disk row cache)"
                .into(),
        );
    }
    if storage.is_some() {
        opts.embedding_table_storage = storage;
    }
    if cache_gib > 0.0 {
        opts.embedding_table_cache_bytes = Some((cache_gib * (1u64 << 30) as f64) as u64);
    }
    if let Some(w) = workers {
        opts.embedding_table_workers = Some(w);
    }
    Ok(())
}

fn next_arg<'a>(
    args: &'a [String],
    idx: &mut usize,
    flag: &str,
) -> Result<&'a str, Box<dyn std::error::Error>> {
    *idx += 1;
    args.get(*idx)
        .map(String::as_str)
        .ok_or_else(|| format!("Missing value for {flag}").into())
}

fn parse_cli_args(args: &[String]) -> Result<CliConfig, Box<dyn std::error::Error>> {
    let mut core_path: Option<PathBuf> = None;
    let mut pool_manifest: Option<PathBuf> = None;
    let mut bind = String::from("127.0.0.1:39504");
    let mut served_name: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut api_key_file: Option<PathBuf> = None;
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
    let mut engram_workers: Option<usize> = None;
    let mut engram_storage: Option<flare_helios::engram::Storage> = None;
    let mut host_kv_gib: f64 = 0.0;
    let mut mtp_draft_tokens: Option<usize> = None;
    let mut scheduler_policy: Option<String> = None;
    let mut spec_fixed_width: Option<usize> = None;
    let mut adaptive_alpha: Option<f64> = None;
    let mut vram_exclusive = false;
    let mut cold_tail_pct: f64 = 0.0;
    let mut publisher_keys: Vec<PathBuf> = Vec::new();
    let mut numa_nodes: Option<Vec<usize>> = None;
    let mut devices: Vec<usize> = vec![0];

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--core" => { core_path = Some(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--pool" => { pool_manifest = Some(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--bind" => { bind = next_arg(args, &mut i, flag)?.to_owned(); }
            "--served-model-name" => { served_name = Some(next_arg(args, &mut i, flag)?.to_owned()); }
            "--api-key" => { api_key = Some(next_arg(args, &mut i, flag)?.to_owned()); }
            "--api-key-file" => { api_key_file = Some(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--lanes-per-node" => { lanes_per_node = next_arg(args, &mut i, flag)?.parse()?; }
            "--hot-slots" => { hot_slots = next_arg(args, &mut i, flag)?.parse()?; }
            "--prestash-k" => { prestash_k = next_arg(args, &mut i, flag)?.parse()?; }
            "--dyn-swaps" => { dyn_swaps = next_arg(args, &mut i, flag)?.parse()?; }
            "--seed-profile" => { seed_profile = Some(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--dump-profile" => { dump_profile = Some(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--engram-cache-gib" => { engram_cache_gib = next_arg(args, &mut i, flag)?.parse()?; }
            "--engram-workers" => { engram_workers = Some(next_arg(args, &mut i, flag)?.parse()?); }
            "--engram-storage" => { engram_storage = parse_engram_storage(next_arg(args, &mut i, flag)?)?; }
            "--numa-nodes" => { numa_nodes = Some(xflare_cpu::numa::parse_numa_nodes_csv(next_arg(args, &mut i, flag)?)?); }
            "--devices" => { devices = parse_devices_csv(next_arg(args, &mut i, flag)?)?; }
            "--host-kv-gib" => { host_kv_gib = next_arg(args, &mut i, flag)?.parse()?; }
            "--mtp-draft-tokens" => { mtp_draft_tokens = Some(next_arg(args, &mut i, flag)?.parse()?); }
            "--scheduler-policy" => { scheduler_policy = Some(next_arg(args, &mut i, flag)?.to_owned()); }
            "--spec-fixed-width" => { spec_fixed_width = Some(next_arg(args, &mut i, flag)?.parse()?); }
            "--adaptive-alpha" => { adaptive_alpha = Some(next_arg(args, &mut i, flag)?.parse()?); }
            "--vram-exclusive" => { vram_exclusive = true; }
            "--cold-tail-pct" => { cold_tail_pct = next_arg(args, &mut i, flag)?.parse()?; }
            "--publisher-keys" => { publisher_keys.push(PathBuf::from(next_arg(args, &mut i, flag)?)); }
            "--no-nta" => { use_nta = false; }
            "--verify-weights" => { verify_weights = true; }
            "--inspect-only" => { inspect_only = true; }
            "--console-telemetry" => { console_telemetry = true; }
            "--no-warmup" => { boot_warmup = false; }
            other => {
                return Err(format!("Unknown argument: {other}").into());
            }
        }
        i += 1;
    }

    if api_key.is_some() && api_key_file.is_some() {
        return Err("Conflicting --api-key and --api-key-file; specify at most one".into());
    }
    let core_path = core_path.ok_or("Missing required --core <PATH>")?;
    Ok(CliConfig {
        core_path,
        pool_manifest,
        bind,
        served_name,
        api_key,
        api_key_file,
        lanes_per_node,
        hot_slots,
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
        engram_workers,
        engram_storage,
        host_kv_gib,
        mtp_draft_tokens,
        scheduler_policy,
        spec_fixed_width,
        adaptive_alpha,
        vram_exclusive,
        cold_tail_pct,
        publisher_keys,
        numa_nodes,
        devices,
    })
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let cli = parse_cli_args(&args)?;
    let core_path = cli.core_path;
    let pool_manifest = cli.pool_manifest;
    let bind = cli.bind;
    let served_name = cli.served_name;
    let auth_source = if cli.api_key_file.is_some() {
        "api-key-file"
    } else if cli.api_key.is_some() {
        "inline-api-key"
    } else {
        "disabled"
    };
    let cli_api_key = cli.api_key;
    let cli_api_key_file = cli.api_key_file;
    let lanes_per_node = cli.lanes_per_node;
    let hot_slots = cli.hot_slots;
    let prestash_k = cli.prestash_k;
    let dyn_swaps = cli.dyn_swaps;
    let seed_profile = cli.seed_profile;
    let dump_profile = cli.dump_profile;
    let use_nta = cli.use_nta;
    let verify_weights = cli.verify_weights;
    let inspect_only = cli.inspect_only;
    let console_telemetry = cli.console_telemetry;
    let boot_warmup = cli.boot_warmup;
    let engram_cache_gib = cli.engram_cache_gib;
    let engram_workers = cli.engram_workers;
    let engram_storage = cli.engram_storage;
    let host_kv_gib = cli.host_kv_gib;
    let mtp_draft_tokens = cli.mtp_draft_tokens;
    let scheduler_policy = cli.scheduler_policy;
    let spec_fixed_width = cli.spec_fixed_width;
    let adaptive_alpha = cli.adaptive_alpha;
    let vram_exclusive = cli.vram_exclusive;
    let cold_tail_pct = cli.cold_tail_pct;
    let publisher_keys = cli.publisher_keys;
    let cli_numa_nodes = cli.numa_nodes;
    let devices = cli.devices;
    let tp_world = devices.len();
    let t_boot = Instant::now();
    let publishers = load_publishers(&publisher_keys)?;
    eprintln!(
        "[xflare-serve] Opening Core {:?} ({} publisher profiles loaded, devices={:?})",
        core_path,
        publishers.len(),
        devices
    );

    let open_rank = if tp_world == 1 { Some(0) } else { None };
    let verified = VerifiedCore::open(&core_path, &publishers, open_rank)?;
    let ns = verified.publisher().namespace.clone();
    eprintln!(
        "[xflare-serve] Verified Core publisher={} (fingerprint={}, ranks={})",
        ns,
        verified.publisher().fingerprint(),
        verified.rank_count()
    );
    if verified.rank_count() != tp_world {
        return Err(format!(
            "Core has {} rank(s) but --devices specifies {} device(s) ({:?})",
            verified.rank_count(),
            tp_world,
            devices
        )
        .into());
    }
    let authorized = verified.authorize(&ns, verify_weights)?;

    // Interleave host heap allocations (`cpu_thread` + Helios Host-RAM KV Offload + Frontend/Vision)
    // across NUMA Nodes 1..7 (`0xFE` or `XFLARE_HOST_NUMA_MASK`) BEFORE spawning threads, while every
    // per-node `NumaBuffer` weight shard still binds strictly to its own node via `SYS_mbind(MPOL_BIND)`!
    let host_numa_nodes = xflare_cpu::numa::detect_numa_nodes_count();
    let set_host_policy = host_numa_nodes >= 2 || cli_numa_nodes.is_some();
    const MPOL_DEFAULT: libc::c_int = 0;
    const MPOL_INTERLEAVE: libc::c_int = 3;
    const SYS_SET_MEMPOLICY: libc::c_long = 238;
    if set_host_policy {
        let mask = xflare_cpu::numa::resolve_interleave_mask(
            xflare_cpu::numa::InterleavePurpose::HostHeap,
            host_numa_nodes,
            cli_numa_nodes.as_deref(),
        );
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

    #[derive(Clone)]
    struct RankSlots {
        mb_addr: Arc<AtomicUsize>,
        stage_addr: Arc<AtomicUsize>,
        stage_nbytes: Arc<AtomicUsize>,
        cuda_ctx: Arc<AtomicUsize>,
        cuda_ready: Arc<AtomicBool>,
        pool_ready: Arc<AtomicBool>,
        pool_failed: Arc<AtomicBool>,
    }
    impl RankSlots {
        fn new() -> Self {
            Self {
                mb_addr: Arc::new(AtomicUsize::new(0)),
                stage_addr: Arc::new(AtomicUsize::new(0)),
                stage_nbytes: Arc::new(AtomicUsize::new(0)),
                cuda_ctx: Arc::new(AtomicUsize::new(0)),
                cuda_ready: Arc::new(AtomicBool::new(false)),
                pool_ready: Arc::new(AtomicBool::new(false)),
                pool_failed: Arc::new(AtomicBool::new(false)),
            }
        }
    }

    // Launch per-rank O_DIRECT XFW pool loader(s) IN PARALLEL with GPU Core loading!
    let cpu_stop = Arc::new(AtomicBool::new(false));
    let rank_slots: Vec<RankSlots> = (0..tp_world).map(|_| RankSlots::new()).collect();
    let prior_fixed_ns_slot = Arc::new(AtomicUsize::new(14_000_000));
    let prior_ezeff_slot = Arc::new(AtomicUsize::new(65));
    let prior_kmiss_x100_slot = Arc::new(AtomicUsize::new(336));
    let prior_exp_layer_ns_slot = Arc::new(AtomicUsize::new(1_800_000));
    let api_key = if inspect_only {
        None
    } else {
        let k = resolve_api_key(cli_api_key, cli_api_key_file.as_deref())?;
        eprintln!("[xflare-serve] HTTP Bearer auth mode: {}", auth_source);
        k
    };

    let mut cpu_threads: Vec<thread::JoinHandle<()>> = Vec::new();
    let mut lockstep_coord: Option<Arc<LockstepSwapCoordinator>> = None;

    if !inspect_only {
        if let Some(pool_path) = pool_manifest.clone() {
            let is_tp_pool = xflare_cpu::xfw::is_tp_pool_manifest(&pool_path)?;
            if tp_world > 1 && !is_tp_pool {
                return Err(format!(
                    "--devices {:?} requires a TP pool manifest (`XFW_TP`), got single-rank pool {:?}",
                    devices, pool_path
                )
                .into());
            }
            if tp_world == 1 && is_tp_pool {
                return Err(format!(
                    "--devices {:?} (TP=1) cannot load TP pool manifest {:?}",
                    devices, pool_path
                )
                .into());
            }

            let rank_nodes = resolve_rank_numa_nodes(
                host_numa_nodes,
                tp_world,
                cli_numa_nodes.as_deref(),
            )?;
            let (elastic_slots_meta, hot_eids_meta) = parse_hot_init_meta(&core_path);

            if tp_world > 1 && dyn_swaps > 0 {
                let (tp_manifest, _) = xflare_cpu::xfw::resolve_rank_manifest_path(&pool_path, 0)?;
                if tp_manifest.tp_size != tp_world {
                    return Err(format!(
                        "TP pool {:?} has tp_size={} but --devices specifies {} device(s) ({:?})",
                        pool_path, tp_manifest.tp_size, tp_world, devices
                    )
                    .into());
                }
                let initial_slot_maps: Vec<Vec<u16>> = if let Some(ref rows) = hot_eids_meta {
                    if rows.len() != tp_manifest.num_layers {
                        return Err(format!(
                            "xflare_hot_init.json hot_eids rows ({}) != TP pool num_layers ({})",
                            rows.len(),
                            tp_manifest.num_layers
                        )
                        .into());
                    }
                    rows.clone()
                } else {
                    let s = hot_slots.min(tp_manifest.num_experts);
                    (0..tp_manifest.num_layers)
                        .map(|_| (0..s as u16).collect())
                        .collect()
                };
                let hot_slots_per_layer: Vec<usize> =
                    initial_slot_maps.iter().map(Vec::len).collect();
                if hot_slots_per_layer.iter().any(|&n| n > 0) {
                    let ls_cfg = build_lockstep_swap_config(
                        tp_world,
                        tp_manifest.num_layers,
                        tp_manifest.num_experts,
                        hot_slots_per_layer,
                        dyn_swaps,
                        vram_exclusive,
                    );
                    let eff_swaps = ls_cfg.max_swaps_per_step;
                    lockstep_coord = Some(Arc::new(LockstepSwapCoordinator::new(
                        ls_cfg,
                        initial_slot_maps,
                    )?));
                    eprintln!(
                        "[xflare-serve] Initialized LockstepSwapCoordinator (tp_world={}, layers={}, experts={}, max_swaps={})",
                        tp_world, tp_manifest.num_layers, tp_manifest.num_experts, eff_swaps
                    );
                }
            }

            let cold_k = if cold_tail_pct > 0.0 {
                std::fs::read_to_string(&pool_path)
                    .ok()
                    .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
                    .and_then(|v| v.get("num_experts").and_then(|e| e.as_u64()))
                    .map(|ne| ((ne as f64) * (cold_tail_pct / 100.0)).round() as usize)
                    .unwrap_or(0)
            } else {
                0
            };

            for (rank, &gpu_dev) in devices.iter().enumerate() {
                let slots = rank_slots[rank].clone();
                let stop_flag = Arc::clone(&cpu_stop);
                let p_fixed_slot = Arc::clone(&prior_fixed_ns_slot);
                let p_ezeff_slot = Arc::clone(&prior_ezeff_slot);
                let p_kmiss_slot = Arc::clone(&prior_kmiss_x100_slot);
                let p_explayer_slot = Arc::clone(&prior_exp_layer_ns_slot);
                let pool_p = pool_path.clone();
                let dump_p = if rank == 0 { dump_profile.clone() } else { None };
                let seed_p = seed_profile.clone();
                let rank_numa = rank_nodes[rank].clone();
                let explicit_hot = if vram_exclusive { hot_eids_meta.clone() } else { None };
                let coord_rank = lockstep_coord.as_ref().map(|c| (rank, Arc::clone(c)));

                cpu_threads.push(thread::spawn(move || {
                    let t_pool = Instant::now();
                    let tier_cfg = xflare_cpu::xfw::PoolTierConfig {
                        vram_exclusive,
                        hot_slots,
                        seed_profile_path: seed_p.clone(),
                        explicit_hot_eids: explicit_hot,
                        cold_tail_experts: cold_k,
                        spare_swap_slots_per_layer: if vram_exclusive { 2 } else { 0 },
                        spare_cold_slots_per_layer: if cold_k > 0 { cold_k.min(5) } else { 0 },
                    };
                    let loaded = if tp_world == 1 {
                        HostExpertEngine::from_xfw_pool_tiered_on_nodes(
                            &pool_p,
                            lanes_per_node,
                            use_nta,
                            &tier_cfg,
                            rank_numa.as_deref(),
                        )
                    } else {
                        HostExpertEngine::from_tp_pool_rank(
                            &pool_p,
                            rank,
                            lanes_per_node,
                            use_nta,
                            &tier_cfg,
                            rank_numa.as_deref(),
                        )
                    };
                    match loaded {
                        Ok((xfw_manifest, mut engine)) => {
                            let active_nodes = engine.active_node_ids().to_vec();
                            if rank == 0 {
                                let nl = (xfw_manifest.num_layers.max(1)) as f64;
                                let ne = (xfw_manifest.num_experts.max(1)) as f64;
                                let eff_hot = ((hot_slots + elastic_slots_meta) as f64).min(ne);
                                let miss_frac = ((ne - eff_hot) / ne).clamp(0.05, 1.0);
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
                                let t_exp_ns = 3_000.0 + avg_exp_bytes / 500.0;
                                let fixed_ns = (nl * 290_000.0) as usize;
                                let e_eff = ((ne - eff_hot) * 0.20).clamp(24.0, 96.0) as usize;
                                let k_miss_x100 = ((3.8 * miss_frac) * 100.0).clamp(50.0, 800.0) as usize;
                                let exp_layer_ns = (nl * t_exp_ns) as usize;
                                p_fixed_slot.store(fixed_ns.max(6_000_000), Ordering::Relaxed);
                                p_ezeff_slot.store(e_eff.max(16), Ordering::Relaxed);
                                p_kmiss_slot.store(k_miss_x100.max(50), Ordering::Relaxed);
                                p_explayer_slot.store(exp_layer_ns.max(200_000), Ordering::Relaxed);
                            }
                            let ram_slots_l0 = engine
                                .tier_plan
                                .as_ref()
                                .and_then(|p| p.layer_ram_slots.first().copied())
                                .unwrap_or(xfw_manifest.num_experts as u16);

                            eprintln!(
                                "[xflare-serve] Rank {rank} (GPU {gpu_dev}, NUMA {:?}): Loaded {} pool '{}' ({}L x {}E, ram_slots/L={}, vram_excl={}, elastic_slots={}, cold_tail={}E, lanes={}/node, nta={}, prestash_k={}) in {:.2}s",
                                active_nodes,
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
                            slots.pool_ready.store(true, Ordering::Release);
                            let worker_numa = if tp_world > 1 {
                                Some(active_nodes)
                            } else {
                                rank_numa
                            };
                            while !stop_flag.load(Ordering::Acquire) {
                                let addr = slots.mb_addr.load(Ordering::Acquire);
                                if addr != 0 {
                                    let cfg = MailboxServeConfig {
                                        num_layers: xfw_manifest.num_layers,
                                        hot_slots,
                                        prestash_k,
                                        seed_profile_path: seed_p,
                                        dump_profile_path: dump_p,
                                        stage_slab_addr: slots.stage_addr.load(Ordering::Acquire),
                                        stage_slab_nbytes: slots.stage_nbytes.load(Ordering::Acquire),
                                        dyn_swaps_per_step: dyn_swaps,
                                        cuda_context: slots.cuda_ctx.load(Ordering::Acquire),
                                        cuda_ready: Some(Arc::clone(&slots.cuda_ready)),
                                        numa_nodes: worker_numa,
                                        lockstep_swap: coord_rank,
                                    };
                                    let mb = unsafe { &*(addr as *const XFlareMailbox) };
                                    engine.serve_mailbox_loop_with_config(mb, &stop_flag, cfg);
                                    break;
                                }
                                thread::sleep(Duration::from_millis(5));
                            }
                        }
                        Err(e) => {
                            eprintln!(
                                "[xflare-serve] FATAL: rank {rank} (GPU {gpu_dev}) failed to load XFW pool {:?}: {e}",
                                pool_p
                            );
                            slots.pool_failed.store(true, Ordering::Release);
                        }
                    }
                }));
            }
        }
    }

    let mut load_options = LoadOptions::default();
    apply_engram_load_options(&mut load_options, engram_storage, engram_cache_gib, engram_workers)?;
    if let Some(st) = engram_storage {
        eprintln!("[xflare-serve] Engram storage mode: {:?}", st);
    }
    if host_kv_gib > 0.0 {
        let bytes = (host_kv_gib * (1u64 << 30) as f64) as u64;
        load_options.prefix_cache.memory_bytes = Some(bytes);
        eprintln!(
            "[xflare-serve] Enabled Helios native Host-RAM KV Offload: {:.2} GiB ({} B)",
            host_kv_gib, bytes
        );
    }
    if let Some(dt) = mtp_draft_tokens {
        load_options.mtp_draft_tokens = Some(dt);
    }

    if console_telemetry {
        eprintln!("[{}] [xtier] xflare-0.2.0: hooks installed", local_timestamp());
        eprintln!("[{}] Load weight begin (GPU Core + XFW pool)", local_timestamp());
    }
    let progress = StartupProgress::stderr();
    let device_ordinals: Vec<i32> = devices.iter().map(|&d| d as i32).collect();
    let owner = unsafe { NativeModel::load(authorized, &device_ordinals, &load_options, &progress)? };
    if console_telemetry {
        eprintln!("[{}] Load weight begin (MTP draft + CUDA graphs ready)", local_timestamp());
        eprintln!("[{}] KV Cache is allocated (native paged KV)", local_timestamp());
        eprintln!("[{}] CUDA graph begin (static Ignition Core mapped)", local_timestamp());
    }
    struct CpuThreadGuard {
        stop: Arc<AtomicBool>,
        lockstep_coord: Option<Arc<LockstepSwapCoordinator>>,
        handles: Vec<thread::JoinHandle<()>>,
    }
    impl CpuThreadGuard {
        fn stop_and_join(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            if let Some(ref coord) = self.lockstep_coord {
                coord.cancel();
            }
            for h in self.handles.drain(..) {
                let _ = h.join();
            }
        }
    }
    impl Drop for CpuThreadGuard {
        fn drop(&mut self) {
            self.stop_and_join();
        }
    }

    // Declared after `owner`, so reverse drop order stops/joins all CPU
    // responders before `owner` destroys CUDA contexts and unmaps mailboxes.
    let mut cpu_guard = CpuThreadGuard {
        stop: Arc::clone(&cpu_stop),
        lockstep_coord: lockstep_coord.clone(),
        handles: cpu_threads,
    };

    let mut manifests = owner.manifests()?;
    if manifests.len() != tp_world {
        return Err(format!(
            "Loaded {} rank manifest(s) from core, expected {} for --devices {:?}",
            manifests.len(),
            tp_world,
            devices
        )
        .into());
    }

    let mut rank_buf_info: Vec<(usize, bool, Option<usize>)> = Vec::with_capacity(tp_world);
    for (rank, m) in manifests.iter().enumerate() {
        let buffer_refs: Vec<(&str, usize)> = m
            .buffers
            .iter()
            .map(|b| (b.name.as_str(), b.nbytes))
            .collect();
        let (mb_idx, mailbox_used_fallback) = find_mailbox_buffer_index(
            &buffer_refs,
            XFlareMailbox::byte_size(),
            MAILBOX_ALLOC_BYTES,
        )?;
        let stg_idx = find_stage_slab_buffer_index(&buffer_refs, mailbox_used_fallback);
        let mb_desc = &m.buffers[mb_idx];
        eprintln!(
            "[xflare-serve] Rank {rank} (GPU {}): Mapped `xflare_mailbox` (`{}`) at UVA=0x{:x} ({} B, ABI v{}, struct={} B){} · {} graphs loaded in {:.2}s",
            devices[rank],
            mb_desc.name,
            mb_desc.address,
            mb_desc.nbytes,
            MAILBOX_ABI_VERSION,
            XFlareMailbox::byte_size(),
            if mailbox_used_fallback { " [host-0 fallback]" } else { "" },
            m.graphs.len(),
            t_boot.elapsed().as_secs_f64()
        );
        rank_buf_info.push((mb_idx, mailbox_used_fallback, stg_idx));
    }

    if inspect_only {
        for (rank, m) in manifests.iter().enumerate() {
            eprintln!(
                "[xflare-serve] --inspect-only rank {rank} GPU {} ({} graphs):",
                devices[rank],
                m.graphs.len()
            );
            for g in &m.graphs {
                eprintln!("  graph[r{rank}]: {}", g.name);
            }
        }
        eprintln!("[xflare-serve] INSPECT_OK");
        return Ok(());
    }

    if pool_manifest.is_some() {
        validate_core_mailbox_abi(&core_path.join("xflare_hot_init.json"))?;
        for (rank, m) in manifests.iter().enumerate() {
            let mb_desc = &m.buffers[rank_buf_info[rank].0];
            if mb_desc.nbytes < XFlareMailbox::byte_size() {
                return Err(format!(
                    "Rank {rank} xflare_mailbox too small: {} B < required {} B (alloc={})",
                    mb_desc.nbytes,
                    XFlareMailbox::byte_size(),
                    MAILBOX_ALLOC_BYTES
                )
                .into());
            }
        }
        // Wait for all per-rank XFW pool loaders to finish before exposing HTTP server
        while rank_slots.iter().any(|s| !s.pool_ready.load(Ordering::Acquire)) {
            if rank_slots.iter().any(|s| s.pool_failed.load(Ordering::Acquire)) {
                return Err("XFW CPU pool load failed".into());
            }
            thread::sleep(Duration::from_millis(20));
        }
        // Publish optional Phase 3 `xflare_stage_slab` & `xflare_mailbox` for every rank
        for (rank, m) in manifests.iter().enumerate() {
            let (mb_idx, _fb, stg_idx_opt) = rank_buf_info[rank];
            let mb_desc = &m.buffers[mb_idx];
            if let Some(stg_idx) = stg_idx_opt {
                let stg_desc = &m.buffers[stg_idx];
                eprintln!(
                    "[xflare-serve] Rank {rank} (GPU {}): Mapped Phase 3 `xflare_stage_slab` (`{}`) at UVA=0x{:x} ({:.2} MiB)",
                    devices[rank],
                    stg_desc.name,
                    stg_desc.address,
                    stg_desc.nbytes as f64 / (1024.0 * 1024.0)
                );
                rank_slots[rank].stage_addr.store(stg_desc.address, Ordering::Release);
                rank_slots[rank].stage_nbytes.store(stg_desc.nbytes, Ordering::Release);
            }
            rank_slots[rank].cuda_ctx.store(m.context, Ordering::Release);
            unsafe {
                let mb = &*(mb_desc.address as *const XFlareMailbox);
                mb.init_header();
            }
            rank_slots[rank].mb_addr.store(mb_desc.address, Ordering::Release);
        }
        // Wait for eager CUDA stream + DMA slab registration on every rank while GPUs are 100% idle!
        while rank_slots.iter().any(|s| !s.cuda_ready.load(Ordering::Acquire))
            && !cpu_stop.load(Ordering::Acquire)
        {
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
                let has_survivor = manifests[0].graphs.iter().any(|g| {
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
        for g in manifests[0].graphs.iter() {
            let is_any_spec = g.name.starts_with("speculative") || g.name.starts_with("packed-speculative");
            if is_any_spec && g.draft_tokens > 0 && g.batch_capacity <= 64 {
                wide_spec_batches[g.batch_capacity] = true;
            }
        }
        let mut calibrated_cnt = 0usize;
        let mut fallback_penalized_cnt = 0usize;
        let mut pruned_starvation_cnt = 0usize;
        for g in &mut manifests[0].graphs {
            let is_spec = g.name.starts_with("speculative")
                || (calibrate_packed && g.name.starts_with("packed-speculative"));
            if is_spec || g.name.starts_with("decode") {
                let b = g.batch_capacity;
                let p_usz = g.packed_tokens().max(1);
                let packed = p_usz as i32;
                let uniq_cold = p_e_eff * (1.0 - (1.0 - miss_p).powi(packed));
                let cpu_moe_ns = (uniq_cold * p_exp_layer_ns) as u64;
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
                    let draft_ns = if g.draft_tokens > 0 { 4_800_000.0 } else { 0.0 };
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
    let manifest0 = manifests.remove(0);
    let peers = (!manifests.is_empty()).then_some(flare_helios::execution::RankPeers::Threads(manifests));
    let bootstrap = Bootstrap::load(&config.to_string(), &manifest0)?;
    let max_ctx = bootstrap.model.limits.max_sequence_tokens;
    let server = match unsafe {
        Server::start(
            manifest0,
            bootstrap.model,
            bootstrap.frontend,
            bootstrap.images,
            bootstrap.server,
            peers,
        )
    } {
        Ok(s) => {
            s.attach_async_transfers(owner.async_transfer_handles());
            s
        }
        Err(err) => {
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
    if set_host_policy {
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
    fn test_parse_engram_storage_variants() {
        assert!(parse_engram_storage("auto").unwrap().is_none());
        assert!(parse_engram_storage(" Auto ").unwrap().is_none());
        assert_eq!(parse_engram_storage("ram").unwrap(), Some(flare_helios::engram::Storage::Ram));
        assert_eq!(parse_engram_storage("disk").unwrap(), Some(flare_helios::engram::Storage::Disk));
        assert!(parse_engram_storage("nvme").is_err());
    }

    #[test]
    fn test_resolve_api_key_file_and_conflict() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let key_path = std::env::temp_dir().join(format!("xflare-key-test-{nanos}.txt"));
        fs::write(&key_path, "  sk-test-secret-123\n").unwrap();

        assert_eq!(
            resolve_api_key(None, Some(&key_path)).unwrap().as_deref(),
            Some("sk-test-secret-123")
        );

        let empty_path = std::env::temp_dir().join(format!("xflare-key-empty-{nanos}.txt"));
        fs::write(&empty_path, "  \n").unwrap();
        assert!(resolve_api_key(None, Some(&empty_path)).is_err());
        assert!(resolve_api_key(Some("   ".into()), None).is_err());
        assert_eq!(
            resolve_api_key(Some("sk-inline".into()), None).unwrap().as_deref(),
            Some("sk-inline")
        );
        assert!(resolve_api_key(None, None).unwrap().is_none());

        let missing_path = std::env::temp_dir().join(format!("xflare-key-missing-{nanos}.txt"));
        assert!(resolve_api_key(None, Some(&missing_path)).is_err());
        assert!(resolve_api_key(Some("inline".into()), Some(&key_path)).is_err());

        let _ = fs::remove_file(&key_path);
        let _ = fs::remove_file(&empty_path);
    }

    #[test]
    fn test_apply_engram_load_options() {
        let mut opts = LoadOptions::default();
        apply_engram_load_options(&mut opts, None, 0.0, None).unwrap();
        assert!(opts.embedding_table_storage.is_none());
        apply_engram_load_options(&mut opts, Some(flare_helios::engram::Storage::Ram), 0.0, Some(4)).unwrap();
        assert_eq!(opts.embedding_table_storage, Some(flare_helios::engram::Storage::Ram));
        assert_eq!(opts.embedding_table_workers, Some(4));

        let mut opts_disk = LoadOptions::default();
        apply_engram_load_options(&mut opts_disk, Some(flare_helios::engram::Storage::Disk), 16.0, None).unwrap();
        assert_eq!(opts_disk.embedding_table_storage, Some(flare_helios::engram::Storage::Disk));
        assert_eq!(opts_disk.embedding_table_cache_bytes, Some(16 * (1u64 << 30)));

        // Helios selection rejects Storage::Ram + embedding_table_cache_bytes > 0
        let mut opts_bad = LoadOptions::default();
        assert!(apply_engram_load_options(&mut opts_bad, Some(flare_helios::engram::Storage::Ram), 8.0, None).is_err());
    }

    #[test]
    fn test_parse_cli_args_new_flags() {
        let args: Vec<String> = vec![
            "xflare-serve",
            "--core", "/tmp/core",
            "--pool", "/tmp/pool.json",
            "--engram-storage", "ram",
            "--api-key-file", "/tmp/test.key",
            "--numa-nodes", "0,1",
        ].into_iter().map(String::from).collect();
        let cli = parse_cli_args(&args).unwrap();
        assert_eq!(cli.engram_storage, Some(flare_helios::engram::Storage::Ram));
        assert_eq!(cli.api_key_file.as_deref(), Some(std::path::Path::new("/tmp/test.key")));
        assert_eq!(cli.numa_nodes.as_deref(), Some(&[0usize, 1][..]));

        let bad_conflict: Vec<String> = vec![
            "xflare-serve", "--core", "/tmp/c", "--pool", "/tmp/p",
            "--api-key", "abc", "--api-key-file", "/tmp/k",
        ].into_iter().map(String::from).collect();
        assert!(parse_cli_args(&bad_conflict).is_err());

        let bad_missing_val: Vec<String> = vec![
            "xflare-serve", "--core", "/tmp/c", "--api-key-file",
        ].into_iter().map(String::from).collect();
        assert!(parse_cli_args(&bad_missing_val).is_err());
    }


    #[test]
    fn test_parse_devices_csv_and_cli_devices() {
        assert_eq!(parse_devices_csv("0").unwrap(), vec![0]);
        assert_eq!(parse_devices_csv("0, 1").unwrap(), vec![0, 1]);
        assert!(parse_devices_csv("0,0").is_err());
        assert!(parse_devices_csv(" ").is_err());
        assert!(parse_devices_csv("0,gpu1").is_err());

        let args: Vec<String> = vec![
            "xflare-serve", "--core", "/tmp/core", "--devices", "0,1",
        ].into_iter().map(String::from).collect();
        let cli = parse_cli_args(&args).unwrap();
        assert_eq!(cli.devices, vec![0, 1]);

        let def_args: Vec<String> = vec![
            "xflare-serve", "--core", "/tmp/core",
        ].into_iter().map(String::from).collect();
        assert_eq!(parse_cli_args(&def_args).unwrap().devices, vec![0]);
    }

    #[test]
    fn test_resolve_rank_numa_nodes() {
        assert_eq!(resolve_rank_numa_nodes(2, 1, None).unwrap(), vec![None]);
        assert_eq!(
            resolve_rank_numa_nodes(2, 1, Some(&[0, 1])).unwrap(),
            vec![Some(vec![0, 1])]
        );
        assert_eq!(
            resolve_rank_numa_nodes(2, 2, None).unwrap(),
            vec![Some(vec![0]), Some(vec![1])]
        );
        assert_eq!(
            resolve_rank_numa_nodes(2, 2, Some(&[0, 1])).unwrap(),
            vec![Some(vec![0]), Some(vec![1])]
        );
        assert_eq!(
            resolve_rank_numa_nodes(4, 2, Some(&[0, 1, 2, 3])).unwrap(),
            vec![Some(vec![0, 1]), Some(vec![2, 3])]
        );
        assert!(resolve_rank_numa_nodes(2, 2, Some(&[0])).is_err());
        assert!(resolve_rank_numa_nodes(2, 2, Some(&[0, 1, 2])).is_err());
    }

    #[test]
    fn test_cli_config_debug_redacts_api_key() {
        let args: Vec<String> = vec![
            "xflare-serve", "--core", "/tmp/core", "--api-key", "super-secret-xyz",
        ].into_iter().map(String::from).collect();
        let cli = parse_cli_args(&args).unwrap();
        let dbg = format!("{cli:?}");
        assert!(dbg.contains("[REDACTED]"));
        assert!(!dbg.contains("super-secret-xyz"));
    }

    #[test]
    fn test_build_lockstep_swap_config_clamps_vram_exclusive() {
        let cfg_excl_hi = build_lockstep_swap_config(2, 4, 16, vec![8; 4], 32, true);
        assert_eq!(cfg_excl_hi.max_swaps_per_step, xflare_cpu::swap::MAX_SWAPS_PER_STEP / 2);
        assert!(cfg_excl_hi.max_per_layer <= 2);

        let cfg_excl_lo = build_lockstep_swap_config(2, 4, 16, vec![8; 4], 4, true);
        assert_eq!(cfg_excl_lo.max_swaps_per_step, 4);
        assert!(cfg_excl_lo.max_per_layer <= 2);

        let cfg_non_excl = build_lockstep_swap_config(2, 4, 16, vec![8; 4], 64, false);
        assert_eq!(cfg_non_excl.max_swaps_per_step, xflare_cpu::swap::MAX_SWAPS_PER_STEP);
    }
}
