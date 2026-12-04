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
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;
use std::time::{Duration, Instant};
use xflare_cpu::mailbox::{MAILBOX_ABI_VERSION, MAILBOX_ALLOC_BYTES, XFlareMailbox};
use xflare_cpu::{HostExpertEngine, MailboxServeConfig};

static STOP: AtomicBool = AtomicBool::new(false);

extern "C" fn handle_signal(_sig: libc::c_int) {
    STOP.store(true, Ordering::SeqCst);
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

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    let mut core_path: Option<PathBuf> = None;
    let mut pool_manifest: Option<PathBuf> = None;
    let mut bind = String::from("127.0.0.1:39504");
    let mut served_name: Option<String> = None;
    let mut api_key: Option<String> = None;
    let mut lanes_per_node: usize = 8;
    let mut hot_slots: usize = 68;
    let mut prestash_k: usize = 0;
    let mut seed_profile: Option<PathBuf> = None;
    let mut dump_profile: Option<PathBuf> = None;
    let mut use_nta = true;
    let mut verify_weights = false;
    let mut inspect_only = false;
    let mut engram_cache_gib: f64 = 4.0;
    let mut publisher_keys: Vec<PathBuf> = Vec::new();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--core" => { i += 1; core_path = Some(PathBuf::from(&args[i])); }
            "--pool" => { i += 1; pool_manifest = Some(PathBuf::from(&args[i])); }
            "--bind" => { i += 1; bind = args[i].clone(); }
            "--served-model-name" => { i += 1; served_name = Some(args[i].clone()); }
            "--api-key" => { i += 1; api_key = Some(args[i].clone()); }
            "--lanes-per-node" => { i += 1; lanes_per_node = args[i].parse()?; }
            "--hot-slots" => { i += 1; hot_slots = args[i].parse()?; }
            "--prestash-k" => { i += 1; prestash_k = args[i].parse()?; }
            "--seed-profile" => { i += 1; seed_profile = Some(PathBuf::from(&args[i])); }
            "--dump-profile" => { i += 1; dump_profile = Some(PathBuf::from(&args[i])); }
            "--engram-cache-gib" => { i += 1; engram_cache_gib = args[i].parse()?; }
            "--publisher-keys" => { i += 1; publisher_keys.push(PathBuf::from(&args[i])); }
            "--no-nta" => { use_nta = false; }
            "--verify-weights" => { verify_weights = true; }
            "--inspect-only" => { inspect_only = true; }
            other => {
                eprintln!("Unknown argument: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let core_path = core_path.ok_or("Missing required --core <PATH>")?;
    let t_boot = Instant::now();
    let publishers = load_publishers(&publisher_keys)?;
    eprintln!(
        "[xflare-serve] Opening Core {:?} ({} publisher profiles loaded)",
        core_path,
        publishers.len()
    );

    let verified = VerifiedCore::open(&core_path, &publishers, Some(0))?;
    let ns = verified.publisher().namespace.clone();
    eprintln!(
        "[xflare-serve] Verified Core publisher={} (fingerprint={}, ranks={})",
        ns,
        verified.publisher().fingerprint(),
        verified.rank_count()
    );
    let authorized = verified.authorize(&ns, verify_weights)?;

    // Launch 4x9100 PRO O_DIRECT XFW1 pool loader IN PARALLEL with GPU Core loading!
    let cpu_stop = Arc::new(AtomicBool::new(false));
    let mb_addr_slot = Arc::new(AtomicUsize::new(0));
    let pool_ready = Arc::new(AtomicBool::new(false));
    let pool_failed = Arc::new(AtomicBool::new(false));
    let mut cpu_thread: Option<thread::JoinHandle<()>> = None;

    if !inspect_only {
        if let Some(pool_path) = pool_manifest.clone() {
            let stop_flag = Arc::clone(&cpu_stop);
            let mb_slot = Arc::clone(&mb_addr_slot);
            let ready_flag = Arc::clone(&pool_ready);
            let fail_flag = Arc::clone(&pool_failed);
            let dump_p = dump_profile.clone();
            let seed_p = seed_profile.clone();
            cpu_thread = Some(thread::spawn(move || {
                let t_pool = Instant::now();
                match HostExpertEngine::from_xfw_pool(&pool_path, lanes_per_node, use_nta) {
                    Ok((xfw_manifest, mut engine)) => {
                        eprintln!(
                            "[xflare-serve] Loaded 8-NUMA XFW1 pool '{}' ({}L x {}E, lanes={}/node, nta={}, prestash_k={}) in {:.2}s",
                            xfw_manifest.model_name,
                            xfw_manifest.num_layers,
                            xfw_manifest.num_experts,
                            lanes_per_node,
                            use_nta,
                            prestash_k,
                            t_pool.elapsed().as_secs_f64()
                        );
                        let cfg = MailboxServeConfig {
                            num_layers: xfw_manifest.num_layers,
                            hot_slots,
                            prestash_k,
                            seed_profile_path: seed_p,
                            dump_profile_path: dump_p,
                        };
                        ready_flag.store(true, Ordering::Release);
                        // Wait until GPU Core finishes mapping `xflare_mailbox`
                        while !stop_flag.load(Ordering::Acquire) {
                            let addr = mb_slot.load(Ordering::Acquire);
                            if addr != 0 {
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
    load_options.embedding_table_cache_bytes = Some((engram_cache_gib * (1u64 << 30) as f64) as u64);

    let progress = StartupProgress::stderr();
    let owner = unsafe { NativeModel::load(authorized, &[0], &load_options, &progress)? };
    let mut manifests = owner.manifests()?;
    let manifest = manifests.remove(0);

    let mb_desc = manifest
        .buffers
        .iter()
        .find(|b| b.name == "xflare_mailbox")
        .ok_or("Core manifest missing required `xflare_mailbox` Mapped-Host buffer")?;
    eprintln!(
        "[xflare-serve] Mapped `xflare_mailbox` at UVA=0x{:x} ({} B, ABI v{}, struct={} B) · {} graphs loaded in {:.2}s",
        mb_desc.address,
        mb_desc.nbytes,
        MAILBOX_ABI_VERSION,
        XFlareMailbox::byte_size(),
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
        if mb_desc.nbytes < XFlareMailbox::byte_size() {
            cpu_stop.store(true, Ordering::SeqCst);
            if let Some(h) = cpu_thread.take() {
                let _ = h.join();
            }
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
                if let Some(h) = cpu_thread.take() {
                    let _ = h.join();
                }
                return Err("XFW1 CPU pool load failed".into());
            }
            thread::sleep(Duration::from_millis(20));
        }
        // Initialize header (publishes MAILBOX_MAGIC) and hand mailbox UVA to pinned CPU dispatcher!
        unsafe {
            let mb = &*(mb_desc.address as *const XFlareMailbox);
            mb.init_header();
        }
        mb_addr_slot.store(mb_desc.address, Ordering::Release);
    } else {
        eprintln!("[xflare-serve] WARNING: no --pool specified; running GPU-hot-only (dry-run mode)");
    }

    let mut config = owner.server_config().clone();
    config["bind"] = bind.clone().into();
    if let Some(name) = served_name {
        config["served_names"] = serde_json::json!([name]);
    }
    if let Some(key) = api_key {
        config["api_key"] = key.into();
    }

    let bootstrap = Bootstrap::load(&config.to_string(), &manifest)?;
    let max_ctx = bootstrap.model.limits.max_sequence_tokens;
    let server = match unsafe {
        Server::start(
            manifest,
            bootstrap.model,
            bootstrap.frontend,
            bootstrap.images,
            bootstrap.server,
            None,
        )
    } {
        Ok(s) => {
            s.attach_async_transfers(owner.async_transfer_handles());
            s
        }
        Err(err) => {
            cpu_stop.store(true, Ordering::SeqCst);
            if let Some(h) = cpu_thread.take() {
                let _ = h.join();
            }
            if !err.drained {
                std::mem::forget(owner);
            }
            return Err(err.message.into());
        }
    };

    eprintln!(
        "[xflare-serve] READY on http://{} (max_ctx={} tok, total_boot={:.2}s)",
        server.address(),
        max_ctx,
        t_boot.elapsed().as_secs_f64()
    );

    unsafe {
        libc::signal(libc::SIGINT, handle_signal as *const () as libc::sighandler_t);
        libc::signal(libc::SIGTERM, handle_signal as *const () as libc::sighandler_t);
    }

    while !STOP.load(Ordering::Relaxed) && server.wait(Duration::from_millis(250)) {}

    eprintln!("[xflare-serve] Shutting down...");
    let shutdown = server.close();
    cpu_stop.store(true, Ordering::SeqCst);
    if let Some(h) = cpu_thread.take() {
        let _ = h.join();
    }
    if !shutdown.drained {
        eprintln!("[xflare-serve] Warning: GPU drain incomplete; exiting without freeing GPU owner");
        std::mem::forget(owner);
    }
    eprintln!("[xflare-serve] Clean exit.");
    Ok(())
}
