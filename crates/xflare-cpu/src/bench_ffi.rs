// SPDX-FileCopyrightText: Copyright (c) 2026 XFlare contributors
// SPDX-License-Identifier: Apache-2.0
//! Minimal C-ABI FFI bridge for SM120 standalone Python+Rust verification harnesses
//! (e.g. `bench/bench_ds41_mxfp4_track2_sm120.py`), allowing an in-process Python test
//! sharing the same CUDA context to drive the real 8-NUMA `HostExpertEngine`,
//! `StageDmaEngine`, and `BatchPrefillDma` against real `XFW2` pool weights.

use std::ffi::{CStr, c_char, c_int, c_void};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crate::mailbox::XFlareMailbox;
use crate::stage::StageSlabLayout;
use crate::{HostExpertEngine, MailboxServeConfig, MoeGeometry};

struct SendEngine(HostExpertEngine);
unsafe impl Send for SendEngine {}

pub struct BenchEngineHandle {
    manifest_num_layers: usize,
    manifest_num_experts: usize,
    geom: MoeGeometry,
    engine: Option<HostExpertEngine>,
    stop_flag: Arc<AtomicBool>,
    serve_thread: Option<JoinHandle<()>>,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn xflare_bench_load_pool(
    manifest_path: *const c_char,
    lanes_per_node: usize,
    use_hugetlb: c_int,
) -> *mut c_void {
    if manifest_path.is_null() {
        return std::ptr::null_mut();
    }
    let path_str = match unsafe { CStr::from_ptr(manifest_path) }.to_str() {
        Ok(s) => s,
        Err(_) => return std::ptr::null_mut(),
    };
    let path = PathBuf::from(path_str);
    let lanes = lanes_per_node.max(1);
    let hugetlb = use_hugetlb != 0;
    // Run `from_xfw_pool` on a short-lived helper thread so `pin_current_thread(disp_cpu)`
    // inside `from_xfw_pool` does NOT pin the calling Python/PyTorch main thread to 1 CPU!
    let load_res = thread::spawn(move || {
        HostExpertEngine::from_xfw_pool(&path, lanes, hugetlb).map(|(m, e)| (m, SendEngine(e))).map_err(|e| e.to_string())
    })
    .join()
    .unwrap_or_else(|_| Err("from_xfw_pool loader thread panicked".to_string()));
    match load_res.map(|(m, se)| (m, se.0)) {
        Ok((manifest, engine)) => {
            let geom = engine.exec.geom;
            let h = Box::new(BenchEngineHandle {
                manifest_num_layers: manifest.num_layers,
                manifest_num_experts: manifest.num_experts,
                geom,
                engine: Some(engine),
                stop_flag: Arc::new(AtomicBool::new(false)),
                serve_thread: None,
            });
            Box::into_raw(h) as *mut c_void
        }
        Err(e) => {
            eprintln!("[xflare-bench-ffi] ERROR: from_xfw_pool({path_str:?}) failed: {e}");
            std::ptr::null_mut()
        }
    }
}

/// Export `num_slots` real MXFP4 experts for `layer` into contiguous `[num_slots, ...]` host planes
/// matching `HybridMoeRuntime.view_b12x_experts_from_u8` zero-copy layout (`b12x` W4A8 `standard`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xflare_bench_export_hot_layer(
    handle: *mut c_void,
    layer: usize,
    eids_ptr: *const u16,
    num_slots: usize,
    out_w1: *mut u8,
    out_s1: *mut u8,
    out_w2: *mut u8,
    out_s2: *mut u8,
) -> c_int {
    if handle.is_null()
        || eids_ptr.is_null()
        || out_w1.is_null()
        || out_s1.is_null()
        || out_w2.is_null()
        || out_s2.is_null()
    {
        return -1;
    }
    let h = unsafe { &mut *(handle as *mut BenchEngineHandle) };
    let Some(engine) = h.engine.as_mut() else {
        return -2;
    };
    if layer >= h.manifest_num_layers {
        return -3;
    }
    let eids = unsafe { std::slice::from_raw_parts(eids_ptr, num_slots) };
    let lay = StageSlabLayout::for_geometry(h.geom, 1);
    let mut tmp = vec![0u8; lay.slab_bytes];
    for (slot, &eid) in eids.iter().enumerate() {
        let global_eid = layer * h.manifest_num_experts + (eid as usize);
        engine.repack_single_expert_b12x(global_eid, tmp.as_mut_ptr());
        unsafe {
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr().add(lay.w1_fp4_off),
                out_w1.add(slot * lay.w1_fp4_bytes),
                lay.w1_fp4_bytes,
            );
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr().add(lay.w1_bs_off),
                out_s1.add(slot * lay.w1_bs_bytes),
                lay.w1_bs_bytes,
            );
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr().add(lay.w2_fp4_off),
                out_w2.add(slot * lay.w2_fp4_bytes),
                lay.w2_fp4_bytes,
            );
            std::ptr::copy_nonoverlapping(
                tmp.as_ptr().add(lay.w2_bs_off),
                out_s2.add(slot * lay.w2_bs_bytes),
                lay.w2_bs_bytes,
            );
        }
    }
    0
}

/// Start the real in-process `HostExpertEngine::serve_mailbox_loop_with_config` background thread
/// sharing PyTorch's active CUDA context, and block until `cuda_ready` (StageDma + BatchPrefillDma
/// + `MAILBOX_MAGIC`) is live!
#[unsafe(no_mangle)]
pub unsafe extern "C" fn xflare_bench_start_mailbox(
    handle: *mut c_void,
    mailbox_host_ptr: usize,
    cuda_ctx_ptr: usize,
    num_layers: usize,
    hot_slots: usize,
    hot_eids_flat_ptr: *const u16,
    cold_order_flat_ptr: *const u16,
    cold_order_stride: usize,
    stage_tile_experts: usize,
    prestash_k: usize,
    dyn_swaps: usize,
) -> c_int {
    if handle.is_null() || mailbox_host_ptr == 0 {
        return -1;
    }
    let h = unsafe { &mut *(handle as *mut BenchEngineHandle) };
    let Some(engine) = h.engine.take() else {
        return -2;
    };
    let nl = num_layers.min(h.manifest_num_layers);
    let mut initial_hot_eids: Vec<Vec<u16>> = Vec::with_capacity(nl);
    if !hot_eids_flat_ptr.is_null() && hot_slots > 0 {
        let flat = unsafe { std::slice::from_raw_parts(hot_eids_flat_ptr, nl * hot_slots) };
        for l in 0..nl {
            initial_hot_eids.push(flat[l * hot_slots..(l + 1) * hot_slots].to_vec());
        }
    }
    let mut cold_rank_order: Vec<Vec<u16>> = Vec::new();
    if !cold_order_flat_ptr.is_null() && cold_order_stride > 0 {
        let flat =
            unsafe { std::slice::from_raw_parts(cold_order_flat_ptr, nl * cold_order_stride) };
        for l in 0..nl {
            let row: Vec<u16> = flat[l * cold_order_stride..(l + 1) * cold_order_stride]
                .iter()
                .copied()
                .filter(|&e| e != u16::MAX)
                .collect();
            cold_rank_order.push(row);
        }
    }
    let stop_flag = Arc::clone(&h.stop_flag);
    let ready_flag = Arc::new(AtomicBool::new(false));
    let ready_bg = Arc::clone(&ready_flag);
    let phys_ids: Vec<usize> = (0..engine.exec.num_nodes).collect();
    let r0_numa = crate::gpu_numa::detect_gpu_numa_node(0, &phys_ids);
    let cfg = MailboxServeConfig {
        num_layers: nl,
        hot_slots,
        prestash_k,
        seed_profile_path: None,
        dump_profile_path: None,
        stage_slab_addr: 0,
        stage_slab_nbytes: 0,
        dyn_swaps_per_step: dyn_swaps,
        cuda_context: cuda_ctx_ptr,
        cuda_ready: Some(ready_bg),
        tp_world: 1,
        tp_peers: Vec::new(),
        rank0_numa_node: r0_numa,
        initial_hot_eids: if initial_hot_eids.is_empty() { None } else { Some(initial_hot_eids) },
        cold_rank_order: if cold_rank_order.is_empty() { None } else { Some(cold_rank_order) },
        stage_tile_experts: stage_tile_experts.max(1),
        cpushare_prefill: false,
        rest_repo_path: None,
    };
    let send_engine = SendEngine(engine);
    let join = thread::Builder::new()
        .name("xflare-bench-mb".to_string())
        .spawn(move || {
            let mut se = send_engine;
            let mb = unsafe { &*(mailbox_host_ptr as *const XFlareMailbox) };
            mb.init_header();
            se.0.serve_mailbox_loop_with_config(mb, &stop_flag, cfg);
        });
    match join {
        Ok(jh) => h.serve_thread = Some(jh),
        Err(e) => {
            eprintln!("[xflare-bench-ffi] ERROR: spawn failed: {e}");
            return -3;
        }
    }
    let t0 = Instant::now();
    while !ready_flag.load(Ordering::Acquire) {
        if t0.elapsed() > Duration::from_secs(30) {
            eprintln!("[xflare-bench-ffi] ERROR: timed out waiting for cuda_ready");
            return -4;
        }
        thread::sleep(Duration::from_millis(5));
    }
    0
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn xflare_bench_stop_and_free(handle: *mut c_void) {
    if handle.is_null() {
        return;
    }
    let mut h = unsafe { Box::from_raw(handle as *mut BenchEngineHandle) };
    h.stop_flag.store(true, Ordering::SeqCst);
    if let Some(jh) = h.serve_thread.take() {
        let _ = jh.join();
    }
}
