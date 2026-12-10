//! `verify_glm_pool.rs` — fast structural + numerical verification of a packed
//! 4-NUMA GLM-5.3 XFW1 pool.
//!
//! This binary intentionally does NOT load the full 373 GiB pool.  It:
//!   1. Reads and validates the 4096-byte `XFW1` header of every NUMA shard.
//!   2. `pread()`s only 8 experts from layer 3 from each shard into tiny
//!      NUMA-bound buffers.
//!   3. Runs a synthetic GLM-geometry parity check and a real-shard finite /
//!      non-zero output check.
//!
//! Exit code is 0 iff every check passes.

use std::env;
use std::fs::File;
use std::io::{self, Read};
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

use xflare_cpu::{
    CpuRoute, GatedAct, HostExpertEngine, MoeGeometry, NodeWeightShard, NumaBuffer,
};

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let b = v.to_bits();
    ((b.wrapping_add(0x7FFF + ((b >> 16) & 1))) >> 16) as u16
}

const XFW_MAGIC: [u8; 8] = *b"XFLRWT01";
const XFW_VERSION: u32 = 1;
const XFW_HEADER_BYTES: usize = 4096;

const GLM_HIDDEN: usize = 6144;
const GLM_INTER: usize = 2048;
const GLM_LAYERS: usize = 78;
const GLM_EXPERTS: usize = 256;
const GLM_NODES: usize = 4;

const VERIFY_LAYER: usize = 3;
const VERIFY_EXPERTS: usize = 8;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
struct XfwHeader {
    magic: [u8; 8],
    version: u32,
    num_layers: u32,
    num_experts: u32,
    hidden: u32,
    inter: u32,
    num_nodes: u32,
    node_id: u32,
    act_kind: u32,
    act_limit: f32,
    expert_stride: u64,
    gu_bytes: u64,
    dn_bytes: u64,
    payload_offset: u64,
    total_payload_bytes: u64,
}

impl XfwHeader {
    fn from_page(page: &[u8]) -> io::Result<Self> {
        if page.len() < std::mem::size_of::<Self>() {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "XFW header page is truncated",
            ));
        }
        let hdr: Self = unsafe { std::ptr::read_unaligned(page.as_ptr() as *const Self) };
        if hdr.magic != XFW_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("bad XFW magic: {:?}", hdr.magic),
            ));
        }
        if hdr.version != XFW_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported XFW version {}", hdr.version),
            ));
        }
        Ok(hdr)
    }

    fn geometry(&self, num_experts: usize) -> MoeGeometry {
        let act = if self.act_kind == 1 {
            GatedAct::ClampedSwiGlu {
                limit: self.act_limit,
            }
        } else {
            GatedAct::SwiGlu
        };
        MoeGeometry {
            hidden: self.hidden as usize,
            inter: self.inter as usize,
            num_experts,
            act,
        }
    }
}

#[derive(Debug)]
struct ManifestInfo {
    manifest_path: PathBuf,
    shard_files: Vec<PathBuf>,
    num_nodes: usize,
}

fn fail(msg: impl AsRef<str>) {
    println!("[FAIL] {}", msg.as_ref());
}

fn pass(msg: impl AsRef<str>) {
    println!("[PASS] {}", msg.as_ref());
}

fn read_header(path: &Path) -> io::Result<XfwHeader> {
    let mut f = File::open(path)?;
    let mut page = [0u8; XFW_HEADER_BYTES];
    f.read_exact(&mut page)?;
    XfwHeader::from_page(&page)
}

fn parse_manifest(path: &Path) -> io::Result<ManifestInfo> {
    let text = std::fs::read_to_string(path)?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    let num_nodes = value
        .get("num_nodes")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "manifest missing num_nodes"))?
        as usize;

    let shard_files_value = value
        .get("shard_files")
        .and_then(|v| v.as_array())
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "manifest missing shard_files"))?;

    let manifest_dir = path.parent().unwrap_or_else(|| Path::new("."));
    let mut shard_files = Vec::with_capacity(shard_files_value.len());
    for v in shard_files_value {
        let s = v.as_str().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                "manifest shard_files contains a non-string entry",
            )
        })?;
        let p = PathBuf::from(s);
        let p = if p.is_absolute() {
            p
        } else {
            manifest_dir.join(p)
        };
        shard_files.push(p);
    }

    Ok(ManifestInfo {
        manifest_path: path.to_path_buf(),
        shard_files,
        num_nodes,
    })
}

fn resolve_pool_arg(arg: Option<String>) -> PathBuf {
    match arg {
        Some(s) => {
            let p = PathBuf::from(s);
            if p.is_dir() {
                p.join("manifest.json")
            } else {
                p
            }
        }
        None => {
            eprintln!("Usage: verify_glm_pool --pool <manifest.json|pool_dir>");
            std::process::exit(2);
        }
    }
}

fn pread_exact(fd: i32, dst: *mut u8, len: usize, offset: i64) -> io::Result<()> {
    let mut done = 0usize;
    while done < len {
        let rc = unsafe {
            libc::pread(
                fd,
                dst.add(done) as *mut libc::c_void,
                len - done,
                offset + done as i64,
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
                format!("short pread at byte {done}/{len} (file offset {offset})"),
            ));
        }
        done += rc as usize;
    }
    Ok(())
}

fn populate_write(ptr: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    unsafe {
        // MADV_POPULATE_WRITE = 23 on Linux.
        let _ = libc::madvise(ptr as *mut libc::c_void, len, 23);
    }
}

fn load_eight_experts(
    path: &Path,
    node_id: usize,
    hdr: &XfwHeader,
) -> io::Result<NodeWeightShard> {
    let expert_stride = hdr.expert_stride as usize;
    let bytes = VERIFY_EXPERTS
        .checked_mul(expert_stride)
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "expert byte count overflow"))?;

    let buf = NumaBuffer::alloc_on_node_unfaulted(node_id, bytes)?;
    populate_write(buf.ptr as *mut u8, bytes);

    let f = File::open(path)?;
    let fd = f.as_raw_fd();

    let layer_expert_offset = (VERIFY_LAYER * GLM_EXPERTS) as u64;
    let offset = hdr
        .payload_offset
        .checked_add(
            layer_expert_offset
                .checked_mul(hdr.expert_stride)
                .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "offset overflow"))?,
        )
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "offset overflow"))?;

    pread_exact(fd, buf.ptr as *mut u8, bytes, offset as i64)?;

    let inter_per_node = (hdr.inter / hdr.num_nodes) as usize;
    let hidden_per_node = (hdr.hidden / hdr.num_nodes) as usize;
    let layer_stride = expert_stride as u32;
    Ok(NodeWeightShard {
        buf,
        expert_stride,
        gate_up_bytes_per_expert: hdr.gu_bytes as usize,
        down_bytes_per_expert: hdr.dn_bytes as usize,
        inter_col_offset: node_id * inter_per_node,
        inter_per_node,
        hidden_col_offset: node_id * hidden_per_node,
        hidden_per_node,
        slot_byte_off: (0..VERIFY_EXPERTS)
            .map(|e| std::sync::atomic::AtomicUsize::new(e * expert_stride))
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        disk_byte_off: (0..VERIFY_EXPERTS)
            .map(|e| offset + (e * expert_stride) as u64)
            .collect::<Vec<_>>()
            .into_boxed_slice(),
        expert_fmt: vec![xflare_cpu::ExpertFormat::Mxfp4Block32; VERIFY_EXPERTS].into_boxed_slice(),
        gu_bytes_lut: vec![hdr.gu_bytes as u32; VERIFY_EXPERTS].into_boxed_slice(),
        dn_bytes_lut: vec![hdr.dn_bytes as u32; VERIFY_EXPERTS].into_boxed_slice(),
        stride_lut: vec![layer_stride; VERIFY_EXPERTS].into_boxed_slice(),
        layer_ram_base: vec![0].into_boxed_slice(),
        layer_stride: vec![layer_stride].into_boxed_slice(),
        layer_ram_slots: vec![VERIFY_EXPERTS as u16].into_boxed_slice(),
    })
}

fn shard_bytes(shard: &NodeWeightShard, len: usize) -> &[u8] {
    unsafe { std::slice::from_raw_parts(shard.buf.ptr as *const u8, len) }
}

fn make_routes(num_tokens: usize, num_experts: usize, weight: f32) -> Vec<CpuRoute> {
    let mut routes = Vec::with_capacity(num_tokens * num_experts);
    for t in 0..num_tokens {
        for e in 0..num_experts {
            routes.push(CpuRoute {
                expert_id: e as u16,
                token_id: t as u8,
                flags: 0,
                weight,
            });
        }
    }
    routes
}

fn active_mask_for(routes: &[CpuRoute], num_tokens: usize) -> [u64; 4] {
    let mut mask = [0u64; 4];
    for r in routes {
        let t = r.token_id as usize;
        if t < num_tokens {
            mask[t >> 6] |= 1u64 << (t & 63);
        }
    }
    mask
}

fn max_abs_and_rel_l2(a: &[f32], b: &[f32]) -> (f32, f64) {
    let mut max_abs = 0.0f32;
    let mut sum_sq_err = 0.0f64;
    let mut sum_sq_ref = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = (x - y).abs();
        if d > max_abs {
            max_abs = d;
        }
        sum_sq_err += (d as f64) * (d as f64);
        sum_sq_ref += (x as f64) * (x as f64);
    }
    let rel_l2 = (sum_sq_err / sum_sq_ref.max(1e-30)).sqrt();
    (max_abs, rel_l2)
}

fn finite_nonzero_stats(v: &[f32]) -> (bool, bool, f64) {
    let mut finite = true;
    let mut nonzero = false;
    let mut sum_sq = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            finite = false;
        }
        if x != 0.0 {
            nonzero = true;
        }
        sum_sq += (x as f64) * (x as f64);
    }
    let rms = (sum_sq / v.len().max(1) as f64).sqrt();
    (finite, nonzero, rms)
}

fn synthetic_geometry_check() -> bool {
    println!("[INFO] synthetic GLM geometry check: H=6144 I=2048 experts=8 nodes=4");

    let geom = MoeGeometry {
        hidden: GLM_HIDDEN,
        inter: GLM_INTER,
        num_experts: 8,
        act: GatedAct::SwiGlu,
    };

    let mut engine = match HostExpertEngine::new_synthetic(geom, 8, 8, false, true) {
        Ok(e) => e,
        Err(e) => {
            fail(format!("new_synthetic failed: {e}"));
            return false;
        }
    };

    let num_tokens = 8usize;
    let routes = make_routes(num_tokens, 8, 0.125);

    // Deterministic BF16 input with small magnitude.
    let mut x_bf16 = vec![0u16; num_tokens * GLM_HIDDEN];
    for (i, w) in x_bf16.iter_mut().enumerate() {
        let v = (((i % 29) as f32) - 14.0) * 0.0025;
        *w = f32_to_bf16(v);
    }

    // MXFP8 input for the scalar reference / SIMD MXFP8 comparison.
    // Use a fixed E8M0 scale of 127 (2^0) and E4M3FN magnitudes derived from
    // the same deterministic pattern.  Values are kept small and exactly
    // representable enough for a parity check.
    let h_blocks = GLM_HIDDEN / 32;
    let mut x_mxfp8 = vec![0u8; num_tokens * GLM_HIDDEN];
    let x_scales = vec![127u8; num_tokens * h_blocks];
    for (i, b) in x_mxfp8.iter_mut().enumerate() {
        let mag = ((i % 17) as u8) & 0x07; // small E4M3 magnitudes
        let sign = if (i / 17) % 2 == 0 { 0x00 } else { 0x80 };
        *b = sign | mag;
    }

    let ref_out = engine.forward_scalar_ref(&x_mxfp8, &x_scales, &routes, num_tokens);
    let mut mxfp8_out = vec![0.0f32; num_tokens * GLM_HIDDEN];
    engine.forward_mxfp8(num_tokens, &x_mxfp8, &x_scales, &routes, &mut mxfp8_out);

    let (max_abs, rel_l2) = max_abs_and_rel_l2(&ref_out, &mxfp8_out);
    let (finite, nonzero, rms) = finite_nonzero_stats(&ref_out);
    println!(
        "[INFO] synthetic scalar-vs-mxfp8: max_abs={max_abs:.6e} rel_l2={rel_l2:.6e} \
         finite={finite} nonzero={nonzero} rms={rms:.6e}"
    );

    let mut ok = true;
    if !finite {
        fail("synthetic scalar reference produced NaN/Inf");
        ok = false;
    } else {
        pass("synthetic scalar reference is finite");
    }
    if !nonzero {
        fail("synthetic scalar reference produced all-zero output");
        ok = false;
    } else {
        pass("synthetic scalar reference is non-zero");
    }
    if rel_l2 < 1e-5 {
        pass(format!("synthetic scalar-vs-mxfp8 rel_l2 < 1e-5 ({rel_l2:.6e})"));
    } else {
        fail(format!(
            "synthetic scalar-vs-mxfp8 rel_l2 too large: {rel_l2:.6e} (max_abs={max_abs:.6e})"
        ));
        ok = false;
    }

    // BF16 path and direct-L1 path must be bit-exact.
    let mut out_bf16 = vec![0.0f32; num_tokens * GLM_HIDDEN];
    engine.forward_bf16(num_tokens, &x_bf16, &routes, &mut out_bf16);

    let (bf_finite, bf_nonzero, bf_rms) = finite_nonzero_stats(&out_bf16);
    println!(
        "[INFO] synthetic forward_bf16: finite={bf_finite} nonzero={bf_nonzero} rms={bf_rms:.6e}"
    );
    if !bf_finite {
        fail("synthetic forward_bf16 produced NaN/Inf");
        ok = false;
    } else {
        pass("synthetic forward_bf16 is finite");
    }
    if !bf_nonzero {
        fail("synthetic forward_bf16 produced all-zero output");
        ok = false;
    } else {
        pass("synthetic forward_bf16 is non-zero");
    }

    let mut ref_bf16_bits = vec![0u16; num_tokens * GLM_HIDDEN];
    for (i, &v) in out_bf16.iter().enumerate() {
        ref_bf16_bits[i] = f32_to_bf16(v);
    }

    let active_mask = active_mask_for(&routes, num_tokens);
    let mut dummy_f32 = vec![123.0f32; num_tokens * GLM_HIDDEN];
    let mut direct_bf16 = vec![0xBEEFu16; num_tokens * GLM_HIDDEN];

    engine.forward_bf16_direct(
        num_tokens,
        active_mask,
        &x_bf16,
        &routes,
        &mut dummy_f32,
        direct_bf16.as_mut_ptr(),
    );

    let mut diffs = 0usize;
    for i in 0..ref_bf16_bits.len() {
        if ref_bf16_bits[i] != direct_bf16[i] {
            diffs += 1;
        }
    }
    if diffs == 0 {
        pass(format!(
            "synthetic forward_bf16 vs forward_bf16_direct bit-exact: 0/{} diffs",
            ref_bf16_bits.len()
        ));
    } else {
        fail(format!(
            "synthetic forward_bf16 vs forward_bf16_direct mismatch: {diffs}/{} bit diffs",
            ref_bf16_bits.len()
        ));
        ok = false;
    }

    ok
}

fn real_shard_check(manifest: &ManifestInfo) -> bool {
    println!(
        "[INFO] real Layer {VERIFY_LAYER} expert check: {} shards, {} experts/shard",
        manifest.shard_files.len(),
        VERIFY_EXPERTS
    );

    if manifest.shard_files.len() != GLM_NODES {
        fail(format!(
            "manifest has {} shard files, expected {}",
            manifest.shard_files.len(),
            GLM_NODES
        ));
        return false;
    }

    let mut headers = Vec::with_capacity(GLM_NODES);
    let mut ok = true;

    for (n, path) in manifest.shard_files.iter().enumerate() {
        match read_header(path) {
            Ok(hdr) => {
                if hdr.node_id as usize != n {
                    fail(format!(
                        "{}: node_id={} expected {}",
                        path.display(),
                        hdr.node_id,
                        n
                    ));
                    ok = false;
                }
                headers.push(hdr);
            }
            Err(e) => {
                fail(format!("{}: cannot read XFW header: {e}", path.display()));
                ok = false;
            }
        }
    }

    if !ok {
        return false;
    }

    for (n, hdr) in headers.iter().enumerate() {
        let mut shard_ok = true;
        if hdr.hidden as usize != GLM_HIDDEN {
            fail(format!("node{n}: hidden={} expected {GLM_HIDDEN}", hdr.hidden));
            shard_ok = false;
        }
        if hdr.inter as usize != GLM_INTER {
            fail(format!("node{n}: inter={} expected {GLM_INTER}", hdr.inter));
            shard_ok = false;
        }
        if hdr.num_layers as usize != GLM_LAYERS && hdr.num_layers as usize != GLM_LAYERS + 1 {
            fail(format!(
                "node{n}: num_layers={} expected 78 or 79",
                hdr.num_layers
            ));
            shard_ok = false;
        }
        if hdr.num_experts as usize != GLM_EXPERTS {
            fail(format!(
                "node{n}: num_experts={} expected {GLM_EXPERTS}",
                hdr.num_experts
            ));
            shard_ok = false;
        }
        if hdr.num_nodes as usize != GLM_NODES {
            fail(format!(
                "node{n}: num_nodes={} expected {GLM_NODES}",
                hdr.num_nodes
            ));
            shard_ok = false;
        }
        if hdr.expert_stride == 0 {
            fail(format!("node{n}: expert_stride is zero"));
            shard_ok = false;
        }
        if hdr.payload_offset < XFW_HEADER_BYTES as u64 {
            fail(format!(
                "node{n}: payload_offset={} is before header end",
                hdr.payload_offset
            ));
            shard_ok = false;
        }
        if shard_ok {
            pass(format!(
                "node{n}: XFW header geometry H={} I={} layers={} experts={} nodes={}",
                hdr.hidden, hdr.inter, hdr.num_layers, hdr.num_experts, hdr.num_nodes
            ));
        } else {
            ok = false;
        }
    }

    if !ok {
        return false;
    }

    // Load only the 8 requested experts from layer 3 on each node.
    let mut shards = Vec::with_capacity(GLM_NODES);
    for (n, (path, hdr)) in manifest.shard_files.iter().zip(headers.iter()).enumerate() {
        match load_eight_experts(path, n, hdr) {
            Ok(shard) => {
                let bytes = VERIFY_EXPERTS * hdr.expert_stride as usize;
                let data = shard_bytes(&shard, bytes);
                let nonzero = data.iter().any(|&b| b != 0);
                let all_ff = data.iter().all(|&b| b == 0xFF);
                let all_same = data.windows(2).all(|w| w[0] == w[1]);
                if !nonzero {
                    fail(format!("node{n}: layer {VERIFY_LAYER} expert bytes are all zero"));
                    ok = false;
                } else if all_ff || all_same {
                    fail(format!(
                        "node{n}: layer {VERIFY_LAYER} expert bytes look like a constant fill"
                    ));
                    ok = false;
                } else {
                    pass(format!(
                        "node{n}: pread {} bytes for {} layer-{VERIFY_LAYER} experts",
                        bytes, VERIFY_EXPERTS
                    ));
                }
                shards.push(shard);
            }
            Err(e) => {
                fail(format!(
                    "node{n}: failed to pread layer {VERIFY_LAYER} experts: {e}"
                ));
                ok = false;
            }
        }
    }

    if !ok || shards.len() != GLM_NODES {
        return false;
    }

    let geom = headers[0].geometry(VERIFY_EXPERTS);
    let mut engine = match HostExpertEngine::from_shards(geom, shards, 8, false) {
        Ok(e) => e,
        Err(e) => {
            fail(format!("HostExpertEngine::from_shards failed: {e}"));
            return false;
        }
    };

    let num_tokens = 8usize;
    let routes = make_routes(num_tokens, VERIFY_EXPERTS, 0.125);

    // Deterministic BF16 input with std ~0.05.
    let mut x_bf16 = vec![0u16; num_tokens * GLM_HIDDEN];
    let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
    for w in x_bf16.iter_mut() {
        rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((rng >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
        let v = (u - 0.5) * 0.17; // approx std 0.05
        *w = f32_to_bf16(v);
    }

    let mut out = vec![0.0f32; num_tokens * GLM_HIDDEN];
    engine.forward_bf16(num_tokens, &x_bf16, &routes, &mut out);

    let (finite, nonzero, rms) = finite_nonzero_stats(&out);
    println!(
        "[INFO] real-shard forward_bf16: finite={finite} nonzero={nonzero} rms={rms:.6e}"
    );

    if !finite {
        fail("real-shard output contains NaN/Inf");
        ok = false;
    } else {
        pass("real-shard output is finite");
    }
    if !nonzero {
        fail("real-shard output is all zero");
        ok = false;
    } else {
        pass("real-shard output is non-zero");
    }
    if rms > 1e-4 && rms < 10.0 {
        pass(format!("real-shard output RMS in (1e-4, 10.0): {rms:.6e}"));
    } else {
        fail(format!(
            "real-shard output RMS out of range (1e-4, 10.0): {rms:.6e}"
        ));
        ok = false;
    }

    ok
}

fn main() {
    let mut pool_arg = None;
    let mut args = env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--pool" => {
                pool_arg = args.next();
                if pool_arg.is_none() {
                    eprintln!("error: --pool requires a path");
                    std::process::exit(2);
                }
            }
            "-h" | "--help" => {
                println!("usage: verify_glm_pool [--pool <manifest.json|pool-dir>]");
                return;
            }
            other => {
                eprintln!("error: unknown argument {other:?}");
                eprintln!("usage: verify_glm_pool [--pool <manifest.json|pool-dir>]");
                std::process::exit(2);
            }
        }
    }

    let manifest_path = resolve_pool_arg(pool_arg);
    println!("[INFO] manifest: {}", manifest_path.display());

    let manifest = match parse_manifest(&manifest_path) {
        Ok(m) => {
            pass(format!(
                "manifest parsed: {} shard files, num_nodes={}",
                m.shard_files.len(),
                m.num_nodes
            ));
            m
        }
        Err(e) => {
            fail(format!("cannot parse manifest {}: {e}", manifest_path.display()));
            std::process::exit(1);
        }
    };

    if manifest.num_nodes != GLM_NODES {
        fail(format!(
            "manifest num_nodes={} expected {GLM_NODES}",
            manifest.num_nodes
        ));
        std::process::exit(1);
    }

    let mut all_ok = true;

    // 1. Header / geometry checks.
    let mut headers_ok = true;
    for (n, path) in manifest.shard_files.iter().enumerate() {
        match read_header(path) {
            Ok(hdr) => {
                let mut shard_ok = true;
                if hdr.node_id as usize != n {
                    fail(format!(
                        "{}: node_id={} expected {}",
                        path.display(),
                        hdr.node_id,
                        n
                    ));
                    shard_ok = false;
                }
                if hdr.hidden as usize != GLM_HIDDEN {
                    fail(format!(
                        "{}: hidden={} expected {GLM_HIDDEN}",
                        path.display(),
                        hdr.hidden
                    ));
                    shard_ok = false;
                }
                if hdr.inter as usize != GLM_INTER {
                    fail(format!(
                        "{}: inter={} expected {GLM_INTER}",
                        path.display(),
                        hdr.inter
                    ));
                    shard_ok = false;
                }
                if hdr.num_layers as usize != GLM_LAYERS && hdr.num_layers as usize != GLM_LAYERS + 1 {
                    fail(format!(
                        "{}: num_layers={} expected 78 or 79",
                        path.display(),
                        hdr.num_layers
                    ));
                    shard_ok = false;
                }
                if hdr.num_experts as usize != GLM_EXPERTS {
                    fail(format!(
                        "{}: num_experts={} expected {GLM_EXPERTS}",
                        path.display(),
                        hdr.num_experts
                    ));
                    shard_ok = false;
                }
                if hdr.num_nodes as usize != GLM_NODES {
                    fail(format!(
                        "{}: num_nodes={} expected {GLM_NODES}",
                        path.display(),
                        hdr.num_nodes
                    ));
                    shard_ok = false;
                }
                if shard_ok {
                    pass(format!(
                        "{}: XFW header OK (H={} I={} L={} E={} N={})",
                        path.display(),
                        hdr.hidden,
                        hdr.inter,
                        hdr.num_layers,
                        hdr.num_experts,
                        hdr.num_nodes
                    ));
                } else {
                    headers_ok = false;
                }
            }
            Err(e) => {
                fail(format!("{}: cannot read XFW header: {e}", path.display()));
                headers_ok = false;
            }
        }
    }
    if !headers_ok {
        all_ok = false;
    }

    // 2. Synthetic GLM-geometry numerical parity.
    if !synthetic_geometry_check() {
        all_ok = false;
    }

    // 3. Real Layer-3 expert pread + numerical sanity.
    if !real_shard_check(&manifest) {
        all_ok = false;
    }

    if all_ok {
        println!("[PASS] all GLM-5.3 XFW1 pool checks passed");
    } else {
        println!("[FAIL] one or more GLM-5.3 XFW1 pool checks failed");
        std::process::exit(1);
    }
}
