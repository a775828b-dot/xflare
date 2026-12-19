//! Read-only PCIe GPU-to-NUMA affinity detection via CUDA Driver PCI BDF query
//! (with NVIDIA procfs + Linux sysfs fallback).
//!
//! Avoids CUDA context initialization and avoids assuming GPUs 0..3 always sit on NUMA 0 and
//! GPUs 4..7 on NUMA 1, AND avoids assuming Linux `/proc/driver/nvidia/gpus/*/information`
//! `Device Minor` matches CUDA logical device order (on many multi-GPU servers Linux assigns
//! `Device Minor` in reverse PCI probe order, e.g. CUDA GPU 0 -> Minor 7, CUDA GPU 7 -> Minor 0).

/// Parsed GPU entry from `/proc/driver/nvidia/gpus/*/information`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuProcEntry {
    pub pci_bdf: String,
    pub device_minor: Option<usize>,
    pub gpu_uuid: Option<String>,
    pub excluded: bool,
}

/// Normalize a PCI BDF string for `/sys/bus/pci/devices/<bdf>/numa_node` lookup
/// (e.g. `"00000000:91:00.0"` -> `"0000:91:00.0"`).
pub fn normalize_pci_bdf_for_sysfs(bdf: &str) -> String {
    let lower = bdf.trim().to_ascii_lowercase();
    if let Some((dom, rest)) = lower.split_once(':') {
        if dom.len() == 8 && dom.starts_with("0000") && dom.chars().all(|c| c.is_ascii_hexdigit()) {
            return format!("{}:{}", &dom[4..], rest);
        }
    }
    lower
}

/// Parse one `/proc/driver/nvidia/gpus/<bdf>/information` file without initializing CUDA.
pub fn parse_nvidia_gpu_information(dir_bdf: &str, text: &str) -> GpuProcEntry {
    let mut pci_bdf = dir_bdf.trim().to_ascii_lowercase();
    let mut device_minor = None;
    let mut gpu_uuid = None;
    let mut excluded = false;

    for line in text.lines() {
        let Some((k, v)) = line.split_once(':') else { continue };
        let key = k.trim();
        let val = v.trim();
        match key {
            "Bus Location" if !val.is_empty() => {
                pci_bdf = val.to_ascii_lowercase();
            }
            "Device Minor" => {
                device_minor = val.parse::<usize>().ok();
            }
            "GPU UUID" if !val.is_empty() => {
                gpu_uuid = Some(val.to_string());
            }
            "GPU Excluded" => {
                excluded = val.eq_ignore_ascii_case("yes") || val == "1" || val.eq_ignore_ascii_case("true");
            }
            _ => {}
        }
    }

    GpuProcEntry {
        pci_bdf,
        device_minor,
        gpu_uuid,
        excluded,
    }
}

/// Query CUDA logical device `dev_id`'s exact PCI Bus ID via `libcuda.so.1`
/// (`cuInit` + `cuDeviceGet` + `cuDeviceGetPCIBusId`).
///
/// Creates **no CUDA context**, allocates **0 bytes of VRAM**, respects `CUDA_VISIBLE_DEVICES`
/// and `CUDA_DEVICE_ORDER`, and is immune to Linux `Device Minor` probe-order reversal.
pub fn query_cuda_device_pci_bdf(dev_id: usize) -> Option<String> {
    use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

    type CuInitFn = unsafe extern "C" fn(c_uint) -> c_int;
    type CuDeviceGetFn = unsafe extern "C" fn(*mut c_int, c_int) -> c_int;
    type CuDeviceGetPCIBusIdFn = unsafe extern "C" fn(*mut c_char, c_int, c_int) -> c_int;

    unsafe {
        let lib = libc::dlopen(b"libcuda.so.1\0".as_ptr() as *const c_char, libc::RTLD_LAZY);
        if lib.is_null() {
            return None;
        }
        let p_init = libc::dlsym(lib, b"cuInit\0".as_ptr() as *const c_char);
        let p_get = libc::dlsym(lib, b"cuDeviceGet\0".as_ptr() as *const c_char);
        let p_bdf = libc::dlsym(lib, b"cuDeviceGetPCIBusId\0".as_ptr() as *const c_char);
        if p_init.is_null() || p_get.is_null() || p_bdf.is_null() {
            return None;
        }
        let cu_init: CuInitFn = std::mem::transmute::<*mut c_void, CuInitFn>(p_init);
        let cu_dev_get: CuDeviceGetFn = std::mem::transmute::<*mut c_void, CuDeviceGetFn>(p_get);
        let cu_bdf: CuDeviceGetPCIBusIdFn = std::mem::transmute::<*mut c_void, CuDeviceGetPCIBusIdFn>(p_bdf);

        if cu_init(0) != 0 {
            return None;
        }
        let mut cu_dev: c_int = -1;
        if cu_dev_get(&mut cu_dev, dev_id as c_int) != 0 || cu_dev < 0 {
            return None;
        }
        let mut buf = [0u8; 64];
        if cu_bdf(buf.as_mut_ptr() as *mut c_char, buf.len() as c_int, cu_dev) != 0 {
            return None;
        }
        let s = CStr::from_ptr(buf.as_ptr() as *const c_char)
            .to_str()
            .ok()?
            .trim()
            .to_ascii_lowercase();
        if s.is_empty() { None } else { Some(s) }
    }
}

fn read_sysfs_numa_checked<F>(bdf: &str, phys_node_ids: &[usize], read_sysfs_numa: F) -> Option<usize>
where
    F: Fn(&str) -> Option<i32>,
{
    let numa_opt = read_sysfs_numa(bdf).or_else(|| {
        let norm = normalize_pci_bdf_for_sysfs(bdf);
        if norm != bdf {
            read_sysfs_numa(&norm)
        } else {
            None
        }
    });
    if let Some(n) = numa_opt {
        if n >= 0 {
            let nu = n as usize;
            if phys_node_ids.contains(&nu) {
                return Some(nu);
            }
        }
    }
    None
}

/// Pure GPU NUMA affinity resolver (handles `CUDA_VISIBLE_DEVICES` ordinal/UUID selection,
/// non-contiguous PCIe BDFs, reversed Linux `Device Minor` ordering, and normalized sysfs lookup
/// without touching CUDA contexts).
/// Returns `Some(phys_node)` only when `phys_node >= 0` and present in `phys_node_ids`.
pub fn resolve_gpu_numa_node_with_entries<F>(
    dev_id: usize,
    phys_node_ids: &[usize],
    cuda_visible_devices: Option<&str>,
    entries: &[GpuProcEntry],
    read_sysfs_numa: F,
) -> Option<usize>
where
    F: Fn(&str) -> Option<i32>,
{
    if phys_node_ids.len() <= 1 {
        return phys_node_ids.first().copied();
    }

    // Sort eligible entries by ascending normalized PCI BDF, which matches CUDA's default
    // PCI_BUS_ID / homogeneous FASTEST_FIRST device enumeration even when Linux assigns
    // `/proc/driver/nvidia/gpus/*/information` `Device Minor` in reverse PCI probe order.
    let mut eligible: Vec<&GpuProcEntry> = entries.iter().filter(|e| !e.excluded).collect();
    eligible.sort_by(|a, b| normalize_pci_bdf_for_sysfs(&a.pci_bdf).cmp(&normalize_pci_bdf_for_sysfs(&b.pci_bdf)));

    let select_by_index = |idx: usize| -> Option<&GpuProcEntry> {
        eligible
            .get(idx)
            .copied()
            .or_else(|| eligible.iter().copied().find(|e| e.device_minor == Some(idx)))
    };

    let target = match cuda_visible_devices.map(str::trim).filter(|s| !s.is_empty()) {
        Some(vis) => {
            let token = vis.split(',').nth(dev_id).map(str::trim).unwrap_or("");
            if let Ok(phys_idx) = token.parse::<usize>() {
                select_by_index(phys_idx)
            } else if token.starts_with("GPU-") {
                let tok_low = token.to_ascii_lowercase();
                eligible.iter().copied().find(|e| {
                    e.gpu_uuid.as_deref().is_some_and(|u| {
                        let u_low = u.to_ascii_lowercase();
                        u_low == tok_low || u_low.starts_with(&tok_low)
                    })
                })
            } else {
                None
            }
        }
        None => select_by_index(dev_id),
    };

    if let Some(entry) = target {
        return read_sysfs_numa_checked(&entry.pci_bdf, phys_node_ids, read_sysfs_numa);
    }

    None
}

/// Detect the local physical NUMA node for logical CUDA device `dev_id`.
///
/// Prefers `cuDeviceGetPCIBusId` (ground-truth CUDA device -> PCI BDF mapping without creating
/// a CUDA context), then falls back to PCI-BDF-sorted `/proc/driver/nvidia/gpus/*/information`,
/// resolving NUMA via `/sys/bus/pci/devices/<bdf>/numa_node`.
pub fn detect_gpu_numa_node(dev_id: usize, phys_node_ids: &[usize]) -> Option<usize> {
    if phys_node_ids.len() <= 1 {
        return phys_node_ids.first().copied();
    }
    let read_sysfs = |bdf: &str| {
        let p = format!("/sys/bus/pci/devices/{bdf}/numa_node");
        std::fs::read_to_string(p).ok()?.trim().parse::<i32>().ok()
    };

    if let Some(bdf) = query_cuda_device_pci_bdf(dev_id) {
        if let Some(node) = read_sysfs_numa_checked(&bdf, phys_node_ids, read_sysfs) {
            return Some(node);
        }
    }

    let mut entries = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/proc/driver/nvidia/gpus") {
        let mut dirs: Vec<_> = rd.filter_map(|e| e.ok()).collect();
        dirs.sort_by_key(|e| e.file_name());
        for dir in dirs {
            let info_path = dir.path().join("information");
            if let Ok(txt) = std::fs::read_to_string(&info_path) {
                let dir_bdf = dir.file_name().to_string_lossy().into_owned();
                entries.push(parse_nvidia_gpu_information(&dir_bdf, &txt));
            }
        }
    }
    let cuda_vis = std::env::var("CUDA_VISIBLE_DEVICES").ok();
    resolve_gpu_numa_node_with_entries(
        dev_id,
        phys_node_ids,
        cuda_vis.as_deref(),
        &entries,
        read_sysfs,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_gpu_numa_node_dual_socket_2gpu_and_8gpu() {
        let dual_socket_entries = vec![
            parse_nvidia_gpu_information(
                "0000:01:00.0",
                "Model: NVIDIA RTX PRO 6000\nBus Location: 0000:01:00.0\nDevice Minor: 0\nGPU UUID: GPU-11111111-1111\nGPU Excluded: No\n",
            ),
            parse_nvidia_gpu_information(
                "0000:91:00.0",
                "Model: NVIDIA RTX PRO 6000\nBus Location: 0000:91:00.0\nDevice Minor: 1\nGPU UUID: GPU-22222222-2222\nGPU Excluded: No\n",
            ),
        ];
        let sysfs_2gpu = |bdf: &str| match bdf {
            "0000:01:00.0" => Some(0),
            "0000:91:00.0" => Some(1),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &[0, 1], None, &dual_socket_entries, sysfs_2gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[0, 1], None, &dual_socket_entries, sysfs_2gpu), Some(1));

        let eight_entries: Vec<GpuProcEntry> = (0..8)
            .map(|m| GpuProcEntry {
                pci_bdf: format!("00000000:{:02x}:00.0", 0x10 + m * 0x10),
                device_minor: Some(m),
                gpu_uuid: Some(format!("GPU-{m:08x}")),
                excluded: false,
            })
            .collect();
        let sysfs_8gpu = |bdf: &str| match bdf {
            "0000:10:00.0" | "0000:20:00.0" | "0000:30:00.0" | "0000:40:00.0" => Some(0),
            "0000:50:00.0" | "0000:60:00.0" | "0000:70:00.0" | "0000:80:00.0" => Some(1),
            _ => None,
        };
        let nodes_8 = [0usize, 1, 2, 3, 4, 5, 6, 7];
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(3, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(1));
        assert_eq!(resolve_gpu_numa_node_with_entries(7, &nodes_8, None, &eight_entries, sysfs_8gpu), Some(1));

        // CUDA_VISIBLE_DEVICES ordinal and UUID prefix remapping
        assert_eq!(
            resolve_gpu_numa_node_with_entries(1, &nodes_8, Some("0,4"), &eight_entries, sysfs_8gpu),
            Some(1)
        );
        assert_eq!(
            resolve_gpu_numa_node_with_entries(0, &[0, 1], Some("GPU-22222222"), &dual_socket_entries, sysfs_2gpu),
            Some(1)
        );
        assert_eq!(normalize_pci_bdf_for_sysfs("00000000:91:00.0"), "0000:91:00.0");

        // Isolated multi-node slice: allow NUMA nodes present in phys_node_ids and reject outside ones.
        let sysfs_4plus4 = |bdf: &str| match bdf {
            "0000:10:00.0" => Some(0),
            "0000:50:00.0" => Some(4),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &[4, 5, 6, 7], None, &eight_entries, sysfs_4plus4), Some(4));
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &[4, 5, 6, 7], None, &eight_entries, sysfs_4plus4), None);
    }

    #[test]
    fn test_resolve_gpu_numa_node_reversed_device_minor() {
        // Real dual-socket 8-GPU Linux topology where Device Minor is reversed (7..0) vs PCI BDF (21..e1).
        let bdfs = [
            "0000:21:00.0", "0000:31:00.0", "0000:41:00.0", "0000:61:00.0",
            "0000:81:00.0", "0000:a1:00.0", "0000:c1:00.0", "0000:e1:00.0",
        ];
        let entries: Vec<GpuProcEntry> = bdfs
            .iter()
            .enumerate()
            .map(|(i, bdf)| GpuProcEntry {
                pci_bdf: bdf.to_string(),
                device_minor: Some(7 - i),
                gpu_uuid: Some(format!("GPU-{i:08x}")),
                excluded: false,
            })
            .collect();
        let sysfs = |bdf: &str| match bdf {
            "0000:21:00.0" | "0000:31:00.0" | "0000:41:00.0" | "0000:61:00.0" => Some(0),
            "0000:81:00.0" | "0000:a1:00.0" | "0000:c1:00.0" | "0000:e1:00.0" => Some(1),
            _ => None,
        };
        assert_eq!(resolve_gpu_numa_node_with_entries(0, &[0, 1], None, &entries, sysfs), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(3, &[0, 1], None, &entries, sysfs), Some(0));
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &[0, 1], None, &entries, sysfs), Some(1));
        assert_eq!(resolve_gpu_numa_node_with_entries(7, &[0, 1], None, &entries, sysfs), Some(1));
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[0, 1], Some("0,4"), &entries, sysfs), Some(1));
    }

    #[test]
    fn test_resolve_gpu_numa_node_returns_none_on_missing_or_minus_one() {
        let entries = vec![GpuProcEntry {
            pci_bdf: "0000:01:00.0".to_string(),
            device_minor: Some(1),
            gpu_uuid: None,
            excluded: false,
        }];
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[0, 1], None, &entries, |_| Some(-1)), None);
        assert_eq!(resolve_gpu_numa_node_with_entries(4, &[0, 1], None, &[], |_| None), None);
        assert_eq!(resolve_gpu_numa_node_with_entries(1, &[4], None, &entries, |_| None), Some(4));
    }

    #[test]
    fn test_detect_gpu_numa_node_live_host() {
        if std::env::var_os("CUDA_VISIBLE_DEVICES").is_some() {
            eprintln!("skipping live host check: CUDA_VISIBLE_DEVICES is set");
            return;
        }
        let topo = crate::NumaTopology::detect();
        for dev_id in 0..8usize {
            let Some(bdf) = query_cuda_device_pci_bdf(dev_id) else {
                break;
            };
            let norm = normalize_pci_bdf_for_sysfs(&bdf);
            if let Ok(raw) = std::fs::read_to_string(format!("/sys/bus/pci/devices/{norm}/numa_node")) {
                if let Ok(expected) = raw.trim().parse::<i32>() {
                    if expected >= 0 && topo.phys_node_ids.contains(&(expected as usize)) {
                        let got = detect_gpu_numa_node(dev_id, &topo.phys_node_ids);
                        println!("[live-cuda] CUDA GPU {dev_id} ({norm}) -> detected={got:?}, sysfs={expected}");
                        assert_eq!(got, Some(expected as usize));
                    }
                }
            }
        }
    }
}
