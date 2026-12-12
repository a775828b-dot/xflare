//! NUMA policy helpers shared across `xflare-cpu` and `xflare-runtime`.

use std::collections::BTreeSet;
use std::io;

/// Allocation site requesting NUMA page interleaving (`MPOL_INTERLEAVE`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InterleavePurpose {
    /// Host RAM heap allocation in `xflare-runtime` (`XFLARE_HOST_NUMA_MASK`).
    HostHeap,
    /// Pinned host staging buffer for `DynamicHotSwapper` (`XFLARE_SWAP_NUMA_MASK`).
    HotSwapSlab,
    /// Pinned host staging buffer for `StageDmaEngine` (`XFLARE_SWAP_NUMA_MASK`).
    StageDmaSlab { raw_len: usize },
    /// Pinned host buffer for `CpuShareEngine`.
    CpuShareSlab,
}

/// Detect total Linux NUMA nodes under `/sys/devices/system/node` (>= 1).
pub fn detect_numa_nodes_count() -> usize {
    std::fs::read_dir("/sys/devices/system/node")
        .ok()
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|s| s.starts_with("node") && !s[4..].is_empty() && s[4..].chars().all(|c| c.is_ascii_digit()))
                })
                .count()
        })
        .unwrap_or(1)
        .max(1)
}

/// Parse a non-zero hexadecimal NUMA bitmask (optional `0x` / `0X` prefix).
pub fn parse_hex_nodemask(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    let hex = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
        .unwrap_or(trimmed);
    if hex.is_empty() {
        return None;
    }
    u64::from_str_radix(hex, 16).ok().filter(|&m| m != 0)
}

/// Parse a comma-separated list of unique NUMA node IDs (e.g. `"0,1,2,3"`).
pub fn parse_numa_nodes_csv(raw: &str) -> io::Result<Vec<usize>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidInput, "Empty --numa-nodes list"));
    }
    let mut nodes = Vec::new();
    let mut seen = BTreeSet::new();
    for part in trimmed.split(',') {
        let p = part.trim();
        let n = p.parse::<usize>().map_err(|e| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("Invalid NUMA node ID '{p}': {e}"))
        })?;
        if n >= 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("NUMA node ID {n} exceeds 64-node bitmask capacity"),
            ));
        }
        if !seen.insert(n) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Duplicate NUMA node ID {n}"),
            ));
        }
        nodes.push(n);
    }
    Ok(nodes)
}

fn nodes_to_bitmask(nodes: &[usize]) -> u64 {
    let mut mask = 0u64;
    for &n in nodes {
        if n < 64 {
            mask |= 1u64 << n;
        }
    }
    mask
}

/// Pure bitmask resolution for tests and explicit env-override injection.
///
/// Preserves upstream 8-NUMA defaults (`0xFE`, `0xEF`, `0x0E`/`0xEF`, `0xFF`) verbatim,
/// generalizes 2-NUMA to `0x03` (both nodes) and 1-NUMA to `0x01`, and constrains
/// allocations to `numa_nodes` when a rank-local NUMA subset is active.
pub fn resolve_interleave_mask_with_env(
    purpose: InterleavePurpose,
    host_nodes: usize,
    numa_nodes: Option<&[usize]>,
    env_override: Option<&str>,
) -> u64 {
    if let Some(raw) = env_override {
        if let Some(m) = parse_hex_nodemask(raw) {
            return m;
        }
    }

    let n = host_nodes.max(1).min(64);
    let all_mask: u64 = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
    let default_mask: u64 = match purpose {
        InterleavePurpose::HostHeap => {
            if n >= 4 {
                all_mask & !1u64
            } else {
                all_mask
            }
        }
        InterleavePurpose::HotSwapSlab => {
            if n >= 8 {
                0xEF
            } else if n >= 4 {
                all_mask & !1u64
            } else {
                all_mask
            }
        }
        InterleavePurpose::StageDmaSlab { raw_len } => {
            if n >= 8 && raw_len > (4usize << 30) {
                0xEF
            } else if n >= 4 {
                0x0E
            } else {
                all_mask
            }
        }
        InterleavePurpose::CpuShareSlab => {
            if n >= 8 {
                0xFF
            } else {
                all_mask
            }
        }
    };

    if let Some(subset) = numa_nodes {
        let sub_mask = nodes_to_bitmask(subset);
        if sub_mask != 0 {
            let masked = default_mask & sub_mask;
            return if masked != 0 { masked } else { sub_mask };
        }
    }
    default_mask
}

/// Look up the first valid hex NUMA mask env override for `purpose` using `get_env`.
fn lookup_interleave_env<F: Fn(&str) -> Option<String>>(
    purpose: InterleavePurpose,
    get_env: F,
) -> Option<String> {
    let keys: &[&str] = match purpose {
        InterleavePurpose::HostHeap => &["XFLARE_HOST_NUMA_MASK"],
        InterleavePurpose::HotSwapSlab | InterleavePurpose::StageDmaSlab { .. } => {
            &["XFLARE_SWAP_NUMA_MASK"]
        }
        InterleavePurpose::CpuShareSlab => {
            &["XFLARE_CPUSHARE_NUMA_MASK", "XFLARE_SWAP_NUMA_MASK"]
        }
    };
    for key in keys {
        if let Some(val) = get_env(key) {
            if parse_hex_nodemask(&val).is_some() {
                return Some(val);
            }
        }
    }
    None
}

/// Resolve the active `MPOL_INTERLEAVE` mask for `purpose` using live env vars.
pub fn resolve_interleave_mask(
    purpose: InterleavePurpose,
    host_nodes: usize,
    numa_nodes: Option<&[usize]>,
) -> u64 {
    let raw_env = lookup_interleave_env(purpose, |k| std::env::var(k).ok());
    resolve_interleave_mask_with_env(purpose, host_nodes, numa_nodes, raw_env.as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_hex_nodemask() {
        assert_eq!(parse_hex_nodemask("0x03"), Some(0x03));
        assert_eq!(parse_hex_nodemask("  0Xef "), Some(0xEF));
        assert_eq!(parse_hex_nodemask("FF"), Some(0xFF));
        assert_eq!(parse_hex_nodemask("0x0"), None);
        assert_eq!(parse_hex_nodemask(""), None);
        assert_eq!(parse_hex_nodemask("xyz"), None);
    }

    #[test]
    fn test_resolve_interleave_mask_8numa_preserved() {
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 8, None, None),
            0xFE
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, None, None),
            0xEF
        );
        assert_eq!(
            resolve_interleave_mask_with_env(
                InterleavePurpose::StageDmaSlab { raw_len: 2usize << 30 },
                8,
                None,
                None
            ),
            0x0E
        );
        assert_eq!(
            resolve_interleave_mask_with_env(
                InterleavePurpose::StageDmaSlab { raw_len: 6usize << 30 },
                8,
                None,
                None
            ),
            0xEF
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, None),
            0xFF
        );
    }

    #[test]
    fn test_resolve_interleave_mask_2numa_and_1numa() {
        for purpose in [
            InterleavePurpose::HostHeap,
            InterleavePurpose::HotSwapSlab,
            InterleavePurpose::StageDmaSlab { raw_len: 1usize << 30 },
            InterleavePurpose::CpuShareSlab,
        ] {
            assert_eq!(
                resolve_interleave_mask_with_env(purpose, 2, None, None),
                0x03,
                "2-NUMA default must interleave both nodes (0x03) for {purpose:?}"
            );
            assert_eq!(
                resolve_interleave_mask_with_env(purpose, 1, None, None),
                0x01,
                "1-NUMA default must be 0x01 for {purpose:?}"
            );
        }
    }

    #[test]
    fn test_resolve_interleave_mask_rank_subsets_and_env() {
        for purpose in [
            InterleavePurpose::HostHeap,
            InterleavePurpose::HotSwapSlab,
            InterleavePurpose::StageDmaSlab { raw_len: 1usize << 30 },
            InterleavePurpose::CpuShareSlab,
        ] {
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[0]), None), 0x01);
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[1]), None), 0x02);
            assert_eq!(resolve_interleave_mask_with_env(purpose, 2, Some(&[0, 1]), None), 0x03);
        }
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 8, Some(&[4, 5, 6, 7]), None),
            0xF0
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, Some(&[4, 5, 6, 7]), None),
            0xE0
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 8, Some(&[4]), None),
            0x10
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HostHeap, 2, None, Some("0x01")),
            0x01
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::HotSwapSlab, 2, None, Some("xyz")),
            0x03
        );
    }

    #[test]
    fn test_lookup_interleave_env_cpushare_slab_override_and_fallback() {
        let primary = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |k| match k {
            "XFLARE_CPUSHARE_NUMA_MASK" => Some("0x0E".to_string()),
            "XFLARE_SWAP_NUMA_MASK" => Some("0x03".to_string()),
            _ => None,
        });
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, primary.as_deref()),
            0x0E
        );

        let fallback = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |k| match k {
            "XFLARE_CPUSHARE_NUMA_MASK" => Some("invalid".to_string()),
            "XFLARE_SWAP_NUMA_MASK" => Some("0x03".to_string()),
            _ => None,
        });
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, fallback.as_deref()),
            0x03
        );

        let none = lookup_interleave_env(InterleavePurpose::CpuShareSlab, |_| None);
        assert!(none.is_none());
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 8, None, none.as_deref()),
            0xFF
        );
        assert_eq!(
            resolve_interleave_mask_with_env(InterleavePurpose::CpuShareSlab, 2, None, none.as_deref()),
            0x03
        );
    }

    #[test]
    fn test_parse_numa_nodes_csv() {
        assert_eq!(parse_numa_nodes_csv("0").unwrap(), vec![0]);
        assert_eq!(parse_numa_nodes_csv(" 0 , 1 ").unwrap(), vec![0, 1]);
        assert!(parse_numa_nodes_csv("").is_err());
        assert!(parse_numa_nodes_csv("0,0").is_err());
        assert!(parse_numa_nodes_csv("0,abc").is_err());
    }
}
