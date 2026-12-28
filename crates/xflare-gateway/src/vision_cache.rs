// SPDX-License-Identifier: Apache-2.0
//! Zero-Patch Multimodal Canonical Image Data-URI LRU (`CanonicalImageLru`).
//!
//! Unpatched `xflare-serve` (upstream `Helios`) hashes multimodal prefix KV from the exact
//! `data:image/...;base64,...` string received over HTTP. When a client re-encodes an
//! identical image (e.g. PNG `compress_level=1` -> `compress_level=9`, or sends the same
//! image across Chat / Anthropic Messages / Responses), the Base64 bytes change completely
//! and cause a false engine KV miss.
//!
//! `CanonicalImageLru` decodes inbound Data-URIs to `(width, height, RGB8)`, hashes the
//! decoded pixels with `blake3`, and maps `rgb_blake3 -> canonical_data_uri` (first-seen URI).
//! Every re-encoded copy with identical pixels is rewritten in-place to the byte-for-byte
//! identical `canonical_data_uri`, yielding **100% engine KV hit** with ZERO `0xFE` token
//! hacks and ZERO `Helios` patches.

use base64::Engine as _;
use serde_json::Value;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

const DOMAIN_SEP: &[u8] = b"xflare-canonical-img-v1\0";

#[derive(Clone, Debug)]
pub struct CanonicalImageResult {
    pub canonical_uri: Arc<str>,
    pub rgb_blake3_hex: String,
    #[allow(dead_code)]
    pub cache_hit: bool,
    #[allow(dead_code)]
    pub was_rewritten: bool,
}

#[derive(Clone, Debug, Default)]
pub struct VisionCacheStats {
    pub entries: usize,
    pub used_bytes: usize,
    pub max_entries: usize,
    pub max_bytes: usize,
    pub hits: u64,
    pub misses: u64,
    pub rewrites: u64,
    pub fast_raw_hits: u64,
}

struct Entry {
    canonical_uri: Arc<str>,
    rgb_hex: String,
    approx_bytes: usize,
    epoch: u64,
}

struct LruInner {
    by_rgb: HashMap<[u8; 32], Entry>,
    by_raw_uri: HashMap<[u8; 32], [u8; 32]>,
    order: VecDeque<([u8; 32], u64)>,
    next_epoch: u64,
    used_bytes: usize,
}

pub struct CanonicalImageLru {
    max_entries: usize,
    max_bytes: usize,
    inner: Mutex<LruInner>,
    hits: AtomicU64,
    misses: AtomicU64,
    rewrites: AtomicU64,
    fast_raw_hits: AtomicU64,
}

impl CanonicalImageLru {
    pub fn new(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            max_entries: max_entries.max(1),
            max_bytes: max_bytes.max(1024 * 1024),
            inner: Mutex::new(LruInner {
                by_rgb: HashMap::new(),
                by_raw_uri: HashMap::new(),
                order: VecDeque::new(),
                next_epoch: 1,
                used_bytes: 0,
            }),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            rewrites: AtomicU64::new(0),
            fast_raw_hits: AtomicU64::new(0),
        }
    }

    pub fn stats(&self) -> VisionCacheStats {
        let g = self.inner.lock().unwrap();
        VisionCacheStats {
            entries: g.by_rgb.len(),
            used_bytes: g.used_bytes,
            max_entries: self.max_entries,
            max_bytes: self.max_bytes,
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            rewrites: self.rewrites.load(Ordering::Relaxed),
            fast_raw_hits: self.fast_raw_hits.load(Ordering::Relaxed),
        }
    }

    pub fn canonicalize_data_uri(&self, uri: &str) -> Option<CanonicalImageResult> {
        let b64_payload = extract_data_uri_base64(uri)?;
        let raw_hash = *blake3::hash(uri.as_bytes()).as_bytes();

        // 1. O(1) fast path: exact raw Data-URI already seen -> skip image decode!
        {
            let mut g = self.inner.lock().unwrap();
            if let Some(&rgb_key) = g.by_raw_uri.get(&raw_hash) {
                let next_ep = g.next_epoch;
                if let Some(ent) = g.by_rgb.get_mut(&rgb_key) {
                    ent.epoch = next_ep;
                    let canonical_uri = Arc::clone(&ent.canonical_uri);
                    let rgb_hex = ent.rgb_hex.clone();
                    let was_rewritten = canonical_uri.as_ref() != uri;
                    g.next_epoch += 1;
                    g.order.push_back((rgb_key, next_ep));
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    self.fast_raw_hits.fetch_add(1, Ordering::Relaxed);
                    if was_rewritten {
                        self.rewrites.fetch_add(1, Ordering::Relaxed);
                    }
                    return Some(CanonicalImageResult {
                        canonical_uri,
                        rgb_blake3_hex: rgb_hex,
                        cache_hit: true,
                        was_rewritten,
                    });
                } else {
                    g.by_raw_uri.remove(&raw_hash);
                }
            }
        }

        // 2. Decode base64 + decode image to RGB8 pixels outside the lock
        let decoded_bytes = decode_base64_lenient(b64_payload)?;
        let img = image::load_from_memory(&decoded_bytes).ok()?;
        let rgb = img.to_rgb8();
        let (w, h) = rgb.dimensions();

        let mut hasher = blake3::Hasher::new();
        hasher.update(DOMAIN_SEP);
        hasher.update(&(w as u64).to_le_bytes());
        hasher.update(&(h as u64).to_le_bytes());
        hasher.update(rgb.as_raw());
        let rgb_hash = hasher.finalize();
        let rgb_key = *rgb_hash.as_bytes();
        let rgb_hex = rgb_hash.to_hex().to_string();

        // 3. Look up or insert canonical first-seen Data-URI under lock
        let mut g = self.inner.lock().unwrap();
        let next_ep = g.next_epoch;
        g.next_epoch += 1;

        if let Some(ent) = g.by_rgb.get_mut(&rgb_key) {
            ent.epoch = next_ep;
            let canonical_uri = Arc::clone(&ent.canonical_uri);
            let rgb_hex_out = ent.rgb_hex.clone();
            let was_rewritten = canonical_uri.as_ref() != uri;
            g.order.push_back((rgb_key, next_ep));
            if g.by_raw_uri.len() < self.max_entries.saturating_mul(8) {
                g.by_raw_uri.insert(raw_hash, rgb_key);
            }
            self.hits.fetch_add(1, Ordering::Relaxed);
            if was_rewritten {
                self.rewrites.fetch_add(1, Ordering::Relaxed);
            }
            return Some(CanonicalImageResult {
                canonical_uri,
                rgb_blake3_hex: rgb_hex_out,
                cache_hit: true,
                was_rewritten,
            });
        }

        let canonical_uri: Arc<str> = Arc::from(uri);
        let approx_bytes = uri.len() + 128;

        while g.by_rgb.len() >= self.max_entries
            || (g.used_bytes + approx_bytes > self.max_bytes && !g.by_rgb.is_empty())
        {
            if let Some((old_key, old_ep)) = g.order.pop_front() {
                let should_remove = g
                    .by_rgb
                    .get(&old_key)
                    .is_some_and(|ent| ent.epoch == old_ep);
                if should_remove {
                    if let Some(removed) = g.by_rgb.remove(&old_key) {
                        g.used_bytes = g.used_bytes.saturating_sub(removed.approx_bytes);
                        g.by_raw_uri.retain(|_, v| *v != old_key);
                    }
                }
            } else {
                break;
            }
        }

        if g.order.len() > self.max_entries.saturating_mul(16) {
            let mut compacted = VecDeque::with_capacity(g.by_rgb.len());
            for (k, e) in &g.by_rgb {
                compacted.push_back((*k, e.epoch));
            }
            g.order = compacted;
        }

        g.used_bytes = g.used_bytes.saturating_add(approx_bytes);
        g.by_rgb.insert(
            rgb_key,
            Entry {
                canonical_uri: Arc::clone(&canonical_uri),
                rgb_hex: rgb_hex.clone(),
                approx_bytes,
                epoch: next_ep,
            },
        );
        g.by_raw_uri.insert(raw_hash, rgb_key);
        g.order.push_back((rgb_key, next_ep));
        self.misses.fetch_add(1, Ordering::Relaxed);

        Some(CanonicalImageResult {
            canonical_uri,
            rgb_blake3_hex: rgb_hex,
            cache_hit: false,
            was_rewritten: false,
        })
    }

    pub fn canonicalize_anthropic_base64(
        &self,
        media_type: &str,
        base64_data: &str,
    ) -> (String, Option<String>) {
        let mt = if media_type.trim().is_empty() {
            "image/png"
        } else {
            media_type.trim()
        };
        let uri = format!("data:{mt};base64,{}", base64_data.trim());
        if let Some(res) = self.canonicalize_data_uri(&uri) {
            (res.canonical_uri.to_string(), Some(res.rgb_blake3_hex))
        } else {
            (uri, None)
        }
    }

    pub fn canonicalize_openai_payload(&self, val: &mut Value) -> HashMap<String, String> {
        let mut uri_to_rgb = HashMap::new();
        self.walk_openai_value(val, &mut uri_to_rgb);
        uri_to_rgb
    }

    fn walk_openai_value(&self, val: &mut Value, uri_to_rgb: &mut HashMap<String, String>) {
        match val {
            Value::Array(arr) => {
                for item in arr.iter_mut() {
                    self.walk_openai_value(item, uri_to_rgb);
                }
            }
            Value::Object(map) => {
                if let Some(img_val) = map.get_mut("image_url") {
                    match img_val {
                        Value::String(s) => {
                            if let Some(res) = self.canonicalize_data_uri(s) {
                                *s = res.canonical_uri.to_string();
                                uri_to_rgb.insert(s.clone(), res.rgb_blake3_hex);
                            }
                        }
                        Value::Object(inner) => {
                            if let Some(Value::String(s)) = inner.get_mut("url") {
                                if let Some(res) = self.canonicalize_data_uri(s) {
                                    *s = res.canonical_uri.to_string();
                                    uri_to_rgb.insert(s.clone(), res.rgb_blake3_hex);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                for (k, v) in map.iter_mut() {
                    if k != "image_url" {
                        self.walk_openai_value(v, uri_to_rgb);
                    }
                }
            }
            _ => {}
        }
    }
}

fn extract_data_uri_base64(uri: &str) -> Option<&str> {
    let rest = uri.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if !meta.to_ascii_lowercase().starts_with("image/") {
        return None;
    }
    if !meta.to_ascii_lowercase().contains(";base64") {
        return None;
    }
    Some(payload.trim())
}

fn decode_base64_lenient(payload: &str) -> Option<Vec<u8>> {
    if !payload.bytes().any(|b| b.is_ascii_whitespace()) {
        return base64::engine::general_purpose::STANDARD
            .decode(payload)
            .ok();
    }
    let clean: String = payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD.decode(clean).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{ImageEncoder, Rgb, RgbImage};

    fn encode_png_uri(img: &RgbImage, comp: CompressionType) -> String {
        let mut buf = Vec::new();
        let enc = PngEncoder::new_with_quality(&mut buf, comp, FilterType::NoFilter);
        enc.write_image(
            img.as_raw(),
            img.width(),
            img.height(),
            image::ExtendedColorType::Rgb8,
        )
        .unwrap();
        let b64 = base64::engine::general_purpose::STANDARD.encode(&buf);
        format!("data:image/png;base64,{b64}")
    }

    #[test]
    fn png_reencode_lvl1_to_lvl9_returns_byte_identical_canonical_uri_and_1px_differs() {
        let mut img = RgbImage::new(64, 64);
        for (x, y, p) in img.enumerate_pixels_mut() {
            *p = Rgb([(x * 3) as u8, (y * 4) as u8, ((x + y) * 2) as u8]);
        }
        let uri_fast = encode_png_uri(&img, CompressionType::Fast);
        let uri_best = encode_png_uri(&img, CompressionType::Best);
        assert_ne!(
            uri_fast, uri_best,
            "PNG fast vs best compression must produce different Base64 bytes"
        );

        let lru = CanonicalImageLru::new(16, 16 * 1024 * 1024);
        let r1 = lru.canonicalize_data_uri(&uri_fast).unwrap();
        assert!(!r1.cache_hit);
        assert!(!r1.was_rewritten);
        assert_eq!(r1.canonical_uri.as_ref(), uri_fast.as_str());

        let r2 = lru.canonicalize_data_uri(&uri_best).unwrap();
        assert!(r2.cache_hit);
        assert!(r2.was_rewritten);
        assert_eq!(r2.canonical_uri.as_ref(), uri_fast.as_str());
        assert_eq!(r2.rgb_blake3_hex, r1.rgb_blake3_hex);

        let b64_best = uri_best.strip_prefix("data:image/png;base64,").unwrap();
        let (anth_uri, anth_hex) = lru.canonicalize_anthropic_base64("image/png", b64_best);
        assert_eq!(anth_uri, uri_fast);
        assert_eq!(anth_hex.as_deref(), Some(r1.rgb_blake3_hex.as_str()));

        let mut img_diff = img.clone();
        img_diff.put_pixel(32, 32, Rgb([255, 0, 128]));
        let uri_diff = encode_png_uri(&img_diff, CompressionType::Fast);
        let r3 = lru.canonicalize_data_uri(&uri_diff).unwrap();
        assert!(!r3.cache_hit);
        assert_ne!(r3.rgb_blake3_hex, r1.rgb_blake3_hex);
        assert_eq!(r3.canonical_uri.as_ref(), uri_diff.as_str());
    }
}
