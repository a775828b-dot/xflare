//! Process-wide lockstep GPU hot-slot swap coordinator for `TP=2` dual-rank serving.
//!
//! Ensures every `TP` rank observes identical inter-step GPU hot-slot evictions and promotions
//! regardless of asynchronous thread scheduling, asymmetric layer execution timings, or
//! per-rank NUMA memory pressure.

use std::cmp::Ordering as CmpOrdering;
use std::collections::HashSet;
use std::io;
use std::sync::{Condvar, Mutex};

/// Configuration for [`LockstepSwapCoordinator`].
#[derive(Clone, Debug)]
pub struct LockstepSwapConfig {
    pub tp_size: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub hot_slots_per_layer: Vec<usize>,
    pub max_swaps_per_step: usize,
    pub max_per_layer: usize,
    pub ema_decay: f32,
    pub swap_ratio: f32,
    pub swap_bias: f32,
    pub swap_cooldown: u32,
    pub min_strikes: u32,
    pub use_doorkeeper: bool,
    pub gpu_guard_us: f32,
}

impl LockstepSwapConfig {
    /// Constructs a uniform-slot configuration matching Stage 1 hot-swap defaults.
    pub fn with_uniform_hot_slots(
        tp_size: usize,
        num_layers: usize,
        num_experts: usize,
        hot_slots: usize,
        max_swaps_per_step: usize,
    ) -> Self {
        Self {
            tp_size,
            num_layers,
            num_experts,
            hot_slots_per_layer: vec![hot_slots; num_layers],
            max_swaps_per_step,
            max_per_layer: 3,
            ema_decay: 0.945,
            swap_ratio: 1.25,
            swap_bias: 0.90,
            swap_cooldown: 6,
            min_strikes: 1,
            use_doorkeeper: true,
            gpu_guard_us: 170.0,
        }
    }

    fn validate(&self, initial_slot_maps: &[Vec<u16>]) -> io::Result<()> {
        if self.tp_size == 0 || self.num_layers == 0 || self.num_experts == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tp_size, num_layers, and num_experts must all be > 0",
            ));
        }
        if self.hot_slots_per_layer.len() != self.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "hot_slots_per_layer len {} != num_layers {}",
                    self.hot_slots_per_layer.len(),
                    self.num_layers
                ),
            ));
        }
        if initial_slot_maps.len() != self.num_layers {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "initial_slot_maps len {} != num_layers {}",
                    initial_slot_maps.len(),
                    self.num_layers
                ),
            ));
        }
        for (l, slots) in initial_slot_maps.iter().enumerate() {
            let expected = self.hot_slots_per_layer[l];
            if slots.len() != expected {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("layer {l} slot map len {} != hot_slots {}", slots.len(), expected),
                ));
            }
            if expected > self.num_experts {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("layer {l} hot_slots {expected} > num_experts {}", self.num_experts),
                ));
            }
            let mut seen = HashSet::with_capacity(slots.len());
            for &eid in slots {
                if (eid as usize) >= self.num_experts {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("layer {l} initial eid {eid} >= num_experts {}", self.num_experts),
                    ));
                }
                if !seen.insert(eid) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("layer {l} duplicate initial eid {eid}"),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Per-layer routing & residency observation reported by one rank after a decode step.
#[derive(Clone, Debug)]
pub struct LayerObservation {
    pub layer: usize,
    pub hot_hit_eids: Vec<u16>,
    pub miss_eids: Vec<u16>,
    pub cpu_us: f32,
    pub ram_resident_mask: Option<Vec<bool>>,
}

/// One concrete slot replacement command executed simultaneously on every TP rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LockstepSwapCmd {
    pub layer: usize,
    pub slot: usize,
    pub old_eid: u16,
    pub new_eid: u16,
}

/// Deterministic swap schedule shared by all TP ranks for a given step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LockstepStepPlan {
    pub step: u64,
    pub commands: Vec<LockstepSwapCmd>,
}

#[derive(Clone, Debug)]
struct NormalizedLayerObs {
    hot_hit_eids: Vec<u16>,
    miss_eids: Vec<u16>,
    cpu_us: f32,
    ram_resident_mask: Option<Vec<bool>>,
}

impl Default for NormalizedLayerObs {
    fn default() -> Self {
        Self {
            hot_hit_eids: Vec::new(),
            miss_eids: Vec::new(),
            cpu_us: 0.0,
            ram_resident_mask: None,
        }
    }
}

struct RankProposal {
    layers: Vec<NormalizedLayerObs>,
    ready_to_swap: bool,
}

struct LayerSwapState {
    hot_slots: usize,
    slot_to_eid: Vec<i32>,
    eid_to_slot: Vec<i32>,
    ema: Vec<f32>,
    doorkeeper: Vec<u64>,
    lfu_sketch: Vec<u8>,
    lfu_age_steps: u64,
    cold_recent_steps: Vec<u16>,
    slot_cooldown: Vec<u32>,
    cpu_us_ema: f32,
    has_cpu_ema: bool,
}

impl LayerSwapState {
    fn new(num_experts: usize, initial_slots: &[u16]) -> Self {
        let hot_slots = initial_slots.len();
        let mut slot_to_eid = vec![-1i32; hot_slots];
        let mut eid_to_slot = vec![-1i32; num_experts];
        let mut ema = vec![0.0f32; num_experts];
        for (slot, &eid) in initial_slots.iter().enumerate() {
            let eu = eid as usize;
            slot_to_eid[slot] = eid as i32;
            eid_to_slot[eu] = slot as i32;
            ema[eu] = 1.6;
        }
        Self {
            hot_slots,
            slot_to_eid,
            eid_to_slot,
            ema,
            doorkeeper: vec![0u64; num_experts.div_ceil(64)],
            lfu_sketch: vec![0u8; num_experts],
            lfu_age_steps: 0,
            cold_recent_steps: vec![0u16; num_experts],
            slot_cooldown: vec![0u32; hot_slots],
            cpu_us_ema: 0.0,
            has_cpu_ema: false,
        }
    }
}

struct DoneBarrierState {
    step: u64,
    arrived: Vec<bool>,
    expected_step: Vec<u64>,
    released: bool,
    readers_left: usize,
}

impl DoneBarrierState {
    fn new(tp_size: usize) -> Self {
        Self {
            step: 0,
            arrived: vec![false; tp_size],
            expected_step: vec![0; tp_size],
            released: false,
            readers_left: 0,
        }
    }
}

struct ProposeState {
    step: u64,
    proposals: Vec<Option<RankProposal>>,
    expected_step: Vec<u64>,
    ready_plan: Option<LockstepStepPlan>,
    readers_left: usize,
}

impl ProposeState {
    fn new(tp_size: usize) -> Self {
        Self {
            step: 0,
            proposals: (0..tp_size).map(|_| None).collect(),
            expected_step: vec![0; tp_size],
            ready_plan: None,
            readers_left: 0,
        }
    }
}

struct CoordinatorInner {
    cancelled: bool,
    propose: ProposeState,
    done: DoneBarrierState,
    layers: Vec<LayerSwapState>,
}

/// Process-local lockstep GPU hot-slot coordinator shared across `TP` rank worker threads.
pub struct LockstepSwapCoordinator {
    cfg: LockstepSwapConfig,
    mu: Mutex<CoordinatorInner>,
    cv: Condvar,
}

impl std::fmt::Debug for LockstepSwapCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LockstepSwapCoordinator")
            .field("tp_size", &self.cfg.tp_size)
            .field("num_layers", &self.cfg.num_layers)
            .field("num_experts", &self.cfg.num_experts)
            .finish()
    }
}

impl LockstepSwapCoordinator {
    /// Creates a new lockstep coordinator seeded with each layer's initial `[hot_slots]` expert IDs.
    pub fn new(cfg: LockstepSwapConfig, initial_slot_maps: Vec<Vec<u16>>) -> io::Result<Self> {
        cfg.validate(&initial_slot_maps)?;
        let layers = initial_slot_maps
            .iter()
            .map(|slots| LayerSwapState::new(cfg.num_experts, slots))
            .collect();
        Ok(Self {
            mu: Mutex::new(CoordinatorInner {
                cancelled: false,
                propose: ProposeState::new(cfg.tp_size),
                done: DoneBarrierState::new(cfg.tp_size),
                layers,
            }),
            cfg,
            cv: Condvar::new(),
        })
    }

    fn normalize_observations(&self, observations: &[LayerObservation]) -> io::Result<Vec<NormalizedLayerObs>> {
        let mut out = vec![NormalizedLayerObs::default(); self.cfg.num_layers];
        let mut seen = vec![false; self.cfg.num_layers];
        for obs in observations {
            if obs.layer >= self.cfg.num_layers {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("observation layer {} >= num_layers {}", obs.layer, self.cfg.num_layers),
                ));
            }
            if seen[obs.layer] {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    format!("duplicate observation for layer {}", obs.layer),
                ));
            }
            if let Some(ref mask) = obs.ram_resident_mask {
                if mask.len() != self.cfg.num_experts {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!(
                            "layer {} ram_resident_mask len {} != num_experts {}",
                            obs.layer,
                            mask.len(),
                            self.cfg.num_experts
                        ),
                    ));
                }
            }
            seen[obs.layer] = true;
            out[obs.layer] = NormalizedLayerObs {
                hot_hit_eids: obs.hot_hit_eids.clone(),
                miss_eids: obs.miss_eids.clone(),
                cpu_us: obs.cpu_us,
                ram_resident_mask: obs.ram_resident_mask.clone(),
            };
        }
        Ok(out)
    }

    /// Submits one rank's step observations and blocks until all `tp_size` ranks converge on an
    /// identical [`LockstepStepPlan`].
    pub fn propose_and_wait_step(
        &self,
        rank: usize,
        step: u64,
        observations: &[LayerObservation],
        ready_to_swap: bool,
    ) -> io::Result<LockstepStepPlan> {
        if rank >= self.cfg.tp_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rank {rank} >= tp_size {}", self.cfg.tp_size),
            ));
        }
        let norm_obs = self.normalize_observations(observations)?;

        let mut g = self.mu.lock().unwrap();
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if step != g.propose.expected_step[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "rank {rank} expected step {}, got {step}",
                    g.propose.expected_step[rank]
                ),
            ));
        }

        // Wait if a faster rank reached step+1 before a slower rank consumed step's ready_plan.
        while !g.cancelled && g.propose.step != step {
            g = self.cv.wait(g).unwrap();
        }
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if g.propose.proposals[rank].is_some() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("duplicate proposal for rank {rank} at step {step}"),
            ));
        }

        g.propose.proposals[rank] = Some(RankProposal {
            layers: norm_obs,
            ready_to_swap,
        });

        let all_arrived = g.propose.proposals.iter().all(|p| p.is_some());
        if all_arrived {
            let plan = {
                let inner = &mut *g;
                compute_step_plan(&self.cfg, step, &inner.propose.proposals, &mut inner.layers)
            };
            g.propose.ready_plan = Some(plan);
            g.propose.readers_left = self.cfg.tp_size;
            self.cv.notify_all();
        } else {
            while !g.cancelled && g.propose.ready_plan.is_none() {
                g = self.cv.wait(g).unwrap();
            }
            if g.cancelled {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
            }
        }

        let plan = g.propose.ready_plan.as_ref().unwrap().clone();
        g.propose.expected_step[rank] = step + 1;
        g.propose.readers_left -= 1;
        if g.propose.readers_left == 0 {
            for slot in &mut g.propose.proposals {
                *slot = None;
            }
            g.propose.ready_plan = None;
            g.propose.step = step + 1;
            self.cv.notify_all();
        }
        Ok(plan)
    }

    /// Blocks until all `tp_size` ranks finish applying their step swap DMAs.
    pub fn barrier_step_done(&self, rank: usize, step: u64) -> io::Result<()> {
        if rank >= self.cfg.tp_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("rank {rank} >= tp_size {}", self.cfg.tp_size),
            ));
        }
        let mut g = self.mu.lock().unwrap();
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if step != g.done.expected_step[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "rank {rank} barrier expected step {}, got {step}",
                    g.done.expected_step[rank]
                ),
            ));
        }

        while !g.cancelled && g.done.step != step {
            g = self.cv.wait(g).unwrap();
        }
        if g.cancelled {
            return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
        }
        if g.done.arrived[rank] {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("duplicate barrier_step_done for rank {rank} at step {step}"),
            ));
        }

        g.done.arrived[rank] = true;
        if g.done.arrived.iter().all(|&b| b) {
            g.done.released = true;
            g.done.readers_left = self.cfg.tp_size;
            self.cv.notify_all();
        } else {
            while !g.cancelled && !g.done.released {
                g = self.cv.wait(g).unwrap();
            }
            if g.cancelled {
                return Err(io::Error::new(io::ErrorKind::Interrupted, "coordinator cancelled"));
            }
        }

        g.done.expected_step[rank] = step + 1;
        g.done.readers_left -= 1;
        if g.done.readers_left == 0 {
            g.done.arrived.fill(false);
            g.done.released = false;
            g.done.step = step + 1;
            self.cv.notify_all();
        }
        Ok(())
    }

    /// Cancels all current and future waits so shutting-down workers unblock immediately.
    pub fn cancel(&self) {
        let mut g = self.mu.lock().unwrap();
        g.cancelled = true;
        self.cv.notify_all();
    }

    /// Returns a snapshot of the canonical `[hot_slots]` expert IDs for `layer`.
    pub fn snapshot_slot_map(&self, layer: usize) -> Vec<u16> {
        let g = self.mu.lock().unwrap();
        g.layers[layer]
            .slot_to_eid
            .iter()
            .map(|&eid| eid as u16)
            .collect()
    }
}

fn compute_step_plan(
    cfg: &LockstepSwapConfig,
    step: u64,
    proposals: &[Option<RankProposal>],
    layers: &mut [LayerSwapState],
) -> LockstepStepPlan {
    let all_ready = proposals
        .iter()
        .all(|p| p.as_ref().is_some_and(|rp| rp.ready_to_swap));

    // Order-independent reduction of per-layer route histograms, timings, and cross-rank RAM intersection.
    let mut cands: Vec<(f32, usize, usize, u16, u16)> = Vec::new();
    let mut cold_top: Vec<(f32, usize)> = Vec::with_capacity(8);
    let mut hot_bot: Vec<(f32, usize, usize)> = Vec::with_capacity(8);

    for (l, st) in layers.iter_mut().enumerate() {
        let max_cpu_us = proposals
            .iter()
            .filter_map(|p| p.as_ref().map(|rp| rp.layers[l].cpu_us))
            .fold(0.0f32, f32::max);
        st.cpu_us_ema = if st.has_cpu_ema {
            st.cpu_us_ema * 0.85 + max_cpu_us * 0.15
        } else {
            st.has_cpu_ema = true;
            max_cpu_us
        };

        for v in st.ema.iter_mut() {
            *v *= cfg.ema_decay;
        }
        for mask in st.cold_recent_steps.iter_mut() {
            *mask <<= 1;
        }
        for cd in st.slot_cooldown.iter_mut() {
            if *cd > 0 {
                *cd -= 1;
            }
        }
        if cfg.use_doorkeeper {
            st.lfu_age_steps = st.lfu_age_steps.wrapping_add(1);
            if (st.lfu_age_steps & 63) == 0 {
                for (ei, cnt) in st.lfu_sketch.iter_mut().enumerate() {
                    *cnt >>= 1;
                    if *cnt == 0 {
                        st.doorkeeper[ei >> 6] &= !(1u64 << (ei & 63));
                    }
                }
            }
        }

        // Rank 0 supplies the canonical routed hits & misses (all TP ranks share the router output).
        let canonical = &proposals[0].as_ref().unwrap().layers[l];
        for &e in &canonical.hot_hit_eids {
            let eu = e as usize;
            if eu < cfg.num_experts {
                st.ema[eu] += 1.0;
                if cfg.use_doorkeeper {
                    st.doorkeeper[eu >> 6] |= 1u64 << (eu & 63);
                    st.lfu_sketch[eu] = st.lfu_sketch[eu].saturating_add(1).min(7);
                }
            }
        }
        if cfg.use_doorkeeper {
            let mut seen_step = vec![0u64; cfg.num_experts.div_ceil(64)];
            for &e in &canonical.miss_eids {
                let ei = e as usize;
                if ei < cfg.num_experts {
                    let w = ei >> 6;
                    let bit = 1u64 << (ei & 63);
                    if (seen_step[w] & bit) == 0 {
                        seen_step[w] |= bit;
                        if (st.doorkeeper[w] & bit) == 0 {
                            st.doorkeeper[w] |= bit;
                        } else {
                            st.lfu_sketch[ei] = st.lfu_sketch[ei].saturating_add(1).min(7);
                        }
                    }
                }
            }
        }
        for &e in &canonical.miss_eids {
            let ei = e as usize;
            if ei < cfg.num_experts {
                st.ema[ei] += 1.0;
                st.cold_recent_steps[ei] |= 1;
            }
        }

        if !all_ready || st.hot_slots == 0 || cfg.max_per_layer == 0 || cfg.max_swaps_per_step == 0 {
            continue;
        }

        let cap = cfg.max_per_layer.min(st.hot_slots);
        cold_top.clear();
        hot_bot.clear();
        for e in 0..cfg.num_experts {
            let slot = st.eid_to_slot[e];
            let sc = st.ema[e];
            if slot < 0 {
                let strikes_ok =
                    cfg.min_strikes <= 1 || st.cold_recent_steps[e].count_ones() >= cfg.min_strikes;
                let dk_ok = !cfg.use_doorkeeper || st.lfu_sketch[e] >= 1;
                let ram_ok = proposals.iter().all(|p| {
                    p.as_ref().is_some_and(|rp| {
                        rp.layers[l]
                            .ram_resident_mask
                            .as_ref()
                            .is_none_or(|m| m[e])
                    })
                });
                if strikes_ok && dk_ok && ram_ok && sc > cfg.swap_bias {
                    cold_top.push((sc, e));
                }
            } else {
                let su = slot as usize;
                if su < st.hot_slots && st.slot_cooldown[su] == 0 {
                    hot_bot.push((sc, su, e));
                }
            }
        }
        // Deterministic ordering: highest cold EMA (tie-break eid asc), lowest hot EMA (tie-break slot asc, eid asc).
        cold_top.sort_by(|a, b| match b.0.total_cmp(&a.0) {
            CmpOrdering::Equal => a.1.cmp(&b.1),
            other => other,
        });
        cold_top.truncate(cap);
        hot_bot.sort_by(|a, b| match a.0.total_cmp(&b.0) {
            CmpOrdering::Equal => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)),
            other => other,
        });
        hot_bot.truncate(cap);

        let layer_prio = if cfg.gpu_guard_us > 0.0 && st.cpu_us_ema < cfg.gpu_guard_us {
            0.10f32
        } else {
            (st.cpu_us_ema / 250.0).clamp(0.5, 3.0)
        };
        let pairs = cold_top.len().min(hot_bot.len());
        for k in 0..pairs {
            let (c_sc, c_eid) = cold_top[k];
            let (h_sc, h_slot, h_eid) = hot_bot[k];
            let lfu_ok = !cfg.use_doorkeeper
                || (st.lfu_sketch[c_eid] + 1 >= st.lfu_sketch[h_eid])
                || (c_sc > h_sc * 1.8 + 1.5);
            if lfu_ok && c_sc > h_sc * cfg.swap_ratio + cfg.swap_bias {
                let gain = (c_sc - h_sc) * layer_prio;
                cands.push((gain, l, h_slot, h_eid as u16, c_eid as u16));
            } else if !cfg.use_doorkeeper {
                break;
            }
        }
    }

    if !all_ready || cands.is_empty() {
        return LockstepStepPlan { step, commands: Vec::new() };
    }

    cands.sort_by(|a, b| match b.0.total_cmp(&a.0) {
        CmpOrdering::Equal => a.1.cmp(&b.1).then_with(|| a.2.cmp(&b.2)).then_with(|| a.4.cmp(&b.4)),
        other => other,
    });
    cands.truncate(cfg.max_swaps_per_step);

    let mut commands = Vec::with_capacity(cands.len());
    for (_gain, l, slot, old_eid, new_eid) in cands {
        let st = &mut layers[l];
        st.slot_to_eid[slot] = new_eid as i32;
        st.eid_to_slot[old_eid as usize] = -1;
        st.eid_to_slot[new_eid as usize] = slot as i32;
        st.slot_cooldown[slot] = cfg.swap_cooldown;
        st.ema[new_eid as usize] = st.ema[new_eid as usize].max(1.6);
        commands.push(LockstepSwapCmd {
            layer: l,
            slot,
            old_eid,
            new_eid,
        });
    }

    LockstepStepPlan { step, commands }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;
    use std::time::{Duration, Instant};

    fn apply_plan_local(slot_maps: &mut [Vec<u16>], plan: &LockstepStepPlan) {
        for cmd in &plan.commands {
            assert_eq!(
                slot_maps[cmd.layer][cmd.slot], cmd.old_eid,
                "rank local map drifted at layer={} slot={} step={}",
                cmd.layer, cmd.slot, plan.step
            );
            slot_maps[cmd.layer][cmd.slot] = cmd.new_eid;
        }
    }

    #[test]
    fn test_validation_rejects_invalid_configs_and_slot_maps() {
        let cfg_zero_tp = LockstepSwapConfig::with_uniform_hot_slots(0, 2, 16, 4, 2);
        assert!(LockstepSwapCoordinator::new(cfg_zero_tp, vec![vec![0, 1, 2, 3]; 2]).is_err());

        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 2, 16, 4, 2);
        assert!(LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 2, 3]]).is_err());
        assert!(
            LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 2, 16], vec![0, 1, 2, 3]])
                .is_err()
        );
        assert!(
            LockstepSwapCoordinator::new(cfg.clone(), vec![vec![0, 1, 1, 3], vec![0, 1, 2, 3]])
                .is_err()
        );

        let coord = LockstepSwapCoordinator::new(cfg, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]).unwrap();
        assert_eq!(
            coord.propose_and_wait_step(2, 0, &[], true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
        assert_eq!(
            coord.propose_and_wait_step(0, 1, &[], true).unwrap_err().kind(),
            io::ErrorKind::InvalidInput
        );
    }

    #[test]
    fn test_dual_rank_lockstep_300_steps_asymmetric_timing_identical_plans_and_maps() {
        let num_layers = 4usize;
        let num_experts = 32usize;
        let hot_slots = 6usize;
        let initial: Vec<Vec<u16>> = (0..num_layers)
            .map(|l| (0..hot_slots).map(|s| ((l * 3 + s) % num_experts) as u16).collect())
            .collect();
        let mut cfg =
            LockstepSwapConfig::with_uniform_hot_slots(2, num_layers, num_experts, hot_slots, 3);
        cfg.use_doorkeeper = false;
        cfg.swap_cooldown = 2;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial.clone()).unwrap());

        let total_steps = 300u64;
        let mut handles = Vec::new();
        for rank in 0..2usize {
            let c = Arc::clone(&coord);
            let mut local_map = initial.clone();
            handles.push(thread::spawn(move || {
                let mut plans = Vec::with_capacity(total_steps as usize);
                for step in 0..total_steps {
                    if (step as usize + rank) % 3 == 0 {
                        thread::sleep(Duration::from_micros(60));
                    }
                    let obs: Vec<LayerObservation> = (0..num_layers)
                        .map(|l| {
                            let phase = (step / 40) as usize;
                            let base = (phase * 7 + l * 5) % num_experts;
                            let mut hits = Vec::new();
                            let mut misses = Vec::new();
                            for k in 0..6usize {
                                let eid = ((base + k) % num_experts) as u16;
                                if local_map[l].contains(&eid) {
                                    hits.push(eid);
                                } else {
                                    misses.push(eid);
                                }
                            }
                            let cpu_us = if rank == 0 { 260.0 + (l as f32) * 15.0 } else { 95.0 };
                            LayerObservation {
                                layer: l,
                                hot_hit_eids: hits,
                                miss_eids: misses,
                                cpu_us,
                                ram_resident_mask: None,
                            }
                        })
                        .collect();
                    let plan = c.propose_and_wait_step(rank, step, &obs, true).unwrap();
                    apply_plan_local(&mut local_map, &plan);
                    c.barrier_step_done(rank, step).unwrap();
                    plans.push(plan);
                }
                (plans, local_map)
            }));
        }

        let (plans0, map0) = handles.remove(0).join().unwrap();
        let (plans1, map1) = handles.remove(0).join().unwrap();
        assert_eq!(plans0, plans1, "rank0 and rank1 received different lockstep plans");
        assert_eq!(map0, map1, "rank0 and rank1 diverged in final hot-slot maps");
        for l in 0..num_layers {
            assert_eq!(map0[l], coord.snapshot_slot_map(l));
        }
        let total_swaps: usize = plans0.iter().map(|p| p.commands.len()).sum();
        assert!(total_swaps > 0, "expected dynamic swaps to occur over 300 shifted steps");
        assert_ne!(map0, initial, "expected slot map to adapt away from initial placement");
    }

    #[test]
    fn test_ready_to_swap_veto_emits_empty_plan_without_mutation() {
        let initial = vec![vec![0u16, 1, 2, 3]];
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 2);
        cfg.use_doorkeeper = false;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial.clone()).unwrap());

        let c0 = Arc::clone(&coord);
        let c1 = Arc::clone(&coord);
        let h0 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![],
                miss_eids: vec![8, 8, 8, 9, 9, 9],
                cpu_us: 400.0,
                ram_resident_mask: None,
            }];
            c0.propose_and_wait_step(0, 0, &obs, true).unwrap()
        });
        let h1 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![],
                miss_eids: vec![8, 8, 8, 9, 9, 9],
                cpu_us: 400.0,
                ram_resident_mask: None,
            }];
            c1.propose_and_wait_step(1, 0, &obs, false).unwrap()
        });
        let p0 = h0.join().unwrap();
        let p1 = h1.join().unwrap();
        assert!(p0.commands.is_empty());
        assert!(p1.commands.is_empty());
        assert_eq!(coord.snapshot_slot_map(0), initial[0]);
    }

    #[test]
    fn test_cross_rank_ram_residency_intersection_gates_promotion() {
        let initial = vec![vec![0u16, 1, 2, 3]];
        let mut cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 1);
        cfg.use_doorkeeper = false;
        cfg.swap_bias = 0.5;
        cfg.swap_ratio = 1.05;
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, initial).unwrap());

        let m0 = vec![true; 16];
        let mut m1 = vec![true; 16];
        m1[10] = false;

        let run_step = |step: u64, mask0: Vec<bool>, mask1: Vec<bool>| {
            let c0 = Arc::clone(&coord);
            let c1 = Arc::clone(&coord);
            let t0 = thread::spawn(move || {
                let obs = vec![LayerObservation {
                    layer: 0,
                    hot_hit_eids: vec![],
                    miss_eids: vec![10, 10, 10, 10, 10],
                    cpu_us: 400.0,
                    ram_resident_mask: Some(mask0),
                }];
                c0.propose_and_wait_step(0, step, &obs, true).unwrap()
            });
            let t1 = thread::spawn(move || {
                let obs = vec![LayerObservation {
                    layer: 0,
                    hot_hit_eids: vec![],
                    miss_eids: vec![10, 10, 10, 10, 10],
                    cpu_us: 400.0,
                    ram_resident_mask: Some(mask1),
                }];
                c1.propose_and_wait_step(1, step, &obs, true).unwrap()
            });
            (t0.join().unwrap(), t1.join().unwrap())
        };

        let (p0, p1) = run_step(0, m0.clone(), m1);
        assert!(p0.commands.is_empty(), "expert 10 must not swap while rank1 lacks RAM residency");
        assert_eq!(p0, p1);

        let (p0_ok, p1_ok) = run_step(1, m0, vec![true; 16]);
        assert_eq!(p0_ok, p1_ok);
        assert_eq!(p0_ok.commands.len(), 1);
        assert_eq!(p0_ok.commands[0].new_eid, 10);
    }

    #[test]
    fn test_cancel_unblocks_waiter_under_100ms() {
        let cfg = LockstepSwapConfig::with_uniform_hot_slots(2, 1, 16, 4, 1);
        let coord = Arc::new(LockstepSwapCoordinator::new(cfg, vec![vec![0, 1, 2, 3]]).unwrap());
        let c0 = Arc::clone(&coord);
        let t0 = thread::spawn(move || {
            let obs = vec![LayerObservation {
                layer: 0,
                hot_hit_eids: vec![0],
                miss_eids: vec![],
                cpu_us: 200.0,
                ram_resident_mask: None,
            }];
            c0.propose_and_wait_step(0, 0, &obs, true)
        });
        thread::sleep(Duration::from_millis(15));
        let t_cancel = Instant::now();
        coord.cancel();
        let res = t0.join().unwrap();
        assert!(res.is_err());
        assert_eq!(res.unwrap_err().kind(), io::ErrorKind::Interrupted);
        assert!(t_cancel.elapsed() < Duration::from_millis(100));
    }
}
