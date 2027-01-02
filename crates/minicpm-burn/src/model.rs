//! Fixed-shape MiniCPM5 decoder. The host handles byte transfers and token IDs.
//! Tensor math and expert selection stay on Burn's GPU stream.
pub use crate::cache::Stats;
use crate::{
    cache::Cache,
    format::*,
    gpu::Device,
    kernels as k,
    policy::{Budget, MIB},
    weights::*,
};
use anyhow::{Context, Result, ensure};
use burn_backend::{IntDType, ops::FloatTensorOps};
use burn_fast_minicpm_pack::StreamPack;
use burn_wgpu::{CubeTensor, Wgpu};
use cubecl::server::Handle;
const CONTEXT: usize = 2048;
#[derive(Debug, Clone, Copy)]
pub struct Options {
    /// Upper bound on retained experts, in bytes. Zero forces transient GPU uploads.
    pub cache_limit_bytes: u64,
}
impl Default for Options {
    fn default() -> Self {
        Self { cache_limit_bytes: 4096 * MIB }
    }
}
struct Block {
    norm: Handle,
    ffnorm: Handle,
    q: Mat,
    key: Mat,
    value: Mat,
    gate: Mat,
    out: Mat,
    keys: Handle,
    values: Handle,
    feed: Feed,
    router: Option<(Mat, Handle)>,
}
fn rms(g: &Device, x: &CubeTensor, weight: &Handle, params: &Handle) -> CubeTensor {
    let y = g.tensor(D);
    g.dispatch(k::RMS, 1, &[&x.handle, weight, &y.handle, params]);
    y
}
impl Block {
    fn load(g: &Device, p: &StreamPack, i: usize) -> Result<Self> {
        let const_w = |s| constant(g, p, &format!("blk.{i}.{s}"));
        let proj = |s| Mat::load(g, p, &format!("blk.{i}.attn_{s}.weight"));
        let router = if i == 0 {
            None
        } else {
            Some((Mat::load(g, p, &format!("blk.{i}.ffn_gate_inp.weight"))?, const_w("exp_probs_b.bias")?))
        };
        Ok(Self {
            norm: const_w("attn_norm.weight")?,
            ffnorm: const_w("ffn_norm.weight")?,
            q: proj("q")?,
            key: proj("k")?,
            value: proj("v")?,
            gate: proj("gate")?,
            out: proj("output")?,
            keys: g.client.empty(KV * CONTEXT * 4),
            values: g.client.empty(KV * CONTEXT * 4),
            feed: Feed::load(g, p, i)?,
            router,
        })
    }
    fn attention(&self, g: &Device, x: CubeTensor, params: &Handle) -> CubeTensor {
        let h = rms(g, &x, &self.norm, params);
        let q = self.q.apply(g, &h);
        let key = self.key.apply(g, &h);
        let v = self.value.apply(g, &h);
        let gate = self.gate.apply(g, &h);
        g.dispatch(k::KV_WRITE, 32, &[&q.handle, &key.handle, &v.handle, &self.keys, &self.values, params]);
        let context = g.tensor(Q);
        g.dispatch(k::ATTEND, 32, &[&q.handle, &self.keys, &self.values, &gate.handle, &context.handle, params]);
        Wgpu::float_add(x, self.out.apply(g, &context))
    }
}
pub struct Model {
    gpu: Device,
    info: Details,
    text: crate::Chat,
    embed: Raw,
    kind: Handle,
    blocks: Vec<Block>,
    last_norm: Handle,
    head: Mat,
    ranks: Vec<Handle>,
    cache: Cache,
    history: Vec<u32>,
    failed: bool,
    // Last to drop, after model storage.
    guard: crate::safety::Guard,
}
fn prefix(previous: &[u32], ids: &[u32], limit: usize) -> Result<usize> {
    ensure!(
        limit > 0 && !ids.is_empty() && ids.len().checked_add(limit).is_some_and(|n| n <= CONTEXT),
        "prompt and response must fit the 2048-token context"
    );
    ensure!(ids.iter().all(|&i| (i as usize) < VOCAB), "prompt contains unknown token IDs");
    // Recompute the final prompt token when all positions are already cached.
    Ok(ids.iter().zip(previous).take(ids.len() - 1).take_while(|(a, b)| a == b).count())
}
fn check_loading(g: &Device, b: &Budget) -> Result<()> {
    let held = g.client.memory_report(cubecl::MemoryScope::Device).usage().bytes_reserved;
    let heap = g.heap()?;
    b.observe(heap);
    let room = b.room(heap, held)?;
    ensure!(Budget::reclaim(room) == 0, "insufficient headroom during checkpoint load");
    Ok(())
}
impl Model {
    /// Load all immutable expert banks in memory and create just the fixed device tensors.
    pub fn load(gpu: Device, checkpoint: Checkpoint, options: Options) -> Result<Self> {
        let Checkpoint { pack, info, text, guard, .. } = checkpoint.protect()?;
        let guard = guard.context("missing protected session")?;
        let embed_len = pack.weights["token_embd.weight"].bytes as u64;
        let host = embed_len + info.expert_bytes;
        guard.check(host)?;
        let budget = Budget::new(gpu.heap()?);
        let base = info.weight_bytes - host + (LAYERS * 2 * CONTEXT * KV * 4) as u64 + 32 * MIB;
        // UMA host banks and device allocations compete for physical pages.
        // Account for banks before loading them, keep host headroom, and
        // avoid retaining a second copy of those same experts on shared RAM.
        let ceiling = if gpu.integrated() {
            let required = host.checked_add(base + 608 * MIB).context("UMA size overflow")?;
            guard.check(required)?;
            budget.initial(host + base, 0)?;
            0
        } else {
            crate::safety::cache_limit(options.cache_limit_bytes, gpu.rx580())
        };
        budget.initial(base, ceiling)?;
        let embed = Raw::load(&pack, "token_embd.weight", VOCAB)?;
        let kind = words(&gpu, &[embed.kind]);
        let mut blocks = Vec::with_capacity(LAYERS);
        let mut banks = Vec::with_capacity(LAYERS - 1);
        let mut remaining = info.expert_bytes;
        for i in 0..LAYERS {
            if i > 0 {
                guard.check(remaining)?;
                let bank = Bank::load(&pack, i)?;
                for s in ["gate", "up", "down"] {
                    remaining -= pack.weights[&format!("blk.{i}.ffn_{s}_exps.weight")].bytes as u64;
                }
                banks.push(bank);
            }
            guard.check(remaining)?;
            check_loading(&gpu, &budget)?;
            blocks.push(Block::load(&gpu, &pack, i)?);
            gpu.barrier()?;
        }
        ensure!(remaining == 0, "missing expert data");
        let last_norm = constant(&gpu, &pack, "output_norm.weight")?;
        check_loading(&gpu, &budget)?;
        let head = Mat::load(&gpu, &pack, "output.weight")?;
        let ranks = (0..TOP as u32).map(|i| words(&gpu, &[i])).collect();
        let mut cache = Cache::new(banks, budget, base, ceiling)?;
        cache.boundary(&gpu)?;
        guard.check(0)?;
        Ok(Self {
            gpu,
            info,
            text,
            embed,
            kind,
            blocks,
            last_norm,
            head,
            ranks,
            cache,
            history: vec![],
            failed: false,
            guard,
        })
    }
    pub fn tokenizer(&self) -> &crate::Chat {
        &self.text
    }
    pub fn stats(&self) -> &Stats {
        &self.cache.stats
    }
    /// Invalidate the reusable KV prefix. No previous row can be attended to until rewritten.
    pub fn clear(&mut self) {
        self.history.clear();
    }
    /// Generate a greedy continuation of the complete tokenized prompt.
    pub fn generate(&mut self, ids: &[u32], max_new: usize) -> Result<Vec<u32>> {
        ensure!(!self.failed, "session invalidated by a previous device or memory failure");
        let shared = prefix(&self.history, ids, max_new)?;
        let started = std::time::Instant::now();
        self.cache.stats.prefix_tokens = shared;
        self.cache.stats.prefill_tokens = ids.len() - shared;
        self.history.truncate(shared);
        // Prevent reuse after a failed or unwound partial forward.
        self.failed = true;
        self.guard.check(0)?;
        self.cache.boundary(&self.gpu)?;
        let mut out = vec![];
        for &id in &ids[shared..ids.len() - 1] {
            self.step(id, false)?;
        }
        // Match the reference boundary: prompt evaluation produces the first
        // token. Decode includes the subsequent forward for every emitted ID.
        let mut next = self.step(ids[ids.len() - 1], true)?.context("missing sample")?;
        self.cache.boundary(&self.gpu)?;
        self.cache.stats.prefill_seconds = started.elapsed().as_secs_f64();
        let decoding = std::time::Instant::now();
        while out.len() < max_new && !self.text.is_end(next) {
            out.push(next);
            next = self.step(next, true)?.context("missing sample")?;
        }
        self.cache.stats.decode_steps = out.len();
        self.cache.stats.decode_seconds = decoding.elapsed().as_secs_f64();
        self.cache.boundary(&self.gpu)?;
        self.guard.check(0)?;
        self.failed = false;
        Ok(out)
    }
    fn step(&mut self, id: u32, sample: bool) -> Result<Option<u32>> {
        self.guard.check(0)?;
        let g = &self.gpu;
        let pos = self.history.len();
        ensure!(pos < CONTEXT && (id as usize) < VOCAB, "token index out of bounds");
        let params = words(
            g,
            &[
                pos as u32,
                self.info.norm_epsilon.to_bits(),
                self.info.rope_base.to_bits(),
                self.info.expert_scale.to_bits(),
            ],
        );
        let packed = g.data(self.embed.row(id as usize));
        let mut x = g.tensor(D);
        g.dispatch(k::EMBED, (D / 64) as u32, &[&packed, &x.handle, &self.kind]);
        for (i, b) in self.blocks.iter().enumerate() {
            self.guard.check(0)?;
            self.cache.boundary(g)?;
            x = b.attention(g, x, &params);
            let h = rms(g, &x, &b.ffnorm, &params);
            let y = b.feed.apply(g, &h);
            if let Some((router, bias)) = &b.router {
                let logits = router.apply(g, &h);
                let ids = g.client.empty(TOP * 4);
                let weights = g.client.empty(TOP * 4);
                g.dispatch(k::ROUTE, 1, &[&logits.handle, bias, &ids, &weights, &params]);
                let chosen = g.read_ids(ids, TOP)?;
                self.cache.route(g, i - 1, &chosen, |rank, ff| {
                    let down = ff.apply(g, &h);
                    g.dispatch(k::ADD, (D / 64) as u32, &[&y.handle, &down.handle, &weights, &self.ranks[rank]]);
                })?;
            }
            x = Wgpu::float_add(x, y);
        }
        self.history.push(id);
        self.cache.stats.processed_tokens += 1;
        if !sample {
            return Ok(None);
        }
        let h = rms(g, &x, &self.last_norm, &params);
        let logits = self.head.apply(g, &h);
        let token = Wgpu::float_argmax(logits, 1, IntDType::I32);
        let next = g.read_ids(token.handle, 1)?[0];
        ensure!((next as usize) < VOCAB, "invalid token returned by GPU");
        Ok(Some(next))
    }
    /// Drain the queue, release retained handles, then ask Burn to clean unused pools.
    pub fn finish(self) -> Result<()> {
        ensure!(!self.failed, "failed session cannot be finalized successfully");
        self.guard.check(0)?;
        self.cache.check_final(&self.gpu)?;
        ensure!(self.stats().samples.below_reserve == 0, "sampled VRAM reserve breach");
        let client = self.gpu.client.clone();
        let _lease = self.guard;
        // Drop GPU resources before pool cleanup, retaining the session lease.
        drop((self.gpu, self.embed, self.kind, self.blocks, self.last_norm, self.head, self.ranks, self.cache));
        client.memory_cleanup().map_err(|e| anyhow::anyhow!("Burn cleanup failed: {e:?}"))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn prefix_never_reuses_the_final_position() {
        assert_eq!(prefix(&[1, 2, 3], &[1, 2, 3], 1).unwrap(), 2);
        assert_eq!(prefix(&[1, 2, 3], &[1, 4, 5], 1).unwrap(), 1);
        assert_eq!(prefix(&[], &[1], 1).unwrap(), 0);
        assert_eq!(prefix(&[2, 3, 4], &[2], 1).unwrap(), 0);
    }
    #[test]
    fn bad_requests_fail_before_device_work() {
        assert!(prefix(&[], &[VOCAB as u32], 2).is_err());
        assert!(prefix(&[], &[1], usize::MAX).is_err());
        assert!(prefix(&[], &[], 1).is_err());
        assert!(prefix(&[], &[1], 0).is_err());
        assert!(prefix(&[], &[1], 2047).is_ok());
    }
}
