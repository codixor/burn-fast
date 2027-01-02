//! Burn 0.22 on discrete wave32 / wave64 Vulkan. The session owns one chat and its GPU cache.
mod device;
mod engine;
pub(crate) mod memory;
pub(crate) mod plan;
mod residency;
pub(crate) mod split;
mod transformer;
use crate::{Chat, Checkpoint};
use anyhow::{Context, Result, ensure};
use device::Card;
use std::time::Instant;
use transformer::{CTX, Transformer};
/// A single greedy conversation and its GPU resources. Use one owning thread.
/// Call [Self::finish] before shutdown to verify routes and the VRAM reserve.
pub struct Session {
    model: Transformer,
    tail: Option<Transformer>,
    card: Card,
    text: Chat,
    history: Vec<(String, String)>,
    kv: Vec<u32>,
    count: usize,
    prefill: usize,
    decode: usize,
    p_secs: f64,
    d_secs: f64,
    failed: bool,
}
impl Session {
    /// Open the exact Vulkan index and UUID. The optional replica ceiling is in bytes.
    pub fn open(ckpt: Checkpoint, index: usize, id: &str, cap_bytes: usize) -> Result<Self> {
        let mut ckpt = ckpt.protect()?;
        let guard = ckpt.guard.take().ok_or_else(|| anyhow::anyhow!("missing protected session"))?;
        let card = Card::open(index, id, cap_bytes, guard.into(), 0)?;
        // Serialize shader preparation, checkpoint reads and bank uploads.
        card.vk().warm()?;
        card.vk().check_host(ckpt.info.weight_bytes)?;
        let mut model = Transformer::load(card.clone(), &ckpt.pack, &ckpt.info, 0..residency::L + 1)?;
        model.prepare()?;
        model.checkpoint("ready")?;
        Ok(Self::start(model, None, ckpt.text))
    }

    /// Validate both explicit (Vulkan loader index, device UUID) pins without hardware access.
    pub fn validate_pair(secondary: (usize, &str), main: (usize, &str)) -> Result<()> {
        split::pins(secondary, main)
    }

    /// Opt-in contiguous two-stage execution. The secondary takes at least 60%
    /// of weight bytes. The display adapter takes at most 40%. The total
    /// optional replica ceiling is in bytes, independent of mandatory weights.
    pub(crate) fn dual_with_inventory(
        mut ckpt: Checkpoint,
        secondary: (usize, &str),
        main: (usize, &str),
        total: usize,
        inventory: &crate::vulkan::Inventory,
    ) -> Result<Self> {
        Self::validate_pair(secondary, main)?;
        let guard = std::sync::Arc::new(ckpt.guard.take().context("missing protected session")?);
        let a = inventory.select(Some(secondary))?;
        let b = inventory.select(Some(main))?;
        split::compatible(a, b)?;
        let caps = split::caps(total, a.rx580 || b.rx580);
        let first = Card::open(a.index, &a.uuid, caps[0], guard.clone(), transformer::BRIDGE_BYTES)?;
        first.vk().warm()?;
        first.check_loading()?;
        let last = Card::open(b.index, &b.uuid, caps[1], guard, 0)?;
        last.vk().warm()?;
        last.check_loading()?;
        first.vk().check_host(ckpt.info.weight_bytes)?;
        let limits = [
            (first.check_vram("secondary-plan")?, a.max_native_buffer.context("secondary allocation limit")?),
            (last.check_vram("main-plan")?, b.max_native_buffer.context("main allocation limit")?),
        ];
        let [left, right] = split::plan(ckpt.pack.weights.iter().map(|(k, w)| (k.as_str(), w.bytes)), limits)?;
        ensure!(
            left.weights as u128 + right.weights as u128 == ckpt.info.weight_bytes as u128,
            "split metadata does not cover checkpoint"
        );
        for (card, part) in [(&first, &left), (&last, &right)] {
            card.vk().check_mapped_capacity(part.mapped.try_into()?)?;
            eprintln!(
                "Burn dual {card} blocks={:?} weights={} mapped={} cache_ceiling={}",
                part.blocks,
                part.weights,
                part.mapped,
                card.vk().cap
            );
        }
        // Keep a single checkpoint lease and fully drain one loader before
        // starting the other. Each stage owns its own KV, graphs and histogram.
        let mut model = Transformer::load(first, &ckpt.pack, &ckpt.info, left.blocks)?;
        model.prepare()?;
        model.checkpoint("secondary-ready")?;
        last.check_loading()?;
        let mut tail = Transformer::load(last, &ckpt.pack, &ckpt.info, right.blocks)?;
        tail.prepare()?;
        tail.checkpoint("main-ready")?;
        model.checkpoint("dual-ready")?;
        Ok(Self::start(model, Some(tail), ckpt.text))
    }

    fn start(model: Transformer, tail: Option<Transformer>, text: Chat) -> Self {
        Self {
            card: model.card.clone(),
            model,
            tail,
            text,
            history: vec![],
            kv: vec![],
            count: 0,
            prefill: 0,
            decode: 0,
            p_secs: 0.,
            d_secs: 0.,
            failed: false,
        }
    }
    /// Forget chat history and invalidate KV reuse while keeping the model loaded.
    pub fn clear(&mut self) {
        self.history.clear();
        self.kv.clear();
    }
    /// Append one question and return up to 128 generated tokens as text. Discard the session on GPU failure.
    pub fn reply(&mut self, question: &str) -> Result<String> {
        self.reply_limited(question, 128)
    }
    pub(crate) fn reply_limited(&mut self, question: &str, max_new: usize) -> Result<String> {
        ensure!((1..=128).contains(&max_new), "output limit must be 1..=128");
        ensure!(!self.failed, "failed GPU session cannot be reused");
        let ids = self.text.prompt(&self.history, question)?;
        ensure!(!ids.is_empty() && ids.len() + max_new <= CTX, "context limit, reset the chat");
        let prefix = self.kv.iter().zip(&ids).take_while(|(x, y)| x == y).count().min(ids.len() - 1);
        self.failed = true;
        let begin = Instant::now();
        self.model.checkpoint("before-prompt")?;
        if let Some(t) = &mut self.tail {
            t.checkpoint("before-prompt")?;
        }
        let mut next = self.model.prompt(self.tail.as_mut(), prefix, &ids[prefix..])?;
        self.model.checkpoint("after-prompt")?;
        if let Some(t) = &mut self.tail {
            t.checkpoint("after-prompt")?;
        }
        self.p_secs = begin.elapsed().as_secs_f64();
        self.prefill = ids.len() - prefix;
        self.kv = ids;
        let begin = Instant::now();
        let mut reply = vec![];
        while reply.len() < max_new && !self.text.is_end(next) {
            reply.push(next);
            let token = next;
            next = self.model.step(self.tail.as_mut(), self.kv.len(), token)?;
            self.kv.push(token);
        }
        let decoded = self.text.decode(&reply)?;
        self.d_secs = begin.elapsed().as_secs_f64();
        self.decode = reply.len();
        self.count += self.prefill + self.decode;
        self.history.push((question.into(), decoded.clone()));
        self.card.vk().check_host(0)?;
        self.card.sample()?.validate()?;
        if let Some(t) = &self.tail {
            t.card.check_loading()?;
        }
        self.failed = false;
        Ok(decoded)
    }
    /// Return the last turn timings and cumulative VRAM observations for diagnostics.
    pub fn snapshot(&self) -> String {
        let m = self.card.vk().monitor();
        let mut summary = format!(
            "prefill_tokens: {}, prefill_seconds: {:.9}, decode_steps: {}, decode_seconds: {:.9}, processed_tokens: {}, cache_bytes: {}, checks: {}, min_free: {}, min_margin: {}, opening_floor: {}, below_reserve: {}",
            self.prefill,
            self.p_secs,
            self.decode,
            self.d_secs,
            self.count,
            self.model.resident(),
            m.checks,
            m.min_free,
            m.min_margin,
            self.card.opening_floor(),
            m.below_reserve
        );
        if let Some(t) = &self.tail {
            let b = t.card.vk().monitor();
            summary.push_str(&format!(
                ", secondary_process_budget: {}, secondary_reserve: {}, main_process_budget: {}, main_reserve: {}, main_cache_bytes: {}, main_checks: {}, main_min_free: {}, main_min_margin: {}, main_opening_floor: {}, main_below_reserve: {}",
                m.last_reported, m.last_reserve, b.last_reported, b.last_reserve, t.resident(), b.checks, b.min_free, b.min_margin, t.card.opening_floor(), b.below_reserve
            ));
        } else {
            summary.push_str(&format!(", process_budget: {}, reserve: {}", m.last_reported, m.last_reserve));
        }
        summary
    }
    /// Consume the session, drain transfers, and validate the GPU route count and sampled reserve.
    pub fn finish(mut self) -> Result<()> {
        ensure!(!self.failed, "failed session cannot be finalized successfully");
        self.model.finish()?;
        if let Some(t) = &mut self.tail {
            t.finish()?;
            t.card.check_vram("main-finish")?;
            ensure!(t.card.vk().monitor().below_reserve == 0, "main VRAM reserve breach");
        }
        self.card.check_vram("finish")?;
        ensure!(self.card.vk().monitor().below_reserve == 0, "VRAM reserve breach");
        eprintln!("BURN_FINAL {}", self.snapshot());
        Ok(())
    }
}
