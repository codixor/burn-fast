//! Burn 0.22 on discrete wave32 / wave64 Vulkan. The session owns one chat and its GPU cache.
mod device;
mod engine;
mod memory;
pub(crate) mod plan;
mod residency;
mod transformer;
use crate::{Chat, Checkpoint};
use anyhow::{Result, ensure};
use device::Card;
use std::time::Instant;
use transformer::{CTX, Transformer};
/// A single greedy conversation and its GPU resources. Use one owning thread.
/// Call [Self::finish] before shutdown to verify routes and the VRAM reserve.
pub struct Session {
    model: Transformer,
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
        memory::check_host_headroom(ckpt.info.weight_bytes.try_into()?, 6 << 30)?;
        let card = Card::open(index, id, cap_bytes)?;
        // No requests are submitted by the pipeline compiler. Join before capture.
        let mut model = std::thread::scope(|scope| -> Result<_> {
            let job = scope.spawn(|| card.vk().warm());
            let result = Transformer::load(card.clone(), &ckpt.pack, &ckpt.info);
            job.join().map_err(|_| anyhow::anyhow!("pipeline compiler failed"))??;
            result
        })?;
        model.prepare()?;
        model.checkpoint("ready")?;
        Ok(Self {
            model,
            card,
            text: ckpt.text,
            history: vec![],
            kv: vec![],
            count: 0,
            prefill: 0,
            decode: 0,
            p_secs: 0.,
            d_secs: 0.,
            failed: false,
        })
    }
    /// Forget chat history and invalidate KV reuse while keeping the model loaded.
    pub fn clear(&mut self) {
        self.history.clear();
        self.kv.clear();
    }
    /// Append one question and return up to 128 generated tokens as text. Discard the session on GPU failure.
    pub fn reply(&mut self, question: &str) -> Result<String> {
        ensure!(!self.failed, "failed GPU session cannot be reused");
        let ids = self.text.prompt(&self.history, question)?;
        ensure!(!ids.is_empty() && ids.len() + 128 <= CTX, "context limit, reset the chat");
        let prefix = self.kv.iter().zip(&ids).take_while(|(x, y)| x == y).count().min(ids.len() - 1);
        self.failed = true;
        let begin = Instant::now();
        self.model.checkpoint("before-prompt")?;
        let mut next = self.model.prompt(prefix, &ids[prefix..])?;
        self.model.checkpoint("after-prompt")?;
        self.p_secs = begin.elapsed().as_secs_f64();
        self.prefill = ids.len() - prefix;
        self.kv = ids;
        let begin = Instant::now();
        let mut reply = vec![];
        while reply.len() < 128 && !self.text.is_end(next) {
            reply.push(next);
            let token = next;
            next = self.model.step(self.kv.len(), token)?;
            self.kv.push(token);
        }
        let decoded = self.text.decode(&reply)?;
        self.d_secs = begin.elapsed().as_secs_f64();
        self.decode = reply.len();
        self.count += self.prefill + self.decode;
        self.history.push((question.into(), decoded.clone()));
        self.card.sample()?.validate()?;
        self.failed = false;
        Ok(decoded)
    }
    /// Return the last turn timings and cumulative VRAM observations for diagnostics.
    pub fn snapshot(&self) -> String {
        let m = self.card.vk().monitor();
        format!(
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
        )
    }
    /// Consume the session, drain transfers, and validate the GPU route count and sampled reserve.
    pub fn finish(mut self) -> Result<()> {
        self.model.finish()?;
        self.card.check_vram("finish")?;
        ensure!(self.card.vk().monitor().below_reserve == 0, "VRAM reserve breach");
        eprintln!("BURN_FINAL {}", self.snapshot());
        Ok(())
    }
}
