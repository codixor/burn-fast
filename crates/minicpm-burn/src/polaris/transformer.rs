//! MiniCPM5 15B-A2.5B inference graph on Burn backend primitives.
//! Private Vulkan primitives, bounded cache and GPU-only greedy sampling.
use super::engine::{ATT_SPLITS, Buf, GgmlType, GpuTensor as W};
use super::{
    device::{Card, Native, Tensor},
    residency::{E, H, K, L, N, Phase, Residency},
};
use crate::Details;
use anyhow::{Context, Result, ensure};
use burn_backend::{Backend, IntDType, ops::FloatTensorOps, tensor::FloatTensor};
use burn_fast_minicpm_pack::StreamPack as Pack;
use std::cell::Cell;

pub const CTX: usize = 2048;
pub const CHUNK: usize = 64;
const HD: usize = 128;
const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const Q: usize = HEADS * HD;
const KV: usize = KV_HEADS * HD;
pub(super) const KV_BYTES: usize = CTX * KV * 2 * 2;
pub(super) const BRIDGE_BYTES: usize = CHUNK * H * size_of::<u32>();

fn hidden_words(rows: usize) -> Result<usize> {
    ensure!((1..=CHUNK).contains(&rows), "invalid stage transfer length");
    Ok(rows * H)
}
const DENSE: usize = 8192;
const VOCAB: usize = 130560;
const DECODE: u64 = 0x42504b01;

struct Attention {
    norm: W,
    q: W,
    k: W,
    v: W,
    gate: W,
    out: W,
    keys: Buf,
    values: Buf,
}
struct SwiGlu {
    gate: W,
    up: W,
    down: W,
}
struct Router {
    weight: Tensor,
    bias: W,
}
struct Block {
    attn: Attention,
    norm: W,
    ff: SwiGlu,
    router: Option<Router>,
}
struct Scratch {
    step: Buf,
    part: Buf,
    tiles: Buf,
    ids: Buf,
    wts: Buf,
    slots: Buf,
    wh: Buf,
    hq: Buf,
    ffq: Buf,
}
impl Scratch {
    fn new(card: &Card) -> Result<Self> {
        Ok(Self {
            step: card.alloc(8)?,
            part: card.alloc(4 * HEADS * ATT_SPLITS * (HD + 2))?,
            tiles: card.alloc(48 * N + 24)?,
            ids: card.alloc(12 * CHUNK * K)?,
            wts: card.alloc(4 * CHUNK * K)?,
            slots: card.alloc(4 * K)?,
            wh: card.alloc(4 * K)?,
            hq: card.alloc(H * 9 / 8)?,
            ffq: card.alloc((K * E).max(DENSE) * 9 / 8)?,
        })
    }
}

// The actual Burn operations for the packed layout. K blocks cannot use
// Burn's general symmetric Q4 primitive: each block has its own subscales.
trait MiniOps: Backend {
    fn rms(
        x: &FloatTensor<Self>,
        norm: &W,
        eps: f32,
        xq: u64,
        res: Option<&FloatTensor<Self>>,
    ) -> Result<FloatTensor<Self>>;
    fn project(x: &FloatTensor<Self>, w: &W, xq: u64, prefill: bool) -> Result<FloatTensor<Self>>;
    fn pair(x: &FloatTensor<Self>, a: &W, b: &W, xq: u64) -> Result<(FloatTensor<Self>, FloatTensor<Self>)>;
    fn lookup(emb: &W, ids: &[u32], dst: &FloatTensor<Self>) -> Result<()>;
}
impl MiniOps for Native {
    fn rms(x: &Tensor, norm: &W, eps: f32, xq: u64, res: Option<&Tensor>) -> Result<Tensor> {
        ensure!(x.card().gpu().owns(norm.buf()), "foreign RMS weights");
        let y = x.card().temp(x.rows, H)?;
        if let Some(r) = res {
            x.unique();
            ensure!(r.card() == x.card() && (r.rows, r.cols) == (x.rows, x.cols), "residual shape or device");
        }
        x.card().gpu().rms_norm_q(x.ptr(), H, norm.ptr, y.ptr(), H, H, x.rows, eps, xq, res.map_or(0, Tensor::ptr))?;
        Ok(y)
    }
    fn project(x: &Tensor, w: &W, xq: u64, prefill: bool) -> Result<Tensor> {
        ensure!(x.cols == w.cols && x.card().gpu().owns(w.buf()), "projection shape or device");
        let y = x.card().temp(x.rows, w.rows)?;
        if prefill {
            x.card().vk().burn_dense(w, x.rows, x.ptr(), y.ptr(), 0)?;
        } else {
            ensure!(x.rows == 1, "decode projection expects a single row");
            x.card().vk().burn_project(w, None, x.ptr(), xq, y.ptr(), 0)?;
        }
        Ok(y)
    }
    fn pair(x: &Tensor, a: &W, b: &W, xq: u64) -> Result<(Tensor, Tensor)> {
        ensure!(a.cols == x.cols && b.cols == x.cols && x.rows == 1, "pair shape");
        ensure!(x.card().gpu().owns(a.buf()) && x.card().gpu().owns(b.buf()), "foreign paired weights");
        let y = x.card().temp(1, a.rows)?;
        let z = x.card().temp(1, b.rows)?;
        x.card().vk().burn_project(a, Some(b), x.ptr(), xq, y.ptr(), z.ptr())?;
        Ok((y, z))
    }
    fn lookup(emb: &W, ids: &[u32], dst: &Tensor) -> Result<()> {
        ensure!(dst.card().gpu().owns(emb.buf()), "foreign embedding");
        let stride = emb.ty.row_bytes(H as u64);
        ensure!(ids.len() == dst.rows && dst.cols == H, "embedding shape");
        for (i, &id) in ids.iter().enumerate() {
            ensure!((id as usize) < emb.rows, "token outside vocabulary");
            let view = Buf::new(emb.ptr + u64::from(id) * stride as u64, stride, emb.buf().clone());
            dst.card().gpu().dequant(&W::new(emb.ty, 1, H, view), 1, dst.ptr() + (i * H * 4) as u64)?;
        }
        Ok(())
    }
}

fn weight(pack: &Pack, card: &Card, name: &str, rows: usize, cols: usize, float: bool) -> Result<W> {
    let t = pack.weights.get(name).with_context(|| format!("missing {name}"))?;
    let shape = if rows == 1 { vec![cols as u64] } else { vec![cols as u64, rows as u64] };
    let ty = GgmlType::from_u32(t.layout.ggml_type)?;
    ensure!(
        t.layout.dims == shape && if float { ty == GgmlType::F32 } else { matches!(ty, GgmlType::Q4K | GgmlType::Q6K) },
        "invalid {name}"
    );
    ensure!(t.bytes == ty.row_bytes(cols as u64) * rows, "bad byte count for {name}");
    let buf = if name == "token_embd.weight" {
        let buf = card.gpu().load_mapped(t.bytes, |dest| {
            pack.chunks(name, |off, bytes| {
                card.check_loading()?;
                dest.get_mut(off..)
                    .and_then(|to| to.get_mut(..bytes.len()))
                    .context("embedding chunk outside mapping")?
                    .copy_from_slice(bytes);
                Ok(())
            })
        })?;
        eprintln!("GPU embedding table: {} MiB mapped RAM", t.bytes >> 20);
        buf
    } else {
        let buf = card.alloc(t.bytes)?;
        pack.chunks(name, |off, bytes| {
            card.check_loading()?;
            card.gpu().htod(bytes, &buf, off)
        })?;
        buf
    };
    Ok(W::new(ty, rows, cols, buf))
}
impl Block {
    fn load(card: &Card, p: &Pack, i: usize) -> Result<Self> {
        let get = |name: &str, rows, cols, float| weight(p, card, &format!("blk.{i}.{name}"), rows, cols, float);
        let mat = |name: &str, r, c| get(&format!("{name}.weight"), r, c, false);
        let norm = |s: &str| get(s, 1, H, true);
        let attn = Attention {
            norm: norm("attn_norm.weight")?,
            q: mat("attn_q", Q, H)?,
            k: mat("attn_k", KV, H)?,
            v: mat("attn_v", KV, H)?,
            gate: mat("attn_gate", Q, H)?,
            out: mat("attn_output", H, Q)?,
            keys: card.alloc(CTX * KV * 2)?,
            values: card.alloc(CTX * KV * 2)?,
        };
        let (suffix, f) = if i == 0 { ("", DENSE) } else { ("_shexp", E) };
        let ff = SwiGlu {
            gate: mat(&format!("ffn_gate{suffix}"), f, H)?,
            up: mat(&format!("ffn_up{suffix}"), f, H)?,
            down: mat(&format!("ffn_down{suffix}"), H, f)?,
        };
        let router = if i == 0 {
            None
        } else {
            Some(Router {
                weight: card.matrix(&get("ffn_gate_inp.weight", N, H, true)?),
                bias: get("exp_probs_b.bias", 1, N, true)?,
            })
        };
        Ok(Self { attn, norm: norm("ffn_norm.weight")?, ff, router })
    }
}
impl SwiGlu {
    fn apply(&self, h: &Tensor, s: &Scratch, prompt: bool) -> Result<Tensor> {
        let g = h.card().gpu();
        if prompt {
            let y = Native::project(h, &self.gate, 0, true)?;
            h.card().vk().burn_dense(&self.up, h.rows, h.ptr(), y.ptr(), 1)?;
            Native::project(&y, &self.down, 0, true)
        } else {
            let (gate, up) = Native::pair(h, &self.gate, &self.up, s.hq.addr())?;
            let q = g.swiglu_q(gate.ptr(), up.ptr(), gate.cols, 1, s.ffq.addr())?;
            Native::project(&gate, &self.down, q, false)
        }
    }
}
pub struct Transformer {
    pub(super) card: Card,
    embed: Option<W>,
    bridge: Option<Buf>,
    blocks: Vec<Block>,
    last_norm: Option<W>,
    lm_head: Option<W>,
    eps: f32,
    theta: f32,
    scale: f32,
    s: Scratch,
    cache: Residency,
    // These two allocations stay put across graph replays, unlike temporary activations.
    input: Tensor,
    token: Buf,
    recordings: Cell<usize>,
    steps: usize,
    prefilled: usize,
    closed: bool,
}
impl Transformer {
    pub fn load(card: Card, pack: &Pack, c: &Details, range: std::ops::Range<usize>) -> Result<Self> {
        let is_input = range.start == 0;
        let is_output = range.end == L + 1;
        ensure!(
            c.norm_epsilon.is_finite()
                && c.norm_epsilon > 0.
                && c.rope_base.is_finite()
                && c.rope_base > 0.
                && c.expert_scale.is_finite()
                && c.expert_scale > 0.
                && pack.weights.len() == 418,
            "unsupported MiniCPM5 layout"
        );
        let (cache, (embed, last_norm, lm_head, blocks, s, input, token, bridge)) =
            Residency::new(&card, pack, range.clone(), || {
                let dense_time = std::time::Instant::now();
                let embed = is_input.then(|| weight(pack, &card, "token_embd.weight", VOCAB, H, false)).transpose()?;
                let last_norm = is_output.then(|| weight(pack, &card, "output_norm.weight", 1, H, true)).transpose()?;
                let lm_head = is_output.then(|| weight(pack, &card, "output.weight", VOCAB, H, false)).transpose()?;
                let blocks = range
                    .map(|i| {
                        card.vk().check_host(0)?;
                        Block::load(&card, pack, i)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let s = Scratch::new(&card)?;
                let input = card.temp(1, H)?;
                let token = card.alloc(4)?;
                let bridge = (!is_output).then(|| card.alloc(BRIDGE_BYTES)).transpose()?;
                card.gpu().sync()?;
                eprintln!("Dense upload {:.3}s", dense_time.elapsed().as_secs_f64());
                Ok((embed, last_norm, lm_head, blocks, s, input, token, bridge))
            })?;
        eprintln!(
            "{}: {} blocks, {} routed experts. GPU stage input={is_input} output={is_output}.",
            Native::name(&card),
            blocks.len(),
            cache.banks.len() * N
        );
        Ok(Self {
            card,
            embed,
            bridge,
            blocks,
            last_norm,
            lm_head,
            eps: c.norm_epsilon,
            theta: c.rope_base,
            scale: c.expert_scale,
            s,
            cache,
            input,
            token,
            recordings: Cell::new(0),
            steps: 0,
            prefilled: 0,
            closed: false,
        })
    }
    fn attention(&self, a: &Attention, x: &Tensor, prompt: bool) -> Result<Tensor> {
        let g = self.card.gpu();
        let t = x.rows;
        let q8 = if prompt { 0 } else { self.s.hq.addr() };
        let h = Native::rms(x, &a.norm, self.eps, q8, None)?;
        let (query, key, value, gate) = if prompt {
            let q = Native::project(&h, &a.q, 0, true)?;
            let k = self.card.temp(t, KV)?;
            let v = self.card.temp(t, KV)?;
            let gate = self.card.temp(t, Q)?;
            for (w, dst) in [(&a.k, &k), (&a.v, &v), (&a.gate, &gate)] {
                self.card.vk().burn_dense(w, t, h.ptr(), dst.ptr(), 0)?;
            }
            (q, k, v, gate)
        } else {
            // A single barrier after these four independent projections. Their
            // shared Q8 input was already materialized by the RMS operation.
            let mut result = None;
            g.batch(&mut || {
                let (q, k) = Native::pair(&h, &a.q, &a.k, q8)?;
                result = Some((q, k, Native::project(&h, &a.v, q8, false)?, Native::project(&h, &a.gate, q8, false)?));
                Ok(())
            })?;
            result.context("projection batch missing")?
        };
        let step = self.s.step.addr();
        if !prompt {
            self.card.vk().burn_attention(
                query.ptr(),
                key.ptr(),
                value.ptr(),
                a.keys.addr(),
                a.values.addr(),
                gate.ptr(),
                self.s.part.addr(),
                step,
                self.theta,
                1.0 / (HD as f32).sqrt(),
                self.s.ffq.addr(),
            )?;
            return Native::project(&query, &a.out, self.s.ffq.addr(), false);
        }
        g.rope_neox(query.ptr(), HD, t * HEADS, HEADS, HD, step, self.theta)?;
        g.rope_neox(key.ptr(), HD, t * KV_HEADS, KV_HEADS, HD, step, self.theta)?;
        g.kv_store(key.ptr(), value.ptr(), a.keys.addr(), a.values.addr(), KV, t, step, HD)?;
        let att = self.card.temp(t, Q)?;
        let scale = 1.0 / (HD as f32).sqrt();
        g.attn_prefill(query.ptr(), a.keys.addr(), a.values.addr(), 0, att.ptr(), step, t, HEADS, KV_HEADS, HD, scale)?;
        g.sigmoid_mul(att.ptr(), gate.ptr(), t * Q)?;
        Native::project(&att, &a.out, 0, prompt)
    }
    fn routed(&self, i: usize, r: &Router, h: &Tensor, ff: &SwiGlu, x: &Tensor, prompt: bool) -> Result<()> {
        let t = x.rows;
        let device = self.card.gpu();
        let mut outputs = None;
        device.batch(&mut || {
            let logits = Native::float_matmul(h.clone(), r.weight.clone());
            let pair = if prompt { None } else { Some(Native::pair(h, &ff.gate, &ff.up, self.s.hq.addr())?) };
            outputs = Some((logits, pair));
            Ok(())
        })?;
        let (logits, pair) = outputs.context("router batch missing")?;
        let b = &self.cache.banks[i];
        let s = &self.s;
        let ids = s.ids.addr();
        let table = if prompt { 0 } else { self.cache.identity.addr() };
        device.minicpm5_split_route(
            logits.ptr(),
            r.bias.ptr,
            N,
            K,
            self.scale,
            ids,
            s.wts.addr(),
            t,
            table,
            s.slots.addr(),
            s.wh.addr(),
            self.cache.histogram.addr() + (4 * N * i) as u64,
        )?;
        let gate = self.card.temp(t * K, E)?;
        let addresses = b.addresses.addr();
        if prompt {
            let y = self.card.temp(t * K, H)?;
            let shared = ff.apply(h, s, true)?;
            let rows = ids + (4 * CHUNK * K) as u64;
            let inverse = ids + (8 * CHUNK * K) as u64;
            self.card.vk().burn_grouped(
                t,
                ids,
                rows,
                inverse,
                addresses,
                &s.tiles,
                b.mats,
                h.ptr(),
                gate.ptr(),
                y.ptr(),
            )?;
            device.moe_combine_seq(x.ptr(), y.ptr(), s.wts.addr(), inverse, K, shared.ptr(), 0, H, t)?;
        } else {
            let [ga, up, down] = b.mats;
            ensure!(ga.ty == GgmlType::Q4K && up.ty == ga.ty && ga.off == 0 && t == 1, "unexpected expert layout");
            let vk = self.card.vk();
            let u = self.card.temp(K, E)?;
            let slots = s.slots.addr();
            let (sh_gate, sh_up) = pair.context("missing shared gate")?;
            let sh_q = self.card.temp(1, E)?;
            let shared = self.card.temp(1, H)?;
            device.batch(&mut || {
                vk.burn_gate(addresses, slots, s.hq.addr(), gate.ptr(), u.ptr(), up.off)?;
                device.swiglu_q(sh_gate.ptr(), sh_up.ptr(), E, 1, sh_q.ptr())?;
                Ok(())
            })?;
            device.batch(&mut || {
                device.swiglu_q(gate.ptr(), u.ptr(), E, K, s.ffq.addr())?;
                vk.burn_project(&ff.down, None, sh_gate.ptr(), sh_q.ptr(), shared.ptr(), 0)
            })?;
            // Preserve the original fused expert reduction, including its
            // floating point order on Polaris. A two-row variant changed output.
            let y = self.card.temp(t * K, H)?;
            let flag = 1usize << 63;
            let q = s.ffq.addr();
            device.moe_down_combine(
                down.ty,
                H,
                E,
                addresses,
                flag | down.off,
                slots,
                K,
                gate.ptr(),
                y.ptr(),
                q,
                x.ptr(),
                s.wh.addr(),
                shared.ptr(),
                0,
                0,
                0,
                s.step.addr(),
                1,
            )?;
        }
        Ok(())
    }
    fn forward(&self, mut x: Tensor, prompt: bool, need_token: bool) -> Result<()> {
        let g = self.card.gpu();
        let mut bank = 0;
        ensure!(x.card() == &self.card && x.cols == H && (1..=CHUNK).contains(&x.rows), "invalid stage input");
        for b in &self.blocks {
            let out = self.attention(&b.attn, &x, prompt)?;
            let q8 = if prompt { 0 } else { self.s.hq.addr() };
            let h = Native::rms(&x, &b.norm, self.eps, q8, Some(&out))?;
            if let Some(r) = &b.router {
                self.routed(bank, r, &h, &b.ff, &x, prompt)?;
                bank += 1;
            } else {
                x = Native::float_add(x, b.ff.apply(&h, &self.s, prompt)?);
            }
        }
        ensure!(bank == self.cache.banks.len(), "stage router count");
        if let Some(bridge) = &self.bridge {
            ensure!(x.cols == H && x.ptr() == x.buf().addr() && x.card() == &self.card, "invalid stage output");
            g.dtod(x.buf(), 0, bridge, 0, hidden_words(x.rows)? * size_of::<u32>())?;
        } else if need_token {
            let q8 = if prompt { 0 } else { self.s.hq.addr() };
            let h = Native::rms(&x.last(), self.last_norm.as_ref().context("missing final norm")?, self.eps, q8, None)?;
            let logits = Native::project(&h, self.lm_head.as_ref().context("missing output")?, q8, false)?;
            let token = Native::float_argmax(logits, 1, IntDType::I32);
            g.dtod(token.buf(), 0, &self.token, 0, 4)?;
        }
        Ok(())
    }
    fn read_id(&self) -> Result<u32> {
        let id = self.card.gpu().get::<u32>(&self.token, 0, 1)?[0];
        ensure!((id as usize) < VOCAB, "invalid GPU argmax");
        Ok(id)
    }
    pub fn resident(&self) -> usize {
        self.cache.resident()
    }
    pub fn checkpoint(&mut self, stage: &str) -> Result<()> {
        self.cache.rebalance(&self.card, self.steps, false)?;
        self.card.check_vram(stage)?;
        Ok(())
    }
    // get() fences the producer before copying raw FP32 bits. Only owned
    // host bytes cross devices. No device address is valid on the other card.
    fn transfer(&self, tail: &mut Self, pos: usize, rows: usize, prompt: bool, last: bool) -> Result<()> {
        ensure!(self.card != tail.card && tail.embed.is_none() && tail.bridge.is_none(), "invalid output stage");
        let words = hidden_words(rows)?;
        let buffer = self.bridge.as_ref().context("missing stage bridge")?;
        let bits = self.card.gpu().get::<u32>(buffer, 0, words)?;
        tail.cache.rebalance(&tail.card, tail.steps, !prompt)?;
        let gpu = tail.card.gpu();
        gpu.put(&[pos as i32, 0], &tail.s.step, 0)?;
        if prompt {
            let x = tail.card.temp(rows, H)?;
            gpu.put(&bits, x.buf(), 0)?;
            tail.forward(x, true, last)?;
            gpu.kick()
        } else {
            ensure!(rows == 1, "decode bridge must be a single row");
            gpu.put(&bits, tail.input.buf(), 0)?;
            gpu.graph(DECODE)
        }
    }
    pub fn prompt(&mut self, mut tail: Option<&mut Self>, pos: usize, ids: &[u32]) -> Result<u32> {
        ensure!(valid_prompt(pos, ids.len()), "prompt outside context");
        let g = self.card.gpu();
        let mut done = 0;
        for slice in ids.chunks(CHUNK) {
            if done > 0 {
                self.cache.rebalance(&self.card, self.steps, false)?;
            }
            let start = pos + done;
            g.put(&[start as i32, 0], &self.s.step, 0)?;
            let x = self.card.temp(slice.len(), H)?;
            Native::lookup(self.embed.as_ref().context("missing embedding")?, slice, &x)?;
            done += slice.len();
            self.forward(x, true, done == ids.len())?;
            if let Some(out) = tail.as_deref_mut() {
                self.transfer(out, start, slice.len(), true, done == ids.len())?;
            } else {
                g.kick()?;
            }
        }
        let id = if let Some(out) = tail {
            let id = out.read_id()?;
            out.prefilled += ids.len();
            out.cache.finish(out.card.gpu(), ids.len(), Phase::Prompt)?;
            id
        } else {
            self.read_id()?
        };
        if self.prefilled == 0 {
            eprintln!("Burn GPU prefill: grouped 8x64 indirect tiles, fused decode attention");
        }
        self.prefilled += ids.len();
        self.cache.finish(g, ids.len(), Phase::Prompt)?;
        Ok(id)
    }
    // Bake the actual graph, with no inference or token advances. All addresses
    // belong to this session and stay allocated in the per-device buffer pool.
    pub fn prepare(&self) -> Result<()> {
        let t = std::time::Instant::now();
        let g = self.card.gpu();
        self.card.vk().burn_prepare_graph(DECODE, &mut || {
            self.recordings.set(self.recordings.get() + 1);
            let x = self.card.temp(1, H)?;
            g.dtod(self.input.buf(), 0, x.buf(), 0, H * 4)?;
            self.forward(x, false, true)
        })?;
        g.sync()?;
        eprintln!("Decode graph prepared in {:.3}ms, no inference", t.elapsed().as_secs_f64() * 1000.);
        Ok(())
    }
    pub fn step(&mut self, tail: Option<&mut Self>, pos: usize, id: u32) -> Result<u32> {
        ensure!(pos < CTX, "context exhausted");
        self.cache.rebalance(&self.card, self.steps, true)?;
        let g = self.card.gpu();
        g.put(&[pos as i32, 0], &self.s.step, 0)?;
        Native::lookup(self.embed.as_ref().context("missing embedding")?, &[id], &self.input)?;
        g.graph(DECODE)?;
        let next = if let Some(out) = tail {
            self.transfer(out, pos, 1, false, true)?;
            let id = out.read_id()?;
            out.steps += 1;
            out.cache.finish(out.card.gpu(), 1, Phase::Decode)?;
            id
        } else {
            self.read_id()?
        };
        self.steps += 1;
        self.cache.finish(g, 1, Phase::Decode)?;
        Ok(next)
    }
    pub fn finish(&mut self) -> Result<()> {
        let g = self.card.gpu();
        self.cache.finish(g, 0, Phase::Drain)?;
        self.cache.rebalance(&self.card, self.steps, false)?;
        self.cache.report();
        g.sync()?;
        ensure!(
            self.cache.routes == ((self.prefilled + self.steps) * self.cache.banks.len() * K) as u64,
            "missing routes"
        );
        ensure!(self.recordings.get() == 1, "expected one resident decode graph");
        eprintln!(
            "verified GPU routes={} graph recordings={} replays={} promotions={} prompt_tokens={} decode_steps={}",
            self.cache.routes,
            self.recordings.get(),
            self.steps,
            self.cache.moves,
            self.prefilled,
            self.steps
        );
        self.card.vk().finish_session()?;
        self.closed = true;
        Ok(())
    }
}
impl Drop for Transformer {
    fn drop(&mut self) {
        if !self.closed
            && let Err(e) = self.card.vk().finish_session()
        {
            eprintln!("Burn teardown failed: {e:#}");
        }
    }
}

fn valid_prompt(pos: usize, n: usize) -> bool {
    n > 0 && n <= CTX.saturating_sub(pos)
}

#[test]
fn reject_invalid_prompt_before_kv_write() {
    assert!(!valid_prompt(0, 0));
    assert!(valid_prompt(CTX - CHUNK, CHUNK));
    assert!(!valid_prompt(CTX - CHUNK, CHUNK + 1));
    assert!(!valid_prompt(usize::MAX, 1));
}

#[test]
fn bounded_hidden_handoff() {
    assert_eq!(hidden_words(1).unwrap() * 4, 8192);
    assert_eq!(hidden_words(CHUNK).unwrap() * 4, BRIDGE_BYTES);
    assert_eq!(BRIDGE_BYTES, 512 * 1024);
    for n in [0, CHUNK + 1, usize::MAX] {
        assert!(hidden_words(n).is_err());
    }
}
