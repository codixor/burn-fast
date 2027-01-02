//! Opt-in single-GPU MiniCPM5 inference on CUDA. Shares the Burnpack loader,
//! tokenizer and host gates with Vulkan. All neural operations, including
//! expert selection and the final argmax, execute on a single CUDA stream.
mod budget;
#[cfg(target_os = "linux")]
mod host;
#[cfg(target_os = "linux")]
type HostBank = host::Registered;
#[cfg(not(target_os = "linux"))]
type HostBank = cudarc::driver::PinnedHostSlice<u8>;
use crate::{Chat, Checkpoint, Details, format::*, safety::Guard};
use anyhow::{Context, Result, ensure};
use budget::Budget;
use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg, sys},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};
use nvml_wrapper::Nvml;
use std::{
    collections::BTreeMap,
    sync::{Arc, OnceLock},
    time::Instant,
};

const CTX: usize = 2048;
const KV_WORDS: usize = CTX * KV * 2;
const Q8_WORDS: usize = DENSE / 32 * 9;
const BATCH: usize = 32;
const STAGE_BYTES: usize = EXPERTS * FF * D / 256 * 210;
const WORK_BYTES: usize =
    (BATCH * (4 * D + 3 * Q + 2 * KV + EXPERTS + 6 * TOP + 2 * DENSE + TOP * D) + EXPERTS + VOCAB + 2 * Q8_WORDS + 1)
        * 4
        + LAYERS * KV_WORDS * 2
        + STAGE_BYTES;
#[derive(Clone, Copy)]
struct Batch {
    rows: u32,
    prompt: bool,
}
impl Batch {
    const DECODE: Self = Self { rows: 1, prompt: false };
    fn checked(n: usize, pos: usize, prompt: bool) -> Result<Self> {
        ensure!((1..=BATCH).contains(&n) && (prompt || n == 1) && pos <= CTX - n, "invalid CUDA token batch");
        Ok(Self { rows: n as u32, prompt })
    }
}
const _: () = assert!(
    D == 2048
        && Q == 4096
        && KV == 256
        && EXPERTS == 160
        && TOP == 16
        && DENSE == TOP * FF
        && FF == 512
        && CTX == 2048
        && VOCAB == 130560
        && LAYERS == 28
);

fn context(index: usize) -> Result<Arc<CudaContext>> {
    // SAFETY: only the installed CUDA driver library is queried. There is no
    // substitute adapter or host execution when the library is absent.
    ensure!(unsafe { cudarc::driver::sys::is_culib_present() }, "CUDA driver unavailable");
    Ok(CudaContext::new(index)?)
}
fn uuid(ctx: &CudaContext) -> Result<String> {
    let bytes = ctx.uuid()?.bytes;
    Ok(bytes.iter().map(|&b| format!("{:02x}", b as u8)).collect())
}
fn matches_pin(pin: &str, actual: &str) -> bool {
    let id = pin.strip_prefix("GPU-").unwrap_or(pin).replace('-', "");
    id.len() == 32 && id.bytes().all(|b| b.is_ascii_hexdigit()) && id.eq_ignore_ascii_case(actual)
}
// WSL can expose much more allocatable CUDA memory than is physically
// free on the Windows GPU. Never infer hardware availability from one API.
struct Meter {
    physical: nvml_wrapper::Device<'static>,
}
fn conservative(cuda: (usize, usize), physical: (usize, usize)) -> Result<(usize, usize)> {
    for (free, total) in [cuda, physical] {
        ensure!(free <= total && total > 0, "invalid CUDA or NVML sample");
    }
    Ok((cuda.0.min(physical.0), cuda.1.max(physical.1)))
}
impl Meter {
    fn open(ctx: &CudaContext) -> Result<Self> {
        let raw = uuid(ctx)?;
        let id = format!("GPU-{}-{}-{}-{}-{}", &raw[..8], &raw[8..12], &raw[12..16], &raw[16..20], &raw[20..]);
        // The device handle is stable for the lifetime of NVML. Cache only the
        // validated handle, never the available bytes or the admission decision.
        static LIBRARY: OnceLock<Result<Nvml, nvml_wrapper::error::NvmlError>> = OnceLock::new();
        let nvml =
            LIBRARY.get_or_init(Nvml::init).as_ref().map_err(|e| anyhow::anyhow!("NVML initialization failed: {e}"))?;
        let physical = nvml.device_by_uuid(id.as_str())?;
        ensure!(matches_pin(&physical.uuid()?, &raw), "NVML and CUDA refer to different GPUs");
        Ok(Self { physical })
    }
    fn sample(&self, ctx: &CudaContext) -> Result<(usize, usize)> {
        let v = self.physical.memory_info()?;
        conservative(ctx.mem_get_info()?, (v.free.try_into()?, v.total.try_into()?))
    }
}
/// Query one device without loading a model or invoking a kernel.
pub fn device_info(index: usize) -> Result<String> {
    let ctx = context(index)?;
    let (major, minor) = ctx.compute_capability()?;
    let (free, total) = Meter::open(&ctx)?.sample(&ctx)?;
    Ok(format!(
        "index={index} uuid={} name={:?} compute={major}.{minor} free={free} total={total} reserve={}",
        uuid(&ctx)?,
        ctx.name()?,
        total.div_ceil(10)
    ))
}

// Only expert weights can live in RAM. The GPU follows the CUDA mapping
// directly. No host thread reads the routed expert indices or runs a layer.
enum Storage {
    Local(CudaSlice<u8>),
    Mapped { _owner: HostBank, address: u64 },
}
struct Matrix {
    data: Storage,
    kind: u32,
    cols: u32,
    rows: u32,
    slots: u32,
}
impl Matrix {
    fn local(&self) -> Result<&CudaSlice<u8>> {
        match &self.data {
            Storage::Local(d) => Ok(d),
            Storage::Mapped { .. } => anyhow::bail!("only 3D expert projections support mapped memory"),
        }
    }
}
type Bank = BTreeMap<String, Matrix>;
struct Feed {
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}
struct Experts {
    router: Matrix,
    bias: Matrix,
    feed: Feed,
}
struct Layer {
    norm: Matrix,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gate: Matrix,
    out: Matrix,
    ffn_norm: Matrix,
    feed: Feed,
    experts: Option<Experts>,
    kv: CudaSlice<u16>,
}
struct Model {
    embedding: Matrix,
    layers: Vec<Layer>,
    norm: Matrix,
    head: Matrix,
}
fn take(w: &mut Bank, key: &str) -> Result<Matrix> {
    w.remove(key).with_context(|| format!("missing CUDA matrix {key}"))
}
impl Feed {
    fn take(w: &mut Bank, i: usize, suffix: &str) -> Result<Self> {
        let mut param = |part: &str| take(w, &format!("blk.{i}.ffn_{part}{suffix}.weight"));
        Ok(Self { gate: param("gate")?, up: param("up")?, down: param("down")? })
    }
}
impl Model {
    fn bind(mut w: Bank, kv: Vec<CudaSlice<u16>>) -> Result<Self> {
        let mut layers = Vec::with_capacity(LAYERS);
        for (i, cache) in kv.into_iter().enumerate() {
            let experts = if i == 0 {
                None
            } else {
                Some(Experts {
                    router: take(&mut w, &format!("blk.{i}.ffn_gate_inp.weight"))?,
                    bias: take(&mut w, &format!("blk.{i}.exp_probs_b.bias"))?,
                    feed: Feed::take(&mut w, i, "_exps")?,
                })
            };
            let mut param = |part: &str| take(&mut w, &format!("blk.{i}.{part}.weight"));
            layers.push(Layer {
                norm: param("attn_norm")?,
                q: param("attn_q")?,
                k: param("attn_k")?,
                v: param("attn_v")?,
                gate: param("attn_gate")?,
                out: param("attn_output")?,
                ffn_norm: param("ffn_norm")?,
                feed: Feed::take(&mut w, i, if i == 0 { "" } else { "_shexp" })?,
                experts,
                kv: cache,
            });
        }
        let m = Self {
            embedding: take(&mut w, "token_embd.weight")?,
            layers,
            norm: take(&mut w, "output_norm.weight")?,
            head: take(&mut w, "output.weight")?,
        };
        ensure!(w.is_empty() && m.layers.len() == LAYERS, "invalid CUDA binding plan");
        Ok(m)
    }
}

struct Kernels {
    embed: CudaFunction,
    rms: CudaFunction,
    quant: CudaFunction,
    prefill: CudaFunction,
    group_routes: CudaFunction,
    stage: CudaFunction,
    prompt_attention: CudaFunction,
    project: CudaFunction,
    rope: CudaFunction,
    attend: CudaFunction,
    route: CudaFunction,
    swiglu: CudaFunction,
    residual: CudaFunction,
    argmax: CudaFunction,
}
impl Kernels {
    fn compile(ctx: &Arc<CudaContext>) -> Result<Self> {
        let (major, minor) = ctx.compute_capability()?;
        ensure!((major, minor) >= (7, 5), "requires CUDA compute capability 7.5 or newer");
        let arch = format!("{major}{minor}");
        let ptx = if option_env!("BURN_FAST_PTX_ARCH") == Some(arch.as_str()) {
            cudarc::nvrtc::Ptx::from_src(include_str!(concat!(env!("OUT_DIR"), "/minicpm.ptx")))
        } else {
            // SAFETY: probe only NVRTC on the installed library search path.
            ensure!(unsafe { cudarc::nvrtc::sys::is_culib_present() }, "CUDA NVRTC unavailable");
            let options = vec![format!("--gpu-architecture=compute_{arch}"), "--std=c++17".into()];
            compile_ptx_with_opts(include_str!("kernels.cu"), CompileOptions { options, ..Default::default() })
                .context("NVRTC failed to compile MiniCPM kernels")?
        };
        let module = ctx.load_module(ptx)?;
        Ok(Self {
            embed: module.load_function("embed")?,
            rms: module.load_function("rms")?,
            quant: module.load_function("quant")?,
            group_routes: module.load_function("group_routes")?,
            stage: module.load_function("stage")?,
            prefill: module.load_function("prefill")?,
            prompt_attention: module.load_function("prompt_attention")?,
            project: module.load_function("project")?,
            rope: module.load_function("rope")?,
            attend: module.load_function("attend")?,
            route: module.load_function("route")?,
            swiglu: module.load_function("swiglu")?,
            residual: module.load_function("residual")?,
            argmax: module.load_function("argmax")?,
        })
    }
}
struct Device {
    meter: Meter,
    stream: Arc<CudaStream>,
    kernels: Kernels,
    ctx: Arc<CudaContext>,
    budget: Budget,
    mapped: usize,
}
impl Device {
    fn check(&mut self, pending: usize) -> Result<()> {
        self.budget.check(self.meter.sample(&self.ctx)?, pending)
    }
    fn zeros<T: cudarc::driver::DeviceRepr + cudarc::driver::ValidAsZeroBits>(
        &mut self,
        n: usize,
    ) -> Result<CudaSlice<T>> {
        let bytes = n.checked_mul(size_of::<T>()).context("CUDA size overflow")?;
        self.budget.charge(self.meter.sample(&self.ctx)?, bytes)?;
        let memory = self.stream.alloc_zeros(n)?;
        self.stream.synchronize()?;
        self.check(0)?;
        Ok(memory)
    }
    fn load(&mut self, pack: &burn_fast_minicpm_pack::StreamPack, guard: &Guard) -> Result<Model> {
        const CHUNK: usize = 32 << 20;
        guard.check(CHUNK as u64)?;
        // SAFETY: initialize the entire staging buffer before borrowing it.
        // Every copy drains before another read may overwrite the buffer.
        let mut staging = unsafe { self.ctx.alloc_pinned_with_flags::<u8>(CHUNK, 0)? };
        unsafe {
            std::ptr::write_bytes(staging.as_mut_ptr()?, 0, CHUNK);
        }
        let scratch = staging.as_mut_slice()?;
        let mut weights = Bank::new();
        let kv = (0..LAYERS).map(|_| self.zeros(KV_WORDS)).collect::<Result<Vec<_>>>()?;
        // Place activations, KV and non-expert tensors first. Re-evaluate
        // remaining room before every bank. A mapped bank stays immutable.
        let mut ordered: Vec<_> = pack.weights.iter().collect();
        ordered.sort_by_key(|(_, w)| w.layout.dims.len() == 3);
        // Optional reproducibility limit for comparing runs on a shared
        // desktop. It can only REDUCE the number of device-resident banks.
        let cap = match std::env::var_os("BURN_FAST_CUDA_MAX_RESIDENT_MIB") {
            None => usize::MAX,
            Some(raw) => raw
                .to_str()
                .context("non-UTF8 CUDA limit")?
                .parse::<usize>()?
                .checked_mul(1 << 20)
                .context("CUDA residency limit overflow")?,
        };
        let mut detail = [0.0f64; 4];
        let mut t = Instant::now();
        let mut mark = |i: usize| {
            detail[i] += t.elapsed().as_secs_f64();
            t = Instant::now();
        };
        for (name, w) in ordered {
            guard.check(0)?;
            let dims = &w.layout.dims;
            let fits = w.bytes <= cap.saturating_sub(self.budget.committed);
            ensure!(fits || dims.len() == 3, "configured CUDA limit cannot hold required tensors");
            let mapped = dims.len() == 3 && (!self.budget.can_cache(self.meter.sample(&self.ctx)?, w.bytes)? || !fits);
            mark(0);
            let data = if mapped {
                guard.check(u64::try_from(w.bytes)?)?;
                #[cfg(target_os = "linux")]
                let (owner, address) = host::Registered::load(&self.ctx, pack, name, w.bytes)?;
                #[cfg(not(target_os = "linux"))]
                let (owner, address) = {
                    // SAFETY: fresh pinned memory for this validated expert matrix.
                    let mut owner =
                        unsafe { self.ctx.alloc_pinned_with_flags::<u8>(w.bytes, sys::CU_MEMHOSTALLOC_DEVICEMAP) }?;
                    let ptr = owner.as_mut_ptr()?;
                    // SAFETY: new allocation, no DMA issued, initialize before borrowing.
                    unsafe {
                        std::ptr::write_bytes(ptr, 0, w.bytes);
                    }
                    pack.read_into(name, owner.as_mut_slice()?)?;
                    let mut address = 0;
                    // SAFETY: keep the DEVICEMAP allocation alive through stream sync.
                    unsafe { sys::cuMemHostGetDevicePointer_v2(&mut address, ptr.cast(), 0) }.result()?;
                    (owner, address)
                };
                ensure!(address != 0 && address.is_multiple_of(16), "invalid mapped address");
                self.mapped = self.mapped.checked_add(w.bytes).context("mapped size overflow")?;
                self.check(0)?;
                mark(1);
                Storage::Mapped { _owner: owner, address }
            } else {
                self.budget.charge(self.meter.sample(&self.ctx)?, w.bytes)?;
                // SAFETY: destination remains private until every byte has been
                // uploaded and the stream has drained. Failure drops the bank.
                let mut data = unsafe { self.stream.alloc::<u8>(w.bytes)? };
                mark(2);
                let mut written = 0;
                pack.chunks_into(name, scratch, |off, bytes| {
                    if off != 0 && off.is_multiple_of(64 << 20) {
                        self.check(0)?;
                    }
                    let end = off.checked_add(bytes.len()).context("CUDA upload overflow")?;
                    ensure!(off == written, "non-contiguous CUDA upload");
                    let mut dst = data.try_slice_mut(off..end).context("CUDA upload outside tensor")?;
                    self.stream.memcpy_htod(bytes, &mut dst)?;
                    self.stream.synchronize()?;
                    written = end;
                    Ok(())
                })
                .with_context(|| format!("upload {name}"))?;
                ensure!(written == w.bytes, "incomplete CUDA upload");
                self.check(0)?;
                mark(3);
                Storage::Local(data)
            };
            weights.insert(
                name.clone(),
                Matrix {
                    data,
                    kind: w.layout.ggml_type,
                    cols: dims[0] as u32,
                    rows: dims.get(1).copied().unwrap_or(1) as u32,
                    slots: if dims.len() == 3 { TOP as u32 } else { 1 },
                },
            );
        }
        eprintln!(
            "BURN_UPLOAD checks={:.4} mapped={:.4} alloc={:.4} copy={:.4}",
            detail[0], detail[1], detail[2], detail[3]
        );
        Model::bind(weights, kv)
    }
}

// The sizes here are checked against WORK_BYTES before any forward. All
// model allocations finish during loading. Decoding only reuses these buffers.
type Floats = CudaSlice<f32>;
struct Routing {
    ids: CudaSlice<u32>,
    groups: CudaSlice<u32>,
    used: CudaSlice<u32>,
    stage: CudaSlice<u8>,
}
struct Work {
    x: Floats,
    h: Floats,
    q: Floats,
    k: Floats,
    v: Floats,
    gate: Floats,
    context: Floats,
    res: Floats,
    gate_ff: Floats,
    up_ff: Floats,
    shared: Floats,
    routed: Floats,
    router: Floats,
    routing: Routing,
    weights: Floats,
    q8: CudaSlice<u32>,
    q8_ff: CudaSlice<u32>,
    logits: Floats,
    next: CudaSlice<u32>,
}
impl Work {
    fn new(d: &mut Device) -> Result<Self> {
        Ok(Self {
            x: d.zeros(BATCH * D)?,
            h: d.zeros(BATCH * D)?,
            q: d.zeros(BATCH * Q)?,
            k: d.zeros(BATCH * KV)?,
            v: d.zeros(BATCH * KV)?,
            gate: d.zeros(BATCH * Q)?,
            context: d.zeros(BATCH * Q)?,
            res: d.zeros(BATCH * D)?,
            gate_ff: d.zeros(BATCH * DENSE)?,
            up_ff: d.zeros(BATCH * DENSE)?,
            shared: d.zeros(BATCH * D)?,
            routed: d.zeros(BATCH * TOP * D)?,
            router: d.zeros(BATCH * EXPERTS)?,
            routing: Routing {
                ids: d.zeros(BATCH * TOP)?,
                groups: d.zeros(BATCH * TOP * 4)?,
                used: d.zeros(EXPERTS)?,
                stage: d.zeros(STAGE_BYTES)?,
            },
            weights: d.zeros(BATCH * TOP)?,
            q8: d.zeros(Q8_WORDS)?,
            q8_ff: d.zeros(Q8_WORDS)?,
            logits: d.zeros(VOCAB)?,
            next: d.zeros(1)?,
        })
    }
}

// Private call sites bind only host scalars of width 32 and device pointers.
// Every kernel runs on the same stream, in submission order. CudaFunction
// holds its module alive and CudaSlice retains the stream until its last use.
macro_rules! launch {
    ($d:expr, $kernel:ident, $x:expr, $y:expr, $threads:expr, $($arg:expr),+ $(,)?) => {{
        let cfg=LaunchConfig{grid_dim:($x,$y,1),block_dim:($threads,1,1),shared_mem_bytes:0};
        let mut args=$d.stream.launch_builder(&$d.kernels.$kernel);
        $(args.arg($arg);)+
        // SAFETY: signatures and fixed launch dimensions match kernels.cu.
        // Checkpoint::open validates all 418 shapes and storage byte counts.
        // Dynamic positions and token IDs are checked before launch.
        unsafe { args.launch(cfg) }.with_context(||concat!("CUDA launch ",stringify!($kernel)))?;
    }};
}
impl Device {
    fn quant(&self, x: &Floats, n: usize, q8: &mut CudaSlice<u32>) -> Result<()> {
        ensure!(n.is_multiple_of(128) && x.len() >= n && q8.len() >= n / 32 * 9, "invalid quant input");
        launch!(self, quant, (n / 128) as u32, 1, 128, x, q8);
        Ok(())
    }

    fn project(
        &self,
        m: &Matrix,
        x: &Floats,
        q8: &CudaSlice<u32>,
        r: &mut Routing,
        batch: Batch,
        y: &mut Floats,
    ) -> Result<()> {
        let n = m.cols as usize * if m.slots > 1 && m.cols == FF as u32 { TOP } else { 1 };
        let rows = batch.rows;
        ensure!(
            x.len() >= n * rows as usize
                && (batch.prompt || q8.len() >= n / 32 * 9)
                && y.len() >= (m.rows * m.slots * rows) as usize
                && r.ids.len() == BATCH * TOP,
            "CUDA matrix input or output out of bounds"
        );
        let buffer = match &m.data {
            Storage::Local(buffer) => buffer,
            Storage::Mapped { address, .. } => {
                ensure!(m.slots == 16, "non-expert staging request");
                let bytes = FF * D / 256 * if m.kind == 12 { 144 } else { 210 };
                ensure!(bytes * EXPERTS <= r.stage.len(), "invalid CUDA expert staging size");
                let words = (bytes / 16) as u32;
                let banks = if batch.prompt { EXPERTS as u32 } else { TOP as u32 };
                launch!(self, stage, 64, banks, 256, address, &r.ids, &r.used, &words, &mut r.stage);
                &r.stage
            }
        };
        if batch.prompt {
            let groups = if m.slots == 1 { rows.div_ceil(4) } else { rows * m.slots };
            launch!(
                self,
                prefill,
                m.rows.div_ceil(64),
                groups,
                64,
                buffer,
                &m.kind,
                &m.rows,
                &m.cols,
                x,
                &r.ids,
                &r.groups,
                &rows,
                &m.slots,
                y
            );
        } else {
            launch!(
                self,
                project,
                m.rows.div_ceil(4),
                m.slots,
                128,
                buffer,
                &m.kind,
                &m.rows,
                &m.cols,
                x,
                q8,
                &r.ids,
                y
            );
        }
        Ok(())
    }

    fn feed(&self, f: &Feed, w: &mut Work, batch: Batch) -> Result<()> {
        self.project(&f.gate, &w.h, &w.q8, &mut w.routing, batch, &mut w.gate_ff)?;
        self.project(&f.up, &w.h, &w.q8, &mut w.routing, batch, &mut w.up_ff)?;
        let n = (f.gate.rows * f.gate.slots) as usize;
        launch!(self, swiglu, (n / 128) as u32 * batch.rows, 1, 128, &mut w.gate_ff, &w.up_ff);
        if !batch.prompt {
            self.quant(&w.gate_ff, n, &mut w.q8_ff)?;
        }
        let target = if f.down.slots == 1 { &mut w.shared } else { &mut w.routed };
        self.project(&f.down, &w.gate_ff, &w.q8_ff, &mut w.routing, batch, target)
    }
}

#[derive(Default)]
struct Timings {
    prefill: usize,
    decode: usize,
    prefill_seconds: f64,
    decode_seconds: f64,
}

/// One pinned CUDA device, one stream, one 2048-token conversation.
pub struct Session {
    model: Model,
    work: Work,
    d: Device,
    info: Details,
    text: Chat,
    history: Vec<(String, String)>,
    tokens: Vec<u32>,
    timings: Timings,
    failed: bool,
    // Drop the host lease last, after draining the stream and releasing all allocations.
    guard: Guard,
}
impl Session {
    /// Load a validated BPK sequentially. Expert weights can be GPU-readable in host RAM.
    pub fn load(ckpt: Checkpoint, index: usize, pin: &str) -> Result<Self> {
        let init = Instant::now();
        let Checkpoint { pack, info, text, guard, .. } = ckpt.protect()?;
        let guard = guard.context("missing host lease")?;
        let ctx = context(index)?;
        let actual = uuid(&ctx)?;
        ensure!(matches_pin(pin, &actual), "CUDA UUID mismatch at index {index}");
        let meter = Meter::open(&ctx)?;
        let mut budget = Budget::open(meter.sample(&ctx)?)?;
        let required = usize::try_from(info.weight_bytes)?.checked_add(WORK_BYTES).context("CUDA plan overflow")?;
        let fixed = required.checked_sub(usize::try_from(info.expert_bytes)?).context("CUDA fixed size")?;
        budget.check(meter.sample(&ctx)?, fixed)?;
        let context_s = init.elapsed().as_secs_f64();
        let kernels = Kernels::compile(&ctx)?;
        let stream = ctx.default_stream();
        let mut d = Device { stream, kernels, ctx, budget, meter, mapped: 0 };
        d.check(fixed)?;
        eprintln!(
            "BURN_CUDA device={:?} index={index} uuid={actual} weights={} working={} reserve={} slack={} total={}",
            d.ctx.name()?,
            info.weight_bytes,
            WORK_BYTES,
            d.budget.reserve,
            budget::SLACK,
            d.budget.total
        );
        let init_s = init.elapsed().as_secs_f64();
        let work = Work::new(&mut d)?;
        let model = d.load(&pack, &guard)?;
        eprintln!("BURN_LOAD context_s={context_s:.5} init_s={init_s:.5} total_s={:.5}", init.elapsed().as_secs_f64());
        ensure!(d.budget.committed.checked_add(d.mapped) == Some(required), "CUDA allocation accounting mismatch");
        guard.check(0)?;
        d.check(0)?;
        Ok(Self {
            model,
            work,
            d,
            info,
            text,
            history: vec![],
            tokens: vec![],
            timings: Timings::default(),
            failed: false,
            guard,
        })
    }
    /// Invalidate every previously cached position.
    pub fn clear(&mut self) {
        self.history.clear();
        self.tokens.clear();
    }
    fn step(&mut self, input: &[u32], prompt: bool, sample: bool) -> Result<Option<u32>> {
        let pos = u32::try_from(self.tokens.len())?;
        let batch = Batch::checked(input.len(), pos as usize, prompt)?;
        let rows = batch.rows;
        let count = rows * TOP as u32;
        let last = rows - 1;
        ensure!(input.iter().all(|&id| (id as usize) < VOCAB), "CUDA token out of range");
        self.guard.check(0)?;
        let d = &mut self.d;
        d.check(0)?;
        let w = &mut self.work;
        let m = &mut self.model;
        let eps = self.info.norm_epsilon;
        for (row, id) in input.iter().enumerate() {
            let row = row as u32;
            launch!(d, embed, 2, 1, 128, m.embedding.local()?, &m.embedding.kind, id, &row, &mut w.x);
        }
        for (layer, b) in m.layers.iter_mut().enumerate() {
            // No per-layer allocations. Sample again inside a long forward.
            if (prompt && rows > 1) || layer.is_multiple_of(7) {
                d.check(0)?;
            }
            launch!(d, rms, 1, rows, 256, b.norm.local()?, &eps, &mut w.x, &w.res, &0u32, &0u32, &mut w.h);
            if !prompt {
                d.quant(&w.h, D, &mut w.q8)?;
            }
            for (matrix, target) in [(&b.q, &mut w.q), (&b.k, &mut w.k), (&b.v, &mut w.v), (&b.gate, &mut w.gate)] {
                d.project(matrix, &w.h, &w.q8, &mut w.routing, batch, target)?;
            }
            launch!(d, rope, 34, rows, 64, &mut w.q, &w.k, &w.v, &mut b.kv, &pos, &self.info.rope_base);
            if prompt {
                launch!(d, prompt_attention, 32, rows, 32, &w.q, &b.kv, &w.gate, &pos, &mut w.context);
            } else {
                launch!(d, attend, 32, 1, 512, &w.q, &b.kv, &w.gate, &pos, &mut w.context);
            }
            if !prompt {
                d.quant(&w.context, Q, &mut w.q8)?;
            }
            d.project(&b.out, &w.context, &w.q8, &mut w.routing, batch, &mut w.res)?;
            launch!(d, rms, 1, rows, 256, b.ffn_norm.local()?, &eps, &mut w.x, &w.res, &1u32, &0u32, &mut w.h);
            if !prompt {
                d.quant(&w.h, D, &mut w.q8)?;
            }
            d.feed(&b.feed, w, batch)?;
            if let Some(e) = &b.experts {
                d.project(&e.router, &w.h, &w.q8, &mut w.routing, batch, &mut w.router)?;
                launch!(
                    d,
                    route,
                    1,
                    rows,
                    32,
                    &w.router,
                    e.bias.local()?,
                    &self.info.expert_scale,
                    &mut w.routing.ids,
                    &mut w.weights
                );
                if prompt {
                    launch!(
                        d,
                        group_routes,
                        1,
                        1,
                        160,
                        &w.routing.ids,
                        &count,
                        &mut w.routing.groups,
                        &mut w.routing.used
                    );
                }
                d.feed(&e.feed, w, batch)?;
            }
            let moe = u32::from(b.experts.is_some());
            launch!(d, residual, 16, rows, 128, &mut w.x, &w.shared, &w.routed, &w.weights, &moe);
        }
        let mut result = [0u32; 1];
        if sample {
            launch!(d, rms, 1, 1, 256, m.norm.local()?, &eps, &mut w.x, &w.res, &0u32, &last, &mut w.h);
            // The vocabulary projection uses Q8 activations on both paths.
            d.quant(&w.h, D, &mut w.q8)?;
            d.project(&m.head, &w.h, &w.q8, &mut w.routing, Batch::DECODE, &mut w.logits)?;
            launch!(d, argmax, 1, 1, 256, &w.logits, &mut w.next);
            d.stream.memcpy_dtoh(&w.next, &mut result[..])?;
        }
        d.stream.synchronize()?;
        d.check(0)?;
        ensure!((result[0] as usize) < VOCAB, "invalid CUDA argmax");
        self.tokens.extend_from_slice(input);
        Ok(sample.then_some(result[0]))
    }
    /// Match the Vulkan chat template, prefix reuse and decode timing boundaries.
    pub fn reply(&mut self, question: &str, max_new: usize) -> Result<String> {
        ensure!(!self.failed, "discard failed CUDA session");
        let ids = self.text.prompt(&self.history, question)?;
        let prefix = prefix(&self.tokens, &ids, max_new)?;
        self.failed = true;
        self.tokens.truncate(prefix);
        let start = Instant::now();
        let mut batches = ids[prefix..].chunks(BATCH).peekable();
        let mut next = loop {
            let input = batches.next().context("missing CUDA prompt")?;
            if let Some(id) = self.step(input, true, batches.peek().is_none())? {
                break id;
            }
        };
        self.timings.prefill_seconds = start.elapsed().as_secs_f64();
        self.timings.prefill = ids.len() - prefix;
        let start = Instant::now();
        let mut out = Vec::new();
        while out.len() < max_new && !self.text.is_end(next) {
            out.push(next);
            next = self.step(&[next], false, true)?.context("missing CUDA sample")?;
        }
        self.timings.decode_seconds = start.elapsed().as_secs_f64();
        self.timings.decode = out.len();
        let answer = self.text.decode(&out)?;
        self.history.push((question.into(), answer.clone()));
        self.guard.check(0)?;
        self.d.check(0)?;
        self.failed = false;
        Ok(answer)
    }
    /// Timings in seconds. All memory fields are byte counts.
    pub fn snapshot(&self) -> String {
        let b = &self.d.budget;
        let t = &self.timings;
        format!(
            "backend=cuda prefill_tokens={} prefill_seconds={:.9} decode_steps={} decode_seconds={:.9} resident={} mapped={} reserve={} minimum_free={} samples={}",
            t.prefill,
            t.prefill_seconds,
            t.decode,
            t.decode_seconds,
            b.committed,
            self.d.mapped,
            b.reserve,
            b.low,
            b.samples
        )
    }
    /// Synchronize and release the model. A failed turn invalidates this session.
    pub fn finish(mut self) -> Result<()> {
        self.d.stream.synchronize()?;
        ensure!(!self.failed, "failed CUDA session");
        self.guard.check(0)?;
        self.d.check(0)
    }
}
impl Drop for Session {
    fn drop(&mut self) {
        let _ = self.d.stream.synchronize();
    }
}
fn prefix(old: &[u32], ids: &[u32], limit: usize) -> Result<usize> {
    ensure!(
        (1..=128).contains(&limit) && !ids.is_empty() && ids.len() <= CTX - limit,
        "invalid output limit or context exhausted"
    );
    ensure!(ids.iter().all(|&id| (id as usize) < VOCAB), "out-of-range prompt token");
    Ok(old.iter().zip(ids).take_while(|(a, b)| a == b).count().min(ids.len() - 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn wsl_budget_uses_physical_free_and_larger_total() {
        let a = (15, 16);
        let b = (11, 17);
        assert_eq!(conservative(a, b).unwrap(), (11, 17));
        assert_eq!(conservative(b, a).unwrap(), (11, 17));
        assert!(conservative((3, 2), b).is_err());
        assert!(conservative(a, (0, 0)).is_err());
    }
    #[test]
    fn pins_full_uuid_only() {
        let id = "00112233445566778899aabbccddeeff";
        assert!(matches_pin("GPU-00112233-4455-6677-8899-AABBCCDDEEFF", id));
        assert!(!matches_pin("00112233", id));
        assert!(!matches_pin("00112233445566778899aabbccddeef0", id));
    }
    #[test]
    fn prompt_cannot_read_invalidated_kv() {
        assert_eq!(prefix(&[1, 2, 3], &[1, 2], 1).unwrap(), 1);
        assert_eq!(prefix(&[1, 2, 3], &[1, 4, 3], 1).unwrap(), 1);
        assert_eq!(prefix(&[], &[0; CTX - 1], 1).unwrap(), 0);
        assert!(prefix(&[], &[0; CTX], 1).is_err());
        assert!(prefix(&[], &[VOCAB as u32], 1).is_err());
        assert!(prefix(&[], &[0], usize::MAX).is_err());
        assert!(prefix(&[], &[], 1).is_err());
    }
    #[test]
    fn storage_sizes_fit_fixed_kernels() {
        assert_eq!(KV_WORDS * LAYERS * 2, 56 << 20);
        assert_eq!(Q8_WORDS * 4, 9216);
        assert!(std::hint::black_box(WORK_BYTES) < (200 << 20));
        assert_eq!(STAGE_BYTES, 137625600);
        assert!(Batch::checked(32, CTX - 32, true).is_ok());
        assert!(Batch::checked(32, CTX - 31, true).is_err());
        assert!(Batch::checked(0, 0, true).is_err());
        assert!(Batch::checked(2, 0, false).is_err());
        assert!(Batch::checked(33, 0, true).is_err());
        assert_eq!(TOP * FF, DENSE);
    }
}
