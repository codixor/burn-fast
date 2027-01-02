# MiniCPM5 on Burn

A Rust library and command-line chat runner for **MiniCPM5-15B-A2.5B** in the
`minicpm5_moe/kblocks-v1` Burnpack format. The checkpoint supplies the BPE
vocabulary, merge rules, model settings and packed Q4_K / Q6_K weights.

[Benchmark and replay instructions](benchmarks/rx580/README.md) · [BPK schema](../../docs/MINICPM-PACK.md) · [Memory policy](../../docs/GPU-RESIDENCY.md) · [Example](examples/vulkan_chat.rs)

## Optional CUDA runner

The default Vulkan selection is unchanged. Enable the separate `cuda` feature
for the [CUDA setup, memory policy and RTX 5080 test](benchmarks/cuda/README.md).
It shares the Burnpack loader, host guards and tokenizer with Vulkan, and runs
the transformer in custom CUDA kernels through `cudarc`. It does not select a
CPU inference backend.

Build just the CUDA runner and check its device identity on the NVIDIA host.

```bash
cargo build --locked --release --no-default-features --features cuda
"${CARGO_TARGET_DIR:-target}/release/burn-fast-minicpm" cuda-info 0
```

Use the [CUDA example](examples/cuda_chat.rs) for an explicit Rust session.
Use `cargo check --locked --features cuda` to compile both the portable
default and the CUDA interface. The `cuda-chat` command requires an explicit
index and full device UUID. The existing Vulkan commands retain their defaults.

## Check host safety before loading

Use a trusted, immutable checkpoint. With a runtime feature enabled,
`burn-fast-minicpm /path/model.bpk preflight` checks the session lease,
storage on Windows, and host headroom. It reads only the BPK directory
and configuration after the initial checks pass. It creates no GPU device
and reads no weight tensors. A successful preflight does not reserve future
capacity. Chat repeats the checks and validates the live GPU heaps.

If a storage check fails, stop. Back up important data and resolve the disk
health or telemetry issue before attempting model work. Older executables
cannot enforce these protections. See [MiniCPM memory safety](SAFETY.md)
for the assumptions, controls and offline audit.

## Automatic Vulkan selection

Run the commands from `crates/minicpm-burn` in a checkout of
`https://github.com/codixor/burn-fast.git`. Use a 64-bit little-endian host.
The combined `vulkan` feature includes native Vulkan compute and portable
Burn WGPU on Vulkan. The original default feature stays `gpu` (portable).
The native implementation uses ash and a private Burn 0.22.1 backend. It
compiles and validates two variants of 21 kernels. The verified build used
Rust 1.100.0, Windows and Vulkan SDK 1.4.363.1. Put `glslc` with
`GL_EXT_integer_dot_product` support and `spirv-val` on PATH. `GLSLC`
can override the compiler path. Compilation and unit tests need no GPU.

```sh
cargo test --locked --no-default-features --features vulkan -j 2
cargo clippy --locked --no-default-features --features vulkan --all-targets -- -D warnings
cargo build --release --locked --no-default-features --features vulkan -j 2
# Enumerate only. No model or compute dispatch.
target/release/burn-fast-minicpm devices
# Select a compatible GPU and its kernels from the live inventory.
target/release/burn-fast-minicpm /path/model.bpk chat auto
# Optional cache ceiling in MiB. The 10% floor takes precedence.
target/release/burn-fast-minicpm /path/model.bpk chat auto 3072
# Or require the exact index and 32-digit hexadecimal UUID printed by devices.
target/release/burn-fast-minicpm /path/model.bpk chat INDEX UUID 3072
```

The commands assume Cargo's default target directory. Windows adds `.exe`.
An unqualified `chat` fails. Use an explicit pin on a workstation where
one specific GPU must remain idle. Device order can change with the loader,
driver or active ICDs. A pin must match both identifiers. There is no CPU
inference, migration after opening a session, or retry on a second card
after a load or execution failure.

### Opt-in two-GPU split

Multi-GPU execution is **off by default**. Build with `--features vulkan` or
`--no-default-features --features polaris`. Choose one of these commands.

```text
burn-fast-minicpm MODEL.bpk chat auto
burn-fast-minicpm MODEL.bpk dual-plan [TOTAL_CACHE_MiB]
burn-fast-minicpm MODEL.bpk dual-chat auto [TOTAL_CACHE_MiB] [MAX_NEW_TOKENS]
burn-fast-minicpm MODEL.bpk dual-chat SECONDARY_INDEX SECONDARY_UUID MAIN_INDEX MAIN_UUID TOTAL_CACHE_MiB [MAX_NEW_TOKENS]
```

- `chat auto` still selects one card.
- `dual-plan` reads the protected BPK directory and queries Vulkan. It prints
  both devices, display roles, process budgets, reserve bytes, block ranges,
  mapped RAM and cache ceilings without creating logical devices, loading
  weights or submitting inference. Ranges exclude the upper endpoint.
- `dual-chat auto` explicitly enables automatic pairing. The default total
  cache ceiling is 5120 MiB. For example, `dual-chat auto 5120 32` limits
  each reply to 32 new tokens. The session selects exactly two devices,
  even when the system reports more.
- Use the last command to pin the two devices manually. Get each index
  and UUID from `devices` with the same Vulkan loader configuration.

Automatic selection checks both orders of each eligible native pair. It
compares vendor, shader profile, subgroup and FP64 capability, then checks
the process budgets, buffer limits and coherent mapped RAM. Duplicate
UUIDs and matching Windows adapter identifiers are rejected. When Windows
identifies the primary display adapter, it cannot take the heavier stage.
Two known non-primary adapters are preferred. When display information
is unavailable the role is reported as unknown. Remaining ties use available
bytes after reserve, then UUID. Use manual pins for a specific display role.

The preview is a snapshot. Opening a session repeats admission against
current memory and rechecks each device identity. If no safe pair fits,
dual mode returns an error. It never switches to a single card or CPU.
For Rust callers, use `vulkan::dual_plan(checkpoint, cap_bytes)`,
`vulkan::Session::dual_auto(checkpoint, cap_bytes)`, or
`vulkan::Session::dual(checkpoint, secondary, main, cap_bytes)`.
The preview consumes its protected checkpoint and releases the lease.

This experimental execution path requires
two distinct, compatible native discrete GPUs. Opening still enforces storage,
physical RAM, commit and checkpoint lease checks. The first card takes at
least 60% of weight bytes, the main card at most 40%, rounded to whole
layers. Each card keeps its own 10% reserve from the reported Vulkan process
budget. For example, 7.4 decimal GB means 6.66 GB before existing usage,
mandatory buffers and workspace. This number is illustrative.

The optional output limit accepts 1 to 128 tokens per reply (default 128).
The total cache limit caps optional expert replicas across both devices.
A 5120 MiB limit gives RX 580 ceilings of 3072 and 2048 MiB. A value of
zero disables replicas. Both cards can independently evict copies to stay
within their live budgets. Expert originals stay mapped in RAM. The only
inter-stage payload is the hidden state, copied via RAM after a fence.
The output GPU handles final scoring. The CPU never evaluates layers.
See [Windows NVMe policy](SAFETY.md#historical-errors-on-the-windows-nvme)
for the optional fixed historical error reference on the system disk.
See [split and memory accounting](../../docs/GPU-RESIDENCY.md#opt-in-two-stage-minicpm5).
See the [pinned two-GPU measurements](benchmarks/rx580/README.md#two-pinned-rx-580s).

### What the selector checks

`devices` lists candidates in priority order and reports exclusions. The
index stays the raw Vulkan enumeration index. Memory numbers are bytes.
Subgroup, FP64 and dedicated transfer fields describe the chosen kernel
configuration. All paths require a physical integrated or discrete GPU, a
Vulkan 1.1 or newer driver and loader, a compute queue, a unique nonzero
UUID, `VK_EXT_memory_budget` and an identifiable local heap. Software,
virtual and CPU devices are excluded. The loader ignores a small mapped
aperture when a main local heap is present. It never sums duplicate views of
VRAM. A single fully mapped local heap is supported.

| Profile | Selection and execution |
|---|---|
| `Rx580` | AMD RX 580, 64 lanes and FP64. Retains the original precise reciprocal, two logical warps, packed projections, FP16 KV and graph replay. |
| `Native32` / `Native64` | Discrete Vulkan 1.3 hardware with the required shader features, separate coherent host memory, buffer addresses, 256-thread groups and 32 KiB shared memory. Fixed subgroup width or explicit per-pipeline size control is required. Uses paired FP32 rotary constants if FP64 is unavailable. |
| `Portable` | Burn WGPU/CubeCL WGSL on Vulkan for supported integrated GPUs or incompatible native profiles. Requires half unpacking, six storage buffers, 32 MiB bindings, 128 threads and at least 8,704 bytes shared memory. |

The [native capability checks](src/polaris/plan.rs) cover integer and storage
widths, dot products, subgroup operations, Vulkan memory model, maintenance4
and maximum allocation sizes. Compute and copy share one queue if a dedicated
transfer queue is unavailable. The native selector uses capabilities across
vendors. The RX 580 name only identifies its tuned profile.

Single-card startup checks the checkpoint's largest bank, fixed allocations and
workspace before choosing an eligible GPU. It prefers native compute, then
discrete portable compute, then integrated portable compute. Within a class
it prefers the most usable live memory, then the lowest loader index. The
portable path resolves WGPU's per-type ordinal by UUID and checks device
limits again. The actual device identity and live budget are verified before
loading weights. Driver limits, available RAM and actual allocation sizes
can still prevent startup. Availability in `devices` is a preliminary check.

Enter one question per line. Use `/clear` for a new conversation or `/exit`
to drain transfers. The 2,048-token context includes room for 128 greedy
output tokens. The optional cache cap only limits retained expert copies.
Omit it in automatic mode for dynamic sizing or set it to zero to disable
retention. On a single RX 580, automatic and explicit caps are limited to
3,072 MiB even if a larger ceiling is requested. CPU work covers tokenization, I/O and scheduling.

### Reuse from another Rust project

```toml
[dependencies]
burn-fast-minicpm = { git = "https://github.com/codixor/burn-fast.git", branch = "main", default-features = false, features = ["vulkan"] }
```

For reproducible deployments replace `branch = "main"` with `rev = "<reviewed commit>"`
and commit the application lockfile. A local path dependency should point to
`crates/minicpm-burn`. Keep its sibling crates. See the [automatic Rust
example](examples/vulkan_chat.rs) and [native pinned example](examples/polaris_chat.rs).

1. Call `vulkan::adapters()?` to show candidates without loading weights.
2. Open a trusted, immutable BPK with `Checkpoint::open_protected(path)?`. Use
   `vulkan::Session::auto(checkpoint, usize::MAX)?` or
   `vulkan::Session::pinned(checkpoint, index, uuid, cap_bytes)?`. For a pair use
   `vulkan::Session::dual_auto(checkpoint, 5120usize << 20)?`. The Rust API
   takes bytes. The CLI takes MiB. `adapter()` identifies the leading GPU.
3. Use `reply(question)` on the owning thread. Common-prefix KV reuse is
   automatic. `snapshot()` reports timings and budget counters. `clear()`
   resets chat history while retaining the model.
4. Call `finish()` on a healthy session. Discard a failed session.
   Unrecoverable native fence failure terminates the process. Use process
   isolation where this matters.

The public API covers MiniCPM5 inference. Other model graphs and training
are outside its scope. For native-only builds use `--no-default-features
--features polaris`. For portable-only builds use the default `gpu`
feature, which needs no Vulkan shader compiler.

## RX 580 fast path

### Native execution and memory

The backend batches up to 64 prompt tokens, keeps KV in FP16, routes experts
on the GPU, fuses K-block projections and reductions, and replays one graph
for decode. GPU shaders read immutable packed expert banks from system RAM.
The host uses aggregate hit counts to schedule DMA into a bounded VRAM cache.
Address tables are updated after fencing the copies. The CPU handles text,
commands, memory management, and I/O. All model math runs on Vulkan.
Loading is sequential. Shader preparation completes before tensor reads,
and each expert bank is fenced before the next bank. The separate coherent
non-local heap has its own 10% floor. Host RAM and Windows commit must each
cover the packed weights plus 6 GiB at startup and new host allocations
plus 5 GiB at runtime. Each VRAM floor uses 10% of the higher of the opening and
current reported process budgets, rounded up to whole bytes. Additional workspace and a 608 MiB target
margin limit cache admission. Samples cannot prevent another process from
making an intervening allocation. See the [budget equations](../../docs/GPU-RESIDENCY.md#polaris-live-budget)
for the exact floor and controller thresholds.

### Troubleshooting

| Symptom | Check |
|---|---|
| Missing shader extension or failed SPIR-V validation | Verify `glslc --version` and `spirv-val --version`. Rebuild after changing the SDK. |
| No eligible device | Check `devices`, the active ICD, memory budgets, UUID and live headroom. Build with `vulkan` for both compute paths. |
| Error opening the checkpoint | Verify the [schema](../../docs/MINICPM-PACK.md), model digest and unrotated K-block layout. |
| Host memory or commit check fails | Free sufficient RAM and Windows commit for packed weights plus 6 GiB. The replica cap controls VRAM only. |
| VRAM budget or allocation fails | End the session and free GPU memory. Lower the replica cap for the next run. Keep budget checks enabled. |

### Recorded result

The saved numbers predate these guards and the 3,072 MiB RX 580 ceiling.
They do not validate performance or output on the guarded build.

**One release run on 31 December 2026** measured 25.42 tokens/s over
85 decode steps after 179 prompt tokens in four English and Arabic turns.
Ready took 8.32 s and the first complete reply took 9.42 s including load.
The four replies matched the saved native reference byte for byte. There
were zero reserve violations across 927 samples. No external pressure was
applied. This is a short benchmark on one machine.

## Portable WGPU path

The following sections describe the original default `gpu` feature. Its
saved run produced 0.983 tokens/s and two matching replies on the same
four prompts. With either build, `chat auto` enables hardware selection.
Use `wgpu-chat` for the original explicit WGPU interface.

## Build and inspect

Use Rust 1.100.0 and a 64-bit little-endian host. Run these commands from the
directory containing this README and Cargo.toml. The first build may fetch
Rust dependencies. The application never downloads model files.

```sh
cargo test --locked -j 2
cargo test --locked -j 2 --manifest-path ../../Cargo.toml -p burn-fast-residency -p burn-fast-minicpm-pack --lib
cargo build --locked -j 2
cargo run --locked --no-default-features -- /path/model.bpk inspect
```

The default build includes the GPU runtime. Disabling default features
retains only the checkpoint and tokenizer commands. Neither `inspect` nor
`tokens` creates a device. To inspect multi-turn token lengths, pipe
UTF-8 lines containing a question, a tab and the reference reply into
`burn-fast-minicpm /path/model.bpk tokens`. This checks the round trip for
each supplied reply. It generates no answers.

## Use the library

A consuming project can depend on this directory via Cargo.

```toml
[dependencies]
burn-fast-minicpm = { path = "../burn-fast/crates/minicpm-burn" }
anyhow = "1"
```

Keep all three crates together. No separate RustingStrata checkout,
CPU inference backend, Python, GGUF converter, server or model API is required.

```rust,no_run
use burn_fast_minicpm::{Checkpoint, Device, Model, Options};
use std::path::Path;

fn reply(path: &Path, index: usize, uuid: &str, question: &str) -> anyhow::Result<String> {
    let pack = Checkpoint::open_protected(path)?;
    let device = Device::open(index, uuid)?;
    let mut session = Model::load(device, pack, Options { cache_limit_bytes: 512 << 20 })?;
    let ids = session.tokenizer().prompt(&[], question)?;
    let answer = session.generate(&ids, 64)?;
    let text = session.tokenizer().decode(&answer)?;
    session.finish()?;
    Ok(text)
}
```

For a long-running app, keep one session alive on its owning thread. CubeCL
registers a runtime once per selector in the process. Reuse the session across
turns. Pass the complete rendered history to `generate`. The session reuses
the common KV prefix, and `clear` logically invalidates it for a new chat.
The prompt and requested response together must fit 2,048 tokens. Responses
use greedy decoding. Inspect `stats()` for cache byte charges, hits, misses,
evictions, reused tokens and the last sampled VRAM floor.

## GPU execution

The `wgpu-chat` command (also `chat INDEX UUID [CACHE_MiB]` in the default
portable-only build) requires an explicit, zero-based **discrete Vulkan adapter
index** and its **32-digit hexadecimal device UUID** without hyphens. For
example, get the UUID from the device properties in `vulkaninfo --summary`.
The index follows WGPU enumeration and can differ from OS display numbering.
The adapter needs one unambiguous local heap and working `VK_EXT_memory_budget`,
packed half-to-float conversion and the compute limits checked by **Device**.
A small host-visible local BAR is excluded from the main VRAM budget.
A device mismatch aborts before the weights are uploaded. Restart the process
after a failed device initialization.

```sh
cargo build --release --locked -j 2
# Replace INDEX and UUID with verified hardware values. This command runs inference.
target/release/burn-fast-minicpm /path/model.bpk wgpu-chat INDEX UUID 512
```

Type a question per line, `/clear` to reset chat or `/exit` to close.
The last numeric argument caps optional expert copies in MiB. It defaults to
4,096 MiB, clamped to 3,072 MiB on RX 580. Zero disables retention while still staging active experts on the
GPU. Every model operation uses Burn WGPU and CubeCL, with WGSL templates for
packed projections, RMS normalization, rotary positions, gated attention,
expert routing, SwiGLU and accumulation. Burn performs residual additions
and argmax. Avoid enabling a separate SPIR-V compiler or fusion features
through dependency unification. These kernels require the WGSL runtime.
Vulkan HAL access through ash reads adapter and memory properties only.

The host reads and validates the file, tokenizes text, keeps the packed
embedding and expert banks in RAM, and schedules uploads based on the 16
expert IDs returned per routed layer. It receives the selected token ID for
decoding. It never computes the transformer or routes experts by scoring
logits on the CPU. Cache misses incur transfers and synchronization.
This implementation processes one prompt token at a time and uses FP32
activations and KV storage. Prior speed figures do not apply.

## Memory and failure handling

- The shared host guard requires packed weights plus 6 GiB to start. At
  runtime it checks a 5 GiB floor for physical RAM and Windows commit.
  For the tested BPK the expert weights
  alone occupy 8,206,417,920 bytes. Keep the source file immutable during loading.
- Checkpoint reads use 4 MiB chunks. A weight is assembled in host memory
  before upload. Matrix bindings are at most 16 MiB each.
- The cache targets at least 10% of the reported process budget at opening and during use
  and holds additional workspace for transient operations. It accounts for
  allocator reservations and checks driver estimates at layer boundaries.
  Shrinking waits for GPU work, releases entries and rechecks memory.
  Growth requires stable samples after a cooldown.
- Automatic mode includes integrated GPUs. For shared memory, startup
  checks host banks plus fixed GPU allocations and workspace against both
  budgets. The portable runtime disables persistent expert replicas on these
  GPUs. Live checks and the 10% floor continue during generation.
- The budget is a sampled policy. It cannot reserve memory against other
  processes or guarantee safety during a sudden external allocation. A failed
  forward invalidates the session. Stop on device errors. Never stress test a
  display adapter while other work depends on it.

## Packaging

Uses RustingStrata by Vasyl Trefilov.

The portable code and the new Vulkan runtime are MIT or Apache-2.0. The
shader and dispatch port carries the RustingStrata license. See [NOTICE.md](NOTICE.md)
and [the full license](src/polaris/shaders/LICENSE.md) before redistribution.
The `strata.model_config_cbor` key is part of the checkpoint format.
Model weights and their licenses are separate.

The repository includes the runtime, pack reader, residency crate, build
scripts, lockfiles, tests and a small public English/Arabic benchmark fixture.
It excludes model weights, compiled shaders, binaries, device identifiers
and private session logs.
