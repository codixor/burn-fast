# MiniCPM5 on Burn

A Rust library and command-line chat runner for **MiniCPM5-15B-A2.5B** in the
`minicpm5_moe/kblocks-v1` Burnpack format. The checkpoint supplies the BPE
vocabulary, merge rules, model settings and packed Q4_K / Q6_K weights.

[Benchmark and replay instructions](benchmarks/rx580/README.md) · [BPK schema](../../docs/MINICPM-PACK.md) · [Memory policy](../../docs/GPU-RESIDENCY.md) · [Example](examples/polaris_chat.rs)

## RX 580 fast path

Use this path for the measured implementation. Run the commands below in
`crates/minicpm-burn` after cloning `https://github.com/codixor/burn-fast.git`.
Use a 64-bit little-endian host. The verified local toolchain used Windows,
Rust 1.100.0 and the Vulkan SDK 1.4.363.1. Use a recent compiler that supports
`GL_EXT_integer_dot_product`. The `GLSLC` environment variable can override
the compiler path. `spirv-val` must be on PATH. No Vulkan device is needed to
compile, test the CPU-side contracts or inspect checkpoint metadata.

The `polaris` feature implements a private Burn 0.22.1 backend. It uses ash to
submit Vulkan compute commands. The build compiles and validates
21 kernels from source. The resulting executable needs a compatible Vulkan
driver and BPK. A separate Strata checkout, library, subprocess or service
is unnecessary.

```sh
cargo test --locked --no-default-features --features polaris -j 2
cargo clippy --locked --no-default-features --features polaris --all-targets -- -D warnings
cargo build --release --locked --no-default-features --features polaris -j 2
# Replace INDEX and UUID with the explicit Vulkan enumeration index and matching 32 hex digits.
target/release/burn-fast-minicpm /path/model.bpk chat INDEX UUID 5400
```

The commands assume Cargo's default target directory. On Windows the binary
has an `.exe` suffix. Check `vulkaninfo --summary` under the same driver
environment and remove hyphens from the hardware UUID. Verify both identifiers
before launching. The measured adapter was the second card on one machine.
Indices can change with driver configuration. Never assume a display number
identifies a Vulkan device.

Use a verified AMD ICD and a discrete RX 580 with a 64-lane subgroup, Vulkan
1.3, a dedicated transfer queue, working memory budgets and GPU-addressable
coherent system RAM. The adapter index is zero-based within the Vulkan ICD.
The final argument is the maximum optional replica cache size in MiB. It is
required for Polaris and does not override the live budget. No CPU fallback
or alternate device is selected. Enter one question per line. Use `/clear`
for a new conversation or `/exit` to drain transfers and verify the route count.
The session permits 2,048 context tokens including room for 128 greedy output
tokens. It returns a complete reply per turn.

### Reuse from another Rust project

```toml
[dependencies]
burn-fast-minicpm = { git = "https://github.com/codixor/burn-fast.git", branch = "main", default-features = false, features = ["polaris"] }
```

For reproducible deployments replace `branch = "main"` with `rev = "<reviewed commit>"`
and commit your application's lockfile. For a local checkout, use
`path = "../burn-fast/crates/minicpm-burn"` in place of `git` and `branch`.
Keep all three crates together. The default `gpu` feature enables the portable
WGPU backend. Disable defaults to keep WGPU out of a Polaris-only binary.

See [the complete Rust example](examples/polaris_chat.rs). The public interface
is a model-specific inference session. The underlying private Burn backend
implements the operations needed by this graph. Arbitrary Burn models and
training are outside its scope.

1. Open `Checkpoint::open(path)` on a trusted, immutable BPK. This validates
   its tensors, embedded tokenizer and profile before initializing the device.
2. Call `polaris::Session::open(checkpoint, index, uuid, cap_bytes)`. The Rust
   API takes bytes. The CLI takes MiB. Use one session on its owning thread.
3. Call `reply(question)` with each new question. History and common-prefix KV
   reuse are automatic. `snapshot()` returns the most recent timing and the
   cumulative budget counters. `clear()` resets the conversation while retaining
   the model. If the context limit is reached, clear it before trying again.
4. Call `finish()` on a healthy session to synchronize transfers, verify routes
   and check the reserve. Discard a failed GPU session. An unrecoverable fence
   failure terminates the process. Use process isolation where that matters.

### Execution and memory

The backend batches up to 64 prompt tokens, keeps KV in FP16, routes experts
on the GPU, fuses K-block projections and reductions, and replays one graph
for decode. GPU shaders read immutable packed expert banks from system RAM.
The host uses aggregate hit counts to schedule DMA into a bounded VRAM cache.
Address tables are updated after fencing the copies. The CPU handles text,
commands, memory management, and I/O. All model math runs on Vulkan.
The model load checks host memory and Windows commit, including 6 GiB of
headroom. The VRAM floor is at least 10% of opening available VRAM and
increases with usable capacity. Additional workspace and a 608 MiB target
margin limit cache admission. Samples cannot prevent another process from
making an intervening allocation. See the [budget equations](../../docs/GPU-RESIDENCY.md#polaris-live-budget)
for the exact floor and controller thresholds.

### Troubleshooting

| Symptom | Check |
|---|---|
| Missing shader extension or failed SPIR-V validation | Verify `glslc --version` and `spirv-val --version`. Rebuild after changing the SDK. |
| No matching card or dedicated transfer queue | Verify the AMD ICD, RX 580 name, UUID, Vulkan index, wave64 and device features. Selection fails closed. |
| Error opening the checkpoint | Verify the [schema](../../docs/MINICPM-PACK.md), model digest and unrotated K-block layout. |
| Host memory or commit check fails | Free sufficient RAM and Windows commit for packed weights plus 6 GiB. The replica cap controls VRAM only. |
| VRAM budget or allocation fails | End the session and free GPU memory. Lower the replica cap for the next run. Keep budget checks enabled. |

### Recorded result

**One final release run on 31 December 2026** measured 25.42 tokens/s over
85 decode steps after 179 prompt tokens in four English and Arabic turns.
Ready took 8.32 s and the first complete reply took 9.42 s including load.
The four replies matched the saved native reference byte for byte. There
were zero reserve violations across 927 samples. No external pressure was
applied. This is a short benchmark on one machine.

## Portable WGPU path

The following sections describe the original default `gpu` feature. Its
saved run produced 0.983 tokens/s and two matching replies on the same
four prompts. If both features are enabled, `chat` uses Polaris and
`wgpu-chat` selects WGPU explicitly.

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
    let pack = Checkpoint::open(path)?;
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

The chat command requires an explicit, zero-based **discrete Vulkan adapter
index** and its **32-digit hexadecimal device UUID** without hyphens. For
example, get the UUID from the device properties in `vulkaninfo --summary`.
The index follows WGPU enumeration and can differ from OS display numbering.
The adapter needs one unambiguous dedicated heap and working `VK_EXT_memory_budget`,
packed half-to-float conversion and the compute limits checked by **Device**.
A small host-visible local BAR is excluded from the main VRAM budget.
A device mismatch aborts before the weights are uploaded. Restart the process
after a failed device initialization.

```sh
cargo build --release --locked -j 2
# Replace INDEX and UUID with verified hardware values. This command runs inference.
target/release/burn-fast-minicpm /path/model.bpk chat INDEX UUID 512
```

Type a question per line, `/clear` to reset chat or `/exit` to close.
The last numeric argument caps optional expert copies in MiB. It defaults to
4,096 MiB. Zero disables retention while still staging active experts on the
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

- The host check requires the packed host banks plus 3 GiB of available RAM.
  Windows also checks available commit. For the tested BPK the expert weights
  alone occupy 8,206,417,920 bytes. Keep the source file immutable during loading.
- Checkpoint reads use 4 MiB chunks. A weight is assembled in host memory
  before upload. Matrix bindings are at most 16 MiB each.
- The cache targets a reserve of at least 10% of initially available VRAM
  and holds additional workspace for transient operations. It accounts for
  allocator reservations and checks driver estimates at layer boundaries.
  Shrinking waits for GPU work, releases entries and rechecks memory.
  Growth requires stable samples after a cooldown.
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
