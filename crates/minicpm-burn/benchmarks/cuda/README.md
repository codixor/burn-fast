# MiniCPM5 CUDA on the RTX 5080

The feature is opt-in. It uses the MiniCPM5 Burnpack loader, tokenizer and host safety checks in this crate. Rust dispatches the model through the CUDA driver and NVRTC using `cudarc`. This path is specific to MiniCPM5 15B-A2.5B. It does not implement a general-purpose Burn tensor backend.

## Verified result

On 2027-01-02 the release executable ran on an NVIDIA GeForce RTX 5080 under Debian WSL2 with driver 621.47, CUDA compute capability 12.0, NVRTC 12.9.86 and Rust 1.100.0. The desktop was active. The four prompts and the reference outputs came from the existing [Vulkan benchmark](../rx580/README.md). The BPK SHA-256 was verified on the destination before execution. The GPU UUID has been replaced with `pinned-device` in the archived traces.

| Measurement | [Previous CUDA](rtx5080.json) | [Same host offload](rtx5080-matched-offload.json) | Automatic placement, median of three |
| --- | ---: | ---: | ---: |
| Exact answers per run | 4/4 | 4/4 | 4/4 |
| Process launch to ready | 9.957 s | 3.020 s | 2.041 s |
| First complete reply, from launch | 13.764 s | 3.243 s | 2.151 s |
| Prefill, 179 new prompt tokens across four turns | 25.781 s | 1.176 s | 0.597 s |
| Decode, 85 steps across four turns | 3.917 s | 2.280 s | 0.975 s |
| Aggregate decode tokens/s | 21.70 | 37.29 | 87.17 |
| Requested GPU memory including scratch | 5,437.96 MiB | 5,577.53 MiB | 8,435.03 MiB |
| Expert weights in mapped host RAM | 3,307.50 MiB | 3,307.50 MiB | 450 MiB |
| Lowest observed free VRAM across runs | 3,246.3 MiB | 5,993.4 MiB | 3,135.0 MiB |
| Required 10% reserve | 1,630.3 MiB | 1,630.3 MiB | 1,630.3 MiB |

[Run 1](rtx5080-optimized-1.json), [run 2](rtx5080-optimized-2.json) and [run 3](rtx5080-optimized-3.json) started separate processes with automatic placement. Decode spanned 78.31–88.17 tokens/s and startup spanned 1.998–2.313 seconds. The desktop had about 11,855 MiB free immediately before these runs. The earlier desktop load was higher. The matched run restricted optional placement to reproduce the prior host weight count without generating external pressure. It does not reproduce earlier desktop activity or isolate the speedup from each code change. No test used a fully resident model.

Each run reads and checksums the BPK before starting the executable, so the OS file cache may be warm. Startup includes the application's own checkpoint opening, CUDA initialization, module loading, transfers and allocation. It excludes the harness checksum, compilation and installation. The first response is the one-token answer Paris. Aggregate speed divides all decode steps by their summed duration. The harness checks per-turn token counts and hashes all four full replies against the archived reference, without comparing internal logits. The [early prototype](initial.json) matched two replies and is excluded from the comparisons.

## CUDA path

- The Vulkan-compatible prefill uses half operands and ordered FP32 accumulation. Up to 32 prompt tokens share a layer traversal. Each attention query is limited to its own position, and only the final row of a completed prompt goes to the vocabulary head.
- GPU routing groups up to four rows for each selected expert without changing the slot order used for mixing. A fixed 131.25 MiB device scratch bank stages active mapped experts with aligned vector reads. The same bank is reused at decode. Each projection continues to use the original Q4_K or Q6_K weights.
- The loader sends sequential 32 MiB chunks through a single pinned buffer. It drains each transfer before reusing that buffer. A discarded overlapping transfer prototype failed a weight comparison. The replacement passed a device readback check on Arbi. The benchmark build excludes diagnostic readback.
- The Linux loader fills a private anonymous allocation before registering an offloaded bank with CUDA. It never maps the checkpoint file. The other targets use CUDA-owned pinned allocations. The monitoring handle is cached, while the free byte counts are queried live.

## Requirements and integration

Use a 64-bit little-endian host with the pinned Rust toolchain, a CUDA device
with compute capability 7.5 or newer, a compatible NVIDIA driver, NVML and
NVRTC supporting the chosen target. The RTX 5080 under WSL2 is the measured
configuration. Other supported architectures still need hardware validation.
The checkpoint must follow the [MiniCPM5 K-block BPK schema](../../../../docs/MINICPM-PACK.md).
Acquire it separately. Set `BPK` to its absolute file path and allow the
validated weight size plus 6 GiB of available host memory at admission.

The [Rust example](../../examples/cuda_chat.rs) opens a protected checkpoint,
pins the CUDA adapter, reuses the conversation across two prompts and drains the
stream on completion. Call `Session::clear` between independent conversations.
A failed forward invalidates the session. Drop it and inspect the error before
reopening. The application owns the session and decides when to close it.

## Running on a CUDA machine

Use the same committed lockfile and an immutable, trusted BPK in the supported format. The driver, CUDA runtime compiler with builtins for the selected architecture, and NVML must be available on the library path. The tested WSL environment used the existing driver in `/usr/lib/wsl/lib` and a directory-local NVRTC installation. From `crates/minicpm-burn` run the following on the NVIDIA host.

```bash
# Optional build-time PTX for the RTX 5080. Omit for runtime compilation.
export BURN_FAST_CUDA_ARCH=120
cargo test --release --locked --no-default-features --features cuda --lib
cargo build --release --locked --no-default-features --features cuda
exe="${CARGO_TARGET_DIR:-target}/release/burn-fast-minicpm"
"$exe" cuda-info 0
"$exe" "$BPK" preflight
# Set GPU_UUID to the full UUID from cuda-info after checking the device name.
"$exe" "$BPK" cuda-chat 0 "$GPU_UUID" 128
# Alternatively, run the two-turn Rust example on the same GPU.
cargo run --locked --release --no-default-features --features cuda --example cuda_chat -- "$BPK" 0 "$GPU_UUID"
```

The build-time setting embeds PTX for the exact compute capability. Other targets still use NVRTC at runtime. The CUDA driver may cache its PTX translation. To reproduce the matched-offload experiment, set `BURN_FAST_CUDA_MAX_RESIDENT_MIB=5580` for the benchmark command. It caps device allocations for optional placement and can never override the live reserve. Omit it for automatic placement.

One question per line. Use `/clear` to reset the conversation and `/exit` to quit. Context is limited to 2,048 tokens including up to 128 generated tokens. The CLI requires an explicit device and full UUID. There is no automatic CPU fallback.

To run a **new** test on an authorized NVIDIA host, Python 3.11 or later is required. Choose a new trace path.

```bash
python3 -B benchmarks/cuda/benchmark.py new-trace.json --run "$exe" "$BPK" 0 "$GPU_UUID"
```

For **offline verification only**, the following commands parse the saved JSON and never launch the model.

```bash
python3 -B benchmarks/cuda/benchmark.py benchmarks/cuda/rtx5080-optimized-2.json
python3 -B benchmarks/cuda/test_trace.py
```

## Tests and troubleshooting

Without loading model weights or opening a CUDA device, run these checks from
`crates/minicpm-burn`. Leave `BURN_FAST_CUDA_ARCH` unset for machines without
the CUDA compiler. The Rust tests cover admission, changing free space, stale
reports, UUID matching, token boundaries and scratch sizes. The Python tests
verify saved measurements and output parity. They do not benchmark the local machine.

```bash
cargo test --locked --no-default-features --features cuda --lib
cargo clippy --locked --no-default-features --features cuda --all-targets -- -D warnings
cargo test --locked --manifest-path ../minicpm-pack/Cargo.toml --lib
cargo test --locked --lib
cargo check --locked --features cuda
python3 -B benchmarks/cuda/test_trace.py
```

| Symptom | What to check |
| --- | --- |
| CUDA or NVML unavailable | Verify driver libraries inside the process environment and confirm the GPU is visible from that same host or WSL distribution. |
| NVRTC fails to compile | Check compiler and builtins support for the detected architecture. Set the optional build target only on a machine with NVRTC. |
| UUID mismatch | Run `cuda-info` again and verify the intended adapter before using its current ordinal. |
| Host admission or VRAM guard stops the session | Inspect the available RAM, storage health and GPU usage. Release unrelated work when safe. Keep the reserve enabled. |
| Host registration fails | Check available RAM and driver support for mapped host memory. A failed registration aborts the load. |

`BURN_READY` records readiness after loading. Each `BURN_TURN` reports prompt
and decode counts and durations for that turn. `minimum_free` and `samples`
are cumulative. Memory counts are in bytes. The benchmark redacts the GPU
UUID after verifying it. Review any new trace for sensitive prompts before sharing.

## Residency and safety

- The physical total was 16,303 MiB. Driver overhead and other applications also consume physical VRAM.
- [NVML](https://docs.nvidia.com/deploy/nvml-api/620/api/group__nvmlDeviceQueries.html) and the CUDA driver are matched by device UUID. WSL reported substantially more free memory through CUDA than through NVML. The guard uses the lower free reading, capped by the initial free reading minus the model's device allocations, and reserves 10% of the larger total rounded upward. It also requires 128 MiB of headroom. It rejects invalid telemetry and stops on a change in total memory.
- The loader validates all 418 tensor layouts. It allocates scratch, the FP16 KV cache, and required weights before placing the 81 expert matrices. It reads bounded chunks sequentially. Each optional matrix must also leave a desktop allowance of one twelfth of total memory capped at 1,536 MiB. A matrix that exceeds this allowance is placed in pinned host RAM. The GPU dereferences that mapping and performs the math. The host handles storage, tokenization, scheduling and the selected token ID.
- Placement is decided at load time. The guard resamples during upload, at batch boundaries, at every layer in multi-token prefill, and every seven layers during single-token processing. Unsafe readings abort the session. It does not rebalance previously placed matrices mid-turn. A third-party allocation between samples cannot be prevented. Each automatic run took 1,804 memory samples. The lowest reading exceeded the reserve by 1,504.7 MiB. No external pressure generator was used.
- The tested model is 9,115,666,688 bytes. Its SHA-256 is `0e26a377746201374fb4be9c3d8c2824159357722762931f2a9d2c02cf8d71d2`. No model weights are included.
