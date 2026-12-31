# MiniCPM5 RX 580 benchmark

Four-turn comparisons on Windows, recorded 2026-12-31. The
standalone Polaris runner used a single AMD Radeon RX 580, Burn 0.22.1,
Rust 1.100.0, a release build with thin LTO, and MiniCPM5-15B-A2.5B
Q4_K_M in K-block BPK format. No competing memory allocation was injected.
No CPU backend was enabled. This is a short hardware result. It gives no
confidence interval, cold-cache guarantee, or result for another card.

| Saved run | Ready | First complete reply | Decode tokens/s | Exact replies |
|---|---:|---:|---:|---:|
| Portable Burn WGPU | 8.501 s | 34.210 s | 0.983 | 2/4 |
| Earlier native runner with Strata | 16.419 s | 17.374 s | 25.355 | reference |
| Standalone Burn Polaris | 8.323 s | 9.425 s | **25.423** | **4/4** |
| Combined `vulkan` build on RX 580 | 10.726 s | 11.753 s | **25.241** | **4/4** |

The combined release was pinned to the same second physical RX 580 by index
and UUID. Profile detection chose the native wave64 settings. All 21 original
shader modules matched the old release byte for byte. The 85 steps took
3.3674723 s. The driver and allocator checks reported the same opening floor,
minimum margin and 927 samples as the original native run, with zero sampled
breaches. No external pressure was applied. Ready time increased by 2.403 s
in this comparison. One observation per build cannot isolate the cause or
establish the significance of the 0.7% throughput difference.

The [original Polaris record](record.json) and [combined build record](vulkan-rx580.json)
are checked by the same verifier. All per-turn numbers below describe the
original Polaris record. The older WGPU and Strata figures are historical.
WGPU generated 111 steps and different text. No other GPU architecture was
benchmarked here. The hardware run measured profile detection on a pinned
card. Automatic ranking is covered separately by adapter tests.

| Turn | Language | New prompt tokens | Prefill (s) | Decode steps | Decode (s) |
|---|---|---:|---:|---:|---:|
| 1 | English | 27 | 1.058665 | 1 | 0.040378 |
| 2 | Arabic | 62 | 0.807784 | 6 | 0.216646 |
| 3 | English | 26 | 0.485941 | 29 | 1.278521 |
| 4 | Arabic | 64 | 0.748151 | 49 | 1.807863 |

Throughput is 85 decode steps / 3.343408 seconds. It excludes loading
and prompt processing. The decode timer includes detokenization.
Prefill produces the first token ID. Each emitted token advances the KV
cache by one step. First complete reply measures wall time from process
launch to the first full line on stdout, including startup and prefill.
There is no streaming first-token timing in this test.

## Memory and execution

- The cache ceiling was 5,400 MiB. Admission allowed 5,314,854,912 bytes
  across 2,798 of 4,320 slots. The mapped expert bank was 7,826 MiB.
- Opening available VRAM was 7,519,494,144 bytes. The 10% opening floor
  rounded up to 751,949,415 bytes. Minimum observed free VRAM was
  1,369,464,832 bytes and minimum accounted margin was 617,515,417 bytes.
- The allocator and session recorded 927 checks, with zero sampled breaches.
  The cache controller separately reported 95 checks including 85 decode checks.
  It made zero grow or shrink operations in this stable run. This record
  cannot establish what happens between samples or during an external spike.
- One graph recording, 85 replays and 1,853 expert promotions. Route count
  was (179 + 85) × 27 routed blocks × 16 experts = 114,048.

## Verify without inference

Run from the directory containing this README with Python 3.11 or newer.
The standard library is sufficient. These commands never launch the model.

```sh
python benchmark.py verify
python -m unittest -v test_benchmark
```

The verifier checks the four [prompts](prompts.txt), reply hash, token counts,
graph replays, routing, opening and final budgets, and cumulative sample counters.
The record contains selected stdout and stderr lines with elapsed seconds.
The host read both pipes concurrently, so lines on different streams can arrive
slightly out of order. Adapter identifiers, machine paths and process IDs are omitted.
The verifier checks the reported counters. Individual driver observations are
not present in the record.

## Reproduce on hardware

[Build the combined Vulkan runtime](../../README.md#automatic-vulkan-selection) or the native-only `polaris` feature. Close unrelated GPU
loads, verify the adapter and supply your own matching BPK. The command below
performs actual GPU inference. Use an absolute executable path and substitute
the verified Vulkan index and UUID. Hardware selection has no implicit default.

```sh
python benchmark.py run --exe /path/burn-fast-minicpm --model /path/model.bpk --index INDEX --uuid UUID
```

The harness hashes the BPK before timing, which can warm the file cache. It
sends the same four UTF-8 lines to one session followed by `/exit`. It prints
a new measurement without replacing the archived file. A different model or
response fails the comparison. Use the standalone CLI to explore other inputs.
The previous binaries and model are excluded from this repository.

| Artifact | SHA-256 |
|---|---|
| BPK, 9,115,666,688 bytes | `0e26a377746201374fb4be9c3d8c2824159357722762931f2a9d2c02cf8d71d2` |
| Original measured Windows executable | `84d54db8ec4badb6c9fe4855238a670c95ec789d84b2184e5792a24632e9d9c5` |
| Combined Vulkan Windows executable | `f319ef741d3eab8c705acb0cdb48b49998ca48bccc0ee4850d2712757a510677` |
| Four prompts normalized to LF | `fc44eebbbaa3b578499567b97d7d50c96673e21eeaa8babe44f7c61e75e6d621` |
| Native reference transcript | `f223b30f6d01bdceeb0c70b2b1c02f2802184a0517290ed25ada6f98630b7ee1` |

Reference framing uses the two bytes `> ` before the first reply and a line
feed followed by `> ` after every reply, including the last. No whitespace or
Unicode normalization is applied to reply text. The executable digest identifies
the measured build. A rebuild can have a different digest.

Uses RustingStrata by Vasyl Trefilov. See [licensing](../../NOTICE.md).
