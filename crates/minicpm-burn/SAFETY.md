# MiniCPM5 memory safety audit

Scope: the MiniCPM5 K-block BPK runner derived from `f48ae10863e075eb15f0b2fe2a16c1eb71bbf3ff`.
The portable and native paths share host admission. The native path also accounts
for coherent mapped allocations separately from local VRAM. The historical
benchmarks predate these changes.

## Opt-in CUDA

The [CUDA runner](benchmarks/cuda/README.md#residency-and-safety) uses the same
protected checkpoint and host admission as Vulkan. It samples both CUDA and
NVML on the UUID-pinned device. For each allocation, the lower of current free
bytes and the opening allowance minus committed bytes must cover the request,
10% of total VRAM rounded up, and 128 MiB of extra headroom. Only expert banks
can spill to registered RAM. The upload buffer is reused only after stream
synchronization. Placement stays fixed during a session. Unsafe readings
stop the session, and a failed turn requires discarding it. No polling
scheme can prevent other processes from allocating between samples.

## Before a session

Use `Checkpoint::open_protected` in applications. The host-only CLI command
`burn-fast-minicpm MODEL.bpk preflight` uses the same entry point. It exits
with an error on refusal. It does not discover GPUs or read tensor payloads.
A passing check reads the directory and configuration and prints the weight
byte count. It releases its lease on exit. Chat repeats admission and holds
a lease through model lifetime. The benchmark wrapper checks this response
before opening the BPK for hashing. There is no automatic rerun on failure.

1. Resolve the existing file. Take a global named Windows session lease or,
   on other systems, an exclusive advisory lock on the same checkpoint.
   Existing unguarded programs do not participate in this protocol.
2. Check physical RAM and on Windows both process and system commit headroom.
   Require 6 GiB before reading the directory, then the validated packed
   weight size plus 6 GiB before starting a runtime.
3. On Windows, resolve the Windows directory, model, and every reported active
   pagefile to physical disks. Query each unique disk through read-only IOCTLs.
   Refuse ambiguous volumes, unreadable data, unknown buses and predicted
   ATA/SATA failures. NVMe critical warnings, exhausted wear and inadequate
   spare always stop the run. By default any media/data integrity error also
   stops the run. See the narrow Windows disk exception below.
4. Use protected open before device discovery. The lower-level
   `Checkpoint::open` remains available for metadata tools such as `inspect`
   and `tokens`. Constructing a model from that object still requires host
   admission. Direct library callers can independently create a device first.

Use a trusted, immutable local checkpoint. A health failure is a reason to stop
and protect data. A lower cache cap does not reduce the mandatory mapped bank
size. Non-Windows hosts have no Windows commit or disk-health checks.

## Historical errors on the Windows NVMe

The optional local file beside the executable replaces its extension with
`.nvme-baseline`. Keep it private to that installation. It contains a single
line `<64 hex digits>:<positive decimal count>`. The hex digits are the
SHA-256 of the ASCII-trimmed storage descriptor product ID and serial,
each terminated by a zero byte. Only use a count independently observed
to be unchanged over time. Burn never creates or updates that reference.

A matching Windows NVMe with exactly that count emits a warning. This
also covers its pagefile on the same physical disk. The model must be on
a separate disk. Other NVMe disks require zero errors. Identity changes,
a count increase or reset, invalid metadata, and unreadable SMART data
all stop admission or the next guarded check. The historical count can
still indicate damage. A stable count does not prove data integrity.

The baseline is read once per session. Remove it to restore strict checks
on the next launch. Without it the original storage policy applies.

## Allocation and execution

| Resource | Enforcement |
|---|---|
| Host allocations | Keep 5 GiB beyond the requested bytes. Recheck physical and Windows commit limits during loading and active generation. The portable path uses fallible exact host reservations. |
| Windows storage | Recheck at the next guarded boundary after five seconds, or one second with a Windows NVMe baseline. No idle polling thread. |
| Native mapped RAM | Choose one coherent non-local heap. Reject local BAR mappings. Check total bank and embedding demand, then driver-sized allocations, including staging. Charge before allocation, verify after mapping, and release on drop even on error. |
| Native VRAM | Preserve the [dynamic reserve](../../docs/GPU-RESIDENCY.md#polaris-live-budget). Charge actual buffer requirements, including padding. Check the cap and headroom again before publishing a page. |
| Optional replicas | RX 580 ceiling of 3,072 MiB, including automatic selection. Smaller caps and zero are respected. Portable WGPU limits retained tensor bytes and separately observes allocator reservations. |
| Queue safety | Synchronize each bank. Before removing published pages, join transfers, drain the queues and check recording state. Update address tables and fence again before retirement. Unpublished allocations may roll back without affecting live pages. |
| Failure | Reject an invalid or failed session. In native code a failed fence wait aborts the process to avoid recycling potentially live memory. No retry on another adapter or CPU inference fallback. |

Native shader preparation finishes before weight loading. The pack reader
retains the original 4 MiB sequential read boundary. Private mapped storage
is initialized before creating a Rust byte slice. Fill and upload callbacks
check headroom during the stream. The native controller checks again at
prompt boundaries, between prefill chunks and on each decode step. Portable
checks run at token and layer boundaries.

The mapped heap reserve is computed independently. Let B0 and U0 be the
opening budget and usage, B and U the current values, and R the sum of
outstanding driver allocation sizes. Budgets are capped by heap size.

```text
floor = ceil(max(B0 - U0, B - U0) / 10)
room  = B - U0 - floor - max(R, max(U - U0, 0))
```

Unknown budgets and negative room stop the run. Delayed driver reporting
cannot hide the application's retained charges. The 10% reserves are sampled
policies. A driver or another process can change available memory between
samples. These checks cannot reserve physical memory with the OS or guarantee
system stability.

## Reproduce the offline audit

From this crate, with dependencies and the shader compilation tools already
installed, run the following commands individually. They do not execute a
shader or load model weights. The explicit Windows test uses the current
test executable as a path on the build volume. On a refused drive it checks
that protected open returns the storage error before attempting BPK parsing.

```sh
cargo test --locked --offline --features vulkan --lib --quiet -- safety::windows::tests::windows_storage_report --ignored --exact --nocapture --test-threads=1
cargo clippy --locked --offline --all-targets --features vulkan --quiet -- -D warnings
cargo test --locked --offline --features vulkan --lib --quiet -- safety:: polaris::memory:: polaris::residency::interleaves_every_expert polaris::residency::bounded_replica_updates polaris::device::scratch_capacity_is_bounded polaris::engine::tests::dynamic_reserve polaris::engine::tests::retirement_requires_idle polaris::engine::tests::reject_stale polaris::device::reserve_rounds polaris::device::budget_accounts policy::tests:: polaris::residency::rapid_budget polaris::residency::archived_pressure polaris::residency::second_cut polaris::residency::burst_margin polaris::residency::growth_requires polaris::residency::full_external polaris::residency::reserve_includes polaris::residency::replica_sizes --test-threads=1
cargo check --offline --locked --no-default-features --all-targets --quiet
cargo check --offline --locked --no-default-features --features polaris --all-targets --quiet
cargo check --offline --locked --all-targets --quiet
cargo fmt --all -- --check
python -B -m unittest discover -s benchmarks/rx580 -p test_benchmark.py
```

The Windows storage test is ignored by default and is run separately above.
The Python suite uses archived records and mocked process calls. This audit
does not establish hardware stability, output parity, startup time or speed.
