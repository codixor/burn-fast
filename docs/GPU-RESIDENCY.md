# GPU expert residency

Enable the optional `residency` feature for `burn_fast::residency`. Engines
that already own a GPU backend can depend directly on `crates/residency`,
which has no dependencies, model evaluator or device driver bindings.

## Contract

* Size a slot for one complete expert including alignment. Call `capacities`
  after subtracting all other allocations and the device safety reserve.
* Keep immutable, GPU-readable home buffers alive for every expert. Allocate
  stable GPU address tables and size device pages at fenced boundaries.
  Each layer has a `Layer` policy with as many slots as its capacity. Drain
  outstanding transfers before calling `resize`. Restore evicted addresses
  before releasing a page.
* Count real routes on the GPU. At a synchronization boundary call `prepare`
  with the histogram since the last update and a transfer limit. Each transfer
  invalidates its old slot owner. Point every eviction back to its home before
  any new reader can run and wait for old readers before overwriting a slot.
* Submit copies from homes into slots. In-flight experts still read from home.
  Join the transfer timeline before calling `publish` and exposing new addresses.
  On failure drain pending copies, keep both sets in RAM and call `cancel`,
  or quarantine the whole cache. Do not recycle storage while work is pending.

The policy uses decayed integer counts and a hysteresis threshold. Storage
and math belong to the consuming backend. See the [Polaris cache](../crates/minicpm-burn/src/polaris/residency.rs)
for a complete implementation. This policy crate has no model execution code.

## Polaris live budget

Use the reported process budget on the chosen local heap of **each** adapter.
Read [VK_EXT_memory_budget](https://docs.vulkan.org/refpages/latest/refpages/source/VK_EXT_memory_budget.html)
for both the budget and process usage. Physical heap size is only a sanity
ceiling on the report. Missing or zero budget stops the session. In bytes,
let B0 and U0 be the opening budget and usage, B and U the live values,
and A the application's retained allocations including driver padding.

```text
reserve  = max(ceil(B0 / 10), ceil(B / 10))
charge   = max(U, U0 + A)
room     = B - charge - reserve
```

`room` is signed. The opening floor cannot fall as the session fills VRAM.
Counting retained allocations covers a lagging usage report. The allocator
rechecks live headroom against the actual Vulkan allocation size and releases
a failed tentative reservation. Vulkan budget values are estimates. Other
processes can consume memory between checks.

The cache cap is an upper bound in addition to the reserve. The controller
uses a 608 MiB target above the floor (96 MiB workspace plus 512 MiB burst
allowance). Below 576 MiB it sheds pages towards the target. Each page has
up to eight expert slots. Growth requires four stable observations over at
least 300 ms and honors a 650 ms cooldown after pressure. Growth is skipped
on a falling sample. Immutable home addresses remain valid for the entire
session. If mandatory buffers cannot fit after shedding replicas, end the
session. A fatal fence failure aborts the process to avoid recycling live
Vulkan storage. Applications requiring process isolation should run the CLI
in a supervised worker.

Uses RustingStrata by Vasyl Trefilov. See [licensing](../crates/minicpm-burn/NOTICE.md).

## Opt-in two-stage MiniCPM5

Use `dual-chat auto` to select two compatible discrete native adapters, or
specify both pins manually. `chat auto` stays on one card. `dual-plan`
previews the pair without reading tensors. It uses the same automatic
selector and mapped-heap rules as the live path. Vulkan loader indices
may change. On Windows a valid adapter LUID identifies the primary display
so it is excluded from the larger stage. Unknown display roles use available
headroom and stable UUID ordering. Manual pins take priority.

The first pin is the secondary GPU. The second pin is the main GPU. Each has its
own Vulkan device, process budget, retained-byte ledger, KV and cache.
There is one checkpoint lease and one host budget check for the complete
model. A single process loads the two stages sequentially. No second copy
of the expert banks is created in RAM.

The planner counts the validated BPK tensor sizes. The secondary owns the
embedding and a contiguous prefix. The main GPU owns the suffix, final norm
and output. The closest feasible whole-layer boundary leaves at most 40%
of weight bytes on the main GPU. Each stage must fit its fixed tensors, KV,
metadata and workspace in its own budget. Each mapped heap must admit its
assigned home bytes. If no safe plan is found, opening fails.

The separate optional cache limit is partitioned 3 to 2, rounded down to
bytes. Current RX 580 guards bound the two ceilings at 3072 and 2048 MiB.
Hot replicas can be fewer on either card. Idle headroom cannot be borrowed
from the peer. Shrinking discards copies while retaining the mapped originals.
The scheduler promotes frequently selected experts independently on each card.

For every prompt chunk or decode token, the first stage completes, then a
fenced CPU memory copy relays raw FP32 hidden-state bits into the second
stage. A row is 8192 bytes, a full 64-row chunk is 512 KiB. Neither weights
nor GPU pointers travel through this bridge. Generation stays sequential.
The split describes ownership, with no implied utilization or throughput
guarantee. Both stages check their own routes and sampled reserve on finish.

## Automatic GPU selection

The [MiniCPM5 selector](../crates/minicpm-burn/src/vulkan.rs) ranks eligible
devices using the local heap budget after subtracting the opening reserve.
A 64-bit application must keep the user-supplied cache ceiling separate from
the driver's available bytes. Both implementations retain the opening 10%
floor and raise it with capacity. A smaller later budget never lowers that
opening floor. A mapped BAR is never added to a dedicated heap.

The native path charges padded allocation sizes. The portable path uses
the larger of its fixed plus replica estimate and the WGPU allocator's
reserved bytes. It checks the driver again at layer boundaries and shutdown.
On integrated devices startup also budgets for RAM-backed weights and
disables long-lived copies of those experts. A missing budget, ambiguous
heap or unsupported hardware causes an error. Sampling provides no protection
against an external allocation that arrives between samples.

## Local validation

    cargo test -p burn-fast-residency
    cargo check --no-default-features --features residency
