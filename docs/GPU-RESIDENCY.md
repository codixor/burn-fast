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

All quantities below use bytes on the selected dedicated heap. At session
open, record available bytes `F0` and usage `U0`. Missing or zero available
memory fails initialization. For each driver sample `F, U` and tracked
allocation total `A`, compute

```text
delta    = max(U - U0, 0)
capacity = saturating_add(F, delta)
reserve  = max(ceil(F0 / 10), ceil(capacity / 10))
charge   = max(delta, A)
room     = capacity - charge - reserve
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

## Local validation

    cargo test -p burn-fast-residency
    cargo check --no-default-features --features residency
