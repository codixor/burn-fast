//! Two pinned devices, one contiguous cut, no replicated model or cross-device pointers.
mod auto;
use super::{
    device::pin,
    residency::{L, replica_budget},
    transformer::KV_BYTES,
};
use crate::vulkan::{Adapter, Profile};
use anyhow::{Context, Result, ensure};
pub(crate) use auto::automatic;
pub use auto::{DualPlan, PlannedStage};
use std::ops::Range;

pub(super) fn pins(secondary: (usize, &str), main: (usize, &str)) -> Result<()> {
    pin(secondary.0, secondary.1)?;
    pin(main.0, main.1)?;
    ensure!(
        secondary.0 != main.0 && !secondary.1.eq_ignore_ascii_case(main.1),
        "dual mode requires distinct Vulkan indices and UUIDs"
    );
    Ok(())
}

pub(super) fn compatible(a: &Adapter, b: &Adapter) -> Result<()> {
    ensure!(
        !a.integrated
            && !b.integrated
            && a.profile != Profile::Portable
            && a.vendor_id == b.vendor_id
            && a.profile == b.profile
            && a.subgroup_size == b.subgroup_size
            && a.shader_fp64 == b.shader_fp64,
        "dual mode requires matching native discrete GPU profiles"
    );
    Ok(())
}

// Only the *ceiling* is shared by ratio. Pressure can lower either card's
// residence independently. Never spend another adapter's unused share.
pub(super) fn caps(total: usize, rx580: bool) -> [usize; 2] {
    let per_card = crate::safety::cache_limit(u64::MAX, rx580) as usize;
    let unit = (total / 5).min(per_card / 3);
    [3 * unit, 2 * unit]
}

#[derive(Clone, Copy, Default, Debug)]
struct Block {
    local: usize,
    mapped: usize,
    bank: usize,
    largest: usize,
}

#[derive(Clone, Debug)]
pub(super) struct Stage {
    pub blocks: Range<usize>,
    pub weights: usize,
    pub mapped: usize,
    pub fixed: usize,
    pub largest: usize,
}

fn stage(blocks: Range<usize>, rows: &[Block]) -> Result<Stage> {
    let mut mapped = 0usize;
    let mut weights = 0usize;
    let mut largest = 0;
    for b in &rows[blocks.clone()] {
        mapped = mapped.checked_add(b.mapped).context("mapping overflow")?;
        weights = weights.checked_add(b.local).and_then(|v| v.checked_add(b.mapped)).context("weight overflow")?;
        largest = largest.max(b.largest).max(b.bank);
    }
    let fixed = (weights - mapped).checked_add(blocks.len() * KV_BYTES + (32 << 20)).context("workspace overflow")?;
    Ok(Stage { blocks, weights, mapped, fixed, largest })
}

// Parse only validated tensor metadata. Treat the embedding as part of block
// zero and the final normalization and output as part of the last block.
pub(super) fn plan<'a>(
    entries: impl Iterator<Item = (&'a str, usize)>,
    limits: [(usize, u64); 2],
) -> Result<[Stage; 2]> {
    let mut rows = [Block::default(); L + 1];
    for (name, bytes) in entries {
        let (i, home) = match name {
            "token_embd.weight" => (0, true),
            "output_norm.weight" | "output.weight" => (L, false),
            _ => {
                let (idx, leaf) =
                    name.strip_prefix("blk.").and_then(|v| v.split_once('.')).context("unassigned weight")?;
                (idx.parse::<usize>()?, leaf.ends_with("_exps.weight"))
            }
        };
        let row = rows.get_mut(i).context("block index out of range")?;
        row.largest = row.largest.max(bytes);
        if home && i > 0 {
            row.bank = row.bank.checked_add(bytes).context("bank overflow")?;
        }
        let sum = if home { &mut row.mapped } else { &mut row.local };
        *sum = sum.checked_add(bytes).context("block size overflow")?;
    }
    ensure!(rows.iter().all(|r| r.local > 0 && r.mapped > 0), "incomplete layer metadata");
    let total = stage(0..L + 1, &rows)?.weights;
    // Whole layers only. Prefer the first feasible cut with at most 40% on
    // the display card. Never oversubscribe it to compensate for a busy peer.
    for cut in 2..=L {
        let pair = [stage(0..cut, &rows)?, stage(cut..L + 1, &rows)?];
        if pair[1].weights as u128 * 5 > total as u128 * 2 {
            continue;
        }
        if pair
            .iter()
            .zip(limits)
            .all(|(s, (room, max_alloc))| s.fixed <= replica_budget(room) && s.largest as u64 <= max_alloc)
        {
            return Ok(pair);
        }
    }
    anyhow::bail!("no safe 60/40 layer cut within the two reported process budgets and allocation limits")
}

#[cfg(test)]
mod tests {
    use super::*;
    const A: &str = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa";
    const B: &str = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb";
    #[test]
    fn pins_are_explicit_and_unique() {
        assert!(pins((1, A), (0, B)).is_ok());
        assert!(pins((1, A), (1, B)).is_err());
        assert!(pins((1, A), (0, &A.to_ascii_uppercase())).is_err());
        assert!(pins((1, A), (0, "")).is_err());
    }
    #[test]
    fn ratio_cannot_raise_a_card_limit() {
        assert_eq!(caps(usize::MAX, true), [3072 << 20, 2048 << 20]);
        assert_eq!(caps(0, true), [0, 0]);
        for n in [1, 5, 301, 2048 << 20, usize::MAX] {
            let [a, b] = caps(n, false);
            assert_eq!(a / 3 * 2, b);
            assert!(a + b <= n && n - a - b < 5);
        }
    }
    pub(super) fn fixture() -> Vec<(String, usize)> {
        let mut v = vec![("token_embd.weight".to_owned(), 90), ("output.weight".to_owned(), 5)];
        for i in 0..=L {
            v.push((format!("blk.{i}.attn_norm.weight"), if i == L { 5 } else { 10 }));
            if i > 0 {
                for k in ["gate", "up", "down"] {
                    v.push((format!("blk.{i}.ffn_{k}_exps.weight"), 30));
                }
            }
        }
        v
    }
    #[test]
    fn weights_and_banks_belong_to_exactly_one_stage() {
        let mut f = fixture();
        let calc = |f: &[(String, usize)]| plan(f.iter().map(|(k, v)| (k.as_str(), *v)), [(2 << 30, 1000); 2]);
        let [a, b] = calc(&f).unwrap();
        assert_eq!((a.blocks, b.blocks), (0..17, 17..28));
        assert_eq!((a.weights, b.weights, a.mapped + b.mapped), (1700, 1100, 28 * 90));
        f[1].1 += 300;
        assert_eq!(calc(&f).unwrap()[0].blocks, 0..19);
        f.push(("bad".into(), 30));
        assert!(calc(&f).is_err());
    }
    #[test]
    fn no_pooling_or_unmapped_fallback() {
        let f = fixture();
        let calc = |lim| plan(f.iter().map(|(k, v)| (k.as_str(), *v)), lim);
        let ok = (2 << 30, 1000);
        for low in [(0, 1000), (32 << 20, 1000), (2 << 30, 89)] {
            assert!(calc([ok, low]).is_err());
            assert!(calc([low, ok]).is_err());
        }
    }
    #[test]
    fn complete_minicpm_layout_fits_without_payload_or_a_driver() {
        // Use the same 418 names and shapes as Checkpoint::open. Byte
        // counts are synthetic packed Q4_K/Q6_K widths, never model data.
        let mut entries = Vec::new();
        crate::format::spec(|key, dims, fp| {
            let n = dims.iter().product::<u64>() as usize;
            let bytes = if fp {
                n * 4
            } else if key.ends_with("down_exps.weight") || key == "output.weight" {
                n / 256 * 210
            } else {
                n / 256 * 144
            };
            entries.push((key, bytes));
            Ok(())
        })
        .unwrap();
        assert_eq!(entries.len(), 418);
        let limits = [(6_660_000_000, 1 << 30), (5_900_000_000, 1 << 30)];
        let [a, b] = plan(entries.iter().map(|(k, w)| (k.as_str(), *w)), limits).unwrap();
        let weight_bytes = entries.iter().map(|(_, w)| w).sum::<usize>();
        let homes = entries
            .iter()
            .filter(|(k, _)| k.ends_with("_exps.weight") || k == "token_embd.weight")
            .map(|(_, w)| w)
            .sum::<usize>();
        assert_eq!(a.weights + b.weights, weight_bytes);
        assert_eq!(a.mapped + b.mapped, homes);
        assert!(a.weights * 5 >= weight_bytes * 3 && b.weights * 5 <= weight_bytes * 2);
        assert_eq!(a.blocks.end, b.blocks.start);
        assert_eq!(a.blocks.chain(b.blocks).collect::<Vec<_>>(), (0..28).collect::<Vec<_>>());
    }
    pub(super) fn card() -> Adapter {
        Adapter {
            index: 1,
            uuid: A.to_owned(),
            name: "test".into(),
            integrated: false,
            profile: Profile::Rx580,
            vendor_id: 0x1002,
            rx580: true,
            process_budget_bytes: 7_400_000_000,
            free_bytes: 7_200_000_000,
            opening_reserve_bytes: 740_000_000,
            subgroup_size: Some(64),
            shader_fp64: true,
            max_native_buffer: Some(1 << 30),
            dedicated_transfer: false,
            portable_reason: None,
        }
    }
    #[test]
    fn reject_portable_integrated_and_mismatched_pairs() {
        let a = card();
        let b = Adapter { index: 0, uuid: B.to_owned(), ..a.clone() };
        assert!(compatible(&a, &b).is_ok());
        for bad in [
            Adapter { integrated: true, ..b.clone() },
            Adapter { vendor_id: 0x10de, ..b.clone() },
            Adapter { profile: Profile::Portable, ..b.clone() },
            Adapter { subgroup_size: Some(32), ..b.clone() },
            Adapter { shader_fp64: false, ..b.clone() },
        ] {
            assert!(compatible(&a, &bad).is_err());
        }
    }
}
