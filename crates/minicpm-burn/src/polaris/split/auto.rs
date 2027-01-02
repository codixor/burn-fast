//! Pair selection runs only on explicit opt-in. No logical devices or tensor reads.
use super::{Stage, caps, compatible, pins, plan};
use crate::{
    Checkpoint,
    vulkan::{Adapter, Inventory, discover},
};
use anyhow::{Context, Result};
use std::{cmp::Reverse, collections::HashMap, ops::Range};

/// A metadata-only estimate. Live device admission is authoritative.
#[derive(Clone, Debug)]
pub struct PlannedStage {
    pub adapter: Adapter,
    pub primary_display: Option<bool>,
    pub blocks: Range<usize>,
    pub weight_bytes: usize,
    pub mapped_bytes: usize,
    pub cache_ceiling_bytes: usize,
}

/// Two contiguous stages in execution order. The main stage owns the output.
#[derive(Clone, Debug)]
pub struct DualPlan {
    pub secondary: PlannedStage,
    pub main: PlannedStage,
}

#[derive(Clone, Copy)]
struct Extra {
    luid: Option<[u8; 8]>,
    mapped_room: u64,
}

// Vulkan loader indices are unrelated to Windows display numbering.
#[cfg(windows)]
fn primary_display() -> Option<[u8; 8]> {
    use windows_sys::{
        Wdk::Graphics::Direct3D::{
            D3DKMT_CLOSEADAPTER, D3DKMT_OPENADAPTERFROMGDIDISPLAYNAME, D3DKMTCloseAdapter,
            D3DKMTOpenAdapterFromGdiDisplayName,
        },
        Win32::Graphics::Gdi::{DISPLAY_DEVICE_PRIMARY_DEVICE, DISPLAY_DEVICEW, EnumDisplayDevicesW},
    };
    let mut display = DISPLAY_DEVICEW { cb: size_of::<DISPLAY_DEVICEW>() as u32, ..Default::default() };
    for i in 0..256 {
        // SAFETY: caller owns the correctly sized output. Null selects display adapters.
        if unsafe { EnumDisplayDevicesW(std::ptr::null(), i, &mut display, 0) } == 0 {
            break;
        }
        if display.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE == 0 {
            continue;
        }
        let mut query = D3DKMT_OPENADAPTERFROMGDIDISPLAYNAME { DeviceName: display.DeviceName, ..Default::default() };
        // SAFETY: Windows supplied the fixed-width display name. Close our adapter
        // handle immediately after a successful query, including on unknown IDs.
        unsafe {
            if D3DKMTOpenAdapterFromGdiDisplayName(&mut query) < 0 {
                return None;
            }
            D3DKMTCloseAdapter(&D3DKMT_CLOSEADAPTER { hAdapter: query.hAdapter });
        }
        let id = query.AdapterLuid;
        let bits = ((id.HighPart as u64) << 32) | u64::from(id.LowPart);
        return (bits != 0).then_some(bits.to_le_bytes());
    }
    None
}

#[cfg(not(windows))]
fn primary_display() -> Option<[u8; 8]> {
    None
}

pub(crate) fn automatic(ckpt: &Checkpoint, total: usize) -> Result<(Inventory, DualPlan)> {
    let primary = primary_display();
    let mut info = HashMap::new();
    let inventory = discover(|p| {
        if let Some(mapped_room) = p.mapped_room {
            info.insert(p.card.index, Extra { luid: p.luid, mapped_room });
        }
    })?;
    let entries = ckpt.pack.weights.iter().map(|(name, w)| (name.as_str(), w.bytes));
    let pair = choose(&inventory, &info, primary, entries, total)?;
    Ok((inventory, pair))
}

fn choose<'a>(
    inventory: &Inventory,
    info: &HashMap<usize, Extra>,
    primary: Option<[u8; 8]>,
    entries: impl Iterator<Item = (&'a str, usize)> + Clone,
    total: usize,
) -> Result<DualPlan> {
    let mut best = None;
    // Enumerate both orders. A larger card may be unable to hold a bank,
    // and the smaller stage needs space for the output projection.
    for a in &inventory.adapters {
        let Some(x) = info.get(&a.index) else { continue };
        let first_display = x.luid.zip(primary).map(|(l, p)| l == p);
        if first_display == Some(true) {
            continue;
        }
        for b in &inventory.adapters {
            let Some(y) = info.get(&b.index) else { continue };
            if pins((a.index, &a.uuid), (b.index, &b.uuid)).is_err()
                || compatible(a, b).is_err()
                || (x.luid.is_some() && x.luid == y.luid)
            {
                continue;
            }
            let Some((left, right)) = limits(a).zip(limits(b)) else { continue };
            let Ok([head, tail]) = plan(entries.clone(), [left, right]) else { continue };
            if head.mapped as u64 > x.mapped_room || tail.mapped as u64 > y.mapped_room {
                continue;
            }
            let last_display = y.luid.zip(primary).map(|(l, p)| l == p);
            // Prefer a known non-display lead and a pair off the desktop.
            // Rank by usable bytes, then stable identity, never loader order.
            let rank = (
                first_display.is_none(),
                last_display == Some(true),
                Reverse(left.0),
                Reverse(right.0),
                &a.uuid,
                &b.uuid,
            );
            if best.as_ref().is_some_and(|(prev, _)| *prev <= rank) {
                continue;
            }
            let [first_cap, last_cap] = caps(total, a.rx580 || b.rx580);
            let describe = |adapter: &Adapter, primary_display, stage: Stage, cache_ceiling_bytes| PlannedStage {
                adapter: adapter.clone(),
                primary_display,
                blocks: stage.blocks,
                weight_bytes: stage.weights,
                mapped_bytes: stage.mapped,
                cache_ceiling_bytes,
            };
            best = Some((
                rank,
                DualPlan {
                    secondary: describe(a, first_display, head, first_cap),
                    main: describe(b, last_display, tail, last_cap),
                },
            ));
        }
    }
    best.map(|(_, pair)| pair).with_context(|| {
        format!(
            "no safe automatic 60/40 pair among {} adapters. Check native profiles, UUIDs, \
             display role, VRAM and mapped RAM budgets. Skipped: {:?}",
            inventory.adapters.len(),
            inventory.skipped
        )
    })
}

fn limits(card: &Adapter) -> Option<(usize, u64)> {
    let reserve = card.opening_reserve_bytes.max(card.process_budget_bytes.div_ceil(10));
    let room = card.free_bytes.min(card.process_budget_bytes).checked_sub(reserve)?;
    Some((room.try_into().ok()?, card.max_native_buffer?))
}

#[cfg(test)]
mod tests {
    use super::super::tests::{card, fixture};
    use super::*;

    fn pair(index: usize) -> Adapter {
        Adapter { index, uuid: format!("{:032x}", index + 1), ..card() }
    }
    fn setup(ids: &[usize]) -> (Inventory, HashMap<usize, Extra>) {
        let cards = ids.iter().copied().map(pair).collect();
        let data = ids.iter().map(|&i| (i, Extra { luid: Some([(i + 1) as u8; 8]), mapped_room: 10000 })).collect();
        (Inventory { adapters: cards, skipped: vec![] }, data)
    }
    fn pick(inv: &Inventory, data: &HashMap<usize, Extra>, display: Option<[u8; 8]>) -> Result<DualPlan> {
        let rows = fixture();
        choose(inv, data, display, rows.iter().map(|(k, v)| (k.as_str(), *v)), 5120 << 20)
    }
    #[test]
    fn primary_never_leads_even_when_larger_and_indices_are_sparse() {
        let (mut inv, data) = setup(&[0, 6]);
        inv.adapters[1].free_bytes -= 1 << 30;
        let r = pick(&inv, &data, Some([1; 8])).unwrap();
        assert_eq!((r.secondary.adapter.index, r.main.adapter.index), (6, 0));
        assert_eq!((r.secondary.primary_display, r.main.primary_display), (Some(false), Some(true)));
        assert_eq!((r.secondary.blocks, r.main.blocks), (0..17, 17..28));
        assert_eq!((r.secondary.cache_ceiling_bytes, r.main.cache_ceiling_bytes), (3072 << 20, 2048 << 20));
        inv.adapters[1].free_bytes = inv.adapters[1].opening_reserve_bytes;
        assert!(pick(&inv, &data, Some([1; 8])).is_err());
    }
    #[test]
    fn one_card_duplicate_ids_and_driver_aliases_do_not_form_a_pair() {
        let (one, x) = setup(&[1]);
        assert!(pick(&one, &x, None).is_err());
        let (mut inv, mut data) = setup(&[1, 2]);
        inv.adapters[1].uuid = inv.adapters[0].uuid.clone();
        assert!(pick(&inv, &data, None).is_err());
        inv.adapters[1] = pair(2);
        data.get_mut(&2).unwrap().luid = data[&1].luid;
        assert!(pick(&inv, &data, None).is_err());
    }
    #[test]
    fn considers_all_pairs_without_using_incompatible_or_unfunded_cards() {
        let (mut inv, mut data) = setup(&[0, 1, 2, 3, 4, 5, 6, 7]);
        inv.adapters[0].integrated = true;
        inv.adapters[1].profile = crate::vulkan::Profile::Portable;
        inv.adapters[2].vendor_id = 1;
        inv.adapters[3].max_native_buffer = Some(89);
        inv.adapters[4].free_bytes = inv.adapters[4].opening_reserve_bytes + 1;
        data.get_mut(&5).unwrap().mapped_room = 1;
        inv.adapters[6].free_bytes -= 1 << 30;
        let r = pick(&inv, &data, None).unwrap();
        assert_eq!((r.secondary.adapter.index, r.main.adapter.index), (7, 6));
        data.remove(&6);
        assert!(pick(&inv, &data, None).is_err());
    }
    #[test]
    fn equal_room_uses_uuid_and_prefers_idle_cards_over_the_primary() {
        let (mut inv, data) = setup(&[5, 0, 3]);
        for _ in 0..2 {
            let r = pick(&inv, &data, Some([1; 8])).unwrap();
            assert_eq!((r.secondary.adapter.index, r.main.adapter.index), (3, 5));
            let r = pick(&inv, &data, None).unwrap();
            assert_eq!((r.secondary.adapter.index, r.main.adapter.index), (0, 3));
            inv.adapters.reverse();
        }
    }
    #[test]
    fn reserve_uses_the_whole_process_budget_and_rounds_up() {
        let mut a = card();
        a.opening_reserve_bytes = 0;
        a.process_budget_bytes = 1001;
        a.free_bytes = 900;
        assert_eq!(limits(&a).unwrap().0, 799);
        a.opening_reserve_bytes = 201;
        assert_eq!(limits(&a).unwrap().0, 699);
    }
}
