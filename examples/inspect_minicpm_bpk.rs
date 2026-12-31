//! Independent compatibility check using Burn's regular file store, with no model backend.
use burn_store::{BurnpackStore, ModuleStore};
use std::error::Error;

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args_os().nth(1).ok_or("pass a MiniCPM5 BPK path")?;
    let mut store = BurnpackStore::from_file(path).auto_extension(false);
    let index = store.get_all_tensors()?;
    if index.len() != 419 || !index.contains_key("strata.model_config_cbor") {
        return Err("expected one config and 418 weight tensors".into());
    }
    let mut bytes = 0u64;
    let mut projections = 0;
    for (name, t) in index {
        if name.contains("_exps.weight") {
            let s = t.shape.to_vec();
            if s.len() != 4 || s[0] != 160 || !matches!(s[3], 144 | 210) {
                return Err(format!("unexpected packed bank shape at {name}").into());
            }
            projections += s[0];
        }
        if name != "strata.model_config_cbor" {
            bytes += t.byte_len() as u64;
        }
    }
    if projections != 12960 || bytes != 9110733696 {
        return Err("unexpected projection count or model size".into());
    }
    // Force file-backed reads near both ends as well as the small floating-point bias.
    for k in ["strata.model_config_cbor", "blk.1.exp_probs_b.bias", "blk.27.ffn_norm.weight"] {
        let t = index.get(k).ok_or_else(|| format!("missing {k}"))?;
        let b = t.to_bytes()?;
        if b.is_empty() || b.iter().all(|&v| v == 0) {
            return Err(format!("empty tensor {k}").into());
        }
        println!("{k}: {:?} {:?}, {} bytes", t.dtype, t.shape, b.len());
    }
    println!(
        "BurnpackStore verified {} entries, {projections} expert projections and {bytes} weight bytes",
        index.len()
    );
    Ok(())
}
