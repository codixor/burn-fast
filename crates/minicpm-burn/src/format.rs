use anyhow::{Context, Result, bail, ensure};
use burn_fast_minicpm_pack::StreamPack;
use serde::Deserialize;
use std::{collections::BTreeMap, path::Path};

pub(crate) const D: usize = 2048;
pub(crate) const VOCAB: usize = 130560;
pub(crate) const LAYERS: usize = 28;
pub(crate) const EXPERTS: usize = 160;
pub(crate) const TOP: usize = 16;
pub(crate) const FF: usize = 512;
pub(crate) const KV: usize = 256;
pub(crate) const Q: usize = 4096;
pub(crate) const DENSE: usize = 8192;

#[derive(Debug, Clone)]
pub struct Details {
    pub name: String,
    pub tensors: usize,
    pub weight_bytes: u64,
    pub expert_bytes: u64,
    pub norm_epsilon: f32,
    pub rope_base: f32,
    pub expert_scale: f32,
}
pub struct Checkpoint {
    #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
    path: std::path::PathBuf,
    #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
    pub(crate) guard: Option<crate::safety::Guard>,
    #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
    pub(crate) pack: StreamPack,
    pub(crate) info: Details,
    pub(crate) text: crate::Chat,
}
// Tagged scalar values serialized by the K-block v1 exporter.
#[derive(Deserialize)]
pub(crate) enum Field {
    Str(String),
    U32(u32),
    I32(i32),
    Bool(bool),
    F32(f32),
    Arr(Vec<Field>),
}
pub(crate) type Fields = BTreeMap<String, Field>;
impl Field {
    pub fn string(&self) -> Result<&str> {
        if let Self::Str(s) = self { Ok(s) } else { bail!("expected text in BPK") }
    }
    pub fn uint(&self) -> Result<u32> {
        match self {
            Self::U32(i) => Ok(*i),
            Self::I32(i) if *i >= 0 => Ok(*i as u32),
            _ => bail!("expected unsigned integer in BPK"),
        }
    }
    pub fn list(&self) -> Result<&[Self]> {
        if let Self::Arr(a) = self { Ok(a) } else { bail!("expected list in BPK") }
    }
}
pub(crate) fn field<'a>(meta: &'a Fields, key: &str) -> Result<&'a Field> {
    meta.get(key).with_context(|| format!("missing BPK field {key}"))
}
pub(crate) fn spec(mut check: impl FnMut(String, Vec<u64>, bool) -> Result<()>) -> Result<()> {
    let shape = |r: usize, c: usize| vec![c as u64, r as u64];
    check("token_embd.weight".into(), shape(VOCAB, D), false)?;
    check("output_norm.weight".into(), vec![D as u64], true)?;
    check("output.weight".into(), shape(VOCAB, D), false)?;
    for i in 0..LAYERS {
        for norm in ["attn_norm", "ffn_norm"] {
            check(format!("blk.{i}.{norm}.weight"), vec![D as u64], true)?;
        }
        for (s, r, c) in [("q", Q, D), ("gate", Q, D), ("k", KV, D), ("v", KV, D), ("output", D, Q)] {
            check(format!("blk.{i}.attn_{s}.weight"), shape(r, c), false)?;
        }
        let (suffix, w) = if i == 0 { ("", DENSE) } else { ("_shexp", FF) };
        for (s, r, c) in [("up", w, D), ("gate", w, D), ("down", D, w)] {
            check(format!("blk.{i}.ffn_{s}{suffix}.weight"), shape(r, c), false)?;
            if i > 0 {
                let mut dims = shape(r, c);
                dims.push(EXPERTS as u64);
                check(format!("blk.{i}.ffn_{s}_exps.weight"), dims, false)?;
            }
        }
        if i > 0 {
            check(format!("blk.{i}.ffn_gate_inp.weight"), shape(EXPERTS, D), true)?;
            check(format!("blk.{i}.exp_probs_b.bias"), vec![EXPERTS as u64], true)?;
        }
    }
    Ok(())
}
impl Checkpoint {
    /// Validate the directory and tokenizer without reading weights or opening a GPU.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().canonicalize().context("resolve BPK file")?;
        let pack = StreamPack::open(&path)?;
        let mut bytes = pack.config.as_slice();
        let meta: Fields = ciborium::de::from_reader_with_recursion_limit(&mut bytes, 16)?;
        ensure!(
            bytes.is_empty() && field(&meta, "general.architecture")?.string()? == "minicpm5_moe",
            "unexpected configuration"
        );
        for (key, want) in [
            ("block_count", LAYERS),
            ("embedding_length", D),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("rope.dimension_count", 128),
            ("expert_count", EXPERTS),
            ("expert_used_count", TOP),
            ("expert_feed_forward_length", FF),
            ("expert_gating_func", 2),
            ("leading_dense_block_count", 1),
            ("expert_shared_count", 1),
            ("feed_forward_length", DENSE),
        ] {
            ensure!(field(&meta, &format!("minicpm5_moe.{key}"))?.uint()? as usize == want, "incompatible {key}");
        }
        ensure!(
            matches!(field(&meta, "minicpm5_moe.expert_weights_norm")?, Field::Bool(true)),
            "unsupported expert normalization"
        );
        ensure!(field(&meta, "minicpm5_moe.context_length")?.uint()? >= 2048, "context too short");
        ensure!(!meta.keys().any(|s| s.starts_with("prism.hadamard.")), "rotated K-blocks are unsupported");
        if let Some(flags) = meta.get("minicpm5_moe.attention.rope_pattern") {
            let flags = flags.list()?;
            ensure!(
                flags.len() == LAYERS
                    && flags.iter().all(|v| matches!(v, Field::Bool(true) | Field::U32(1) | Field::I32(1))),
                "partial RoPE unsupported"
            );
        }
        let scalar = |name: &str| -> Result<f32> {
            match field(&meta, &format!("minicpm5_moe.{name}"))? {
                Field::F32(x) if x.is_finite() && *x > 0.0 => Ok(*x),
                _ => bail!("invalid {name}"),
            }
        };
        let mut count = 0;
        let mut total = 0u64;
        let mut experts = 0u64;
        spec(|name, shape, fp| {
            let w = pack.weights.get(&name).with_context(|| format!("missing {name}"))?;
            ensure!(
                w.layout.dims == shape
                    && if fp { w.layout.ggml_type == 0 } else { matches!(w.layout.ggml_type, 12 | 14) },
                "invalid tensor {name}"
            );
            count += 1;
            total += w.bytes as u64;
            if shape.len() == 3 {
                experts += w.bytes as u64;
            }
            Ok(())
        })?;
        ensure!(count == pack.weights.len(), "unexpected tensors in checkpoint");
        let info = Details {
            name: field(&meta, "general.name")?.string()?.to_owned(),
            tensors: count,
            weight_bytes: total,
            expert_bytes: experts,
            norm_epsilon: scalar("attention.layer_norm_rms_epsilon")?,
            rope_base: scalar("rope.freq_base")?,
            expert_scale: scalar("expert_weights_scale")?,
        };
        let text = crate::Chat::from_fields(&meta)?;
        Ok(Self {
            #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
            pack,
            #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
            path,
            #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
            guard: None,
            info,
            text,
        })
    }
    /// Check storage before even reading the directory. Runtime entry points
    /// recheck headroom with the exact validated weight count.
    #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
    pub fn open_protected(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().canonicalize().context("resolve BPK file")?;
        let guard = crate::safety::Guard::acquire(&path, 0)?;
        let mut checkpoint = Self::open(&path)?;
        ensure!(checkpoint.path == path, "checkpoint path changed during preflight");
        guard.check_start(checkpoint.info.weight_bytes)?;
        checkpoint.guard = Some(guard);
        Ok(checkpoint)
    }
    /// Reserve the session and validate the host before adapter discovery. Idempotent.
    /// Runtime entry points also require this check for library callers.
    #[cfg(any(feature = "gpu", feature = "polaris", feature = "cuda"))]
    pub(crate) fn protect(mut self) -> Result<Self> {
        if let Some(guard) = &self.guard {
            guard.check_start(self.info.weight_bytes)?;
        } else {
            self.guard = Some(crate::safety::Guard::acquire(&self.path, self.info.weight_bytes)?);
        }
        Ok(self)
    }
    pub fn details(&self) -> &Details {
        &self.info
    }
    pub fn tokenizer(&self) -> &crate::Chat {
        &self.text
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn required_weights_are_unique() {
        let mut all = std::collections::BTreeSet::new();
        let mut expert = 0;
        spec(|n, d, _| {
            assert!(all.insert(n));
            if d.len() == 3 {
                expert += 1;
                assert_eq!(d[2], 160)
            }
            Ok(())
        })
        .unwrap();
        assert_eq!((all.len(), expert), (418, 81));
    }
    #[test]
    fn rejects_wrong_field_types() {
        assert!(Field::I32(-4).uint().is_err());
        assert!(Field::Bool(true).list().is_err());
    }
}
