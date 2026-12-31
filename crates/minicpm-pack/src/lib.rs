//! Lossless MiniCPM5 Burnpack. Packed weights are [.., blocks, bytes_per_block]
//! U8 tensors. Never reinterpret them as Burn's symmetric INT4 representation.
#![forbid(unsafe_code)]
use anyhow::{Context, Result, bail, ensure};
use burn_pack::{Bytes, DType, Reader, Tensor, Writer};
use burn_std::{AllocationProperty, TensorData};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, path::Path};

mod stream;
pub use stream::{StreamPack, StreamWeight};

const SCHEMA: &str = "minicpm5_moe/kblocks-v1";
const METADATA: &str = "strata.model_config_cbor";
pub fn is_pack(data: &[u8]) -> bool {
    data.starts_with(&burn_pack::MAGIC_NUMBER.to_le_bytes())
}
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct Layout {
    /// Fastest axis first. The Burn shape itself uses row-major order.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
}
impl Layout {
    fn storage(&self) -> Result<(DType, Vec<usize>, usize)> {
        ensure!((1..=3).contains(&self.dims.len()), "bad tensor rank");
        let mut shape = self.dims.iter().rev().map(|&d| usize::try_from(d)).collect::<Result<Vec<_>, _>>()?;
        ensure!(shape.iter().all(|&d| d > 0 && d <= 1 << 24), "invalid tensor dimension");
        let (dtype, size) = match self.ggml_type {
            0 => (DType::F32, 4),
            12 | 14 => {
                let cols = shape.pop().unwrap();
                ensure!(cols % 256 == 0, "incomplete K block");
                shape.extend([cols / 256, if self.ggml_type == 12 { 144 } else { 210 }]);
                (DType::U8, 1)
            }
            id => bail!("unsupported GGML type {id}"),
        };
        let len = shape.iter().try_fold(size as usize, |n, &d| n.checked_mul(d)).context("tensor length overflow")?;
        Ok((dtype, shape, len))
    }
}

pub struct Input {
    pub name: String,
    pub layout: Layout,
    pub offset: usize,
    pub len: usize,
}

/// Shared backing stays alive through every mapped tensor view and the write.
fn backing(owner: impl AsRef<[u8]> + Send + 'static) -> Bytes {
    Bytes::from_shared(bytes::Bytes::from_owner(owner), AllocationProperty::File)
}
fn plan(owner: impl AsRef<[u8]> + Send + 'static, config: Vec<u8>, weights: Vec<Input>) -> Result<Writer> {
    ensure!(!config.is_empty() && config.len() <= 32 << 20, "bad config size");
    ensure!(!weights.is_empty(), "no weights");
    let src = backing(owner).shared();
    let mut layouts = BTreeMap::new();
    let mut tensors =
        vec![Tensor::new(METADATA.into(), DType::U8, vec![config.len()], None, Bytes::from_bytes_vec(config))];
    for w in weights {
        let (dtype, shape, len) = w.layout.storage().with_context(|| w.name.clone())?;
        ensure!(w.len == len && w.name != METADATA && !w.name.is_empty(), "bad input {}", w.name);
        let end = w.offset.checked_add(len).context("input offset overflow")?;
        let b = src.view(w.offset, end).map_err(|_| anyhow::anyhow!("input range invalid for {}", w.name))?;
        ensure!(layouts.insert(w.name.clone(), w.layout).is_none(), "duplicate {}", w.name);
        tensors.push(Tensor::new(w.name, dtype, shape, None, b));
    }
    Ok(Writer::new(tensors)
        .with_metadata("format", SCHEMA)
        .with_metadata("layouts", &serde_json::to_string(&layouts)?)
        .with_metadata("architecture", "minicpm5_moe")
        .with_metadata("producer", "burn-fast-minicpm-pack")
        .overwrite(false)
        .auto_extension(false))
}

pub fn write(
    path: &Path,
    owner: impl AsRef<[u8]> + Send + 'static,
    config: Vec<u8>,
    weights: Vec<Input>,
) -> Result<()> {
    ensure!(path.extension().and_then(|e| e.to_str()) == Some("bpk"), "output must end in .bpk");
    plan(owner, config, weights)?.write_to_file(path)?;
    Ok(())
}

pub struct Weight {
    pub layout: Layout,
    pub data: TensorData,
    /// Absolute byte offset in the supplied mapping.
    pub offset: usize,
}
pub struct Pack {
    pub config: Vec<u8>,
    pub weights: BTreeMap<String, Weight>,
    pub first_weight: usize,
}

impl Pack {
    /// Pass an immutable owner, e.g. a shared mmap. Verify all Burn views still
    /// reference that exact map before returning offsets for the Vulkan backend.
    pub fn open(owner: impl AsRef<[u8]> + Send + 'static) -> Result<Self> {
        let raw = backing(owner);
        let (base, limit) = (raw.as_ptr() as usize, raw.len());
        let reader = Reader::from_bytes(raw)?;
        let meta = reader.metadata();
        ensure!(
            meta.get("format").map(String::as_str) == Some(SCHEMA)
                && meta.get("architecture").map(String::as_str) == Some("minicpm5_moe"),
            "wrong Burnpack format"
        );
        let mut layouts: BTreeMap<String, Layout> =
            serde_json::from_str(meta.get("layouts").context("missing weight layouts")?)?;
        ensure!(!layouts.is_empty(), "empty model");
        let mut config = None;
        let mut weights = BTreeMap::new();
        let mut ranges = Vec::new();
        let mut first_weight = limit;
        for tensor in reader.into_tensors()? {
            let (name, dtype, shape, _, bytes) = tensor.into_parts()?;
            let offset = (bytes.as_ptr() as usize).checked_sub(base).context("detached Burn view")?;
            let end = offset.checked_add(bytes.len()).context("weight offset overflow")?;
            ensure!(end <= limit && offset % 256 == 0, "bad tensor range {name}");
            ranges.push((offset, end));
            if name == METADATA {
                ensure!(
                    dtype == DType::U8 && shape.to_vec() == [bytes.len()] && (1..=32 << 20).contains(&bytes.len()),
                    "invalid metadata"
                );
                config = Some(bytes.to_vec());
                continue;
            }
            let layout = layouts.remove(&name).with_context(|| format!("missing layout {name}"))?;
            let (d, s, n) = layout.storage()?;
            ensure!(dtype == d && shape.to_vec() == s && bytes.len() == n, "storage mismatch {name}");
            let data = TensorData::try_from_bytes(bytes, shape, dtype)?;
            ensure!(data.as_bytes().as_ptr() as usize == base + offset, "copied tensor {name}");
            weights.insert(name, Weight { layout, data, offset });
            first_weight = first_weight.min(offset);
        }
        ranges.sort_unstable();
        ensure!(ranges.windows(2).all(|x| x[0].1 <= x[1].0), "overlapping BPK tensors");
        ensure!(layouts.is_empty(), "missing Burn tensor");
        Ok(Self { config: config.context("missing config")?, weights, first_weight })
    }

    /// Slice a single routed projection without decoding or copying it.
    pub fn expert(&self, layer: usize, expert: usize, projection: &str) -> Result<TensorData> {
        ensure!(
            (1..=27).contains(&layer) && expert < 160 && matches!(projection, "gate" | "up" | "down"),
            "invalid expert"
        );
        let name = format!("blk.{layer}.ffn_{projection}_exps.weight");
        let w = self.weights.get(&name).with_context(|| name.clone())?;
        let shape = w.data.shape().to_vec();
        ensure!(shape.len() == 4 && shape[0] == 160, "unexpected expert bank {name}");
        let stride = w.data.bytes().len() / 160;
        let b = w
            .data
            .bytes()
            .view(expert * stride, (expert + 1) * stride)
            .map_err(|_| anyhow::anyhow!("expert view unavailable"))?;
        Ok(TensorData::try_from_bytes(b, shape[1..].to_vec(), DType::U8)?)
    }
}

#[cfg(test)]
mod tests;
