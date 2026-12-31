//! Only packed bytes cross the host/device boundary. The GPU reads the K-blocks.
use crate::{format::*, gpu::Device, kernels as k, policy::MIB};
use anyhow::{Context, Result, ensure};
use burn_fast_minicpm_pack::StreamPack;
use burn_wgpu::CubeTensor;
use cubecl::server::Handle;

pub(crate) fn preflight(bytes: u64) -> Result<()> {
    ensure!(usize::BITS >= 64 && cfg!(target_endian = "little"), "64-bit little-endian host required");
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    let required = bytes.checked_add(3072 * MIB).context("host reservation overflow")?;
    ensure!(
        sys.available_memory() >= required,
        "insufficient physical memory for packed weights and 3 GiB host reserve"
    );
    #[cfg(windows)]
    {
        use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
        let mut status =
            MEMORYSTATUSEX { dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
        // SAFETY: initialized, correctly sized output buffer for this synchronous query.
        ensure!(
            unsafe { GlobalMemoryStatusEx(&mut status) } != 0 && status.ullAvailPageFile >= required,
            "insufficient Windows commit headroom"
        );
    }
    Ok(())
}
pub(crate) fn words(device: &Device, data: &[u32]) -> Handle {
    device.data(bytemuck::cast_slice(data))
}
pub(crate) struct Raw {
    bytes: Vec<u8>,
    stride: usize,
    pub kind: u32,
}
impl Raw {
    pub fn load(p: &StreamPack, name: &str, n: usize) -> Result<Self> {
        let dir = p.weights.get(name).context("missing validated weight")?;
        ensure!(n > 0 && dir.bytes.is_multiple_of(n), "tensor does not split exactly");
        let stride = dir.bytes / n;
        ensure!(stride > 0 && stride.is_multiple_of(4), "invalid packed stride");
        let mut bytes = Vec::new();
        bytes.try_reserve_exact(dir.bytes)?;
        p.chunks(name, |off, b| {
            ensure!(off == bytes.len() && off + b.len() <= dir.bytes, "invalid chunk");
            bytes.extend_from_slice(b);
            Ok(())
        })?;
        ensure!(bytes.len() == dir.bytes, "short tensor read");
        Ok(Self { bytes, stride, kind: dir.layout.ggml_type })
    }
    pub fn row(&self, id: usize) -> &[u8] {
        &self.bytes[id * self.stride..(id + 1) * self.stride]
    }
}
pub(crate) fn constant(g: &Device, p: &StreamPack, name: &str) -> Result<Handle> {
    Ok(g.data(&Raw::load(p, name, 1)?.bytes))
}
struct Part {
    buffer: Handle,
    info: Handle,
    groups: u32,
}
pub(crate) struct Mat {
    parts: Vec<Part>,
    rows: usize,
}
const PART: usize = 16 << 20;
fn part_rows(row: usize) -> usize {
    (PART / row).min(32768)
}
impl Mat {
    pub fn load(g: &Device, p: &StreamPack, name: &str) -> Result<Self> {
        let dims = &p.weights[name].layout.dims;
        let raw = Raw::load(p, name, 1)?;
        Self::upload(g, &raw, 0, dims[1] as usize, dims[0] as usize, false)
    }
    fn upload(g: &Device, raw: &Raw, index: usize, rows: usize, cols: usize, cache: bool) -> Result<Self> {
        let stride = raw.stride / rows;
        let limit = part_rows(stride);
        ensure!(limit > 0 && stride.is_multiple_of(4) && stride * rows == raw.stride, "invalid matrix stride");
        let mut parts = Vec::new();
        for (i, bytes) in raw.row(index).chunks(limit * stride).enumerate() {
            let buffer = if cache {
                let c = &g.client;
                c.memory_dedicated_allocation(bytes, |buf| c.create_from_slice(buf))
            } else {
                g.data(bytes)
            };
            let info = words(g, &[cols as u32, raw.kind, (i * limit) as u32]);
            parts.push(Part { buffer, info, groups: (bytes.len() / stride) as u32 });
            if rows > limit {
                g.barrier()?;
            }
        }
        Ok(Self { parts, rows })
    }
    pub fn apply(&self, g: &Device, x: &CubeTensor) -> CubeTensor {
        let y = g.tensor(self.rows);
        for part in &self.parts {
            g.dispatch(k::PROJECT, part.groups, &[&part.buffer, &x.handle, &y.handle, &part.info]);
        }
        y
    }
}
pub(crate) struct Feed {
    gate: Mat,
    up: Mat,
    down: Mat,
}
impl Feed {
    pub fn load(g: &Device, p: &StreamPack, i: usize) -> Result<Self> {
        let suffix = if i == 0 { "" } else { "_shexp" };
        let get = |s| Mat::load(g, p, &format!("blk.{i}.ffn_{s}{suffix}.weight"));
        Ok(Self { gate: get("gate")?, up: get("up")?, down: get("down")? })
    }
    pub fn apply(&self, g: &Device, x: &CubeTensor) -> CubeTensor {
        let gate = self.gate.apply(g, x);
        let up = self.up.apply(g, x);
        let y = g.tensor(self.gate.rows);
        g.dispatch(k::FFN, (self.gate.rows / 64) as u32, &[&gate.handle, &up.handle, &y.handle]);
        self.down.apply(g, &y)
    }
}
pub(crate) struct Bank {
    gate: Raw,
    up: Raw,
    down: Raw,
}
impl Bank {
    pub fn load(p: &StreamPack, i: usize) -> Result<Self> {
        let get = |s| Raw::load(p, &format!("blk.{i}.ffn_{s}_exps.weight"), EXPERTS);
        Ok(Self { gate: get("gate")?, up: get("up")?, down: get("down")? })
    }
    pub fn cost(&self) -> usize {
        // Charge alignment and small auxiliary buffers to every persistent copy.
        [self.gate.stride, self.up.stride, self.down.stride].into_iter().map(|n| n.next_multiple_of(65536) + 4096).sum()
    }
    pub fn stage(&self, g: &Device, index: usize, cache: bool) -> Result<Feed> {
        ensure!(index < EXPERTS, "invalid expert index");
        Ok(Feed {
            gate: Mat::upload(g, &self.gate, index, FF, D, cache)?,
            up: Mat::upload(g, &self.up, index, FF, D, cache)?,
            down: Mat::upload(g, &self.down, index, D, FF, cache)?,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_shards_cover_all_rows() {
        for rows in [EXPERTS, KV, DENSE, FF, Q, D, VOCAB] {
            for stride in [144 * 8, 210 * 8, D * 4, 210 * 32] {
                let size = part_rows(stride);
                assert!(size > 0 && size <= 65535 && size * stride <= PART);
                assert_eq!((0..rows).step_by(size).map(|i| size.min(rows - i)).sum::<usize>(), rows);
            }
        }
    }
}
