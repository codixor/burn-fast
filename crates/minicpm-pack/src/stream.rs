//! Bounded reader for a single immutable Burnpack. No payload memory mapping.
//! Reads and validates the header, tensor ranges and typed settings up front.
//! Only the requested upload chunk is live while streaming weights.
use super::*;
use std::{
    cell::RefCell,
    fs::File,
    io::{Read, Seek, SeekFrom},
};

const CHUNK: usize = 4 << 20;
#[derive(Deserialize)]
struct Directory {
    metadata: BTreeMap<String, String>,
    tensors: BTreeMap<String, Entry>,
}
#[derive(Deserialize)]
struct Entry {
    dtype: DType,
    shape: Vec<u64>,
    data_offsets: (u64, u64),
}
pub struct StreamWeight {
    pub layout: Layout,
    offset: u64,
    pub bytes: usize,
}
pub struct StreamPack<R = File> {
    pub config: Vec<u8>,
    pub weights: BTreeMap<String, StreamWeight>,
    reader: RefCell<R>,
    buffer: RefCell<Vec<u8>>,
}
impl StreamPack<File> {
    pub fn open(path: &Path) -> Result<Self> {
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1); // FILE_SHARE_READ only, throughout validation and upload.
        }
        Self::read(options.open(path).with_context(|| format!("open {}", path.display()))?)
    }
}
impl<R: Read + Seek> StreamPack<R> {
    pub fn read(mut input: R) -> Result<Self> {
        let file_len = input.seek(SeekFrom::End(0))?;
        input.rewind()?;
        let mut header = [0; burn_pack::HEADER_SIZE];
        input.read_exact(&mut header)?;
        let h = burn_pack::Header::from_bytes(&header)?;
        ensure!(
            h.version == burn_pack::FORMAT_VERSION && h.metadata_size <= burn_pack::MAX_METADATA_SIZE,
            "unsupported BPK header"
        );
        let base = burn_pack::aligned_data_section_start(h.metadata_size as usize) as u64;
        ensure!(base <= file_len, "truncated BPK directory");
        let mut data = vec![0; h.metadata_size as usize];
        input.read_exact(&mut data)?;
        let mut cursor = data.as_slice();
        let dir: Directory =
            ciborium::de::from_reader_with_recursion_limit(&mut cursor, burn_pack::MAX_CBOR_RECURSION_DEPTH)?;
        ensure!(cursor.is_empty() && dir.tensors.len() <= burn_pack::MAX_TENSOR_COUNT, "invalid BPK directory");
        ensure!(
            dir.metadata.get("format").map(String::as_str) == Some(SCHEMA)
                && dir.metadata.get("architecture").map(String::as_str) == Some("minicpm5_moe"),
            "wrong Burnpack format"
        );
        let mut layouts: BTreeMap<String, Layout> =
            serde_json::from_str(dir.metadata.get("layouts").context("missing layouts")?)?;
        let mut weights = BTreeMap::new();
        let mut ranges = Vec::new();
        let mut settings = None;
        for (name, e) in dir.tensors {
            let (a, b) = e.data_offsets;
            let offset = base.checked_add(a).context("BPK offset overflow")?;
            let end = base.checked_add(b).context("BPK end overflow")?;
            ensure!(
                offset < end && end <= file_len && offset % burn_pack::TENSOR_ALIGNMENT == 0,
                "bad tensor range {name}"
            );
            let bytes = usize::try_from(end - offset)?;
            ranges.push((offset, end));
            if name == METADATA {
                ensure!(e.dtype == DType::U8 && e.shape == [bytes as u64] && bytes <= 32 << 20, "invalid settings");
                settings = Some((offset, bytes));
                continue;
            }
            let layout = layouts.remove(&name).with_context(|| format!("missing layout {name}"))?;
            let (ty, shape, len) = layout.storage()?;
            ensure!(
                e.dtype == ty
                    && e.shape.iter().copied().eq(shape.iter().map(|&x| x as u64))
                    && bytes == len
                    && bytes <= burn_pack::MAX_TENSOR_SIZE,
                "storage mismatch {name}"
            );
            weights.insert(name, StreamWeight { layout, offset, bytes });
        }
        ranges.sort_unstable();
        ensure!(ranges.windows(2).all(|w| w[0].1 <= w[1].0), "overlapping BPK tensors");
        ensure!(layouts.is_empty() && !weights.is_empty(), "incomplete BPK index");
        let (offset, len) = settings.context("missing settings")?;
        let mut config = vec![0; len];
        input.seek(SeekFrom::Start(offset))?;
        input.read_exact(&mut config)?;
        Ok(Self { config, weights, reader: RefCell::new(input), buffer: RefCell::new(vec![0; CHUNK]) })
    }

    /// Read a validated tensor directly into a caller-owned, exact-size buffer.
    /// Uses the same exclusive reader as chunks, with no simultaneous file IO.
    pub fn read_into(&self, name: &str, dst: &mut [u8]) -> Result<()> {
        let w = self.weights.get(name).with_context(|| format!("missing weight {name}"))?;
        ensure!(dst.len() == w.bytes, "destination size mismatch for {name}");
        let mut file = self.reader.try_borrow_mut()?;
        file.seek(SeekFrom::Start(w.offset))?;
        file.read_exact(dst).with_context(|| format!("BPK read {name} at {}", w.offset))
    }

    /// Stop on the first failed read or failed upload. The same file handle and
    /// scratch buffer serve every tensor, so simultaneous reads cannot fan out.
    pub fn chunks(&self, name: &str, mut upload: impl FnMut(usize, &[u8]) -> Result<()>) -> Result<()> {
        let mut scratch = self.buffer.try_borrow_mut()?;
        self.chunks_into(name, &mut scratch, &mut upload)
    }

    /// Use bounded, caller-owned DMA scratch. The callback must finish
    /// consuming the slice before it returns and allows the next file read.
    pub fn chunks_into(
        &self,
        name: &str,
        scratch: &mut [u8],
        mut upload: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<()> {
        ensure!(!scratch.is_empty(), "empty BPK staging buffer");
        let w = self.weights.get(name).with_context(|| format!("missing weight {name}"))?;
        let mut file = self.reader.try_borrow_mut()?;
        file.seek(SeekFrom::Start(w.offset))?;
        let step = scratch.len();
        for offset in (0..w.bytes).step_by(step) {
            let part = &mut scratch[..step.min(w.bytes - offset)];
            file.read_exact(part).with_context(|| format!("BPK read {name} at {}", w.offset + offset as u64))?;
            upload(offset, part)?;
        }
        Ok(())
    }
}
