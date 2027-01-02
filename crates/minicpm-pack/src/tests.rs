use super::*;
fn input(name: &str, t: u32, dims: &[u64], offset: usize, len: usize) -> Input {
    Input { name: name.into(), layout: Layout { ggml_type: t, dims: dims.to_vec() }, offset, len }
}
fn sample() -> Vec<u8> {
    let mut raw: Vec<u8> = (0..(144 * 160 + 210 + 8)).map(|x| (x % 251) as u8).collect();
    raw[144 * 160..144 * 160 + 210].fill(83);
    let weights = vec![
        input("blk.1.ffn_gate_exps.weight", 12, &[256, 1, 160], 0, 144 * 160),
        input("output", 14, &[256, 1], 144 * 160, 210),
        input("norm", 0, &[2], 144 * 160 + 210, 8),
    ];
    plan(raw, vec![1, 2, 3], weights).unwrap().into_bytes().unwrap().to_vec()
}
#[test]
fn burn_reads_precise_storage_and_expert_offsets() {
    let data = sample();
    let base = data.as_ptr() as usize;
    let reader = Reader::from_bytes(Bytes::from_bytes_vec(data.clone())).unwrap();
    assert_eq!(reader.tensor_names().len(), 4);
    assert_eq!(reader.tensor_data("output").unwrap(), vec![83; 210]);
    let p = Pack::open(data).unwrap();
    assert_eq!(p.config, [1, 2, 3]);
    assert_eq!(p.weights["output"].data.shape().to_vec(), [1, 1, 210]);
    assert_eq!(p.weights["norm"].data.dtype(), DType::F32);
    let b = &p.weights["blk.1.ffn_gate_exps.weight"];
    assert_eq!(b.data.as_bytes().as_ptr() as usize, base + b.offset);
    for i in 0..160 {
        let x = p.expert(1, i, "gate").unwrap();
        assert_eq!(x.as_bytes().as_ptr(), b.data.as_bytes()[i * 144..].as_ptr());
        assert_eq!(x.as_bytes()[0], ((i * 144) % 251) as u8);
    }
    assert!(p.expert(1, 160, "gate").is_err());
    assert!(p.expert(1, 0, "down").is_err());
    assert!(p.expert(0, 0, "gate").is_err());
    assert!(p.expert(1, 0, "other").is_err());
}
#[test]
fn refuses_incorrect_ranges_types_and_dimensions() {
    for t in [
        input("a", 12, &[255], 0, 144),
        input("a", 14, &[256], 0, 144),
        input("a", 12, &[256], 1, 144),
        input("a", 0, &[0], 0, 0),
        input("a", 42, &[256], 0, 144),
        input("a", 0, &[1], usize::MAX, 4),
        input("a", 0, &[1 << 24, 1 << 24, 1 << 24], 0, 4),
    ] {
        assert!(plan(vec![0; 144], vec![1], vec![t]).is_err());
    }
}
#[test]
fn refuses_malformed_or_foreign_burnpacks() {
    let data = sample();
    for n in [0, 1, 9, 10, 30, data.len() / 2, data.len() - 1] {
        assert!(Pack::open(data[..n].to_vec()).is_err());
    }
    let foreign = Writer::new(vec![Tensor::new("x".into(), DType::U8, vec![1], None, Bytes::from_bytes_vec(vec![7]))])
        .into_bytes()
        .unwrap();
    assert!(Pack::open(foreign.to_vec()).is_err());
}
#[test]
fn duplicates_and_reserved_config_are_rejected() {
    let i = || input("x", 0, &[4], 0, 16);
    assert!(plan(vec![0; 16], vec![1], vec![i(), i()]).is_err());
    assert!(plan(vec![0; 16], vec![1], vec![input(METADATA, 0, &[4], 0, 16)]).is_err());
}

#[test]
fn stream_validates_and_reads_exact_weights_with_bounded_chunks() {
    use std::io::Cursor;
    let bytes = sample();
    let normal = Pack::open(bytes.clone()).unwrap();
    let stream = StreamPack::read(Cursor::new(&bytes)).unwrap();
    assert_eq!(stream.config, normal.config);
    for (name, t) in normal.weights {
        let mut data = Vec::new();
        stream
            .chunks(&name, |off, part| {
                assert_eq!(off, data.len());
                data.extend_from_slice(part);
                Ok(())
            })
            .unwrap();
        assert_eq!(data, t.data.as_bytes());
        let mut buf = vec![0; data.len()];
        stream.read_into(&name, &mut buf).unwrap();
        assert_eq!(buf, data);
        assert!(stream.read_into(&name, &mut buf[1..]).is_err());
        assert!(stream.chunks_into(&name, &mut [], |_, _| Ok(())).is_err());
        let mut rebuilt = Vec::new();
        stream
            .chunks_into(&name, &mut [0; 7], |off, part| {
                assert_eq!(off, rebuilt.len());
                rebuilt.extend_from_slice(part);
                Ok(())
            })
            .unwrap();
        assert_eq!(rebuilt, data);
    }
    assert!(StreamPack::read(Cursor::new(&bytes[..bytes.len() / 2])).is_err());
    assert!(stream.chunks("missing", |_, _| Ok(())).is_err());
    let n = (4 << 20) + 16;
    let raw = vec![31; n];
    let data = plan(raw, vec![9], vec![input("block", 0, &[(n / 4) as u64], 0, n)]).unwrap().into_bytes().unwrap();
    let reader = StreamPack::read(Cursor::new(&data[..])).unwrap();
    let mut ranges = Vec::new();
    reader
        .chunks("block", |off, x| {
            assert!(x.iter().all(|&v| v == 31));
            ranges.push((off, x.len()));
            Ok(())
        })
        .unwrap();
    assert_eq!(ranges, [(0, 4 << 20), (4 << 20, 16)]);
    let mut calls = 0;
    assert!(
        reader
            .chunks("block", |_, _| {
                calls += 1;
                anyhow::bail!("stop")
            })
            .is_err()
    );
    assert_eq!(calls, 1);
}

#[test]
fn failed_payload_read_never_publishes_partial_chunk() {
    use std::{
        cell::Cell,
        io::{self, Cursor, Read, Seek, SeekFrom},
        rc::Rc,
    };
    struct Fault {
        bytes: Cursor<Vec<u8>>,
        left: Rc<Cell<usize>>,
    }
    impl Seek for Fault {
        fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
            self.bytes.seek(pos)
        }
    }
    impl Read for Fault {
        fn read(&mut self, dst: &mut [u8]) -> io::Result<usize> {
            let count = dst.len().min(self.left.get());
            if count == 0 {
                return Err(io::Error::other("simulated read failure"));
            }
            let n = self.bytes.read(&mut dst[..count])?;
            self.left.set(self.left.get() - n);
            Ok(n)
        }
    }
    let left = Rc::new(Cell::new(usize::MAX));
    let stream = StreamPack::read(Fault { bytes: Cursor::new(sample()), left: left.clone() }).unwrap();
    let name = stream.weights.keys().next().unwrap();
    left.set(1);
    let result = stream.chunks(name, |_, _| panic!("published partial weight data")).unwrap_err();
    assert!(format!("{result:#}").contains("simulated read failure"));
    let mut dst = vec![0; stream.weights[name].bytes];
    left.set(1);
    let result = stream.read_into(name, &mut dst).unwrap_err();
    assert!(format!("{result:#}").contains("simulated read failure"));
    left.set(1);
    let result = stream.chunks_into(name, &mut dst, |_, _| panic!("published partial DMA data")).unwrap_err();
    assert!(format!("{result:#}").contains("simulated read failure"));
}
