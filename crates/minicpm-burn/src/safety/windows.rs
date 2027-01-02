//! Read-only Windows preflight. No external scripts, drive letters or model names baked in.
use super::Available;
use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeSet,
    ffi::{OsStr, OsString, c_void},
    fs::{File, OpenOptions},
    io,
    mem::{offset_of, size_of},
    os::windows::{
        ffi::{OsStrExt, OsStringExt},
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
    },
    path::{Path, PathBuf},
    ptr,
    sync::Mutex,
    time::{Duration, Instant},
};
use windows_sys::Win32::{
    Foundation::{ERROR_ALREADY_EXISTS, GetLastError},
    Storage::{
        FileSystem::*,
        Nvme::{NVME_HEALTH_INFO_LOG, NVME_LOG_PAGE_HEALTH_INFO},
    },
    System::{IO::DeviceIoControl, Ioctl::*, ProcessStatus::*, SystemInformation::*, Threading::CreateMutexW},
};

fn wide(s: &OsStr) -> Vec<u16> {
    s.encode_wide().chain([0]).collect()
}

pub(super) fn lease() -> Result<OwnedHandle> {
    // Object existence, not mutex ownership, is the lease. Handles close even on abort.
    let name = wide(OsStr::new(r"Global\Codixor.BurnFast.MiniCPM5.Session.1"));
    // SAFETY: terminated name, default security, no inherited handles.
    let h = unsafe { CreateMutexW(ptr::null(), 0, name.as_ptr()) };
    if h.is_null() {
        return Err(io::Error::last_os_error()).context("MiniCPM session lock");
    }
    // SAFETY: inspect last error immediately and take ownership of this new handle only.
    let (exists, handle) = unsafe { (GetLastError() == ERROR_ALREADY_EXISTS, OwnedHandle::from_raw_handle(h)) };
    ensure!(!exists, "another protected MiniCPM session is active");
    Ok(handle)
}

pub(super) fn available() -> Result<Available> {
    let mut s = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    let mut p = PERFORMANCE_INFORMATION::default();
    // SAFETY: both outputs are initialized and sized for these synchronous calls.
    ensure!(
        unsafe {
            GlobalMemoryStatusEx(&mut s) != 0
                && K32GetPerformanceInfo(&mut p, size_of::<PERFORMANCE_INFORMATION>() as u32) != 0
        },
        "Windows memory counters unavailable"
    );
    ensure!(p.PageSize > 0, "invalid commit page size");
    let bytes = |pages: usize| pages.checked_mul(p.PageSize).context("memory counter overflow").map(|v| v as u64);
    Ok(Available {
        physical: s.ullAvailPhys.min(bytes(p.PhysicalAvailable)?),
        process_commit: s.ullAvailPageFile,
        system_commit: bytes(p.CommitLimit.checked_sub(p.CommitTotal).context("Windows commit exhausted")?)?,
    })
}

#[derive(Default)]
struct PageFiles {
    paths: Vec<OsString>,
    invalid: bool,
}

// Enumerator success alone is insufficient if a callback ended enumeration early.
// The callback never retains a pointer into Windows-owned storage.
unsafe extern "system" fn collect(ctx: *mut c_void, _: *mut ENUM_PAGE_FILE_INFORMATION, name: *const u16) -> i32 {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: the caller provides an exclusive, live PageFiles for the entire call.
    let files = unsafe { &mut *ctx.cast::<PageFiles>() };
    if name.is_null() {
        files.invalid = true;
        return 0;
    }
    let mut n = 0;
    // SAFETY: the OS owns this NUL-terminated PCWSTR for the call.
    unsafe {
        while n < 32768 && *name.add(n) != 0 {
            n += 1;
        }
        if n == 0 || n == 32768 {
            files.invalid = true;
            return 0;
        }
        files.paths.push(OsString::from_wide(std::slice::from_raw_parts(name, n)));
    }
    1
}

fn volume(path: &OsStr) -> Result<OsString> {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\Device\HarddiskVolume") {
        let id = rest.split('\\').next().unwrap_or_default();
        ensure!(!id.is_empty() && id.bytes().all(|v| v.is_ascii_digit()), "unrecognized pagefile volume");
        return Ok(format!(r"\\?\GLOBALROOT\Device\HarddiskVolume{id}").into());
    }
    let path = if let Some(dos) = raw.strip_prefix(r"\??\") { wide(OsStr::new(dos)) } else { wide(path) };
    let mut mount = vec![0u16; 32768];
    let mut guid = [0u16; 128];
    // SAFETY: all inputs are terminated and output lengths are measured in UTF-16 units.
    let ok = unsafe {
        GetVolumePathNameW(path.as_ptr(), mount.as_mut_ptr(), mount.len() as u32) != 0
            && GetVolumeNameForVolumeMountPointW(mount.as_ptr(), guid.as_mut_ptr(), guid.len() as u32) != 0
    };
    if !ok {
        return Err(io::Error::last_os_error()).context("cannot resolve local storage volume");
    }
    let n = guid.iter().position(|v| *v == 0).context("invalid volume name")?;
    ensure!(n > 1 && guid[n - 1] == 92, "invalid local volume");
    Ok(OsString::from_wide(&guid[..n - 1]))
}

fn open(path: impl AsRef<Path>) -> Result<File> {
    Ok(OpenOptions::new().read(true).access_mode(0).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE).open(path)?)
}

fn ioctl(handle: &File, op: u32, input: &[u8], out: &mut [u8]) -> Result<usize> {
    let mut written = 0;
    let src = if input.is_empty() { ptr::null() } else { input.as_ptr().cast() };
    // SAFETY: zero-access read-only query handles, separate bounded buffers and synchronous IO.
    let ok = unsafe {
        DeviceIoControl(
            handle.as_raw_handle(),
            op,
            src,
            input.len().try_into()?,
            out.as_mut_ptr().cast(),
            out.len().try_into()?,
            &mut written,
            ptr::null_mut(),
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error().into());
    }
    ensure!(written as usize <= out.len(), "invalid storage response size");
    Ok(written as usize)
}

fn word(buf: &[u8], off: usize) -> Result<u32> {
    Ok(u32::from_le_bytes(buf.get(off..off + 4).context("truncated storage descriptor")?.try_into()?))
}
fn disk_number(vol: OsString) -> Result<u32> {
    let mut data = [0; size_of::<VOLUME_DISK_EXTENTS>()];
    let n = ioctl(&open(vol)?, IOCTL_VOLUME_GET_VOLUME_DISK_EXTENTS, &[], &mut data)?;
    ensure!(n == data.len() && word(&data, 0)? == 1, "cannot verify multi-extent volume");
    word(&data, offset_of!(VOLUME_DISK_EXTENTS, Extents) + offset_of!(DISK_EXTENT, DiskNumber))
}

const PROTOCOL: usize = offset_of!(STORAGE_PROTOCOL_DATA_DESCRIPTOR, ProtocolSpecificData);
const DESCRIPTOR: usize = size_of::<STORAGE_PROTOCOL_DATA_DESCRIPTOR>();
const LOG: usize = 512;
/// Optional, operator-supplied, immutable per-session reference. Never learn a
/// baseline from the current reading or advance it on subsequent launches.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Baseline {
    fingerprint: [u8; 32],
    errors: u128,
}

impl Baseline {
    fn parse(s: &str) -> Result<Self> {
        let (id, value) = s.trim().split_once(':').context("expected device fingerprint and media count")?;
        ensure!(id.len() == 64 && id.bytes().all(|b| b.is_ascii_hexdigit()), "invalid disk fingerprint");
        let mut fingerprint = [0; 32];
        for (i, byte) in fingerprint.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&id[2 * i..2 * i + 2], 16)?;
        }
        let errors = value.parse::<u128>().context("invalid NVMe error baseline")?;
        ensure!(errors > 0 && errors < u128::MAX, "invalid historical media count");
        Ok(Self { fingerprint, errors })
    }

    fn load() -> Result<Option<Self>> {
        let path = std::env::current_exe()?.with_extension("nvme-baseline");
        match std::fs::read_to_string(&path) {
            Ok(data) => Ok(Some(Self::parse(&data).context("invalid Windows NVMe baseline")?)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e).context("cannot read Windows NVMe baseline"),
        }
    }
}

// Do not store or log the device serial. Bind to the physical device, not
// the Windows physical-drive number, which can change after a reboot.
fn fingerprint(data: &[u8]) -> Result<[u8; 32]> {
    let len = word(data, offset_of!(STORAGE_DEVICE_DESCRIPTOR, Size))? as usize;
    let data = data.get(..len).context("truncated storage device descriptor")?;
    let mut hash = Sha256::new();
    for field in [
        offset_of!(STORAGE_DEVICE_DESCRIPTOR, ProductIdOffset),
        offset_of!(STORAGE_DEVICE_DESCRIPTOR, SerialNumberOffset),
    ] {
        let off = word(data, field)? as usize;
        ensure!(
            off >= offset_of!(STORAGE_DEVICE_DESCRIPTOR, RawDeviceProperties) && off < len,
            "missing NVMe identity"
        );
        let value = &data[off..];
        let end = value.iter().position(|&b| b == 0).context("unterminated NVMe identity")?;
        let part = value[..end].trim_ascii();
        ensure!(!part.is_empty() && part.is_ascii(), "invalid NVMe identity");
        hash.update(part);
        hash.update([0]);
    }
    Ok(hash.finalize().into())
}

fn check_nvme(data: &[u8], expected: Option<u128>) -> Result<()> {
    ensure!(
        word(data, 0)? as usize == DESCRIPTOR && word(data, 4)? as usize == DESCRIPTOR,
        "invalid NVMe response header"
    );
    ensure!(
        word(data, PROTOCOL)? == ProtocolTypeNvme as u32 && word(data, PROTOCOL + 4)? == NVMeDataTypeLogPage as u32,
        "unexpected NVMe protocol or response type"
    );
    let start = word(data, PROTOCOL + offset_of!(STORAGE_PROTOCOL_SPECIFIC_DATA, ProtocolDataOffset))? as usize;
    let len = word(data, PROTOCOL + offset_of!(STORAGE_PROTOCOL_SPECIFIC_DATA, ProtocolDataLength))? as usize;
    ensure!(start >= size_of::<STORAGE_PROTOCOL_SPECIFIC_DATA>() && len == LOG, "invalid NVMe health page");
    let first = PROTOCOL.checked_add(start).context("NVMe offset overflow")?;
    let page = data.get(first..).and_then(|s| s.get(..LOG)).context("truncated NVMe health page")?;
    let off = offset_of!(NVME_HEALTH_INFO_LOG, MediaErrors);
    let errors = u128::from_le_bytes(page[off..off + 16].try_into()?);
    ensure!(
        page[0] == 0,
        "unsafe NVMe health: critical warning {:#x}, {errors} unrecovered media/data integrity errors",
        page[0]
    );
    let permitted = expected.unwrap_or(0);
    ensure!(errors == permitted, "NVMe media/data integrity count {errors} differs from required {permitted}");
    ensure!(
        page[3] > 0 && page[3] <= 100 && page[3] >= page[4] && page[5] < 100,
        "NVMe spare, wear or SMART data unsafe"
    );
    Ok(())
}

fn check_disk(number: u32, baseline: Option<&Baseline>) -> Result<()> {
    let drive = open(format!(r"\\.\PhysicalDrive{number}"))?;
    let mut buf = [0; 4096];
    let mut query = [0u8; size_of::<STORAGE_PROPERTY_QUERY>()];
    query[..4].copy_from_slice(&StorageDeviceProperty.to_le_bytes());
    let n = ioctl(&drive, IOCTL_STORAGE_QUERY_PROPERTY, &query, &mut buf)?;
    let bus = word(&buf[..n], offset_of!(STORAGE_DEVICE_DESCRIPTOR, BusType))? as i32;
    if let Some(b) = baseline {
        ensure!(bus == BusTypeNvme && fingerprint(&buf[..n])? == b.fingerprint, "Windows NVMe identity changed");
    }
    if bus == BusTypeNvme {
        // Adapter-level log page 02h, 512 bytes. ProtocolDataOffset is relative to the protocol struct.
        let mut req = [0; DESCRIPTOR + LOG];
        for (chunk, value) in req.as_chunks_mut::<4>().0.iter_mut().zip([
            StorageAdapterProtocolSpecificProperty as u32,
            PropertyStandardQuery as u32,
            ProtocolTypeNvme as u32,
            NVMeDataTypeLogPage as u32,
            NVME_LOG_PAGE_HEALTH_INFO as u32,
            0,
            size_of::<STORAGE_PROTOCOL_SPECIFIC_DATA>() as u32,
            LOG as u32,
        ]) {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        let n = ioctl(&drive, IOCTL_STORAGE_QUERY_PROPERTY, &req, &mut buf)?;
        check_nvme(&buf[..n], baseline.map(|b| b.errors))
    } else if bus == BusTypeSata || bus == BusTypeAta {
        let n = ioctl(&drive, IOCTL_STORAGE_PREDICT_FAILURE, &[], &mut buf)?;
        ensure!(
            n >= size_of::<STORAGE_PREDICT_FAILURE>() && word(&buf, 0)? == 0,
            "disk failure predicted or health data missing"
        );
        Ok(())
    } else {
        bail!("storage bus {bus} has no verified health provider")
    }
}

fn disks(model: &Path) -> Result<Vec<(&'static str, u32)>> {
    let mut dir = vec![0; 32768];
    // SAFETY: buffer contains len UTF-16 slots.
    let n = unsafe { GetWindowsDirectoryW(dir.as_mut_ptr(), dir.len() as u32) } as usize;
    ensure!(n > 0 && n < dir.len(), "Windows volume unavailable");
    let mut files = PageFiles::default();
    // SAFETY: callback and exclusive context live through this synchronous enumeration.
    ensure!(
        unsafe { K32EnumPageFilesW(Some(collect), ptr::from_mut(&mut files).cast()) } != 0 && !files.invalid,
        "cannot enumerate pagefiles"
    );
    let mut disks = vec![];
    for (role, path) in [("Windows", OsString::from_wide(&dir[..n])), ("checkpoint", model.as_os_str().to_owned())]
        .into_iter()
        .chain(files.paths.into_iter().map(|f| ("pagefile", f)))
    {
        let disk = volume(&path).and_then(disk_number).with_context(|| format!("cannot verify {role} disk"))?;
        disks.push((role, disk));
    }
    Ok(disks)
}

/// Windows and its pagefile may share the same physical disk. Never
/// relax the checkpoint check, even when a disk appears under both roles.
fn windows_disk(roles: &[(&str, u32)], baseline: Option<&Baseline>) -> Result<Option<u32>> {
    if baseline.is_none() {
        return Ok(None);
    }
    let disk = roles.iter().find(|v| v.0 == "Windows").context("missing Windows disk")?.1;
    ensure!(!roles.contains(&("checkpoint", disk)), "checkpoint must be separate from the historical-error disk");
    Ok(Some(disk))
}

fn check_storage(model: &Path, baseline: Option<&Baseline>) -> Result<()> {
    let roles = disks(model)?;
    let allowed = windows_disk(&roles, baseline)?;
    let mut checked = BTreeSet::new();
    for (role, disk) in roles {
        if checked.insert(disk) {
            let policy = baseline.filter(|_| Some(disk) == allowed);
            check_disk(disk, policy).with_context(|| format!("MiniCPM refused {role} disk {disk}"))?;
        }
    }
    Ok(())
}

pub(super) struct Storage {
    model: PathBuf,
    baseline: Option<Baseline>,
    last: Mutex<Instant>,
}
impl Storage {
    pub(super) fn open(model: &Path) -> Result<Self> {
        let baseline = Baseline::load()?;
        check_storage(model, baseline.as_ref())?;
        if let Some(b) = &baseline {
            eprintln!(
                "WARNING: Windows NVMe has {} historical media errors, unchanged. Any change stops this session.",
                b.errors
            );
        }
        Ok(Self { model: model.to_owned(), baseline, last: Mutex::new(Instant::now()) })
    }
    pub(super) fn poll(&self) -> Result<()> {
        let mut last = self.last.lock().map_err(|_| anyhow::anyhow!("storage check lock poisoned"))?;
        let interval = if self.baseline.is_some() { 1 } else { 5 };
        if last.elapsed() >= Duration::from_secs(interval) {
            check_storage(&self.model, self.baseline.as_ref())?;
            *last = Instant::now();
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn invalid_callback_name_fails_closed() {
        let mut state = PageFiles::default();
        let ctx = ptr::from_mut(&mut state).cast();
        let empty = [0u16];
        // SAFETY: the empty string and callback context outlive the call.
        assert_eq!(unsafe { collect(ctx, ptr::null_mut(), empty.as_ptr()) }, 0);
        assert!(state.invalid);
    }
    #[test]
    fn session_lock_rejects_overlap_and_releases_on_drop() {
        let a = lease().unwrap();
        assert!(lease().is_err());
        drop(a);
        drop(lease().unwrap());
    }
    #[test]
    fn native_volume_path_is_bounded() {
        assert_eq!(
            volume(OsStr::new(r"\Device\HarddiskVolume4\pagefile.sys")).unwrap(),
            OsStr::new(r"\\?\GLOBALROOT\Device\HarddiskVolume4")
        );
        assert!(volume(OsStr::new(r"\Device\HarddiskVolumeX\pagefile.sys")).is_err());
    }
    #[test]
    #[ignore = "explicit read-only Windows storage check, no model or GPU"]
    fn windows_storage_report() {
        let path = std::env::current_exe().unwrap();
        let snapshot = available().unwrap();
        snapshot.admit(0, super::super::RUN_FLOOR).unwrap();
        let roles = disks(&path).unwrap();
        assert!(roles.len() >= 2);
        eprintln!("Storage roles for test executable: {roles:?}");
        let baseline = Baseline::load().unwrap();
        let result = check_storage(&path, baseline.as_ref());
        let gate = crate::safety::Guard::acquire(&path, 0);
        assert_eq!(gate.is_ok(), result.is_ok());
        if let Err(reason) = result {
            let Err(err) = gate else { panic!("storage refusal was ignored") };
            assert_eq!(format!("{reason:#}"), format!("{err:#}"));
            // This executable is deliberately not a BPK. A pack parser error here
            // would show that storage refusal failed to precede directory reads.
            let Err(open_err) = crate::Checkpoint::open_protected(&path) else {
                panic!("protected open bypassed the storage refusal");
            };
            assert_eq!(format!("{reason:#}"), format!("{open_err:#}"));
            eprintln!("Protected host preflight stopped: {err:#}");
        }
    }
    fn healthy() -> Vec<u8> {
        let mut data = vec![0; DESCRIPTOR + LOG];
        for (chunk, value) in
            data.as_chunks_mut::<4>().0.iter_mut().zip([DESCRIPTOR as u32, DESCRIPTOR as u32, 3, 2, 2, 0, 40, 512])
        {
            chunk.copy_from_slice(&value.to_le_bytes());
        }
        data[DESCRIPTOR + 3] = 99;
        data[DESCRIPTOR + 4] = 10;
        data[DESCRIPTOR + 5] = 16;
        data
    }
    #[test]
    fn parses_full_128_bit_media_error_count() {
        let mut d = healthy();
        check_nvme(&d, None).unwrap();
        for n in [1u128, 141, 1 << 100] {
            d[DESCRIPTOR + 160..DESCRIPTOR + 176].copy_from_slice(&n.to_le_bytes());
            assert!(check_nvme(&d, None).is_err());
        }
    }
    #[test]
    fn only_the_exact_historical_reading_can_pass() {
        let mut d = healthy();
        for n in [0u128, 140, 141, 142, 141 + (1 << 80)] {
            d[DESCRIPTOR + 160..DESCRIPTOR + 176].copy_from_slice(&n.to_le_bytes());
            assert_eq!(check_nvme(&d, Some(141)).is_ok(), n == 141);
            assert_eq!(check_nvme(&d, None).is_ok(), n == 0);
        }
        d[DESCRIPTOR + 160..DESCRIPTOR + 176].copy_from_slice(&141u128.to_le_bytes());
        for (offset, value) in [(0, 1), (3, 9), (5, 100)] {
            let mut bad = d.clone();
            bad[DESCRIPTOR + offset] = value;
            assert!(check_nvme(&bad, Some(141)).is_err());
        }
        assert!(check_nvme(&d[..d.len() - 1], Some(141)).is_err());
    }

    #[test]
    fn historical_policy_never_applies_to_checkpoint_or_unrelated_pagefile() {
        let b = Baseline::parse(&format!("{}:141\n", "ab".repeat(32))).unwrap();
        assert_eq!(b.errors, 141);
        assert_eq!(b.fingerprint, [0xab; 32]);
        for value in ["0", "-1", "1.0", "100:2", "1\n2", ""] {
            assert!(Baseline::parse(&format!("{}:{value}", "aa".repeat(32))).is_err());
        }
        assert!(Baseline::parse("unknown:141").is_err());
        let roles = [("Windows", 1), ("checkpoint", 0), ("pagefile", 1), ("pagefile", 2)];
        assert_eq!(windows_disk(&roles, Some(&b)).unwrap(), Some(1));
        assert_eq!(windows_disk(&roles, None).unwrap(), None);
        assert!(windows_disk(&[("Windows", 1), ("checkpoint", 1)], Some(&b)).is_err());
    }

    #[test]
    fn drive_identity_requires_both_product_and_serial() {
        let mut d = [0u8; 56];
        for (off, num) in [(4, 56u32), (16, 40), (24, 48)] {
            d[off..off + 4].copy_from_slice(&num.to_le_bytes());
        }
        d[40..44].copy_from_slice(b"disk");
        d[48..52].copy_from_slice(b"1234");
        let id = fingerprint(&d).unwrap();
        assert_eq!(id, <[u8; 32]>::from(Sha256::digest(b"disk\0\x31\x32\x33\x34\0")));
        d[48] = b'X';
        assert_ne!(fingerprint(&d).unwrap(), id);
        d[48] = 0;
        assert!(fingerprint(&d).is_err());
        assert!(fingerprint(&d[..50]).is_err());
        d[24] = 250;
        assert!(fingerprint(&d).is_err());
    }

    #[test]
    fn rejects_bad_log_and_bad_health() {
        let d = healthy();
        for end in 0..d.len() {
            assert!(check_nvme(&d[..end], None).is_err());
        }
        for (i, v) in [
            (0, 0),
            (4, 0),
            (8, 1),
            (12, 0),
            (24, 0),
            (28, 1),
            (DESCRIPTOR, 1),
            (DESCRIPTOR + 3, 0),
            (DESCRIPTOR + 3, 9),
            (DESCRIPTOR + 5, 100),
        ] {
            let mut bad = d.clone();
            bad[i] = v;
            assert!(check_nvme(&bad, None).is_err(), "byte {i}");
        }
    }
}
