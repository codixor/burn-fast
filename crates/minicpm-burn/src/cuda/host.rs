//! Sequentially initialize a private, page-aligned allocation, then pin it.
//! No file mapping: a truncated BPK fails the read instead of causing SIGBUS.
use super::*;
use std::{ffi::c_void, ptr::NonNull};

pub(super) struct Registered {
    ptr: NonNull<c_void>,
    len: usize,
    ctx: Arc<CudaContext>,
    pinned: bool,
}
impl Registered {
    pub(super) fn load(
        ctx: &Arc<CudaContext>,
        pack: &burn_fast_minicpm_pack::StreamPack,
        name: &str,
        len: usize,
    ) -> Result<(Self, u64)> {
        ensure!(len > 0 && len <= isize::MAX as usize, "invalid registered bank size");
        // SAFETY: fresh anonymous memory, never shared with other mappings.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(std::io::Error::last_os_error().into());
        }
        let mut bank =
            Self { ptr: NonNull::new(ptr).context("null host mapping")?, len, ctx: ctx.clone(), pinned: false };
        // SAFETY: exclusively owned zero-initialized mapping.
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr.cast::<u8>(), len) };
        pack.read_into(name, bytes)?;
        ctx.bind_to_thread()?;
        // SAFETY: registered region stays immutable until the session drains.
        unsafe { sys::cuMemHostRegister_v2(ptr, len, sys::CU_MEMHOSTREGISTER_DEVICEMAP) }.result()?;
        bank.pinned = true;
        let mut address = 0;
        // SAFETY: DEVICEMAP registration succeeded on this context.
        unsafe { sys::cuMemHostGetDevicePointer_v2(&mut address, ptr, 0) }.result()?;
        Ok((bank, address))
    }
}
impl Drop for Registered {
    fn drop(&mut self) {
        let ptr = self.ptr.as_ptr();
        if self.pinned {
            // SAFETY: called once for a live registration after work drains.
            if self.ctx.bind_to_thread().is_err() || unsafe { sys::cuMemHostUnregister(ptr) }.result().is_err() {
                // Do not recycle a region that the driver might still reference.
                eprintln!("CUDA host unregister failed; retaining memory until process exit");
                return;
            }
        }
        // SAFETY: no registration or borrow remains; exactly one owner.
        unsafe {
            libc::munmap(ptr, self.len);
        }
    }
}
