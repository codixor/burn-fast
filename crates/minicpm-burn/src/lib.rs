#![cfg_attr(feature = "gpu", doc = include_str!("../README.md"))]
//! MiniCPM5 15B-A2.5B for Burn Vulkan (polaris) and WGPU (gpu). No implicit device, model download or CPU runtime.
mod format;
mod text;
pub use format::{Checkpoint, Details};
pub use text::Chat;
#[cfg(feature = "gpu")]
mod cache;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod kernels;
#[cfg(feature = "gpu")]
mod model;
#[cfg(feature = "gpu")]
mod policy;
#[cfg(feature = "gpu")]
mod weights;
#[cfg(feature = "gpu")]
pub use gpu::Device;
#[cfg(feature = "gpu")]
pub use model::{Model, Options, Stats};

#[cfg(feature = "polaris")]
pub mod polaris;
