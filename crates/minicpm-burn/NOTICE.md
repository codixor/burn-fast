# Licensing and third-party notices

Uses RustingStrata by Vasyl Trefilov.

The standalone Burn backend, model integration and command-line code are available under MIT or Apache-2.0 at your option, except for the following source port. See [LICENSE-MIT](../../LICENSE-MIT) and [LICENSE-APACHE](../../LICENSE-APACHE) in the source distribution.

The Polaris shader set in src/polaris/shaders, the adapted dispatch code in src/polaris/ops.rs and the CUDA kernel port in src/cuda/kernels.cu are distributed under the RustingStrata License 1.0. Original RustingStrata author and copyright holder Vasyl Trefilov, Copyright (c) 2026. The complete license is included at [src/polaris/shaders/LICENSE.md](src/polaris/shaders/LICENSE.md).

The port selects only MiniCPM5 compute kernels, builds SPIR-V from GLSL, binds fixed layouts and specializations, and replaces the original runtime, memory allocation, transfers, kernel registry and graph submission with a separate Burn Vulkan implementation. The dispatch port now selects 32 or 64 lanes, chooses between FP64 and paired FP32 rotary constants and can share one queue for transfers and compute. It needs no RustingStrata crate, executable, checkout or installed runtime. Retain this notice and the full license alongside any distribution of the port. Additional licenses apply to dependencies and model weights separately.

The CUDA port adapts MiniCPM5 K-block unpacking, quantized projections, split attention and expert routing to NVRTC. It uses a separate Rust driver, causal prompt batches of up to 32 tokens, grouped expert staging, 64-row prefill tiles, interleaved Q8 records and CUDA-mapped expert banks.
