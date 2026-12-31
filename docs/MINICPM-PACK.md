# MiniCPM5 K-block Burnpack

For the Windows RX 580 GPU-only transformer, see the
[standalone Burn executable](../crates/minicpm-burn/README.md) and
[benchmark](../crates/minicpm-burn/benchmarks/rx580/README.md).

The optional `minicpm-pack` feature exposes `burn_fast::minicpm_pack` and
the residency policy. Engines with their own Vulkan backend can depend
directly on `crates/minicpm-pack` and `crates/residency` to omit the CPU
kernel library. Storage uses Burn 0.22.1's burn-pack Writer / Reader and
burn-std TensorData, with immutable mapped byte views.

## On disk

The schema ID is `minicpm5_moe/kblocks-v1`. The model is a standard Burnpack
container with a model-specific representation of quantized matrices.
The `architecture` attribute must equal `minicpm5_moe`. The `layouts`
attribute is a JSON map from weight names to original fastest-axis-first
dimensions and GGML type IDs. Entries keep their original tensor names.

| Storage | Type ID | Burn dtype | Shape for a matrix with R rows and C columns |
|---|---:|---|---|
| FP32 | 0 | F32 | [R, C] |
| Q4_K | 12 | U8 | [R, C / 256, 144] |
| Q6_K | 14 | U8 | [R, C / 256, 210] |

An expert bank prepends the expert count to the indicated shape. Floats
retain their source precision. Each packed block includes the original
scales and codes. Generic dense layers cannot multiply those U8 values
directly. The compute backend must implement the corresponding K-block
format. See the [Vulkan transformer](../crates/minicpm-burn/src/polaris/transformer.rs).

The extra U8 tensor `strata.model_config_cbor` stores the CBOR serialization
of a sorted map from strings to RustingStrata's tagged metadata values. This
includes all tokenizer tokens, merges, special IDs, chat template, model
dimensions, sampling settings and architecture fields. No original file
path or second copy of the weights is needed. See the [metadata types and
profile checks](../crates/minicpm-burn/src/format.rs). The runtime accepts
the unrotated 28-block MiniCPM5 MoE profile with 160 experts per routed
layer and top-16 routing. Its input is a compatible BPK. Renaming a GGUF,
a generic Burn checkpoint or a safetensors file will fail validation.

## Creating a pack

The [writer](../crates/minicpm-pack/src/lib.rs) takes the original packed
bytes, a tensor directory of `Input` entries and the serialized model settings.
Supply byte offsets into that buffer and original GGML dimensions, including
the expert axis where present. The caller is responsible for reading its
source format. This repository ships neither a pretrained checkpoint nor
a standalone GGUF converter. Check model distribution terms independently.

## Reading

The chat runner uses `StreamPack::open` and `chunks` to read validated
weights into a reusable 4 MiB buffer. Keep the file immutable until upload
completes. The alternative API below is for callers with an existing mapping.

Pass an immutable owned mapping or byte buffer to `Pack::open`. The reader
validates the schema, shapes, types, ranges, non-overlap and tensor sizes.
It retains actual Burn TensorData views in `weights` and reports absolute
offsets to backends retaining the same mapping. Avoid mutating or replacing
the underlying file during use. `pack.expert(layer, index, "gate")` returns
a zero-copy view into the selected projection. Routed layers range from 1
through 27, experts from 0 through 159 and projections are gate, up and down.
No quantization or backend initialization occurs when inspecting a file.

## Tests

    cargo test -p burn-fast-minicpm-pack -p burn-fast-residency
    cargo check --no-default-features --features minicpm-pack
    cargo run --no-default-features --features burn,minicpm-pack --example inspect_minicpm_bpk -- MODEL.bpk

The last command independently checks the 15B-A2.5B Q4_K_M profile with
BurnpackStore. Validate the BPK against a known digest before use.
Standard Burnpack has no per-weight checksum.

Uses RustingStrata by Vasyl Trefilov. See the [Polaris notices](../crates/minicpm-burn/NOTICE.md).
