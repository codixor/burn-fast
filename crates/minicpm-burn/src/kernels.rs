//! Burn can place disjoint tensor slices in the same WGPU buffer. Bind all storage as
//! read_write to keep the WGPU usage consistent when inputs and outputs share a page.
//! The shader code writes only to its explicit output or accumulator slices.
use crate::gpu::Shader;
pub const EMBED: Shader =
    Shader::new(concat!(include_str!("kernels/blocks.wgsl"), include_str!("kernels/embed.wgsl")), 64);
pub const PROJECT: Shader =
    Shader::new(concat!(include_str!("kernels/blocks.wgsl"), include_str!("kernels/project.wgsl")), 64);
pub const RMS: Shader = Shader::new(include_str!("kernels/rms.wgsl"), 128);
pub const KV_WRITE: Shader = Shader::new(include_str!("kernels/kv.wgsl"), 64);
pub const ATTEND: Shader = Shader::new(include_str!("kernels/attention.wgsl"), 128);
pub const ROUTE: Shader = Shader::new(include_str!("kernels/route.wgsl"), 1);
pub const FFN: Shader = Shader::new(include_str!("kernels/swiglu.wgsl"), 64);
pub const ADD: Shader = Shader::new(include_str!("kernels/add.wgsl"), 64);
#[cfg(test)]
mod tests {
    use super::*;
    use burn_wgpu::KernelSource;
    #[test]
    fn all_wgsl_templates_validate_without_a_device() {
        for (kernel, count) in
            [(EMBED, 3), (PROJECT, 4), (RMS, 4), (KV_WRITE, 6), (ATTEND, 6), (ROUTE, 5), (FFN, 3), (ADD, 4)]
        {
            let source = kernel.source().complete();
            assert_eq!(source, kernel.text);
            let module =
                naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            assert_eq!(module.entry_points[0].workgroup_size, [kernel.threads, 1, 1]);
            let mut ids: Vec<_> = module
                .global_variables
                .iter()
                .filter_map(|(_, v)| v.binding.as_ref().map(|b| (b.group, b.binding)))
                .collect();
            ids.sort();
            assert_eq!(ids, (0..count).map(|i| (0, i)).collect::<Vec<_>>());
        }
    }
}
