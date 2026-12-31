@group(0) @binding(0) var<storage,read_write> gate:array<f32>;
@group(0) @binding(1) var<storage,read_write> up:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
    let i=id.x;
    y[i]=(gate[i]/(1.0+exp(-gate[i])))*up[i];
}
