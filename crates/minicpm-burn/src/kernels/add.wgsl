@group(0) @binding(0) var<storage,read_write> acc:array<f32>;
@group(0) @binding(1) var<storage,read_write> value:array<f32>;
@group(0) @binding(2) var<storage,read_write> weights:array<f32>;
@group(0) @binding(3) var<storage,read_write> slot:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){
    acc[id.x]+=value[id.x]*weights[slot[0]];
}
