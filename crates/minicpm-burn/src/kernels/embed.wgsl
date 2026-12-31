@group(0) @binding(1) var<storage,read_write> out: array<f32>;
@group(0) @binding(2) var<storage,read_write> info:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) id:vec3<u32>){out[id.x]=weight(id.x,info[0]);}
