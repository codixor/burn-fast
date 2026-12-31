@group(0) @binding(0) var<storage,read_write> q:array<f32>;
@group(0) @binding(1) var<storage,read_write> key:array<f32>;
@group(0) @binding(2) var<storage,read_write> val:array<f32>;
@group(0) @binding(3) var<storage,read_write> keys:array<f32>;
@group(0) @binding(4) var<storage,read_write> vals:array<f32>;
@group(0) @binding(5) var<storage,read_write> params:array<u32>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) k:u32){
    let pos=params[0];
    let t=f32(pos)*pow(bitcast<f32>(params[2]),-f32(k)/64.0);
    let c=cos(t);
    let s=sin(t);
    let p=wg.x*128u+k;
    let a=q[p];
    let b=q[p+64u];
    q[p]=a*c-b*s;
    q[p+64u]=b*c+a*s;
    if wg.x<2u {
        let off=pos*256u+p;
        keys[off]=key[p]*c-key[p+64u]*s;
        keys[off+64u]=key[p]*s+key[p+64u]*c;
        vals[off]=val[p];
        vals[off+64u]=val[p+64u];
    }
}
