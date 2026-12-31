@group(0) @binding(1) var<storage,read_write> x: array<f32>;
@group(0) @binding(2) var<storage,read_write> out: array<f32>;
@group(0) @binding(3) var<storage,read_write> info: array<u32>;
var<workgroup> sums:array<f32,64>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) k:u32){
    let cols=info[0];
    let base=wg.x*cols;
    var acc=0.0;
    for(var i=k;i<cols;i+=64u){acc+=weight(base+i,info[1])*x[i];}
    sums[k]=acc;
    workgroupBarrier();
    for(var d=32u;d!=0u;d>>=1u){
        if k<d {sums[k]+=sums[k+d];}
        workgroupBarrier();
    }
    if k==0u {out[wg.x+info[2]]=sums[0];}
}
