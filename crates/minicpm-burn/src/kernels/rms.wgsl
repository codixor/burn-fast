@group(0) @binding(0) var<storage,read_write> x:array<f32>;
@group(0) @binding(1) var<storage,read_write> gamma:array<f32>;
@group(0) @binding(2) var<storage,read_write> y:array<f32>;
@group(0) @binding(3) var<storage,read_write> params:array<u32>;
var<workgroup> sums:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(local_invocation_index) k:u32){
    var sum=0.0;
    for(var i=k;i<2048u;i+=128u){sum+=x[i]*x[i];}
    sums[k]=sum;
    workgroupBarrier();
    for(var d=64u;d!=0u;d>>=1u){
        if k<d {sums[k]+=sums[k+d];}
        workgroupBarrier();
    }
    let s=inverseSqrt(sums[0]/2048.0+bitcast<f32>(params[1]));
    for(var i=k;i<2048u;i+=128u){y[i]=x[i]*s*gamma[i];}
}
