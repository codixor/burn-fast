@group(0) @binding(0) var<storage,read_write> q:array<f32>;
@group(0) @binding(1) var<storage,read_write> keys:array<f32>;
@group(0) @binding(2) var<storage,read_write> vals:array<f32>;
@group(0) @binding(3) var<storage,read_write> gate:array<f32>;
@group(0) @binding(4) var<storage,read_write> y:array<f32>;
@group(0) @binding(5) var<storage,read_write> params:array<u32>;
var<workgroup> scores:array<f32,2048>;
var<workgroup> tmp:array<f32,128>;
@compute @workgroup_size(128)
fn main(@builtin(workgroup_id) wg:vec3<u32>, @builtin(local_invocation_index) k:u32){
    let n=params[0]+1u;
    let base=wg.x*128u;
    let keybase=(wg.x/16u)*128u;
    var hi=-3.4e38;
    for(var p=k;p<n;p+=128u){
        var v=0.0;
        for(var d=0u;d<128u;d++){v+=q[base+d]*keys[p*256u+keybase+d];}
        v*=inverseSqrt(128.0);
        scores[p]=v;
        hi=max(hi,v);
    }
    tmp[k]=hi;
    workgroupBarrier();
    for(var d=64u;d!=0u;d>>=1u){
        if k<d {tmp[k]=max(tmp[k],tmp[k+d]);}
        workgroupBarrier();
    }
    let peak=tmp[0];
    workgroupBarrier();
    var z=0.0;
    for(var p=k;p<n;p+=128u){let w=exp(scores[p]-peak);scores[p]=w;z+=w;}
    tmp[k]=z;
    workgroupBarrier();
    for(var d=64u;d!=0u;d>>=1u){
        if k<d {tmp[k]+=tmp[k+d];}
        workgroupBarrier();
    }
    var v=0.0;
    for(var p=0u;p<n;p++){v+=scores[p]*vals[p*256u+keybase+k];}
    y[base+k]=(v/tmp[0])/(1.0+exp(-gate[base+k]));
}
