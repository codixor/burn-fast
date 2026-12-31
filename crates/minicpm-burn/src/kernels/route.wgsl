// Ranking uses corrected scores. Mixture weights use uncorrected probabilities.
@group(0) @binding(0) var<storage,read_write> logits:array<f32>;
@group(0) @binding(1) var<storage,read_write> bias:array<f32>;
@group(0) @binding(2) var<storage,read_write> ids:array<u32>;
@group(0) @binding(3) var<storage,read_write> weights:array<f32>;
@group(0) @binding(4) var<storage,read_write> params:array<u32>;
@compute @workgroup_size(1)
fn main(){
    var probs:array<f32,160>;
    var scores:array<f32,160>;
    for(var i=0u;i<160u;i++){
        probs[i]=1.0/(1.0+exp(-logits[i]));
        scores[i]=probs[i]+bias[i];
    }
    var sum=0.0;
    for(var j=0u;j<16u;j++){
        var best=0u;
        for(var i=1u;i<160u;i++){if scores[i]>scores[best]{best=i;}}
        scores[best]=-3.4e38;
        ids[j]=best;
        weights[j]=probs[best];
        sum+=probs[best];
    }
    for(var j=0u;j<16u;j++){weights[j]*=bitcast<f32>(params[3])/max(sum,1e-20);}
}
