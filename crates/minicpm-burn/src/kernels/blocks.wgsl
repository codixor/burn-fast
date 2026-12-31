// Each block holds 256 weights. Q6_K has a 210-byte stride, so a block
// can start in the high half of a storage word. Always index by bytes.
@group(0) @binding(0) var<storage,read_write> packed: array<u32>;
fn byte_at(i: u32) -> u32 {
    return (packed[i/4u] >> ((i%4u)*8u)) & 255u;
}
fn fp16(i: u32) -> f32 {
    return unpack2x16float(byte_at(i) | (byte_at(i+1u)<<8u)).x;
}
fn weight(i: u32, kind:u32) -> f32 {
    if kind == 0u { return bitcast<f32>(packed[i]); }
    let t=i%256u;
    if kind == 12u {
        let b=(i/256u)*144u;
        let j=t/32u;
        let g=j%4u;
        var sc=byte_at(b+4u+g);
        var mn=byte_at(b+8u+g);
        if j>=4u {
            let extra=byte_at(b+12u+g);
            sc=(extra&15u)|((sc>>6u)<<4u);
            mn=(extra>>4u)|((mn>>6u)<<4u);
        }
        let code=(byte_at(b+16u+(j/2u)*32u+t%32u)>>((j%2u)*4u))&15u;
        return fp16(b)*f32(sc&63u)*f32(code)-fp16(b+2u)*f32(mn&63u);
    }
    let b=(i/256u)*210u;
    let half=t/128u;
    let q=(t%128u)/32u;
    let lane=t%32u;
    let lo=(byte_at(b+half*64u+(q%2u)*32u+lane)>>((q/2u)*4u))&15u;
    let hi=(byte_at(b+128u+half*32u+lane)>>(2u*q))&3u;
    let s=bitcast<i32>(byte_at(b+192u+t/16u)<<24u)>>24u;
    return fp16(b+208u)*f32(s)*f32(i32(lo|(hi<<4u))-32);
}
