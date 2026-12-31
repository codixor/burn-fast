// MiniCPM5 decode. All matrices contain complete groups of 256 values.
// Keep the reference 32-lane summation and FMA order on the wave64 device.
// qw_sb provides exactly the same Q4_K / Q6_K bit unpacking as prefill.
#include "common.glsl"
// K-only subset of the Strata qw_sb full-block unpacker. Keeping the IQ,
// legacy quantization and partial-block branches out of SPIR-V also cuts JIT time.
layout(constant_id=1) const uint T = 12;
layout(constant_id=2) const uint SBB = 144;
const bool MIN = T == 12;
float h2f(uint h) { return unpackHalf2x16(h).x; }
int sb(uint x) { return int(x << 24) >> 24; }
uint vsub4(uint a, uint c) { return ((a | 0x80808080u) - c) ^ 0x80808080u; }
uint shfl32(uint v, uint src) { return subgroupShuffle(v, W64 ? ((gl_SubgroupInvocationID & ~31u) | src) : src); }
void qw_sb(U8 w, uint b, uint sub, out uint lo, out uint hi, out float d, out float m) {
    if (T == 12) {
        uint64_t base = uint64_t(w) + b;
        U32 u = U32(base);
        uint dm = u.v[0], sc1 = u.v[1], sc2 = u.v[2], sc3 = u.v[3];
        uint j = sub >> 3u, h = (sub >> 2u) & 1u, r_w = 2u * (sub & 3u), bit = sub >> 2u;
        uint sh = 8u * (bit & 3u), sa = (sc1 >> sh) & 255u, sc = (sc2 >> sh) & 255u, se = (sc3 >> sh) & 255u;
        uint s = bit < 4u ? (sa & 63u) : ((se & 15u) | ((sa >> 6u) << 4u));
        uint mi = bit < 4u ? (sc & 63u) : ((se >> 4u) | ((sc >> 6u) << 4u));
        d = h2f(dm & 0xFFFFu) * float(s);
        m = h2f(dm >> 16u) * float(mi);
        uint qs_w = U32(base + 16ul).v[sub];
        uint vx = shfl32(qs_w, 8u * j + r_w), vy = shfl32(qs_w, 8u * j + r_w + 1u);
        lo = (vx >> (4u * h)) & 0x0F0F0F0Fu;
        hi = (vy >> (4u * h)) & 0x0F0F0F0Fu;
    } else {
        m = 0.0;
        uint64_t addr = uint64_t(w) + b, base4 = addr & ~3ul;
        uint align_sh = uint(addr & 2ul) * 8u;
        uint raw0 = U32(base4).v[sub], raw1 = U32(base4).v[min(sub + 32u, 52u)];
        // A block on a 4-byte boundary (every other one of a row) needs no realignment: the three shuffles are for the odd blocks only
        // (align_sh is the same for the whole subgroup: one row, one block).
        uint w0 = raw0, w1 = raw1;
        if (align_sh != 0u) {
            uint s0 = shfl32(raw0, min(sub + 1u, 31u)), s1 = shfl32(raw1, 0u);
            uint next0 = sub < 31u ? s0 : s1;
            uint next1 = shfl32(raw1, min(sub + 1u, 20u));
            w0 = (raw0 >> 16) | (next0 << 16);
            w1 = (raw1 >> 16) | (next1 << 16);
        }
        uint n = sub >> 4, qt = (sub >> 2) & 3u, kw = (sub & 3u) * 2u, ns = 4u * (qt >> 1), hs = 2u * qt;
        uint sc_idx = 8u * n + ((sub >> 1) & 1u) + 2u * qt;
        uint sc_w = shfl32(w1, 16u + (sc_idx >> 2));
        d = h2f(shfl32(w1, 20u) & 0xFFFFu) * float(sb(sc_w >> (8u * (sc_idx & 3u))));
        uint lw = 16u * n + (qt & 1u) * 8u + kw, hw = 8u * n + kw;
        uvec2 l = uvec2(shfl32(w0, lw), shfl32(w0, lw + 1u));
        uvec2 h = uvec2(shfl32(w1, hw), shfl32(w1, hw + 1u));
        lo = vsub4(((l.x >> ns) & 0x0F0F0F0Fu) | ((h.x >> hs) & 0x03030303u) << 4, 0x20202020u);
        hi = vsub4(((l.y >> ns) & 0x0F0F0F0Fu) | ((h.y >> hs) & 0x03030303u) << 4, 0x20202020u);
        return;
    }
}
#extension GL_EXT_integer_dot_product : require
layout(buffer_reference, std430, buffer_reference_align = 8) readonly buffer Addresses { uint64_t v[]; };

// Offsets count super-blocks, with two activation words per logical lane.
// The scale vector starts immediately after all quantized activation bytes.
void accumulate_block(U8 w, U32 x, F32 scales, uint block, uint a_id, inout precise float acc) {
    uint lane = LANE, lo, hi;
    float d, m;
    qw_sb(w, block * SBB, lane, lo, hi, d, m);
    uint off = a_id * 64u + lane * 2u;
    int a = int(x.v[off]), b = int(x.v[off+1u]);
    float dx = scales.v[a_id * 8u + (lane >> 2)];
    int dot = dotPacked4x8EXT(int(lo), a) + dotPacked4x8EXT(int(hi), b);
    acc = fma(d * dx, float(dot), acc);
    if (MIN) {
        int sum = dotPacked4x8EXT(0x01010101, a) + dotPacked4x8EXT(0x01010101, b);
        acc = fma(-(m * dx), float(sum), acc);
    }
}
