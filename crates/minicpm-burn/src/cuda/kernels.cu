// MiniCPM5 fixed shapes. NVRTC compiles this module without any SDK headers.
// CUDA warp width is 32. K blocks hold 256 weights in 144 or 210 bytes.
// The quantized projections follow the K-block ordering in the Vulkan runtime.
using byte = unsigned char;
using u32 = unsigned int;
using h16 = unsigned short;
#define FN __device__ __forceinline__
#define KERNEL extern "C" __global__ void
constexpr u32 MASK = 0xffffffffu;

FN float from_half(h16 h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}
FN h16 to_half(float x) {
    h16 h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}
FN float fp16(const byte *p) { return from_half(h16(p[0] | (p[1] << 8))); }
FN float sum_warp(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v += __shfl_xor_sync(MASK, v, i);
    return v;
}
FN float max_warp(float v) {
    #pragma unroll
    for (int i = 16; i; i >>= 1) v = fmaxf(v, __shfl_xor_sync(MASK, v, i));
    return v;
}
FN float sigmoid(float v) { return 1.f / (1.f + expf(-v)); }
FN int dot4(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0,%1,%2,%3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

// Each lane unpacks eight consecutive codes with the same scale and minimum.
struct Codes { float scale, minimum; int lo, hi; };
FN Codes unpack(const byte *p, int kind, int lane) {
    const int group = lane >> 2;
    const int off = (lane & 3) * 8;
    Codes r;
    if (kind == 12) {
        int i = group & 3;
        int s = p[4+i], m = p[8+i], extra = p[12+i];
        if (group >= 4) {
            s = ((s >> 6) << 4) | (extra & 15);
            m = ((m >> 6) << 4) | (extra >> 4);
        }
        r.scale = fp16(p) * (s & 63);
        r.minimum = fp16(p+2) * (m & 63);
        const u32 *codes = (const u32 *)(p+16+32*(group>>1)+off);
        const int shift = 4*(group&1);
        r.lo = (codes[0] >> shift) & 0x0f0f0f0f;
        r.hi = (codes[1] >> shift) & 0x0f0f0f0f;
    } else {
        // Q6_K alternates between 2- and 4-byte alignment.
        int bank = group >> 2, q = group & 3;
        r.scale = fp16(p+208) * (signed char)p[192+(lane>>1)];
        r.minimum = 0.f;
        const byte *lo = p+bank*64+32*(q&1)+off;
        const byte *hi = p+128+bank*32+off;
        u32 a = 0, b = 0;
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            int raw = ((lo[j] >> (4*(q>>1))) & 15) | (((hi[j] >> (2*q)) & 3) << 4);
            u32 part = u32(byte(raw-32)) << (8*(j&3));
            if (j < 4) a |= part;
            else b |= part;
        }
        r.lo = int(a);
        r.hi = int(b);
    }
    return r;
}
FN float value(Codes codes, int j) {
    int code = (signed char)((j < 4 ? codes.lo : codes.hi) >> (8*(j&3)));
    return codes.scale * code - codes.minimum;
}
KERNEL embed(const byte *w, int kind, int token, int row, float *x) {
    x+=row*2048;
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    int block = token*8 + (i>>5);
    Codes codes = unpack(w + block*(kind == 12 ? 144 : 210), kind, i&31);
    #pragma unroll
    for (int j = 0; j < 8; j++) x[8*i+j] = value(codes, j);
}

KERNEL rms(const float *gamma, float eps, float *x, const float *res, int add, int start, float *out) {
    x+=(start+blockIdx.y)*2048; res+=blockIdx.y*2048; out+=blockIdx.y*2048;
    __shared__ float sums[8];
    int t = threadIdx.x, lane = t&31;
    float acc = 0.f;
    for (int i=t; i<2048; i+=256) {
        if (add) x[i] += res[i];
        acc = fmaf(x[i], x[i], acc);
    }
    acc = sum_warp(acc);
    if (!lane) sums[t>>5] = acc;
    __syncthreads();
    float inv = 1.f / sqrtf(sum_warp(lane < 8 ? sums[lane] : 0.f) / 2048.f + eps);
    for (int i=t; i<2048; i+=256) out[i] = x[i]*inv*gamma[i];
}

// One 36-byte record per 32 activations. The 8 packed words are signed bytes.
struct Q8 { int data[8]; float scale; };
static_assert(sizeof(Q8) == 36, "Q8 record layout");
KERNEL quant(const float *x, Q8 *quantized) {
    int i = blockIdx.x*128+threadIdx.x, lane = i&31;
    float v = x[i], peak = max_warp(fabsf(v));
    int code = __float2int_rn(v * (peak > 0.f ? 127.f/peak : 0.f));
    Q8 &r = quantized[i>>5];
    ((signed char *)r.data)[lane] = (signed char)code;
    if (!lane) r.scale = peak/127.f;
}

// Group up to four token/slot pairs per expert. Slot order within each
// token is unchanged. Each route occurs in exactly one output group.
KERNEL group_routes(const int *ids, int count, int *groups, int *used) {
    int expert=threadIdx.x;
    if (expert>=160) return;
    int n=0, first=0;
    for (int i=0; i<count; ++i) {
        if (ids[i]!=expert) continue;
        if (!(n&3)) {
            first=i;
            #pragma unroll
            for(int j=1;j<4;j++) groups[4*i+j]=-1;
        } else {
            groups[4*i]=-1;
        }
        groups[4*first+(n&3)]=i;
        n++;
    }
    used[expert]=n;
}

// Coalesce PCIe reads before unpacking K blocks. Read each active expert
// once per batch and preserve its original address within the scratch bank.
KERNEL stage(const uint4 *src, const int *ids, const int *used, int words, uint4 *dst) {
    int expert=blockIdx.y;
    if(gridDim.y==16) expert=ids[expert];
    else if(!used[expert]) return;
    int base=expert*words;
    for(int i=blockIdx.x*256+threadIdx.x;i<words;i+=gridDim.x*256) dst[base+i]=src[base+i];
}

// One thread owns a row for up to four tokens. Preserve the original
// half rounding and left-to-right FMA order, including router matrices.
KERNEL prefill(const byte *w, int kind, int rows, int cols, const float *x,
               const int *ids, const int *groups, int batch, int slots, float *out) {
    int t=threadIdx.x, lane=t&31, first=blockIdx.x*64;
    int gi=blockIdx.y;
    int bank=0, input[4], output[4];
    if (slots==16) {
        if (groups[4*gi]<0) return;
        bank=ids[gi]*rows;
    }
    #pragma unroll
    for(int j=0;j<4;++j) {
        int i=slots==16 ? groups[4*gi+j] : 4*gi+j;
        output[j]=(i>=0 && i<batch*slots) ? i*rows : -1;
        input[j]=output[j]<0 ? 0 : (slots==16 && cols!=512 ? i/16 : i)*cols;
    }
    __shared__ h16 tile[64][66], act[4][64];
    float acc[4]={};
    for (int col=0;col<cols;col+=64) {
        #pragma unroll
        for(int j=0;j<4;++j) act[j][t]=to_half(fminf(65504.f,fmaxf(-65504.f,x[input[j]+col+t])));
        #pragma unroll
        for(int r=0;r<64;r+=8) {
            int local=r+(t>>3), wr=first+local;
            if(wr>=rows) continue;
            wr+=bank;
            int group=lane&7;
            if(kind==0) {
                const float *src=(const float *)w+wr*cols+col+8*group;
                #pragma unroll
                for(int j=0;j<8;j++) tile[local][group*8+j]=to_half(src[j]);
            } else {
                int stride=kind==12 ? 144:210;
                Codes c=unpack(w+((wr*cols+col)>>8)*stride,kind,((col&255)>>3)+group);
                #pragma unroll
                for(int j=0;j<8;j++) tile[local][group*8+j]=to_half(value(c,j));
            }
        }
        __syncthreads();
        if(first+t<rows) {
            #pragma unroll 16
            for(int j=0;j<64;j++) {
                float wt=from_half(tile[t][j]);
                #pragma unroll
                for(int a=0;a<4;a++) acc[a]=fmaf(wt,from_half(act[a][j]),acc[a]);
            }
        }
        __syncthreads();
    }
    if(first+t<rows) {
        #pragma unroll
        for(int a=0;a<4;++a) if(output[a]>=0) out[output[a]+first+t]=acc[a];
    }
}
KERNEL project(const byte *w, int kind, int rows, int cols, const float *x,
               const Q8 *quantized, const int *ids, float *out) {
    int lane = threadIdx.x & 31, slot = blockIdx.y;
    int row = blockIdx.x*4+(threadIdx.x>>5);
    if (row >= rows) return;
    int wr = row + (gridDim.y == 16 ? ids[slot]*rows : 0);
    int offset = (gridDim.y == 16 && cols == 512 ? slot*cols : 0);
    float acc = 0.f;
    if (kind == 0) {
        // Router matrices are F32 even during quantized decoding.
        const float *weights = (const float *)w + wr*cols;
        for (int k=lane*8; k<cols; k+=256) {
            float s = 0.f;
            #pragma unroll
            for (int j=0; j<8; j++) s = fmaf(weights[k+j], x[k+j], s);
            acc += s;
        }
    } else {
        const int stride = (kind == 12 ? 144 : 210);
        w += wr*(cols/256)*stride;
        for (int k=0; k<cols; k+=256) {
            Codes c = unpack(w+(k>>8)*stride, kind, lane);
            const Q8 &a = quantized[((offset+k)>>5)+(lane>>2)];
            int i = (lane&3)*2;
            int lo = a.data[i], hi = a.data[i+1];
            int dot = dot4(c.hi, hi, dot4(c.lo, lo, 0));
            acc = fmaf(c.scale*a.scale, float(dot), acc);
            if (kind == 12) {
                int sum = dot4(0x01010101, hi, dot4(0x01010101, lo, 0));
                acc = fmaf(-c.minimum*a.scale, float(sum), acc);
            }
        }
    }
    acc = sum_warp(acc);
    if (!lane) out[slot*rows+row] = acc;
}

KERNEL rope(float *q, const float *k, const float *v, h16 *kv, int pos, float base) {
    int row=blockIdx.y; pos+=row; q+=row*4096; k+=row*256; v+=row*256;
    int t = threadIdx.x, head = blockIdx.x;
    double angle = double(pos) * pow(double(base), -double(t)/64.);
    float c = (float)cos(angle), s = (float)sin(angle);
    int i = (head % 32)*128+t;
    const float *src = head < 32 ? q : k;
    float a = src[i], b = src[i+64];
    float lo = __fmul_rn(a,c) - __fmul_rn(b,s), hi = __fmul_rn(b,c) + __fmul_rn(a,s);
    if (head < 32) {
        q[i] = lo;
        q[i+64] = hi;
    } else {
        int dst = pos*512+i;
        kv[dst] = to_half(lo);
        kv[dst+64] = to_half(hi);
        kv[dst+256] = to_half(v[i]);
        kv[dst+320] = to_half(v[i+64]);
    }
}
// One warp per query, online softmax and FP32 partials, as in prompt evaluation.
KERNEL prompt_attention(const float *q,const h16 *kv,const float *gate,int pos,float *out) {
    int row=blockIdx.y; pos+=row; q+=row*4096; gate+=row*4096; out+=row*4096;
    int t=threadIdx.x, h=blockIdx.x;
    float acc[4]={}, scaled[4];
    #pragma unroll
    for (int j=0;j<4;j++) scaled[j]=q[128*h+t+32*j]*0.08838834764831844f;
    float peak=0.f,total=0.f;
    for (int p=0;p<=pos;p++){
        int off=p*512+(h/16)*128+t;
        float score=0.f;
        #pragma unroll
        for(int j=0;j<4;j++) score=fmaf(scaled[j],from_half(kv[off+32*j]),score);
        score=sum_warp(score);
        float m=p ? fmaxf(peak,score):score;
        float a=p ? expf(peak-m):0.f, b=expf(score-m);
        total=fmaf(total,a,b);
        #pragma unroll
        for(int j=0;j<4;j++) acc[j]=fmaf(b,from_half(kv[off+256+32*j]),acc[j]*a);
        peak=m;
    }
    float inv=1.f/total;
    #pragma unroll
    for(int j=0;j<4;j++) {
        int i=h*128+t+32*j;
        out[i]=acc[j]*inv*sigmoid(gate[i]);
    }
}
// Decode uses sixteen ordered splits of at least 16 positions. Each warp
// computes a split, accumulating four adjacent channels per lane.
KERNEL attend(const float *q,const h16 *kv,const float *gate,int pos,float *out) {
    __shared__ float part[16][130];
    int t=threadIdx.x, lane=t&31, h=blockIdx.x, split=t>>5;
    int size=max(16,(pos+16)/16), start=split*size, end=min(pos+1,start+size);
    float m=-3.402823466e38f, total=0.f, accum[4][8]={};
    for(int base=start;base<end;base+=32) {
        float own=-3.402823466e38f;
        for(int n=0;n<min(32,end-base);n++) {
            int off=(base+n)*512+(h/16)*128+lane*4;
            float dot=0.f;
            #pragma unroll
            for(int j=0;j<4;j++) dot=fmaf(q[h*128+lane*4+j],from_half(kv[off+j]),dot);
            dot=sum_warp(dot);
            if(lane==n) own=dot*0.08838834764831844f;
        }
        float mx=fmaxf(m,max_warp(own)), scale=expf(m-mx), e=expf(own-mx);
        total=fmaf(total,scale,sum_warp(e));
        m=mx;
        for(int n=0;n<32;n++) {
            int off=(base+n)*512+(h/16)*128+256+lane*4;
            float coeff=__shfl_sync(MASK,e,n);
            #pragma unroll
            for(int j=0;j<4;j++){
                float v=base+n<end ? from_half(kv[off+j]) : 0.f;
                float &prev=accum[j][n>>2];
                prev=(n&3) ? fmaf(coeff,v,prev) : fmaf(prev,scale,coeff*v);
            }
        }
    }
    #pragma unroll
    for(int j=0;j<4;j++){
        float v=0.f;
        #pragma unroll
        for(int i=0;i<8;i++) v+=accum[j][i];
        part[split][lane*4+j]=v;
    }
    if(lane==0) {part[split][128]=m; part[split][129]=total;}
    __syncthreads();
    if (t<128) {
        float peak=part[0][128];
        for(int i=1;i<16;i++) peak=fmaxf(peak,part[i][128]);
        float num=0.f,den=0.f;
        for(int i=0;i<16;i++){
            float factor=expf(part[i][128]-peak);
            den=fmaf(part[i][129],factor,den);
            num=fmaf(part[i][t],factor,num);
        }
        out[h*128+t]=(num/den)*sigmoid(gate[h*128+t]);
    }
}
// Bias changes the winners only. Mixing uses the original sigmoid scores.
KERNEL route(const float *logits, const float *bias, float scale, int *ids, float *weights) {
    int lane = threadIdx.x;
    logits+=blockIdx.y*160; ids+=blockIdx.y*16; weights+=blockIdx.y*16;
    float prob[5], score[5], sum = 0.f, chosen = 0.f;
    #pragma unroll
    for (int i=0; i<5; i++) {
        prob[i] = sigmoid(logits[i*32+lane]);
        score[i] = prob[i] + bias[i*32+lane];
    }
    for (int rank=0; rank<16; rank++) {
        int best = 0;
        #pragma unroll
        for (int i=1; i<5; i++) if (score[i] > score[best]) best = i;
        float m = max_warp(score[best]);
        int winner = score[best] == m ? best*32+lane : 160;
        #pragma unroll
        for (int d=16; d; d>>=1) winner = min(winner, __shfl_xor_sync(MASK, winner, d));
        // Invalid model data must never turn into an out-of-bounds bank address.
        if (winner >= 160) winner = 0;
        float p = __shfl_sync(MASK, prob[best], winner&31);
        if (lane == (winner&31)) score[best] = -3.402823466e38f;
        if (lane == rank) { ids[rank] = winner; chosen = p; }
        sum += p;
    }
    if (lane<16) weights[lane] = chosen*((1.f/fmaxf(sum,6.103515625e-5f))*scale);
}
KERNEL swiglu(float *g, const float *u) {
    int i = blockIdx.x*128 + threadIdx.x;
    g[i] = (g[i]/(1.f+expf(-g[i])))*u[i];
}
KERNEL residual(float *x, const float *shared, const float *routed, const float *weights, int moe) {
    int row=blockIdx.y; x+=row*2048; shared+=row*2048; routed+=row*32768; weights+=row*16;
    int i = blockIdx.x*128+threadIdx.x;
    float a = 0.f;
    if (moe) {
        #pragma unroll
        for (int j=0; j<16; j++) a = fmaf(weights[j], routed[j*2048+i], a);
    }
    x[i] += a+shared[i];
}
KERNEL argmax(const float *logits, int *token) {
    __shared__ float values[256];
    __shared__ int ids[256];
    int t = threadIdx.x, id = 130560;
    float v = -3.402823466e38f;
    for (int i=t; i<130560; i+=256) {
        float f = logits[i];
        if (f>v) { v=f; id=i; }
    }
    values[t]=v;
    ids[t]=id;
    __syncthreads();
    for (int d=128; d; d>>=1) {
        if (t<d && (values[t+d]>values[t] || (values[t+d]==values[t] && ids[t+d]<ids[t]))) {
            values[t]=values[t+d]; ids[t]=ids[t+d];
        }
        __syncthreads();
    }
    if (!t) token[0] = ids[0];
}
