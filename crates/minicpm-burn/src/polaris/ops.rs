//! Uses RustingStrata by Vasyl Trefilov. See shaders/LICENSE.md.
//! Fixed-layout dispatch port for the standalone Burn queue encoder.
//! No general model loader, scheduler, mailbox or host matrix operation.
// Scalar arguments follow each shader push-constant ABI in order.
#![allow(clippy::too_many_arguments)]
use super::*;
fn spec(ty: GgmlType) -> Result<[u32; 3]> {
    match ty {
        GgmlType::Q4K => Ok([0, 12, 144]),
        GgmlType::Q6K => Ok([0, 14, 210]),
        _ => anyhow::bail!("expected Q4_K or Q6_K for MiniCPM5"),
    }
}

impl Vk {
    /// Single-token GQA with contiguous FP16 KV. The original split attention
    /// still computes the partials. Adjacent pointwise passes are folded into
    /// the rotate/store and the ordered split-merge kernels respectively.
    pub fn burn_attention(
        &self,
        q: u64,
        k: u64,
        v: u64,
        kc: u64,
        vc: u64,
        gate: u64,
        part: u64,
        step: u64,
        theta: f32,
        scale: f32,
        out_q: u64,
    ) -> Result<()> {
        let ts = self.core.plan.theta((theta as f64).powf(-2.0 / 128.));
        self.run("burn_rope_kv", &[], [34, 1, 1], &[&q, &k, &v, &kc, &vc, &step, &ts])?;
        let pz = (32 * ATT_SPLITS * 130) as u32;
        self.run(
            "attn_decode",
            &[0, 4, 1, 0, 0],
            [32, 16usize, 1],
            &[
                &q,
                &kc,
                &vc,
                &part,
                &step,
                &0u64,
                &0u32,
                &32u32,
                &2u32,
                &scale,
                &i32::MAX,
                &pz,
                &1u32,
                &0i32,
                &0u64,
                &0u64,
                &0u64,
                &0u64,
                &0u32,
            ],
        )?;
        self.run("burn_merge", &[], [32, 1, 1], &[&part, &gate, &out_q])
    }

    pub fn burn_dense(&self, w: &GpuTensor, t: usize, x: u64, y: u64, act: u32) -> Result<()> {
        ensure!(
            w.rows.is_multiple_of(64) && w.cols.is_multiple_of(256) && t > 0 && t <= 64 && act < 2,
            "Burn dense shape"
        );
        self.run(
            "burn_tile",
            &self.wspec(w.ty),
            [w.rows / 64, t.div_ceil(8), 1],
            &[
                &0u64,
                &w.ptr,
                &x,
                &0u64,
                &y,
                &(t as u32),
                &(w.cols as u32),
                &(w.rows as u32),
                &(w.rows as u32),
                &((w.cols / 64) as u32),
                &act,
                &w.scale,
            ],
        )
    }

    /// Reuse the GPU compaction and indirect dispatch records with a
    /// narrow tile. Each active expert owns one contiguous range of rows.
    pub fn burn_grouped(
        &self,
        t: usize,
        ids: u64,
        xrow: u64,
        inv: u64,
        addresses: u64,
        tiles: &Buf,
        mats: [Mat; 3],
        h: u64,
        ge: u64,
        ye: u64,
    ) -> Result<()> {
        let [gate, up, down] = mats;
        let (n, k) = (160usize, 16usize);
        ensure!(
            (1..=64).contains(&t)
                && gate.off == 0
                && gate.cols == 2048
                && gate.rows == 512
                && up.cols == gate.cols
                && up.rows == gate.rows
                && down.rows == gate.cols
                && down.cols == gate.rows
                && addresses != 0
                && self.owns(tiles)
                && tiles.len() >= 48 * n + 24
                && mats.iter().all(|m| spec(m.ty).is_ok()),
            "invalid MiniCPM5 prefill tile"
        );
        let cmds = tiles.addr() + (48 * n) as u64;
        let (b, off) = (tiles.handle(), (48 * n) as u64);
        self.run(
            "minicpm5_group",
            &[],
            [1, 1, 1],
            &[
                &ids,
                &xrow,
                &inv,
                &addresses,
                &tiles.addr(),
                &cmds,
                &(n as u32),
                &(k as u32),
                &((t * k) as u32),
                &(up.off as u32),
                &(down.off as u32),
                &8u32,
                &32u32,
            ],
        )?;
        {
            let cb = self.st().cb()?;
            self.barrier(
                cb,
                Stage::COMPUTE_SHADER,
                Stage::DRAW_INDIRECT,
                Access::SHADER_WRITE,
                Access::INDIRECT_COMMAND_READ,
            );
        }
        for (i, m) in mats.iter().enumerate() {
            let (x, rows, y, cmd) = if i == 2 { (ge, 0u64, ye, off + 12) } else { (h, xrow, ge, off) };
            let tile = tiles.addr() + (16 * i * n) as u64;
            let (xs, ys, nk) = (m.cols as u32, m.rows as u32, (m.cols / 64) as u32);
            self.run_indirect(
                "burn_tile",
                &self.wspec(m.ty),
                b,
                cmd,
                &[&tile, &0u64, &x, &rows, &y, &0u32, &xs, &ys, &ys, &nk, &((i == 1) as u32), &1.0f32],
            )?;
        }
        Ok(())
    }

    pub fn burn_project(
        &self,
        a: &GpuTensor,
        other: Option<&GpuTensor>,
        x: u64,
        xq: u64,
        y: u64,
        z: u64,
    ) -> Result<()> {
        ensure!(
            a.cols > 0 && a.cols <= 8192 && a.cols.is_multiple_of(512) && a.rows.is_multiple_of(8) && a.scale == 1.,
            "unsupported projection {:?} {}x{} scale={}",
            a.ty,
            a.rows,
            a.cols,
            a.scale
        );
        let constants = spec(a.ty)?;
        let q = if xq == 0 {
            let scratch = self.scratch();
            self.quant_xq(x, a.cols, a.cols, 1, scratch)?;
            scratch
        } else {
            xq
        };
        let (b, rows) = match other {
            None => (0u64, 0),
            Some(w) => {
                ensure!(
                    w.cols == a.cols && w.rows.is_multiple_of(8) && w.scale == 1. && z != 0,
                    "invalid paired projection"
                );
                if w.ty != a.ty {
                    self.burn_project(a, None, x, q, y, 0)?;
                    return self.burn_project(w, None, x, q, z, 0);
                }
                (w.ptr, w.rows)
            }
        };
        self.run(
            "burn_project",
            &constants,
            [(a.rows + rows) / 8, 1, 1],
            &[&a.ptr, &b, &q, &y, &z, &(a.rows as u32), &((a.cols / 256) as u32)],
        )
    }

    pub fn burn_gate(&self, table: u64, slots: u64, xq: u64, gate: u64, up: u64, offset: usize) -> Result<()> {
        self.run(
            "burn_expert_gate",
            &spec(GgmlType::Q4K)?,
            [64, 16, 2],
            &[&table, &slots, &xq, &gate, &up, &u32::try_from(offset)?],
        )
    }

    pub fn quant_xq(&self, x: u64, x_stride: usize, n: usize, nt: usize, out: u64) -> anyhow::Result<()> {
        self.run("quant_xq", &[0], [n.div_ceil(256), nt, 1], &[&x, &out, &0u64, &(x_stride as u32), &(n as u32)])
    }
    pub fn swiglu_q(&self, g: u64, u: u64, n: usize, rows: usize, xq: u64) -> anyhow::Result<u64> {
        self.run("quant_xq", &[0], [n.div_ceil(256), rows, 1], &[&g, &xq, &u, &(n as u32), &(n as u32)])?;
        Ok(xq)
    }
    pub fn rms_norm_q(
        &self,
        x: u64,
        x_stride: usize,
        w: u64,
        out: u64,
        out_stride: usize,
        n: usize,
        rows: usize,
        eps: f32,
        xq: u64,
        res: u64,
    ) -> anyhow::Result<()> {
        self.run(
            "rms_norm",
            &[0, (res != 0) as u32, 0, 0],
            [rows, 1, 1],
            &[
                &x,
                &w,
                &out,
                &xq,
                &(x_stride as u32),
                &(out_stride as u32),
                &(n as u32),
                &eps,
                &0u64,
                &0f64,
                &0u32,
                &0u32,
                &res,
                &0u64,
                &0u64,
                &0u64,
                &0u64,
            ],
        )
    }
    pub fn minicpm5_split_route(
        &self,
        p: u64,
        bias: u64,
        n: usize,
        k: usize,
        scale: f32,
        ids: u64,
        wts: u64,
        t: usize,
        table: u64,
        slots: u64,
        wh: u64,
        hits: u64,
    ) -> anyhow::Result<()> {
        ensure!(
            k > 0
                && k <= n.min(32)
                && n <= 512
                && t > 0
                && bias != 0
                && hits != 0
                && (table == 0 || (slots != 0 && wh != 0)),
            "invalid split router"
        );
        self.run(
            "minicpm5_route",
            &[],
            [t, 1, 1],
            &[&p, &bias, &ids, &wts, &table, &slots, &wh, &hits, &(n as u32), &(k as u32), &scale],
        )
    }
    pub fn sigmoid_mul(&self, x: u64, gate: u64, n: usize) -> anyhow::Result<()> {
        ensure!(n <= u32::MAX as usize, "sigmoid_mul: length exceeds shader range");
        if n == 0 {
            return Ok(());
        }
        self.run("minicpm5_sigmoid_mul", &[], [n.div_ceil(256), 1, 1], &[&x, &gate, &(n as u32)])
    }

    pub fn add(&self, x: u64, y: u64, n: usize) -> Result<()> {
        self.run("add", &[], [n.div_ceil(256), 1, 1], &[&x, &y, &(n as u32)])
    }
    pub fn dequant(&self, w: &GpuTensor, rows: usize, out: u64) -> Result<()> {
        ensure!(rows == 1 && w.cols == 2048, "embedding row");
        self.run("dequant", &self.wspec(w.ty), [rows, 1, 1], &[&w.ptr, &out, &2048u32, &1f32])
    }
    pub fn gemvn(&self, w: &GpuTensor, x: u64, xs: usize, y: u64, ys: usize, t: usize) -> Result<()> {
        ensure!(
            (w.ty, w.rows, w.cols, xs, ys, t) == (GgmlType::F32, 160, 2048, 2048, 160, 1) && x.is_multiple_of(16),
            "invalid decode router"
        );
        self.run(
            "gemv_f",
            &[0, 0, 1024, 0, 0, 1, 32, 1],
            [160, 1, 1],
            &[&w.ptr, &x, &y, &2048u32, &160u32, &2048u32, &160u32, &1f32],
        )
    }
    pub fn gemm_dense(&self, w: &GpuTensor, t: usize, x: u64, xs: usize, y: u64, ys: usize, act: i32) -> Result<()> {
        ensure!(
            (w.ty, w.rows, w.cols, xs, ys, act) == (GgmlType::F32, 160, 2048, 2048, 160, 0) && t <= 64,
            "invalid prefill router"
        );
        self.run(
            "gemm_f_dp",
            &self.wspec(w.ty),
            [3, 1, 1],
            &[&0u64, &w.ptr, &x, &0u64, &y, &(t as u32), &2048u32, &160u32, &160u32, &32u32, &0u32, &1f32],
        )
    }
    pub fn argmax_rows(&self, x: u64, n: usize, rows: usize, out: u64) -> Result<()> {
        ensure!(rows == 1 && n == 130560, "argmax size");
        let part = self.scratch();
        let args: &[&dyn Arg] = &[&x, &part, &out, &(n as u32)];
        self.run("argmax_rows", &[0, 0], [64, 1, 1], args)?;
        self.run("argmax_rows", &[0, 1], [1, 1, 1], args)
    }
    pub fn rope_neox(
        &self,
        x: u64,
        stride: usize,
        heads: usize,
        per: usize,
        n: usize,
        step: u64,
        base: f32,
    ) -> Result<()> {
        ensure!(n == 128 && stride == n && heads.is_multiple_of(per), "rotary shape");
        let ts = self.core.plan.theta((base as f64).powf(-2.0 / 128.));
        self.run(
            "rope_neox",
            &[],
            [heads / per, 1, 1],
            &[&x, &step, &ts, &128u32, &(per as u32), &128u32, &0u32, &64u32],
        )
    }
    pub fn kv_store(&self, k: u64, v: u64, kc: u64, vc: u64, n: usize, t: usize, step: u64, hd: usize) -> Result<()> {
        ensure!(n == 256 && hd == 128, "KV shape");
        self.run("kv_store", &[], [t, 1, 1], &[&k, &v, &kc, &vc, &step, &256u32, &((t * n) as u32), &128u32])
    }
    pub fn attn_prefill(
        &self,
        q: u64,
        kc: u64,
        vc: u64,
        qg: u64,
        y: u64,
        step: u64,
        t: usize,
        h: usize,
        kv: usize,
        hd: usize,
        scale: f32,
    ) -> Result<()> {
        ensure!((h, kv, hd, qg) == (32, 2, 128, 0), "prefill shape");
        self.run(
            "attn_prefill_dp",
            &[0, 4],
            [t.div_ceil(4), 32, 1],
            &[&q, &kc, &vc, &qg, &y, &step, &(t as u32), &32u32, &2u32, &scale],
        )
    }
    pub fn moe_combine_seq(
        &self,
        x: u64,
        ye: u64,
        wts: u64,
        inv: u64,
        k: usize,
        sh: u64,
        sg: u64,
        n: usize,
        t: usize,
    ) -> Result<()> {
        ensure!((k, n, sg) == (16, 2048, 0), "expert reduction");
        self.run("moe_combine_seq", &[], [t * 8, 1, 1], &[&x, &ye, &wts, &inv, &sh, &sg, &16u32, &2048u32, &(t as u32)])
    }
    pub fn moe_down_combine(
        &self,
        ty: GgmlType,
        rows: usize,
        cols: usize,
        w: u64,
        stride: usize,
        slots: u64,
        k: usize,
        _h: u64,
        _y: u64,
        xq: u64,
        x: u64,
        wh: u64,
        sh: u64,
        sg: u64,
        mb: u64,
        y_off: usize,
        step: u64,
        t: usize,
    ) -> Result<()> {
        ensure!(
            (rows, cols, k, t, sg, mb, y_off) == (2048, 512, 16, 1, 0, 0, 0) && xq != 0 && stride >> 63 == 1,
            "fused down shape"
        );
        self.run(
            "moe_down_combine",
            &self.wspec(ty),
            [512, 1, 1],
            &[
                &w,
                &slots,
                &xq,
                &(stride as u64),
                &x,
                &wh,
                &sh,
                &sg,
                &mb,
                &step,
                &0u64,
                &2048u32,
                &2u32,
                &16u32,
                &16u32,
                &0u32,
                &4u32,
            ],
        )
    }
}
