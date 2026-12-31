"""The strictly causal attention of Loom and WoWo as one Triton kernel (forward and backward), for speed only.

o_t = sum_{s < t} softmax_s(q_t . k_s) v_s over the keys of positions 0 .. Tk - 1, the queries being the positions
c0 .. c0 + Tq - 1 (Tk = c0 + Tq); a row with no key (position 0) gives 0. The scale is 1 (q carries 1 / sqrt(d)).

Why: the keys are d + r wide (64 + 16) and the values d (64). The flash kernel needs one head width and rounds it up
to its 96 template, so it computes q.k over 96 and p.v over 96 (values padded). Here q.k is two dots (64 and 16) and
p.v is 64 wide: about 0.75 of the flash FLOPs. GQA reads KV head h // (H / Hkv) in place (no repeat).

Layouts: q [B, H, Tq, Dq], k [B, Hkv, Tk, Dq], v [B, Hkv, Tk, Dv] with any strides but a unit last stride (q is a
transposed view); the output is [B, Tq, H, Dv] contiguous (what the layer adds to the bypass). bf16 in, fp32
accumulation; dq is accumulated with fp32 atomics as in the flash backward (not bitwise deterministic, like it). The
reference is common.strict_attention (tests/test_kernels.py compares the two). Measured on the RTX 4090
(B 2, 8 heads, T 8192, fwd + bwd): 4.75 ms against 6.10 ms for flash with padded values.
"""
import torch
import triton
import triton.language as tl

LOG2E = tl.constexpr(1.4426950408889634)


@triton.jit
def _fwd(Q, K, V, O, LSE,
         sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, sot, soh,
         H, G, Tq, Tk, c0,
         DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    hk = h // G
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_c, offs_r, offs_v = tl.arange(0, DC), tl.arange(0, DR), tl.arange(0, DV)
    offs_n0 = tl.arange(0, BN)
    qp = Q + b * sqb + h * sqh + offs_m[:, None] * sqt
    mq = offs_m[:, None] < Tq
    qc = tl.load(qp + offs_c[None, :], mask=mq, other=0.0)
    qr = tl.load(qp + DC + offs_r[None, :], mask=mq, other=0.0)
    kbase = K + b * skb + hk * skh
    vbase = V + b * svb + hk * svh
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, DV], tl.float32)
    pos = c0 + offs_m  # global positions of the queries; key s visible iff s < pos
    lo_full = c0 + pid_m * BM  # keys < lo_full are visible to every query of the block
    hi = tl.minimum(c0 + pid_m * BM + BM - 1, Tk)  # keys >= hi are visible to none
    n_full = (lo_full // BN) * BN
    for start_n in range(0, n_full, BN):
        offs_n = start_n + offs_n0
        kc = tl.load(kbase + offs_n[None, :] * skt + offs_c[:, None])
        kr = tl.load(kbase + offs_n[None, :] * skt + DC + offs_r[:, None])
        s = (tl.dot(qc, kc) + tl.dot(qr, kr)) * LOG2E
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vbase + offs_n[:, None] * svt + offs_v[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    for start_n in range(n_full, hi, BN):
        offs_n = start_n + offs_n0
        mn = offs_n < Tk
        kc = tl.load(kbase + offs_n[None, :] * skt + offs_c[:, None], mask=mn[None, :], other=0.0)
        kr = tl.load(kbase + offs_n[None, :] * skt + DC + offs_r[:, None], mask=mn[None, :], other=0.0)
        s = (tl.dot(qc, kc) + tl.dot(qr, kr)) * LOG2E
        vis = (offs_n[None, :] < pos[:, None]) & mn[None, :]
        s = tl.where(vis, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vbase + offs_n[:, None] * svt + offs_v[None, :], mask=mn[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse = tl.where(empty, float("inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))  # base 2; inf: p = 0 in backward
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sot + offs_v[None, :], o.to(O.dtype.element_ty), mask=mq)
    tl.store(LSE + bh * Tq + offs_m, lse, mask=offs_m < Tq)


@triton.jit
def _bwd_pre(O, DO, DELTA, sob, sot, soh, H, Tq, DV: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_v = tl.arange(0, DV)
    mq = offs_m[:, None] < Tq
    off = b * sob + h * soh + offs_m[:, None] * sot + offs_v[None, :]
    o = tl.load(O + off, mask=mq, other=0.0).to(tl.float32)
    do = tl.load(DO + off, mask=mq, other=0.0).to(tl.float32)
    tl.store(DELTA + bh * Tq + offs_m, tl.sum(o * do, 1), mask=offs_m < Tq)


@triton.jit
def _bwd_dkdv(Q, K, V, DO, LSE, DELTA, DK, DV_,
              sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, sot, soh,
              sdkb, sdkh, sdkt, sdvb, sdvh, sdvt, DQA,
              H, HK, G, Tq, Tk, c0,
              DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              ATOMIC_DQ: tl.constexpr):
    pid_n = tl.program_id(0)
    bhk = tl.program_id(1)
    b, hk = bhk // HK, bhk % HK
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_c, offs_r, offs_v = tl.arange(0, DC), tl.arange(0, DR), tl.arange(0, DV)
    offs_m0 = tl.arange(0, BM)
    mn = offs_n[:, None] < Tk
    kp = K + b * skb + hk * skh + offs_n[:, None] * skt
    kc = tl.load(kp + offs_c[None, :], mask=mn, other=0.0)
    kr = tl.load(kp + DC + offs_r[None, :], mask=mn, other=0.0)
    v = tl.load(V + b * svb + hk * svh + offs_n[:, None] * svt + offs_v[None, :], mask=mn, other=0.0)
    dkc = tl.zeros([BN, DC], tl.float32)
    dkr = tl.zeros([BN, DR], tl.float32)
    dv = tl.zeros([BN, DV], tl.float32)
    # queries that see some key of the block: pos = c0 + i > pid_n * BN, i.e. i >= pid_n * BN - c0 + 1
    i_lo = tl.maximum(pid_n * BN - c0 + 1, 0)
    m_lo = (i_lo // BM) * BM
    # queries that see every key of the block: c0 + i > pid_n * BN + BN - 1, i.e. i >= pid_n * BN + BN - c0
    i_full = tl.maximum(pid_n * BN + BN - c0, 0)
    m_full = tl.minimum(((i_full + BM - 1) // BM) * BM, ((Tq + BM - 1) // BM) * BM)
    for g in range(0, G):
        h = hk * G + g
        bh = b * H + h
        qbase = Q + b * sqb + h * sqh
        dobase = DO + b * sob + h * soh
        for start_m in range(m_lo, m_full, BM):  # masked blocks (the diagonal)
            offs_m = start_m + offs_m0
            mq = offs_m < Tq
            qc = tl.load(qbase + offs_m[:, None] * sqt + offs_c[None, :], mask=mq[:, None], other=0.0)
            qr = tl.load(qbase + offs_m[:, None] * sqt + DC + offs_r[None, :], mask=mq[:, None], other=0.0)
            lse = tl.load(LSE + bh * Tq + offs_m, mask=mq, other=float("inf"))
            st = (tl.dot(kc, tl.trans(qc)) + tl.dot(kr, tl.trans(qr))) * LOG2E  # [BN, BM]
            pt = tl.exp2(st - lse[None, :])
            vis = (offs_n[:, None] < (c0 + offs_m)[None, :]) & mn
            pt = tl.where(vis, pt, 0.0)
            do = tl.load(dobase + offs_m[:, None] * sot + offs_v[None, :], mask=mq[:, None], other=0.0)
            dv += tl.dot(pt.to(do.dtype), do)
            dpt = tl.dot(v, tl.trans(do))
            delta = tl.load(DELTA + bh * Tq + offs_m, mask=mq, other=0.0)
            dst = (pt * (dpt - delta[None, :])).to(qc.dtype)
            dkc += tl.dot(dst, qc)
            dkr += tl.dot(dst, qr)
            if ATOMIC_DQ:  # dq [BM, Dq] fp32 (row-major [B * H, Tq, Dq]) += ds k
                dqp = DQA + (bh * Tq + offs_m[:, None]) * (DC + DR)
                tl.atomic_add(dqp + offs_c[None, :], tl.dot(tl.trans(dst), kc.to(dst.dtype)), mask=mq[:, None],
                              sem="relaxed")
                tl.atomic_add(dqp + DC + offs_r[None, :], tl.dot(tl.trans(dst), kr.to(dst.dtype)), mask=mq[:, None],
                              sem="relaxed")
        for start_m in range(m_full, Tq, BM):  # unmasked blocks (only the tail may run past Tq)
            offs_m = start_m + offs_m0
            mq = offs_m < Tq
            qc = tl.load(qbase + offs_m[:, None] * sqt + offs_c[None, :], mask=mq[:, None], other=0.0)
            qr = tl.load(qbase + offs_m[:, None] * sqt + DC + offs_r[None, :], mask=mq[:, None], other=0.0)
            lse = tl.load(LSE + bh * Tq + offs_m, mask=mq, other=float("inf"))
            st = (tl.dot(kc, tl.trans(qc)) + tl.dot(kr, tl.trans(qr))) * LOG2E
            pt = tl.exp2(st - lse[None, :])
            do = tl.load(dobase + offs_m[:, None] * sot + offs_v[None, :], mask=mq[:, None], other=0.0)
            dv += tl.dot(pt.to(do.dtype), do)
            dpt = tl.dot(v, tl.trans(do))
            delta = tl.load(DELTA + bh * Tq + offs_m, mask=mq, other=0.0)
            dst = (pt * (dpt - delta[None, :])).to(qc.dtype)
            dkc += tl.dot(dst, qc)
            dkr += tl.dot(dst, qr)
            if ATOMIC_DQ:  # dq [BM, Dq] fp32 (row-major [B * H, Tq, Dq]) += ds k
                dqp = DQA + (bh * Tq + offs_m[:, None]) * (DC + DR)
                tl.atomic_add(dqp + offs_c[None, :], tl.dot(tl.trans(dst), kc.to(dst.dtype)), mask=mq[:, None],
                              sem="relaxed")
                tl.atomic_add(dqp + DC + offs_r[None, :], tl.dot(tl.trans(dst), kr.to(dst.dtype)), mask=mq[:, None],
                              sem="relaxed")
    dkp = DK + b * sdkb + hk * sdkh + offs_n[:, None] * sdkt
    tl.store(dkp + offs_c[None, :], dkc.to(DK.dtype.element_ty), mask=mn)
    tl.store(dkp + DC + offs_r[None, :], dkr.to(DK.dtype.element_ty), mask=mn)
    tl.store(DV_ + b * sdvb + hk * sdvh + offs_n[:, None] * sdvt + offs_v[None, :], dv.to(DV_.dtype.element_ty),
             mask=mn)


@triton.jit
def _bwd_dq(Q, K, V, DO, LSE, DELTA, DQ,
            sqb, sqh, sqt, skb, skh, skt, svb, svh, svt, sob, sot, soh, sdqb, sdqh, sdqt,
            H, G, Tq, Tk, c0,
            DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    hk = h // G
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_c, offs_r, offs_v = tl.arange(0, DC), tl.arange(0, DR), tl.arange(0, DV)
    offs_n0 = tl.arange(0, BN)
    mq = offs_m < Tq
    qp = Q + b * sqb + h * sqh + offs_m[:, None] * sqt
    qc = tl.load(qp + offs_c[None, :], mask=mq[:, None], other=0.0)
    qr = tl.load(qp + DC + offs_r[None, :], mask=mq[:, None], other=0.0)
    do = tl.load(DO + b * sob + h * soh + offs_m[:, None] * sot + offs_v[None, :], mask=mq[:, None], other=0.0)
    lse = tl.load(LSE + bh * Tq + offs_m, mask=mq, other=float("inf"))
    delta = tl.load(DELTA + bh * Tq + offs_m, mask=mq, other=0.0)
    kbase = K + b * skb + hk * skh
    vbase = V + b * svb + hk * svh
    dqc = tl.zeros([BM, DC], tl.float32)
    dqr = tl.zeros([BM, DR], tl.float32)
    pos = c0 + offs_m
    lo_full = c0 + pid_m * BM
    hi = tl.minimum(c0 + pid_m * BM + BM - 1, Tk)
    n_full = (lo_full // BN) * BN
    for start_n in range(0, n_full, BN):
        offs_n = start_n + offs_n0
        kc = tl.load(kbase + offs_n[:, None] * skt + offs_c[None, :])
        kr = tl.load(kbase + offs_n[:, None] * skt + DC + offs_r[None, :])
        s = (tl.dot(qc, tl.trans(kc)) + tl.dot(qr, tl.trans(kr))) * LOG2E
        p = tl.exp2(s - lse[:, None])
        v = tl.load(vbase + offs_n[:, None] * svt + offs_v[None, :])
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(kc.dtype)
        dqc += tl.dot(ds, kc)
        dqr += tl.dot(ds, kr)
    for start_n in range(n_full, hi, BN):
        offs_n = start_n + offs_n0
        mn = offs_n < Tk
        kc = tl.load(kbase + offs_n[:, None] * skt + offs_c[None, :], mask=mn[:, None], other=0.0)
        kr = tl.load(kbase + offs_n[:, None] * skt + DC + offs_r[None, :], mask=mn[:, None], other=0.0)
        s = (tl.dot(qc, tl.trans(kc)) + tl.dot(qr, tl.trans(kr))) * LOG2E
        p = tl.exp2(s - lse[:, None])
        vis = (offs_n[None, :] < pos[:, None]) & mn[None, :]
        p = tl.where(vis, p, 0.0)
        v = tl.load(vbase + offs_n[:, None] * svt + offs_v[None, :], mask=mn[:, None], other=0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = (p * (dp - delta[:, None])).to(kc.dtype)
        dqc += tl.dot(ds, kc)
        dqr += tl.dot(ds, kr)
    dqp = DQ + b * sdqb + h * sdqh + offs_m[:, None] * sdqt
    tl.store(dqp + offs_c[None, :], dqc.to(DQ.dtype.element_ty), mask=mq[:, None])
    tl.store(dqp + DC + offs_r[None, :], dqr.to(DQ.dtype.element_ty), mask=mq[:, None])


CFG = dict(fwd=(64, 32, 4, 2), dkdv=(64, 64, 4, 1), dq=(64, 64, 4, 3), pre=128, atomic=True)  # BM, BN, warps, stages


class _StrictAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, c0, dc):
        B, H, Tq, Dq = q.shape
        HK, Tk, Dv = k.shape[1], k.shape[2], v.shape[-1]
        assert Tk == c0 + Tq and q.stride(-1) == k.stride(-1) == v.stride(-1) == 1 and H % HK == 0
        o = torch.empty(B, Tq, H, Dv, device=q.device, dtype=q.dtype)
        lse = torch.empty(B * H, Tq, device=q.device, dtype=torch.float32)
        BM, BN, w, st = CFG["fwd"]
        _fwd[(triton.cdiv(Tq, BM), B * H)](
            q, k, v, o, lse, q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
            v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2),
            H, H // HK, Tq, Tk, c0, DC=dc, DR=Dq - dc, DV=Dv, BM=BM, BN=BN, num_warps=w, num_stages=st)
        ctx.save_for_backward(q, k, v, o, lse)
        ctx.c0, ctx.dc = c0, dc
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, lse = ctx.saved_tensors
        c0, dc = ctx.c0, ctx.dc
        B, H, Tq, Dq = q.shape
        HK, Tk, Dv = k.shape[1], k.shape[2], v.shape[-1]
        do = do.contiguous()
        delta = torch.empty_like(lse)
        BMp = CFG["pre"]
        _bwd_pre[(triton.cdiv(Tq, BMp), B * H)](o, do, delta, o.stride(0), o.stride(1), o.stride(2), H, Tq,
                                                 DV=Dv, BM=BMp)
        dk, dv = torch.empty_like(k), torch.empty_like(v)
        atomic = CFG["atomic"]
        dqa = torch.zeros(B * H, Tq, Dq, device=q.device, dtype=torch.float32) if atomic else lse
        qs = (q.stride(0), q.stride(1), q.stride(2), k.stride(0), k.stride(1), k.stride(2),
              v.stride(0), v.stride(1), v.stride(2), o.stride(0), o.stride(1), o.stride(2))
        BM, BN, w, st = CFG["dkdv"]
        _bwd_dkdv[(triton.cdiv(Tk, BN), B * HK)](
            q, k, v, do, lse, delta, dk, dv, *qs, dk.stride(0), dk.stride(1), dk.stride(2),
            dv.stride(0), dv.stride(1), dv.stride(2), dqa, H, HK, H // HK, Tq, Tk, c0,
            DC=dc, DR=Dq - dc, DV=Dv, BM=BM, BN=BN, ATOMIC_DQ=atomic, num_warps=w, num_stages=st)
        if atomic:
            return dqa.view(B, H, Tq, Dq).to(q.dtype), dk, dv, None, None
        dq = torch.empty_like(q)
        BM, BN, w, st = CFG["dq"]
        _bwd_dq[(triton.cdiv(Tq, BM), B * H)](
            q, k, v, do, lse, delta, dq, *qs, dq.stride(0), dq.stride(1), dq.stride(2), H, H // HK, Tq, Tk, c0,
            DC=dc, DR=Dq - dc, DV=Dv, BM=BM, BN=BN, num_warps=w, num_stages=st)
        return dq, dk, dv, None, None


@torch.compiler.disable
def strict_attention_triton(q, k, v, c0, dc):
    """q [B, H, Tq, dc + r], k [B, Hkv, c0 + Tq, dc + r], v [B, Hkv, c0 + Tq, Dv] -> o [B, Tq, H, Dv]."""
    return _StrictAttn.apply(q, k, v, c0, dc)
