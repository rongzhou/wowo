"""LastKV's attention for one chunk (Loom, WoWo), reading the source's history in place (forward and backward), for
speed only: the same function as lastkv.LastKV with common.strict_attention, up to rounding.

The keys of the call at chunk c (queries at positions c0 .. c0 + C - 1, c0 = c C) are, by position s:
  s < nh            the source's own K/V, read from the history buffers KH / VH [B, Hkv, T, *] (positions 0 .. T - 1)
  nh <= s < c0      (only when blending, nh = c0 - C) the blend pk + a (sk - pk) of the call's own previous chunk
                    (pk, pv) and the source's previous chunk (sk, sv), a = alpha[head], computed in fp32 in the kernel
  c0 <= s           the call's own chunk (k, v), strictly causal (s < t)
The source itself reads its whole history from KH (nh = c0, no blend). Every history key is visible to every query.

Why: the engine used to concatenate, per call, the source's chunks with the blended chunk and its own (a copy of the
whole history per call and chunk), and autograd then summed the source's key/value gradients chunk by chunk in bf16.
Here the history is read where it is, and the gradients of the source's keys and values are accumulated in place in
fp32 (dKH / dVH, one buffer per micro-batch): every call adds its share for the keys it read (the history and a times
the blended chunk); the source's own call at chunk j takes the sum for its chunk on its way back (inject). The
dependency order of autograd guarantees that every reader of chunk j has run its backward before (each reader at a
later chunk depends on the source's chunk j + 1, which depends on chunk j through the explicit blend inputs sk, sv).

Layouts as in attention.py: q [B, H, C, Dq], k [B, Hkv, C, Dq], v [B, Hkv, C, Dv] with any strides but a unit last
stride; o [B, C, H, Dv]. dq is accumulated with fp32 atomics (not bitwise deterministic), as is d alpha.
"""
import torch
import triton
import triton.language as tl

from .attention import LOG2E

CFG = dict(fwd=(128, 32, 8, 3), dkdv=(64, 64, 4, 1), pre=128)  # BM, BN, warps, stages (swept: B 2, C 1024, RTX 4090)


@triton.jit
def _upd(qc, qr, kc, kr, v, m_i, l_i, acc):
    """One block of keys every query of the block sees (online softmax, base 2)."""
    s = (tl.dot(qc, kc) + tl.dot(qr, kr)) * LOG2E
    m_new = tl.maximum(m_i, tl.max(s, 1))
    p = tl.exp2(s - m_new[:, None])
    alpha = tl.exp2(m_i - m_new)
    l_i = l_i * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, l_i, acc


@triton.jit
def _fwd(Q, K, V, KH, VH, PK, PV, SK, SV, AL, O, LSE,
         sqb, sqh, sqt, skb, skh, skt, svb, svh, svt,
         shb, shh, sht, sgb, sgh, sgt,
         spb, sph, spt, srb, srh, srt,
         ssb, ssh, sst, sub, suh, sut,
         sob, sot, soh,
         H, G, Tq, c0, nh,
         DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
         BLEND: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    hk = h // G
    offs_m = pid_m * BM + tl.arange(0, BM)  # local query index i (position c0 + i)
    offs_c, offs_r, offs_v = tl.arange(0, DC), tl.arange(0, DR), tl.arange(0, DV)
    offs_n0 = tl.arange(0, BN)
    qp = Q + b * sqb + h * sqh + offs_m[:, None] * sqt
    qc = tl.load(qp + offs_c[None, :])
    qr = tl.load(qp + DC + offs_r[None, :])
    m_i = tl.full([BM], float("-inf"), tl.float32)
    l_i = tl.zeros([BM], tl.float32)
    acc = tl.zeros([BM, DV], tl.float32)
    # the source's history
    hb, gb = KH + b * shb + hk * shh, VH + b * sgb + hk * sgh
    for start_n in range(0, nh, BN):
        offs_n = start_n + offs_n0
        kc = tl.load(hb + offs_n[None, :] * sht + offs_c[:, None])
        kr = tl.load(hb + offs_n[None, :] * sht + DC + offs_r[:, None])
        v = tl.load(gb + offs_n[:, None] * sgt + offs_v[None, :])
        m_i, l_i, acc = _upd(qc, qr, kc, kr, v, m_i, l_i, acc)
    # the blended previous chunk
    if BLEND:
        a = tl.load(AL + hk)
        pb, rb = PK + b * spb + hk * sph, PV + b * srb + hk * srh
        sb, ub = SK + b * ssb + hk * ssh, SV + b * sub + hk * suh
        for start_n in range(0, c0 - nh, BN):
            offs_n = start_n + offs_n0
            p1 = tl.load(pb + offs_n[None, :] * spt + offs_c[:, None]).to(tl.float32)
            s1 = tl.load(sb + offs_n[None, :] * sst + offs_c[:, None]).to(tl.float32)
            kc = (p1 + a * (s1 - p1)).to(qc.dtype)
            p1 = tl.load(pb + offs_n[None, :] * spt + DC + offs_r[:, None]).to(tl.float32)
            s1 = tl.load(sb + offs_n[None, :] * sst + DC + offs_r[:, None]).to(tl.float32)
            kr = (p1 + a * (s1 - p1)).to(qc.dtype)
            p2 = tl.load(rb + offs_n[:, None] * srt + offs_v[None, :]).to(tl.float32)
            s2 = tl.load(ub + offs_n[:, None] * sut + offs_v[None, :]).to(tl.float32)
            v = (p2 + a * (s2 - p2)).to(qc.dtype)
            m_i, l_i, acc = _upd(qc, qr, kc, kr, v, m_i, l_i, acc)
    # the own chunk: local key j visible iff j < i
    kb, vb = K + b * skb + hk * skh, V + b * svb + hk * svh
    n_full = ((pid_m * BM) // BN) * BN
    for start_n in range(0, n_full, BN):
        offs_n = start_n + offs_n0
        kc = tl.load(kb + offs_n[None, :] * skt + offs_c[:, None])
        kr = tl.load(kb + offs_n[None, :] * skt + DC + offs_r[:, None])
        v = tl.load(vb + offs_n[:, None] * svt + offs_v[None, :])
        m_i, l_i, acc = _upd(qc, qr, kc, kr, v, m_i, l_i, acc)
    hi = tl.minimum(pid_m * BM + BM - 1, Tq)
    for start_n in range(n_full, hi, BN):
        offs_n = start_n + offs_n0
        kc = tl.load(kb + offs_n[None, :] * skt + offs_c[:, None])
        kr = tl.load(kb + offs_n[None, :] * skt + DC + offs_r[:, None])
        s = (tl.dot(qc, kc) + tl.dot(qr, kr)) * LOG2E
        s = tl.where(offs_n[None, :] < offs_m[:, None], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_safe[:, None])
        alpha = tl.exp2(m_i - m_safe)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(vb + offs_n[:, None] * svt + offs_v[None, :])
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    empty = l_i == 0.0
    o = acc / tl.where(empty, 1.0, l_i)[:, None]
    lse = tl.where(empty, float("inf"), m_i + tl.log2(tl.where(empty, 1.0, l_i)))
    tl.store(O + b * sob + h * soh + offs_m[:, None] * sot + offs_v[None, :], o.to(O.dtype.element_ty))
    tl.store(LSE + bh * Tq + offs_m, lse)


@triton.jit
def _bwd_pre(O, DO, DELTA, sob, sot, soh, H, Tq, DV: tl.constexpr, BM: tl.constexpr):
    pid_m = tl.program_id(0)
    bh = tl.program_id(1)
    b, h = bh // H, bh % H
    offs_m = pid_m * BM + tl.arange(0, BM)
    off = b * sob + h * soh + offs_m[:, None] * sot + tl.arange(0, DV)[None, :]
    o = tl.load(O + off).to(tl.float32)
    do = tl.load(DO + off).to(tl.float32)
    tl.store(DELTA + bh * Tq + offs_m, tl.sum(o * do, 1))


@triton.jit
def _acc_hist(DKH, DVH, base, TT, offs_s, offs_c, offs_r, offs_v, dkc, dkr, dv, w,
              DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr):
    """DKH[s] += w dk, DVH[s] += w dv (fp32, contiguous [B, HK, TT, *]; base = b HK + hk)."""
    DQ_: tl.constexpr = DC + DR
    kp = DKH + (base * TT + offs_s[:, None]) * DQ_
    tl.store(kp + offs_c[None, :], tl.load(kp + offs_c[None, :]) + w * dkc)
    tl.store(kp + DC + offs_r[None, :], tl.load(kp + DC + offs_r[None, :]) + w * dkr)
    vp = DVH + (base * TT + offs_s[:, None]) * DV + offs_v[None, :]
    tl.store(vp, tl.load(vp) + w * dv)


@triton.jit
def _bwd_dkdv(Q, K, V, KH, VH, PK, PV, SK, SV, AL, DO, LSE, DELTA,
              DK, DV_, DKH, DVH, DPK, DPV, DAL, DQA,
              sqb, sqh, sqt, skb, skh, skt, svb, svh, svt,
              shb, shh, sht, sgb, sgh, sgt,
              spb, sph, spt, srb, srh, srt,
              ssb, ssh, sst, sub, suh, sut,
              sob, sot, soh,
              H, HK, G, Tq, c0, nh, TT,
              DC: tl.constexpr, DR: tl.constexpr, DV: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              BLEND: tl.constexpr):
    """One program per block of BN keys (global positions s0 .. s0 + BN - 1, all in one region). DK, DV_, DPK, DPV
    contiguous [B, HK, C, *]; DKH, DVH contiguous fp32 [B, HK, T, *]; DQA fp32 [B * H, Tq, DC + DR]."""
    pid_n = tl.program_id(0)
    bhk = tl.program_id(1)
    b, hk = bhk // HK, bhk % HK
    s0 = pid_n * BN
    offs_s = s0 + tl.arange(0, BN)  # global key positions
    offs_c, offs_r, offs_v = tl.arange(0, DC), tl.arange(0, DR), tl.arange(0, DV)
    offs_m0 = tl.arange(0, BM)
    DQ_: tl.constexpr = DC + DR
    if s0 < nh:  # history
        kp = KH + b * shb + hk * shh + offs_s[:, None] * sht
        kc = tl.load(kp + offs_c[None, :])
        kr = tl.load(kp + DC + offs_r[None, :])
        v = tl.load(VH + b * sgb + hk * sgh + offs_s[:, None] * sgt + offs_v[None, :])
    elif s0 < c0:  # blend (BLEND only)
        a = tl.load(AL + hk)
        j = offs_s - nh
        pp, sp = PK + b * spb + hk * sph + j[:, None] * spt, SK + b * ssb + hk * ssh + j[:, None] * sst
        p1, s1 = tl.load(pp + offs_c[None, :]).to(tl.float32), tl.load(sp + offs_c[None, :]).to(tl.float32)
        kc = (p1 + a * (s1 - p1)).to(K.dtype.element_ty)
        p1, s1 = tl.load(pp + DC + offs_r[None, :]).to(tl.float32), tl.load(sp + DC + offs_r[None, :]).to(tl.float32)
        kr = (p1 + a * (s1 - p1)).to(K.dtype.element_ty)
        p2 = tl.load(PV + b * srb + hk * srh + j[:, None] * srt + offs_v[None, :]).to(tl.float32)
        s2 = tl.load(SV + b * sub + hk * suh + j[:, None] * sut + offs_v[None, :]).to(tl.float32)
        v = (p2 + a * (s2 - p2)).to(K.dtype.element_ty)
    else:  # own chunk
        j = offs_s - c0
        kp = K + b * skb + hk * skh + j[:, None] * skt
        kc = tl.load(kp + offs_c[None, :])
        kr = tl.load(kp + DC + offs_r[None, :])
        v = tl.load(V + b * svb + hk * svh + j[:, None] * svt + offs_v[None, :])
    dkc = tl.zeros([BN, DC], tl.float32)
    dkr = tl.zeros([BN, DR], tl.float32)
    dv = tl.zeros([BN, DV], tl.float32)
    # queries that see some key of the block: c0 + i > s0, i.e. i >= s0 - c0 + 1; every key: i >= s0 + BN - c0
    i_lo = tl.maximum(s0 - c0 + 1, 0)
    m_lo = (i_lo // BM) * BM
    i_full = tl.maximum(s0 + BN - c0, 0)
    m_full = tl.minimum(((i_full + BM - 1) // BM) * BM, Tq)
    for g in range(0, G):
        h = hk * G + g
        bh = b * H + h
        qbase = Q + b * sqb + h * sqh
        dobase = DO + b * sob + h * soh
        for start_m in range(m_lo, m_full, BM):  # the diagonal of the own chunk
            offs_m = start_m + offs_m0
            qc = tl.load(qbase + offs_m[:, None] * sqt + offs_c[None, :])
            qr = tl.load(qbase + offs_m[:, None] * sqt + DC + offs_r[None, :])
            lse = tl.load(LSE + bh * Tq + offs_m)
            st = (tl.dot(kc, tl.trans(qc)) + tl.dot(kr, tl.trans(qr))) * LOG2E
            pt = tl.exp2(st - lse[None, :])
            pt = tl.where(offs_s[:, None] < (c0 + offs_m)[None, :], pt, 0.0)
            do = tl.load(dobase + offs_m[:, None] * sot + offs_v[None, :])
            dv += tl.dot(pt.to(do.dtype), do)
            dpt = tl.dot(v, tl.trans(do))
            delta = tl.load(DELTA + bh * Tq + offs_m)
            dst = (pt * (dpt - delta[None, :])).to(qc.dtype)
            dkc += tl.dot(dst, qc)
            dkr += tl.dot(dst, qr)
            dqp = DQA + (bh * Tq + offs_m[:, None]) * DQ_
            tl.atomic_add(dqp + offs_c[None, :], tl.dot(tl.trans(dst), kc), sem="relaxed")
            tl.atomic_add(dqp + DC + offs_r[None, :], tl.dot(tl.trans(dst), kr), sem="relaxed")
        for start_m in range(m_full, Tq, BM):  # every query sees every key of the block
            offs_m = start_m + offs_m0
            qc = tl.load(qbase + offs_m[:, None] * sqt + offs_c[None, :])
            qr = tl.load(qbase + offs_m[:, None] * sqt + DC + offs_r[None, :])
            lse = tl.load(LSE + bh * Tq + offs_m)
            st = (tl.dot(kc, tl.trans(qc)) + tl.dot(kr, tl.trans(qr))) * LOG2E
            pt = tl.exp2(st - lse[None, :])
            do = tl.load(dobase + offs_m[:, None] * sot + offs_v[None, :])
            dv += tl.dot(pt.to(do.dtype), do)
            dpt = tl.dot(v, tl.trans(do))
            delta = tl.load(DELTA + bh * Tq + offs_m)
            dst = (pt * (dpt - delta[None, :])).to(qc.dtype)
            dkc += tl.dot(dst, qc)
            dkr += tl.dot(dst, qr)
            dqp = DQA + (bh * Tq + offs_m[:, None]) * DQ_
            tl.atomic_add(dqp + offs_c[None, :], tl.dot(tl.trans(dst), kc), sem="relaxed")
            tl.atomic_add(dqp + DC + offs_r[None, :], tl.dot(tl.trans(dst), kr), sem="relaxed")
    base = (b * HK + hk).to(tl.int64)
    if s0 < nh:  # the source's history: accumulate in place (one program per key block, launches in sequence)
        _acc_hist(DKH, DVH, base, TT, offs_s, offs_c, offs_r, offs_v, dkc, dkr, dv, 1.0, DC, DR, DV)
    elif s0 < c0:  # the blended chunk: a times to the source's previous chunk
        a = tl.load(AL + hk)
        j = offs_s - nh
        _acc_hist(DKH, DVH, base, TT, offs_s, offs_c, offs_r, offs_v, dkc, dkr, dv, a, DC, DR, DV)
        # the own previous chunk's share, (1 - a) times
        T_C = c0 - nh
        pkp = DPK + (base * T_C + j[:, None]) * DQ_
        tl.store(pkp + offs_c[None, :], ((1.0 - a) * dkc).to(DPK.dtype.element_ty))
        tl.store(pkp + DC + offs_r[None, :], ((1.0 - a) * dkr).to(DPK.dtype.element_ty))
        tl.store(DPV + (base * T_C + j[:, None]) * DV + offs_v[None, :], ((1.0 - a) * dv).to(DPV.dtype.element_ty))
        # d a = sum dK (sk - pk) + dV (sv - pv)
        pp, sp = PK + b * spb + hk * sph + j[:, None] * spt, SK + b * ssb + hk * ssh + j[:, None] * sst
        da = tl.sum(dkc * (tl.load(sp + offs_c[None, :]).to(tl.float32) - tl.load(pp + offs_c[None, :]).to(tl.float32)))
        da += tl.sum(dkr * (tl.load(sp + DC + offs_r[None, :]).to(tl.float32)
                            - tl.load(pp + DC + offs_r[None, :]).to(tl.float32)))
        da += tl.sum(dv * (tl.load(SV + b * sub + hk * suh + j[:, None] * sut + offs_v[None, :]).to(tl.float32)
                           - tl.load(PV + b * srb + hk * srh + j[:, None] * srt + offs_v[None, :]).to(tl.float32)))
        tl.atomic_add(DAL + hk, da, sem="relaxed")
    else:
        j = offs_s - c0
        dkp = DK + (base * Tq + j[:, None]) * DQ_
        tl.store(dkp + offs_c[None, :], dkc.to(DK.dtype.element_ty))
        tl.store(dkp + DC + offs_r[None, :], dkr.to(DK.dtype.element_ty))
        tl.store(DV_ + (base * Tq + j[:, None]) * DV + offs_v[None, :], dv.to(DV_.dtype.element_ty))


class HistBuffers:
    """The source's keys and values by position (KH bf16 [B, Hkv, T, Dq], VH [B, Hkv, T, Dv]) and the fp32 sums of
    their gradients (dKH, dVH), reused from micro-batch to micro-batch (and across CUDA graph replays)."""

    def __init__(self, B, HK, T, Dq, Dv, device, dtype):
        self.KH = torch.zeros(B, HK, T, Dq, device=device, dtype=dtype)
        self.VH = torch.zeros(B, HK, T, Dv, device=device, dtype=dtype)
        self.dKH = torch.zeros(B, HK, T, Dq, device=device, dtype=torch.float32)
        self.dVH = torch.zeros(B, HK, T, Dv, device=device, dtype=torch.float32)

    def start(self):
        """At the start of a forward: the gradient sums of the previous micro-batch were taken."""
        self.dKH.zero_()
        self.dVH.zero_()


def _strides(t):
    return t.stride(0), t.stride(1), t.stride(2)


class _Inject(torch.autograd.Function):
    """The source's own k, v at chunk [c0, c0 + C): stored into KH / VH; on the way back, the readers' fp32 gradient
    sums for these positions are added."""

    @staticmethod
    def forward(ctx, k, v, buf, c0):
        C = k.shape[2]
        buf.KH[:, :, c0:c0 + C].copy_(k)
        buf.VH[:, :, c0:c0 + C].copy_(v)
        ctx.buf, ctx.c0, ctx.C = buf, c0, C
        return k.view_as(k), v.view_as(v)

    @staticmethod
    def backward(ctx, gk, gv):
        s = slice(ctx.c0, ctx.c0 + ctx.C)
        hk, hv = ctx.buf.dKH[:, :, s], ctx.buf.dVH[:, :, s]
        gk = hk.to(ctx.buf.KH.dtype) if gk is None else (gk.float() + hk).to(gk.dtype)
        gv = hv.to(ctx.buf.VH.dtype) if gv is None else (gv.float() + hv).to(gv.dtype)
        return gk, gv, None, None


@torch.compiler.disable
def inject(k, v, buf, c0):
    return _Inject.apply(k, v, buf, c0)


class _HistAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pk, pv, sk, sv, alpha, buf, c0, nh, dc):
        B, H, Tq, Dq = q.shape
        HK, Dv = k.shape[1], v.shape[-1]
        blend = nh < c0
        assert q.stride(-1) == k.stride(-1) == v.stride(-1) == 1 and H % HK == 0 and k.shape[2] == Tq
        assert Tq % 128 == 0 and c0 % 128 == 0 and (not blend or c0 - nh == Tq)
        if not blend:  # dummies of the right kind (never read)
            pk, pv, sk_, sv_, al = k, v, k, v, buf.dKH
        else:
            sk_, sv_, al = sk, sv, alpha
        o = torch.empty(B, Tq, H, Dv, device=q.device, dtype=q.dtype)
        lse = torch.empty(B * H, Tq, device=q.device, dtype=torch.float32)
        BM, BN, w, st = CFG["fwd"]
        _fwd[(Tq // BM, B * H)](
            q, k, v, buf.KH, buf.VH, pk, pv, sk_, sv_, al, o, lse,
            *_strides(q), *_strides(k), *_strides(v), *_strides(buf.KH), *_strides(buf.VH),
            *_strides(pk), *_strides(pv), *_strides(sk_), *_strides(sv_), o.stride(0), o.stride(1), o.stride(2),
            H, H // HK, Tq, c0, nh, DC=dc, DR=Dq - dc, DV=Dv, BM=BM, BN=BN, BLEND=blend, num_warps=w,
            num_stages=st)
        ctx.save_for_backward(q, k, v, pk, pv, sk_, sv_, al, o, lse)
        ctx.buf, ctx.c0, ctx.nh, ctx.dc, ctx.blend = buf, c0, nh, dc, blend
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, pk, pv, sk, sv, al, o, lse = ctx.saved_tensors
        buf, c0, nh, dc, blend = ctx.buf, ctx.c0, ctx.nh, ctx.dc, ctx.blend
        B, H, Tq, Dq = q.shape
        HK, Dv = k.shape[1], v.shape[-1]
        do = do.contiguous()
        delta = torch.empty_like(lse)
        _bwd_pre[(Tq // CFG["pre"], B * H)](o, do, delta, o.stride(0), o.stride(1), o.stride(2), H, Tq,
                                             DV=Dv, BM=CFG["pre"])
        dk = torch.empty(B, HK, Tq, Dq, device=q.device, dtype=k.dtype)
        dv = torch.empty(B, HK, Tq, Dv, device=q.device, dtype=v.dtype)
        dpk, dpv = (torch.empty_like(dk), torch.empty_like(dv)) if blend else (dk, dv)
        dal = torch.zeros(HK, device=q.device, dtype=torch.float32) if blend else buf.dKH
        dqa = torch.zeros(B * H, Tq, Dq, device=q.device, dtype=torch.float32)
        BM, BN, w, st = CFG["dkdv"]
        _bwd_dkdv[((c0 + Tq) // BN, B * HK)](
            q, k, v, buf.KH, buf.VH, pk, pv, sk, sv, al, do, lse, delta,
            dk, dv, buf.dKH, buf.dVH, dpk, dpv, dal, dqa,
            *_strides(q), *_strides(k), *_strides(v), *_strides(buf.KH), *_strides(buf.VH),
            *_strides(pk), *_strides(pv), *_strides(sk), *_strides(sv), do.stride(0), do.stride(1), do.stride(2),
            H, HK, H // HK, Tq, c0, nh, buf.KH.shape[2],
            DC=dc, DR=Dq - dc, DV=Dv, BM=BM, BN=BN, BLEND=blend, num_warps=w, num_stages=st)
        dq = dqa.view(B, H, Tq, Dq).to(q.dtype)
        if blend:
            return dq, dk, dv, dpk, dpv, None, None, dal, None, None, None, None
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


@torch.compiler.disable
def hist_attention(q, k, v, prev, src_prev, alpha, buf, c0, dc, blend):
    """o [B, C, H, Dv] of one call at chunk [c0, c0 + C).
    blend True (a reader at c0 > 0): history [0, c0 - C) from buf, the blend of prev (own k, v of the previous chunk)
    and src_prev (the source's, as returned by inject) with alpha [Hkv] (fp32), the own chunk.
    blend False (the source, or the first chunk): history [0, c0) from buf, the own chunk; src_prev (if any) is only
    passed so that autograd orders the backward (see the module docstring)."""
    C = q.shape[2]
    pk, pv = prev if blend else (None, None)
    sk, sv = src_prev if src_prev is not None else (None, None)
    return _HistAttn.apply(q, k, v, pk, pv, sk, sv, alpha if blend else None, buf, c0, c0 - C if blend else c0, dc)
