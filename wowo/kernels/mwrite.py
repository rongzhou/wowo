"""WoWo's write with the static read after it (memory.write_and_read) as one Triton kernel, forward and backward.

Per position (M [R, d]: R rows of d features; P static writers / readers, NW dynamic writers):
  M_out = M + K_S^T C_S + K_D^T C_D     K_S [P, R] shared (static keys), C_S [P, d];
                                        K_D [NW, R], C_D [NW, d] per position
  U     = S M_out                       S [P, R] shared (the static probes of the next reader), U [P, d]
M_out is rounded to the dtype of M before it is read, as when it is formed in memory. The backward recomputes
M_out (it is not saved), sums the shared parameters' gradients per program in fp32 and adds them with atomics. The
static and the dynamic writers are one tile (static rows first), so the write is one product with the inner
dimension P + NW. Shapes that are not powers of two (R 24) are padded with masked loads and stores. The reference
is memory.write_and_read.

SAME_C (WoWo): the dynamic writers write the static contents (C_D = C_S, NW = P): the tile's contents are
C_S read once (rows j and P + j both from C_S row j), and the backward returns one content gradient, the sum of the
two halves of the tile's, so neither a second copy of the contents nor its gradient is formed.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _fwd(M, KS, CS, KD, CD, S, MO, U, smb, smt, C,
         R: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, P: tl.constexpr, PP: tl.constexpr,
         NW: tl.constexpr, WP: tl.constexpr, HAS_D: tl.constexpr, SAME_C: tl.constexpr, BT: tl.constexpr):
    # the writers as one tile of WP rows: rows 0..P-1 static (K_S shared, C_S), rows P..P+NW-1 dynamic (K_D, C_D);
    # one product K^T C with the inner dimension P + NW (16 for 8 + 8: no padding)
    pid = tl.program_id(0)
    nb = C // BT
    b, t0 = pid // nb, (pid % nb) * BT
    rr, rd, rp, rw = tl.arange(0, RP), tl.arange(0, D), tl.arange(0, PP), tl.arange(0, WP)
    mr, mp = rr < R, rp < P
    ws, wd = rw < P, (rw >= P) & (rw < P + NW)  # static, dynamic writer rows
    rcs = tl.where(rw < P, rw, rw - P)  # SAME_C: the C_S row of each tile row
    DT = M.dtype.element_ty
    ksw = tl.load(KS + rw[:, None] * R + rr[None, :], mask=ws[:, None] & mr[None, :], other=0.0)
    s = tl.load(S + rp[:, None] * R + rr[None, :], mask=mp[:, None] & mr[None, :], other=0.0)
    for i in range(BT):
        t = t0 + i
        pos = b * C + t
        mc = tl.load(M + b * smb + t * smt + rr[:, None] * D + rd[None, :], mask=mr[:, None], other=0.0)
        kk = ksw
        if SAME_C:  # C_D = C_S: tile row P + j is C_S row j (NW = P, WP = 2 P)
            cc = tl.load(CS + (pos * P + rcs[:, None]) * D + rd[None, :])
        else:
            cc = tl.load(CS + (pos * P + rw[:, None]) * D + rd[None, :], mask=ws[:, None], other=0.0)
        if HAS_D:
            kk += tl.load(KD + (pos * NW + rw[:, None] - P) * R + rr[None, :],
                          mask=wd[:, None] & mr[None, :], other=0.0)
            if not SAME_C:
                cc += tl.load(CD + (pos * NW + rw[:, None] - P) * D + rd[None, :], mask=wd[:, None], other=0.0)
        mo = (mc.to(tl.float32) + tl.dot(tl.trans(kk), cc)).to(DT)
        tl.store(MO + (pos * R + rr[:, None]) * D + rd[None, :], mo, mask=mr[:, None])
        u = tl.dot(s, mo)
        tl.store(U + (pos * P + rp[:, None]) * D + rd[None, :], u.to(U.dtype.element_ty), mask=mp[:, None])


@triton.jit
def _bwd(M, KS, CS, KD, CD, S, DMO, DU, DM, DKS, DCS, DKD, DCD, DS, smb, smt, C,
         R: tl.constexpr, RP: tl.constexpr, D: tl.constexpr, P: tl.constexpr, PP: tl.constexpr,
         NW: tl.constexpr, WP: tl.constexpr, HAS_D: tl.constexpr, HAS_G: tl.constexpr, SAME_C: tl.constexpr,
         BT: tl.constexpr):
    pid = tl.program_id(0)
    nb = C // BT
    b, t0 = pid // nb, (pid % nb) * BT
    rr, rd, rp, rw = tl.arange(0, RP), tl.arange(0, D), tl.arange(0, PP), tl.arange(0, WP)
    mr, mp = rr < R, rp < P
    ws, wd = rw < P, (rw >= P) & (rw < P + NW)
    rcs = tl.where(rw < P, rw, rw - P)
    DT = M.dtype.element_ty
    ksw = tl.load(KS + rw[:, None] * R + rr[None, :], mask=ws[:, None] & mr[None, :], other=0.0)
    s = tl.load(S + rp[:, None] * R + rr[None, :], mask=mp[:, None] & mr[None, :], other=0.0)
    dkw = tl.zeros([WP, RP], tl.float32)  # the static rows' key gradient, summed over the program's positions
    dss = tl.zeros([PP, RP], tl.float32)
    for i in range(BT):
        t = t0 + i
        pos = b * C + t
        tile = (pos * R + rr[:, None]) * D + rd[None, :]
        du = tl.load(DU + (pos * P + rp[:, None]) * D + rd[None, :], mask=mp[:, None], other=0.0)
        g = tl.dot(tl.trans(s), du)  # S^T dU [RP, D]
        if HAS_G:
            g += tl.load(DMO + tile, mask=mr[:, None], other=0.0).to(tl.float32)
        gb = g.to(DT)
        tl.store(DM + tile, gb, mask=mr[:, None])
        kk = ksw
        if SAME_C:  # C_D = C_S: tile row P + j is C_S row j (NW = P, WP = 2 P)
            cc = tl.load(CS + (pos * P + rcs[:, None]) * D + rd[None, :])
        else:
            cc = tl.load(CS + (pos * P + rw[:, None]) * D + rd[None, :], mask=ws[:, None], other=0.0)
        if HAS_D:
            kk += tl.load(KD + (pos * NW + rw[:, None] - P) * R + rr[None, :],
                          mask=wd[:, None] & mr[None, :], other=0.0)
            if not SAME_C:
                cc += tl.load(CD + (pos * NW + rw[:, None] - P) * D + rd[None, :], mask=wd[:, None], other=0.0)
        dc = tl.dot(kk, gb)  # [WP, D]: the contents' gradient, static rows then dynamic
        if SAME_C:  # one gradient for C_S: the sum of the two halves
            dcs = tl.sum(tl.reshape(dc, (2, P, D)), 0)
            tl.store(DCS + (pos * P + tl.arange(0, P)[:, None]) * D + rd[None, :], dcs.to(DCS.dtype.element_ty))
        else:
            tl.store(DCS + (pos * P + rw[:, None]) * D + rd[None, :], dc.to(DCS.dtype.element_ty), mask=ws[:, None])
        dk = tl.dot(cc, tl.trans(gb))  # [WP, RP]: the keys' gradient
        dkw += dk
        if HAS_D:
            if not SAME_C:
                tl.store(DCD + (pos * NW + rw[:, None] - P) * D + rd[None, :], dc.to(DCD.dtype.element_ty),
                         mask=wd[:, None])
            tl.store(DKD + (pos * NW + rw[:, None] - P) * R + rr[None, :], dk.to(DKD.dtype.element_ty),
                     mask=wd[:, None] & mr[None, :])
        # M_out again, for dS
        mc = tl.load(M + b * smb + t * smt + rr[:, None] * D + rd[None, :], mask=mr[:, None], other=0.0)
        acc = mc.to(tl.float32) + tl.dot(tl.trans(kk), cc)
        dss += tl.dot(du.to(DT), tl.trans(acc.to(DT)))
    tl.atomic_add(DKS + rw[:, None] * R + rr[None, :], dkw, mask=ws[:, None] & mr[None, :])
    tl.atomic_add(DS + rp[:, None] * R + rr[None, :], dss, mask=mp[:, None] & mr[None, :])


BT = 16  # positions per program
WARPS = 4


def _p2(x):
    return max(16, triton.next_power_of_2(x))


class _MWrite(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, KS, CS, KD, CD, S):
        B, C, R, D = M.shape
        P, NW = KS.shape[0], (KD.shape[2] if KD is not None else 0)
        same = NW > 0 and CD is None  # C_D = C_S
        assert M.stride(-1) == 1 and M.stride(-2) == D and C % BT == 0 and S.shape == KS.shape
        assert not same or (NW == P and _p2(2 * P) == 2 * P), "SAME_C: NW = P, a power of two"
        dt = M.dtype
        ks, s = KS.to(dt).contiguous(), S.to(dt).contiguous()
        cs = CS.to(dt).contiguous()
        kd = KD.to(dt).contiguous() if NW else cs
        cd = CD.to(dt).contiguous() if NW and not same else cs
        MO = torch.empty(B, C, R, D, device=M.device, dtype=dt)
        U = torch.empty(B, C, P, D, device=M.device, dtype=dt)
        _fwd[(B * (C // BT),)](M, ks, cs, kd, cd, s, MO, U, M.stride(0), M.stride(1), C, R=R, RP=_p2(R), D=D, P=P,
                               PP=_p2(P), NW=NW, WP=_p2(P + NW), HAS_D=NW > 0, SAME_C=same, BT=BT,
                               num_warps=WARPS)
        ctx.save_for_backward(M, ks, cs, kd, cd, s)
        ctx.dtypes = (KS.dtype, CS.dtype, KD.dtype if NW else None, CD.dtype if NW and not same else None, S.dtype)
        ctx.NW, ctx.same = NW, same
        return MO, U

    @staticmethod
    def backward(ctx, dMO, dU):
        M, ks, cs, kd, cd, s = ctx.saved_tensors
        B, C, R, D = M.shape
        P, NW, same = ks.shape[0], ctx.NW, ctx.same
        has_g = dMO is not None  # M_out unused downstream (the last layer's): only U's gradient
        dU = torch.zeros(B, C, P, D, device=M.device, dtype=M.dtype) if dU is None else dU.to(M.dtype).contiguous()
        dMO = dMO.to(M.dtype).contiguous() if has_g else dU
        dM = torch.empty(B, C, R, D, device=M.device, dtype=M.dtype)
        dCS = torch.empty_like(cs)
        dKD = torch.empty_like(kd) if NW else cs
        dCD = torch.empty_like(cd) if NW and not same else cs
        dKS = torch.zeros(P, R, device=M.device, dtype=torch.float32)
        dS = torch.zeros(P, R, device=M.device, dtype=torch.float32)
        _bwd[(B * (C // BT),)](M, ks, cs, kd, cd, s, dMO, dU, dM, dKS, dCS, dKD, dCD, dS, M.stride(0), M.stride(1), C,
                               R=R, RP=_p2(R), D=D, P=P, PP=_p2(P), NW=NW, WP=_p2(P + NW),
                               HAS_D=NW > 0, HAS_G=has_g, SAME_C=same, BT=BT,
                               num_warps=WARPS)
        tk, tc, tkd, tcd, ts = ctx.dtypes
        return (dM, dKS.to(tk), dCS.to(tc), dKD.to(tkd) if NW else None, dCD.to(tcd) if NW and not same else None,
                dS.to(ts))


@torch.compiler.disable
def mwrite(M, K, c, kappa, S):
    """(M + sum_j (K_j + kappa_j) c_j^T, S^T of that) for M [B, C, R, d] (bf16, C a multiple of 16), K, S [n, R],
    kappa [B, C, n, R], c [B, C, n, d]: memory.write_and_read on the GPU."""
    P = K.shape[0]
    CD = None if kappa.shape[2] == P and _p2(2 * P) == 2 * P else c  # else: the contents read twice, autograd sums
    return _MWrite.apply(M, K, c, kappa, CD, S)
