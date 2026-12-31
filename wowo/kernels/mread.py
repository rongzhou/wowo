"""The memory read (memory.memory_read) as one Triton kernel (forward and backward), for speed only.

Per position t of a chunk (rows of M are the d_k slots, columns the d features):
  M^_t = z_t * M_{t-1} + (1 - z_t) * M_t   (z_t [d_k] per slot; M_{-1} = Mb, the position before the chunk, or M_0)
  M~_t = M^_t / sqrt(mean(M^_t^2) + eps)    (rounded to the dtype of M, as in memory.memory_read)
  u_t  = p_t M~_t                           (p_t [A, d_k] -> u_t [A, d])
The unfused form (memory.memory_read off the GPU) writes M^ (fp32) and M~ and reads them back; here M is read once and
u written once; the backward recomputes M^, M~ from M and z. A program handles BT consecutive positions; the
backward runs them in reverse and recomputes the one position after the block (whose MShift reads the block's last
M). The reference is the unfused form (tests/test_kernels.py compares the two). A slot count that is not a power
of two (WoWo: 24) is padded to the next one with masked loads and stores (PAD); a power of two
compiles the unmasked code as before.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _mshift_norm(Mc, Mp, z, EPS: tl.constexpr, NEL: tl.constexpr):
    zz = z[:, None]
    Ms = zz * Mp + (1.0 - zz) * Mc
    r = 1.0 / tl.sqrt(tl.sum(tl.sum(Ms * Ms, 1), 0) / NEL + EPS)
    return Ms, r


@triton.jit
def _ld(ptr, mask, PAD: tl.constexpr):
    if PAD:
        return tl.load(ptr, mask=mask, other=0.0)
    else:
        return tl.load(ptr)


@triton.jit
def _st(ptr, val, mask, PAD: tl.constexpr):
    if PAD:
        tl.store(ptr, val, mask=mask)
    else:
        tl.store(ptr, val)


@triton.jit
def _fwd(M, MB, Z, P, U, smb, smt, sbb, C, A,
         HAS_MB: tl.constexpr, DK: tl.constexpr, D: tl.constexpr, BA: tl.constexpr, BT: tl.constexpr,
         EPS: tl.constexpr, DKP: tl.constexpr, PAD: tl.constexpr):
    pid = tl.program_id(0)
    nb = C // BT
    b, t0 = pid // nb, (pid % nb) * BT
    rk, rd, ra = tl.arange(0, DKP), tl.arange(0, D), tl.arange(0, BA)
    tile = rk[:, None] * D + rd[None, :]
    ma = ra[:, None] < A
    mk = rk < DK
    mt = mk[:, None]  # the slot rows of a tile
    mp = ma & mk[None, :]  # the probes' tile
    mb = M + b * smb
    if t0 == 0:
        if HAS_MB:
            Mp = _ld(MB + b * sbb + tile, mt, PAD).to(tl.float32)
        else:
            Mp = _ld(mb + tile, mt, PAD).to(tl.float32)
    else:
        Mp = _ld(mb + (t0 - 1) * smt + tile, mt, PAD).to(tl.float32)
    for i in range(BT):
        t = t0 + i
        Mc = _ld(mb + t * smt + tile, mt, PAD).to(tl.float32)
        z = _ld(Z + (b * C + t) * DK + rk, mk, PAD).to(tl.float32)
        Ms, r = _mshift_norm(Mc, Mp, z, EPS, DK * D)
        Mt = (Ms * r).to(M.dtype.element_ty)
        p = tl.load(P + ((b * C + t) * A + ra[:, None]) * DK + rk[None, :], mask=mp, other=0.0)
        u = tl.dot(p, Mt)
        tl.store(U + ((b * C + t) * A + ra[:, None]) * D + rd[None, :], u.to(U.dtype.element_ty), mask=ma)
        Mp = Mc


@triton.jit
def _bwd_pos(Mc, Mp, z, p, du, DTYPE: tl.constexpr, EPS: tl.constexpr, NEL: tl.constexpr):
    """dMs [DK, D] (fp32), dp [BA, DK] (fp32) at one position."""
    Ms, r = _mshift_norm(Mc, Mp, z, EPS, NEL)
    Mt = (Ms * r).to(DTYPE)
    dp = tl.dot(du, tl.trans(Mt))
    dMt = tl.dot(tl.trans(p), du)
    dMs = r * dMt - (r * r * r / NEL) * Ms * tl.sum(tl.sum(Ms * dMt, 1), 0)
    return dMs, dp


@triton.jit
def _bwd(M, MB, Z, P, DU, DM, DMB, DZ, DP, smb, smt, sbb, sdmb, sdmt, C, A,
         HAS_MB: tl.constexpr, DK: tl.constexpr, D: tl.constexpr, BA: tl.constexpr, BT: tl.constexpr,
         EPS: tl.constexpr, DKP: tl.constexpr, PAD: tl.constexpr):
    pid = tl.program_id(0)
    nb = C // BT
    b, t0 = pid // nb, (pid % nb) * BT
    rk, rd, ra = tl.arange(0, DKP), tl.arange(0, D), tl.arange(0, BA)
    tile = rk[:, None] * D + rd[None, :]
    ma = ra[:, None] < A
    mk = rk < DK
    mt = mk[:, None]  # the slot rows of a tile
    mp = ma & mk[None, :]  # the probes' tile
    mb = M + b * smb
    DT = M.dtype.element_ty
    NEL = DK * D
    # M_{t0 + BT - 1} (the block's last M) and the carry z_{t+1} dMs_{t+1} from the position after the block
    Mc = _ld(mb + (t0 + BT - 1) * smt + tile, mt, PAD).to(tl.float32)
    carry = tl.zeros([DKP, D], tl.float32)
    tn = t0 + BT
    if tn < C:
        Mn = _ld(mb + tn * smt + tile, mt, PAD).to(tl.float32)
        zn = _ld(Z + (b * C + tn) * DK + rk, mk, PAD).to(tl.float32)
        pn = tl.load(P + ((b * C + tn) * A + ra[:, None]) * DK + rk[None, :], mask=mp, other=0.0)
        dun = tl.load(DU + ((b * C + tn) * A + ra[:, None]) * D + rd[None, :], mask=ma, other=0.0)
        dMsn, _ = _bwd_pos(Mn, Mc, zn, pn, dun, DT, EPS, NEL)
        carry = zn[:, None] * dMsn
    for j in range(BT):
        t = t0 + BT - 1 - j
        if t > 0:
            Mp = _ld(mb + (t - 1) * smt + tile, mt, PAD).to(tl.float32)
        else:
            if HAS_MB:
                Mp = _ld(MB + b * sbb + tile, mt, PAD).to(tl.float32)
            else:
                Mp = Mc
        z = _ld(Z + (b * C + t) * DK + rk, mk, PAD).to(tl.float32)
        p = tl.load(P + ((b * C + t) * A + ra[:, None]) * DK + rk[None, :], mask=mp, other=0.0)
        du = tl.load(DU + ((b * C + t) * A + ra[:, None]) * D + rd[None, :], mask=ma, other=0.0)
        dMs, dp = _bwd_pos(Mc, Mp, z, p, du, DT, EPS, NEL)
        tl.store(DP + ((b * C + t) * A + ra[:, None]) * DK + rk[None, :], dp.to(DP.dtype.element_ty), mask=mp)
        _st(DZ + (b * C + t) * DK + rk, tl.sum(dMs * (Mp - Mc), 1).to(DZ.dtype.element_ty), mk, PAD)
        zz = z[:, None]
        dMt_ = (1.0 - zz) * dMs + carry
        carry = zz * dMs  # to M_{t-1}
        if t == 0:
            if HAS_MB:
                _st(DMB + b * sbb + tile, carry.to(DMB.dtype.element_ty), mt, PAD)
            else:
                dMt_ += carry
        _st(DM + b * sdmb + t * sdmt + tile, dMt_.to(DM.dtype.element_ty), mt, PAD)
        Mc = Mp


BT = 16  # positions per program (swept 4..32 with 2..8 warps on the 4090: within noise; 16 x 2 warps)
WARPS = 2


def _dkp(dk):
    return max(16, triton.next_power_of_2(dk))


class _MRead(torch.autograd.Function):
    @staticmethod
    def forward(ctx, M, Mb, z, p, eps):
        B, C, DK, D = M.shape
        A = p.shape[2]
        assert M.stride(-1) == 1 and M.stride(-2) == D and C % BT == 0
        z, p = z.contiguous(), p.contiguous()
        if Mb is not None:
            Mb = Mb.contiguous()
        u = torch.empty(B, C, A, D, device=M.device, dtype=p.dtype)
        _fwd[(B * (C // BT),)](M, Mb if Mb is not None else M, z, p, u, M.stride(0), M.stride(1),
                               Mb.stride(0) if Mb is not None else 0, C, A, HAS_MB=Mb is not None, DK=DK, D=D,
                               BA=triton.next_power_of_2(max(A, 16)), BT=BT, EPS=eps, DKP=_dkp(DK), PAD=_dkp(DK) != DK,
                               num_warps=WARPS)
        ctx.save_for_backward(M, Mb if Mb is not None else M, z, p)
        ctx.has_mb, ctx.eps = Mb is not None, eps
        return u

    @staticmethod
    def backward(ctx, du):
        M, Mb, z, p = ctx.saved_tensors
        B, C, DK, D = M.shape
        A = p.shape[2]
        du = du.contiguous()
        dM = torch.empty(B, C, DK, D, device=M.device, dtype=M.dtype)
        dMb = torch.empty_like(Mb) if ctx.has_mb else dM
        dz, dp = torch.empty_like(z), torch.empty_like(p)
        _bwd[(B * (C // BT),)](M, Mb, z, p, du, dM, dMb, dz, dp, M.stride(0), M.stride(1),
                               Mb.stride(0) if ctx.has_mb else 0, dM.stride(0), dM.stride(1), C, A,
                               HAS_MB=ctx.has_mb, DK=DK, D=D, BA=triton.next_power_of_2(max(A, 16)), BT=BT,
                               EPS=ctx.eps, DKP=_dkp(DK), PAD=_dkp(DK) != DK, num_warps=WARPS)
        return dM, (dMb if ctx.has_mb else None), dz, dp, None


@torch.compiler.disable
def mread(M, Mb, z, p, eps):
    """u [B, C, A, d] = p (MNorm(MShift(M))) per position; M [B, C, d_k, d], Mb [B, 1, d_k, d] or None,
    z [B, C, d_k] (the shift gate, in the dtype of M), p [B, C, A, d_k]."""
    return _MRead.apply(M, Mb, z, p, eps)
