"""The per-position matrix memory M shared by Loom and WoWo: how it is read and written.

Every position t carries a small matrix M_t [R, d] (R rows of d numbers). It is not a recurrent state: M_t belongs
to position t alone, exactly like the residual vector of a Transformer. Layers talk to it in two ways:

  read    u = p^T M~      a probe p [R] (one weight per row) mixes the rows into one d-vector; a layer reads
                          many at once, p [A, R] -> u [A, d]
  write   M += k c^T      a key k [R] says how much of the content c [d] goes into each row; many writers add
                          their outer products

Before a layer reads, M is prepared in two steps (Loom's MShift and MNorm):
  MShift  M^_t = (1 - z) * M_t + z * M_{t-1}      per row, z = sigmoid(...) [R] from the layer's input: a row may
                                                  take its value from the previous position (a short local mixing
                                                  along the sequence; at a chunk's first position, M_{t-1} is the
                                                  previous chunk's last; at position 0, M_0 itself)
  MNorm   M~ = M^ / sqrt(mean(M^^2) + eps)        over the whole matrix

On a CUDA GPU in bf16 the read and the write run as Triton kernels (kernels/), the same functions, faster.
"""
import torch

from .common import EPS, f32

FAST = {"on": True}  # use the Triton kernels where they apply (tests switch them off to compare)


def _fast(M):
    return FAST["on"] and M.is_cuda and M.dtype in (torch.bfloat16, torch.float16)


def write(key, content):
    """sum_j key_j content_j^T: key [B, T, j, R], content [B, T, j, d] -> [B, T, R, d]."""
    return torch.einsum("btjr,btjd->btrd", key, content.to(key.dtype))


def read(p, M):
    """p^T M per position: p [B, T, A, R], M [B, T, R, d] -> [B, T, A, d]."""
    return torch.einsum("btar,btrd->btad", p, M)


def memory_read(M, M_before, z, p):
    """u = p^T MNorm(MShift(M)): M [B, C, R, d]; M_before [B, 1, R, d], the M of the position before the chunk (None:
    the chunk starts the sequence); z [B, C, R]; p [B, C, A, R] -> [B, C, A, d]."""
    if _fast(M) and M.shape[1] % 16 == 0:
        from .kernels.mread import mread
        return mread(M, M_before, z, p, EPS)
    z = z[..., None]
    M_prev = torch.cat((M[:, :1] if M_before is None else M_before, M[:, :-1]), 1)
    Ms = f32(z * M_prev + (1 - z) * M)
    Mn = (Ms * torch.rsqrt(Ms.pow(2).mean((-2, -1), keepdim=True) + EPS)).to(M.dtype)
    return read(p, Mn)


def static_read(S, M):
    """S^T M as one D-vector: n static probes S [n, R] read n d-vectors, concatenated: M [B, C, R, d] -> [B, C, n d]."""
    return torch.einsum("pr,btrd->btpd", S.to(M.dtype), M).flatten(-2)


def write_and_read(M, K, kappa, c, S):
    """WoWo's write followed by the next static read: M' = M + sum_j (K_j + kappa_j) c_j^T and U = S^T M' [B, C, n, d]
    (K [n, R] static keys, kappa [B, C, n, R] dynamic keys, c [B, C, n, d] contents, S [n, R] the next reader's static
    probes). Returns (M', U). On the GPU one kernel (kernels/mwrite.py): M' is written once and read once."""
    if _fast(M) and M.shape[1] % 16 == 0 and M.stride(-1) == 1 and M.stride(-2) == M.shape[-1]:
        from .kernels.mwrite import mwrite
        return mwrite(M, K, c, kappa, S)
    dt = M.dtype
    M1 = M + torch.einsum("jr,btjd->btrd", K.to(dt), c.to(dt))
    M1 = M1 + torch.einsum("btjr,btjd->btrd", kappa.to(dt), c.to(dt))
    return M1, torch.einsum("pr,btrd->btpd", S.to(dt), M1)
