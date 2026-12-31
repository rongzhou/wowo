"""Triton kernels for Loom and WoWo on a CUDA GPU (bf16). Each computes the same function as a few lines of plain
PyTorch elsewhere in the package and exists for speed and memory only; tests/test_kernels.py compares each with its
reference. They are used automatically on the GPU under bf16 autocast (memory.FAST switches them off).

  attention.py        the strictly causal attention with keys d + r wide          (common.strict_attention)
  history_kernel.py   the same, reading LastKV's shared history in place           (lastkv.LastKV)
  history.py          the LastKV history object around it
  mread.py            MShift, MNorm and the probe reads in one pass                (memory.memory_read)
  mwrite.py           WoWo's write with the next static read                       (memory.write_and_read)
"""
