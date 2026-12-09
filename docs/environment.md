# Environment

## Tested configuration (2026-12-05)

| Component | Version |
|---|---|
| OS | Windows 11 Pro |
| GPU | NVIDIA GeForce RTX 5060 Ti, 16 GB (sm_120), driver 621.24 |
| CPU | 12-core desktop CPU (CPU tests and examples) |
| Python | 3.14.2 |
| PyTorch | 2.11.0+cu128 (CUDA 12.8) |
| Triton | triton-windows 3.9.0.post30 (imports as `triton` 3.9.0) |
| NumPy | 2.5.5 |

`requirements.lock.txt` is the full `pip freeze` of the development environment. It includes packages this
repository does not need (torchaudio, snac, safetensors, huggingface_hub, PyYAML); the framework itself needs only
`torch` and `numpy`, and `tiktoken` is needed only for `scripts/prepare_data.py`.

## Installing

1. Install PyTorch for your platform from https://pytorch.org (CUDA or CPU build).
2. `pip install -e .` in the repository root; add `[gpu]` for Triton on machines with an NVIDIA GPU
   (`triton-windows` on Windows; Linux PyTorch wheels usually include Triton), `[data]` for tiktoken, `[test]` for
   pytest.

To reproduce the development environment exactly: `pip install -r requirements.lock.txt` with the PyTorch CUDA 12.8
index available (`--extra-index-url https://download.pytorch.org/whl/cu128`). Python 3.14 is required for that file.

## Notes

* Hide the GPU from a CPU-only run with `CUDA_VISIBLE_DEVICES=-1`. On some systems an empty value still reports CUDA
  as available.
* `torch.compile` on the CPU (`inductor` backend) needs a C++ compiler; the CPU tests use the `aot_eager` backend.
  `train.py --device cpu` needs `--no_compile`.
* Give concurrent jobs separate compile caches (`TORCHINDUCTOR_CACHE_DIR`, `TRITON_CACHE_DIR`); jobs sharing one
  cache can corrupt it.
* The fused optimizer kernel's bit-exactness with the plain PyTorch step was verified with the versions above.
  After upgrading PyTorch, Triton or the driver, re-run `TBT_GPU_TESTS=1 pytest -m gpu`. `test_lean` is a known
  failure on the GPU and is marked xfail ([limitations](limitations.md)).
