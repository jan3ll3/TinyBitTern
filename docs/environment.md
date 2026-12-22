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
repository does not need (torchaudio, snac, PyYAML). The framework itself needs only `torch` and `numpy`. The
optional packages and what needs them:

| Package | Needed by | Extra |
|---|---|---|
| `triton` (`triton-windows` on Windows) | the fused kernels and compiled layers on CUDA | `gpu` |
| `tiktoken` | `scripts/prepare_data.py` (GPT-2 tokenizer), `scripts/generate.py` | `data`, `generate` |
| `huggingface_hub` | `scripts/prepare_data.py` without `--text` (downloads TinyStories) | `data` |
| `safetensors` | `.safetensors` models: `tbt.load_packed`, `tbt.save_packed_safetensors`, `scripts/to_safetensors.py`; the `.safetensors` round trips of `tests/test_example_model.py` | `generate`, `test` |
| `pytest` | the tests | `test` |

## Installing

1. Install PyTorch for your platform from https://pytorch.org (CUDA or CPU build).
2. `pip install -e .` in the repository root; add `[gpu]` for Triton on machines with an NVIDIA GPU
   (`triton-windows` on Windows; Linux PyTorch wheels usually include Triton), `[data]` for preparing datasets,
   `[generate]` for `.safetensors` models and sampling, `[test]` for the tests.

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
  After upgrading PyTorch, Triton or the driver, re-run `TBT_GPU_TESTS=1 pytest -m gpu`, which includes the fused
  kernels of the gradient sums, and `TBT_GPU_TESTS=1 TBT_TEST_DEVICE=cuda pytest -m gpu tests/test_accum_loop.py`.
  On the GPU `test_lean` fails one check, a compiled function that differs from the default arithmetic on a later
  call on a small test model (the fast path falls back for it); every other GPU check must pass
  ([limitations](limitations.md#engineering)).
