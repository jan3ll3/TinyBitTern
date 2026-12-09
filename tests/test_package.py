"""The package imports without a GPU, exposes its public names, and depends only on torch, numpy and triton."""
from __future__ import annotations

import ast
from pathlib import Path

import torch

import tbt

ROOT = Path(__file__).resolve().parents[1]


def test_public_names():
    for name in ("Config", "TernaryLM", "build_packed", "load_packed", "save_packed_safetensors", "BitLinear",
                 "PackedBitLinear", "pack_ternary", "unpack_ternary", "ternary_quant", "act_quant"):
        assert hasattr(tbt, name), name


def test_submodules_import_on_cpu():
    import tbt.lean
    import tbt.lowbit_opt
    import tbt.packed_opt
    import tbt.real  # noqa: F401


def test_framework_imports_only_its_dependencies():
    """tbt/ may import only the standard library, torch, numpy, triton and itself, and safetensors inside the
    functions that read and write .safetensors files (an optional package: `import tbt` must not need it)."""
    allowed = {"torch", "numpy", "triton", "tbt", "__future__", "safetensors"}
    for path in (ROOT / "tbt").glob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        outside_functions = [tree]                          # module level, including if/try blocks and class bodies
        while outside_functions:
            node = outside_functions.pop()
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
                    continue
                names = [child.module or ""] if isinstance(child, ast.ImportFrom) else (
                    [a.name for a in child.names] if isinstance(child, ast.Import) else [])
                assert all(n.split(".")[0] != "safetensors" for n in names),                     f"{path.name} imports safetensors outside a function"
                outside_functions.append(child)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
            elif isinstance(node, ast.Import):
                top = node.names[0].name.split(".")[0]
            else:
                continue
            import sys
            assert top in allowed or top in sys.stdlib_module_names, f"{path.name} imports {top}"


def test_ternary_quant_values():
    w = torch.randn(64, 96)
    q, scale = tbt.ternary_quant(w)
    assert set(q.unique().tolist()) <= {-1.0, 0.0, 1.0}
    assert float(scale) > 0


def test_pack_roundtrip():
    q = torch.randint(-1, 2, (16, 37)).float()
    assert torch.equal(tbt.unpack_ternary(tbt.pack_ternary(q), q.shape[1]).float(), q)
