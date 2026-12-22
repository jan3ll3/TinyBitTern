"""Regressions from the review of the documentation: statements the docs make about the code, checked against the
code (CPU, a few seconds)."""
from __future__ import annotations

import dataclasses
import re

import pytest
import torch

from conftest import ROOT


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def slug(heading):
    """GitHub's anchor for a Markdown heading."""
    s = re.sub(r"[^\w\- ]", "", heading.strip().lower())
    return s.replace(" ", "-")


def test_readme_documents_gradient_accumulation_and_its_cost():
    """0.1.2 adds accumulation: the README must not say the packed path cannot do it, and the bytes per summed weight
    it gives must be the accumulator's."""
    from tbt.accum import bytes_per_weight
    readme = read("README.md")
    for stale in ("cannot accumulate gradients", "does not support gradient accumulation",
                  "optimizer-in-backward pattern; no full gradient set is ever held"):
        assert stale not in readme, stale
    for bits in (32, 16, 8, 4):
        b = bytes_per_weight(bits)
        assert (f"{b:g}" in readme) or (f"{b:.3f}".rstrip("0") in readme), (bits, b)


def test_readme_alternative_commands_use_separate_run_directories():
    """A second run into a used run directory is refused, so the README's two alternative commands differ in --run."""
    runs = re.findall(r"python train_real\.py [^\n]*--run (\S+)", read("README.md"))
    assert len(runs) >= 2 and len(set(runs)) == len(runs), runs


def test_readme_links_to_the_low_bit_traffic_section():
    lim = read("docs/limitations.md")
    heads = [slug(h) for h in re.findall(r"^## (.+)$", lim, flags=re.M)]
    for doc in ("README.md", "docs/architecture.md", "docs/limitations.md"):
        for anchor in re.findall(r"limitations\.md#([\w\-]+)|\]\(#([\w\-]+)\)", read(doc)):
            a = anchor[0] or anchor[1]
            if a and "low-bit" in a:
                assert a in heads, (doc, a, heads)


def test_gpu_test_docs_match_the_markers():
    """test_lean on the GPU is no longer a blanket xfail, and the accumulation kernels are in `pytest -m gpu`."""
    import test_accum_kernels
    marks = test_accum_kernels.pytestmark
    assert "gpu" in [m.name for m in (marks if isinstance(marks, list) else [marks])]
    for doc in ("README.md", "docs/environment.md"):
        text = read(doc)
        assert "known failure (xfail)" not in text and "marked xfail" not in text, doc
        assert "TBT_TEST_DEVICE=cuda" in text, doc


def test_changelog_names_the_accumulation_kernels_and_switch():
    import tbt.accum as A
    cl = read("CHANGELOG.md")
    assert "TBT_ACCUM_KERNELS" in A.__doc__ + open(A.__file__, encoding="utf-8").read()
    assert "TBT_ACCUM_KERNELS=0" in cl and "tbt/accum_kernels.py" in cl and "Philox" in cl
    assert "no GPU run" not in cl
    for doc in ("CHANGELOG.md", "docs/training.md"):
        assert "adds nothing and" not in read(doc), doc       # 8/4-bit adds of zeros still re-round the sums


def test_lagged_spike_rule_is_the_code_rule():
    import inspect
    from tbt.real import LaggedClipTrainer
    assert "gnorm > 1.5 * ref and gnorm > self.clip.clip" in inspect.getsource(LaggedClipTrainer)
    tr = read("docs/training.md")
    assert "above 1.5 times the recent maximum and above the" in tr


def test_rebuild_chunk_documented_as_in_code():
    from tbt.packed_opt import PackedTernaryState
    assert PackedTernaryState.rebuild_chunk == 1 << 20
    assert "`PackedTernaryState.rebuild_chunk` weights (default 2^20" in read("docs/training.md")


def test_config_table_lists_every_config_field():
    from tbt.model import Config
    arch = read("docs/architecture.md")
    for f in dataclasses.fields(Config):
        assert f"`{f.name}`" in arch, f.name


def test_storage_formats_lists_every_checkpoint_key():
    from tbt import Config, TernaryLM
    from tbt.real import RealTrainer
    cfg = Config(vocab_size=64, seq_len=16, d_model=32, n_layers=1, n_heads=2, ffn_dim=64, act_bits=4)
    torch.manual_seed(0)
    sd = RealTrainer(TernaryLM(cfg), device="cpu", seed=0).state_dict()
    row = next(ln for ln in read("docs/storage_formats.md").splitlines() if ln.startswith("| `tbt-real-v1`"))
    for k in sd:
        assert f"`{k}`" in row, k
    for k in next(iter(sd["tern"].values())):
        assert re.search(rf"\b{re.escape(k)}\b", row), k
    for k in ("accum", "accum_bits"):
        assert k in sd["hyper"] and f"`{k}`" in row


def test_environment_and_extras_cover_the_scripts_imports():
    import tomllib
    extras = tomllib.loads(read("pyproject.toml"))["project"]["optional-dependencies"]
    pkgs = lambda name: {re.split(r"[<>=;\s]", d)[0] for d in extras[name]}   # noqa: E731
    assert "from huggingface_hub import" in read("scripts/prepare_data.py") and "huggingface_hub" in pkgs("data")
    assert "tiktoken" in pkgs("data") and {"safetensors", "tiktoken"} <= pkgs("generate")
    assert "safetensors" in pkgs("test")
    env = read("docs/environment.md")
    for name, deps in extras.items():
        assert f"`{name}`" in env, name
        for p in {re.split(r"[<>=;\s]", d)[0] for d in deps}:
            assert p.split("-")[0] in env, p
    assert "safetensors, huggingface_hub" not in env


def test_citation_matches_the_release():
    import tomllib
    version = tomllib.loads(read("pyproject.toml"))["project"]["version"]
    cff = read("CITATION.cff")
    m = re.search(r"^## (\S+) \((\d{4}-\d{2}-\d{2}|unreleased)\)", read("CHANGELOG.md"), flags=re.M)
    assert m.group(1) == version
    assert f"version: {version}" in cff
    if m.group(2) == "unreleased":                       # the date goes in when the release is made
        assert "date-released:" not in cff
    else:
        assert f"date-released: {m.group(2)}" in cff


def test_changelog_records_the_licence_removal():
    cl = read("CHANGELOG.md")
    assert not (ROOT / "LICENSE").exists()
    assert "Licensed under CC BY-NC 4.0" in cl and "carry no licence" in cl


@pytest.mark.parametrize("doc", ["docs/references.md", "docs/storage_formats.md", "docs/example_model.md",
                                 "docs/datasets.md", "docs/limitations.md", "docs/training.md", "README.md",
                                 "CHANGELOG.md"])
def test_markdown_carries_no_author_names(doc):
    text = read(doc)
    assert "et al." not in text, doc
    low = text.lower()
    for name in ("eldan", "dettmers", "gupta", "bengio", "hutter", "loshchilov", "mahoney"):
        assert name not in low, (doc, name)                # also inside dataset handles and URLs
    if doc == "docs/references.md":
        for ln in text.splitlines():
            if re.match(r"^\d+\. ", ln):
                assert re.match(r'^\d+\. ("|PyTorch|Unsloth)', ln), ln


def test_docs_do_not_describe_removed_internals():
    for doc in ("README.md", "docs/limitations.md", "docs/training.md", "docs/architecture.md"):
        text = read(doc)
        assert "saved_tensors[1]" not in text and "_HeadWeightFn" not in text, doc
        assert "reads one gradient from an autograd node" not in text, doc
    assert "`scripts/export.py` requires" not in read("docs/limitations.md")


def test_gpu_evidence_is_limited_to_what_was_run():
    """The 0.1.2 memory and speed runs are plain and accumulation runs only, and looped blocks have been run on the GPU
    only on the 6.8M quality model: the docs that cite the runs link their raw file, which must exist and hold no
    looped run, and say that looped blocks have not been run on the GPU above 6.8M."""
    import json
    rel = "benchmarks/results/2026-12-16-0.1.2/memory.json"
    runs = json.loads(read(rel))["runs"]
    assert not any(a.startswith("--loop") for r in runs for a in r["args"])
    assert any("--accum" in r["args"] for r in runs)
    for doc in ("README.md", "CHANGELOG.md", "docs/limitations.md"):
        text = " ".join(read(doc).split())
        assert "memory.json" in text, doc
        assert "both are tested on small CPU models. On the GPU, where" not in text
        assert "On the GPU there are only 30-step memory" not in text
        assert "memory with either option" not in text
        assert "looped blocks have not been run on the GPU above 6.8M" in text, doc
        assert "no GPU memory, speed or quality run" not in text and "None of the new options has had a quality run" not in text


def test_quality_claims_match_the_logs():
    """The 6.8M quality table of docs/results.md (2026-12-21) gives each run's mean final loss and its paired difference
    from the default; both must be what the logs in benchmarks/results/2026-12-21-0.1.2-quality/ give (for the
    accumulation runs, which logged on a quarter of the validation sequences, the re-scored losses there)."""
    import json
    import math
    d = ROOT / "benchmarks/results/2026-12-21-0.1.2-quality"
    seeds = (1337, 1338, 1339)

    rescored = json.loads((d / "val_rescored.json").read_text(encoding="utf-8"))

    def final(run, s):
        if run.startswith("acc"):
            return rescored[f"{run}_s{s}"]["val_loss_64x40"]
        with open(d / f"{run}_s{s}" / "log.jsonl", encoding="utf-8") as f:
            return [r["val_loss"] for r in map(json.loads, f) if r.get("step") == 2000 and "val_loss" in r][0]
    text = read("docs/results.md").split("### 0.1.2's options on the 6.8M model, 2026-12-21")[1].split("\n### ")[0]
    rows = {"base": "Default (d256", "acc32": "`--batch 16 --accum 4`, 32-bit", "acc16": "the same, 16-bit",
            "acc8": "the same, 8-bit", "acc4": "the same, 4-bit", "loop": "Looped core", "plain12": "12 plain blocks",
            "gqa2": "Grouped-query attention", "win64": "Sliding window", "exact": "Control: the default with"}
    base = [final("base", s) for s in seeds]
    for run, label in rows.items():
        line = next(l for l in text.splitlines() if l.startswith("| " + label))
        cells = [c.strip().strip("*") for c in line.split("|")[1:-1]]
        v = [final(run, s) for s in seeds]
        assert cells[1] == f"{sum(v) / 3:.3f}", run
        if run != "base":
            diff = [a - b for a, b in zip(v, base)]
            m = sum(diff) / 3
            se = math.sqrt(sum((x - m) ** 2 for x in diff) / 6)
            assert cells[2] == f"{m:+.3f} ({se:.3f})".replace("-", "\u2212"), (run, cells[2])


def test_accumulation_traffic_claims_match_the_code():
    """At 32 bits take() returns the stored buffer (no fp32 copy is written), and add_matmul needs kept activation
    codes; the docs must say both."""
    from tbt.accum import GradAccumulator
    acc = GradAccumulator((4, 128), bits=32)
    g = torch.randn(4, 128)
    acc.add(g)
    buf = acc.buf
    assert acc.take().data_ptr() == buf.data_ptr()
    assert not acc.can_add_matmul(torch.zeros(2, 4), None, False)
    lim = " ".join(read("docs/limitations.md").split())
    assert "At 32 bits, reading a sum back (`GradAccumulator.take()`) returns the fp32 buffer itself" in lim
    tr = " ".join(read("docs/training.md").split())
    assert "with kept activation codes (`act_bits` 4 or 8" in tr
    assert "a 32-bit sum needs no kernel for the rest" in tr
    assert "a 16-, 8- or 4-bit sum uses the PyTorch path: chunks of 2^20 weights" in tr
    readme = " ".join(read("README.md").split())
    assert "on CUDA the sums run in fused kernels" not in readme


def test_private_internals_are_listed():
    """The packed trainer does use private PyTorch calls; the limitations must name each one the package makes."""
    import inspect
    import tbt.packed_opt as po
    import tbt.quant as quant
    import tbt.real as real
    lim = read("docs/limitations.md")
    assert "The packed trainer uses none" not in lim
    # _codes_matmul (the evaluation's torch._int_mm) lives in tbt.quant, which tbt.real imports it from
    for mod, call in ((po, "torch._C._cuda_getCurrentRawStream"), (quant, "torch._int_mm"),
                      (real, "torch._foreach_mul_")):
        assert call in inspect.getsource(mod), call
        assert f"`{call}`" in lim, call


def test_int_mm_fallback_and_roundtrip_wording():
    """_codes_matmul re-raises out-of-memory, so the fallback is not 'on any failure'; enwik8_roundtrip's fp32 copy
    is its main model, not only its timing comparison."""
    import inspect
    import tbt.real as real
    src = inspect.getsource(real._codes_matmul)
    assert "except torch.OutOfMemoryError:\n            raise" in src
    lim = " ".join(read("docs/limitations.md").split())
    assert "on any failure it falls back" not in lim
    assert "keeps a permanent fp32 copy for its timing comparison" not in lim
    rt = read("examples/enwik8_roundtrip.py")
    assert "unpack_once=False" in rt and "unpack_once=True" in rt
    assert "runs its whole encode/decode round trip on a permanent fp32 copy" in lim


def test_low_bit_section_covers_activations_and_embedding():
    """The plan for low-bit memory traffic must cover the largest items: the float activations kept for backward,
    the fp16 embedding and the head's copy of it."""
    lim = read("docs/limitations.md")
    sec = lim[lim.index("## Low-bit memory traffic"):]
    for item in ("**Float activations kept for backward.**", "**The tied embedding's weights.**",
                 "**The head's copy of the embedding.**"):
        assert item in sec, item
    assert sec.index("**Float activations kept for backward.**") < sec.index("**Inference layer.**")
    # the bytes quoted are training.md's measurement
    tr = " ".join(read("docs/training.md").split())
    assert "lean packed with recomputed products 130,572" in tr and "12,288 (9.4%) are the 4-bit codes" in tr
    assert 130_572 - 12_288 == 118_284 and "118,284 of the 130,572 bytes" in " ".join(sec.split())
