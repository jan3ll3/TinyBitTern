"""The .safetensors format for packed models, and the published example model when it is present (CPU).

The round trip runs whenever safetensors is installed (CI installs it; skipped otherwise). The example-model check
needs the release asset: set TBT_EXAMPLE_MODEL to its path (see docs/example_model.md).
"""
from __future__ import annotations

import hashlib
import os

import pytest
import torch

from tbt import Config, TernaryLM, load_packed, save_packed_safetensors

EXAMPLE_SHA256 = "e9cd96ef4ffd324543561df7ed7d134b68a1e8ae08d98c048b850794096cb891"
README_SAMPLE = (
    "Once upon a time, there was a boy named Tim. He had a big, strong dog named Max. They loved to play together all "
    "day. Yesterday, Tim saw a big, heavy rock. He knew it was a gift.\nTim took the rock to Max. He showed it to Max. "
    "Max was very happy. He said, \"I had fun playing with my new friend.\" Max was happy too. They played together "
    "and had lots of fun.\nAs the days went on, Tim and Max were tired. But they didn't know what to do. As they left, "
    "they saw that Max was very tired. Lily said, \"Max, you are tired. You need to rest.\" They took their big bag and "
    "went back to the big, dark cave.\nIn the end, they were happy they had found their fun day. Tim and Max learned "
    "that it is good to be careful and not to go to stay warm.")  # sample 2 of proof_of_learning_outputs.txt


def tiny_export():
    torch.manual_seed(0)
    cfg = Config(vocab_size=64, seq_len=32, d_model=32, n_layers=2, n_heads=2, ffn_dim=64, act_bits=4)
    model = TernaryLM(cfg).to_packed().eval()
    meta = {"tokenizer": "gpt2_remap", "vocab_size": 64, "eot": 1, "unk": 63, "remap": "data_x/new2old.npy"}
    return cfg, {"format": "tbt-packed2-v1", "cfg": cfg.to_dict(), "model": model.state_dict(), "meta": meta}


def test_safetensors_round_trip(tmp_path):
    pytest.importorskip("safetensors")
    cfg, packed = tiny_export()
    pt, st = tmp_path / "packed.pt", tmp_path / "model.safetensors"
    torch.save(packed, pt)
    new2old = list(range(63)) + [-1]
    save_packed_safetensors(packed, st, new2old=new2old)

    a, _, _ = load_packed(pt)
    b, cfg_b, meta_b = load_packed(st)
    assert cfg_b == cfg
    assert meta_b["new2old"] == new2old and meta_b["eot"] == 1 and meta_b["unk"] == 63
    assert "remap" not in meta_b                          # the dataset path is replaced by the table itself
    x = torch.randint(0, cfg.vocab_size, (2, cfg.seq_len), generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        assert torch.equal(a(x)[0], b(x)[0])


def test_save_refuses_a_training_checkpoint(tmp_path):
    pytest.importorskip("safetensors")
    _, packed = tiny_export()
    with pytest.raises(ValueError):
        save_packed_safetensors({**packed, "format": "tbt-real-v1"}, tmp_path / "x.safetensors")



def test_save_needs_the_vocabulary_table(tmp_path):
    pytest.importorskip("safetensors")
    _, packed = tiny_export()                             # its metadata names the gpt2_remap tokenizer
    with pytest.raises(ValueError):
        save_packed_safetensors(packed, tmp_path / "x.safetensors")


def test_conversion_is_byte_identical(tmp_path):
    pytest.importorskip("safetensors")
    _, packed = tiny_export()
    new2old = list(range(63)) + [-1]
    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    save_packed_safetensors(packed, a, new2old=new2old)
    save_packed_safetensors(packed, b, new2old=new2old)
    assert a.read_bytes() == b.read_bytes()


def test_load_refuses_a_foreign_safetensors_file(tmp_path):
    st = pytest.importorskip("safetensors.torch")
    path = tmp_path / "foreign.safetensors"
    st.save_file({"w": torch.zeros(2)}, str(path), metadata={"cfg": "{}"})
    with pytest.raises(ValueError):
        load_packed(path)

@pytest.mark.skipif(not os.environ.get("TBT_EXAMPLE_MODEL"), reason="set TBT_EXAMPLE_MODEL to the release asset")
def test_example_model_scores_the_readme_sample():
    pytest.importorskip("safetensors")
    tiktoken = pytest.importorskip("tiktoken")
    path = os.environ["TBT_EXAMPLE_MODEL"]
    with open(path, "rb") as f:
        assert hashlib.sha256(f.read()).hexdigest() == EXAMPLE_SHA256
    model, cfg, meta = load_packed(path)
    old2new = {o: n for n, o in enumerate(meta["new2old"]) if o >= 0}
    ids = [old2new.get(t, meta["unk"]) for t in tiktoken.get_encoding("gpt2").encode_ordinary(README_SAMPLE)]
    n_prompt = 1                                          # "Once": the prompt the GPU run received
    x = torch.tensor([ids])
    with torch.no_grad():
        logits = model(x)[0][0, :-1].float()
    target = x[0, 1:]
    rank = (logits > logits.gather(1, target[:, None])).sum(1) + 1
    nll = -torch.log_softmax(logits, -1).gather(1, target[:, None])[:, 0]
    gen = slice(n_prompt - 1, None)                       # the tokens sampled after the prompt
    assert len(ids) - n_prompt == 190
    assert int(rank[gen].max()) <= 50                     # every sampled token was inside top-k 50
    assert float(nll[gen].mean()) < 1.5                   # 1.31 when this test was written
