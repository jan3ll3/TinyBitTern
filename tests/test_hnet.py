"""The byte H-Net prototype (tbt/hnet.py): causality, routing, gradients."""
import torch

from tbt.hnet import ByteHNet, HNetConfig
from tbt.model import Config


def _model(seed=0, **kw):
    torch.manual_seed(seed)
    core = Config(vocab_size=256, seq_len=128, d_model=64, n_layers=2, n_heads=4, ffn_dim=128, act_bits=8)
    return ByteHNet(HNetConfig(core=core, seq_bytes=128, d_enc=32, enc_layers=1, dec_layers=1, enc_heads=2,
                               enc_window=16, **kw))


def _bytes(n, seed=1):
    text = ("def f(x):\n    return x + 1  # add one\n" * 8).encode()[:n]
    return torch.tensor(list(text))[None]


def test_no_byte_reads_a_later_byte():
    """Perturb byte s: logits, boundaries and probabilities before s must not move (at several s, so that the
    perturbation lands inside chunks, at their starts and their ends)."""
    m = _model().eval()
    x = _bytes(96)
    with torch.no_grad():
        ref = m(x)
        p_ref = m.route(_enc(m, x))
    for s in (5, 17, 40, 41, 77):
        y = x.clone()
        y[0, s] = (y[0, s] + 37) % 256
        with torch.no_grad():
            got = m(y)
            p = m.route(_enc(m, y))
        assert torch.equal(got[:, :s], ref[:, :s]), s
        assert torch.equal(p[:, :s], p_ref[:, :s]), s
        assert not torch.equal(got[:, s:], ref[:, s:]), s


def _enc(m, x):
    h = m.embed(x)
    t = x.shape[1]
    for blk in m.enc:
        h = blk(h, m.rope_e[0, :t], m.rope_e[1, :t])
    return h


def test_router_and_every_part_get_gradients():
    m = _model()
    with torch.no_grad():               # down starts at zero (the decoder starts from the residual): as after a step
        m.down.weight.normal_(0, 0.02)
    x = _bytes(97)
    loss, st = m(x[:, :-1], x[:, 1:], return_stats=True)
    loss.backward()
    for name in ("wq.weight", "wk.weight", "up.weight", "down.weight", "embed.weight"):
        g = dict(m.named_parameters())[name].grad
        assert g is not None and g.abs().sum() > 0, name
    assert all(p.grad is not None for p in m.core.parameters() if p.requires_grad)
    assert 1 <= st["bytes_per_chunk"] <= 96 and torch.isfinite(st["ratio_loss"])


def test_ratio_loss_moves_compression_toward_target():
    """A few steps on the ratio loss alone move the bytes per chunk up toward targets of 4 and 8 from the random
    start (~1.4-2 bytes per chunk). The loss steers the mean probability G, not the hard fraction F directly:
    with a target of 2 from 1.4, 60 steps were measured to bunch the probabilities just above 0.5 (every byte a
    boundary) while G fell, so that case is not asserted; in training the byte loss shapes p as well."""
    for target in (4.0, 8.0):
        m = _model(ratio=target, ratio_weight=1.0)
        opt = torch.optim.Adam([p for n, p in m.named_parameters() if n.startswith(("wq", "wk", "enc", "embed"))],
                               lr=3e-3)
        x = _bytes(96)
        first = None
        for _ in range(60):
            _, st = m(x[:, :-1], x[:, 1:], return_stats=True)
            n = target
            h = _enc(m, x[:, :-1])
            p = m.route(h)
            b = (p >= 0.5).float()
            f, g = b.mean(), p.mean()
            loss = n / (n - 1) * ((n - 1) * f * g + (1 - f) * (1 - g))
            opt.zero_grad()
            loss.backward()
            opt.step()
            first = first if first is not None else st["bytes_per_chunk"].item()
        last = m(x[:, :-1], x[:, 1:], return_stats=True)[1]["bytes_per_chunk"].item()
        assert last > first and abs(last - target) < abs(first - target), (target, first, last)


def test_padding_and_batches_do_not_mix():
    """Two sequences in one batch (different chunk counts, so one is padded) give what each gives alone."""
    m = _model().eval()
    a, b = _bytes(64), torch.randint(0, 256, (1, 64), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        both = m(torch.cat([a, b]))
        sa, sb = m(a), m(b)
    assert torch.allclose(both[0], sa[0], atol=1e-5) and torch.allclose(both[1], sb[0], atol=1e-5)
