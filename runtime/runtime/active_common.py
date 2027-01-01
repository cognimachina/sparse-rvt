"""Shared helpers for the "active only" models in ONNX Runtime with the custom operators.

Model name: act_<mlp>_<forms>[_all] with mlp = smlp (MLP on the kept tokens) or dmlp (MLP on all tokens), forms = one
letter per stage, f = 'fused' (rvt.RaggedBlock), s = 'split' (rvt.RaggedIndex + rvt.RaggedAttention, the rest in
ordinary operators); _all = every token counts as active (control: all tokens through the same operators).
"""
import os
import os
import re

import numpy as np
import torch

from runtime.common import (build_model, pairs_blocks, SingleFrame, zero_states_torch, STATE_NAMES, OUT_NAMES,
                            STATE_SHAPES)

# The three benchmark blocks (scripts/make_blocks.py); folder from RVT_BLOCKS, default ./blocks.
BLOCK_DIR = os.environ.get('RVT_BLOCKS', 'blocks')
CKPTS = {}  # weights are given as a checkpoint path
BLOCKS = {'quiet': f'{BLOCK_DIR}/gen1_pi_benchmark_128.npy',
          'busy': f'{BLOCK_DIR}/gen1_pi_busy_block_128.npy',
          'typical': f'{BLOCK_DIR}/gen1_pi_typical_block_128.npy'}
FORM = {'f': 'fused', 's': 'split'}
LAYERS = ['S1-W', 'S1-G', 'S2-W', 'S2-G', 'S3-W', 'S3-G', 'S4-W', 'S4-G']
MASK_NAMES = ['m1', 'm2', 'm3', 'm4']
STAT_NAMES = [f'stats_{i + 1}' for i in range(8)]


def parse_name(name):
    """Act_<smlp|dmlp>_<4 block forms>[_l<4 LSTM forms>][_all]; LSTM form per stage: d = dense LSTM (the original
    operators), f = rvt.SparseLSTM, s = the sparse LSTM in ordinary operators on the gathered active tokens."""
    m = re.fullmatch(r'act_(smlp|dmlp|m[ds]{4})_([fs]{4})(_l[dfs]{4})?(_d[df]{4})?(_all)?', name)
    assert m, name
    lstm = None if m.group(3) is None else [{'d': None, 'f': 'fused', 's': 'split'}[ch] for ch in m.group(3)[2:]]
    down = None if m.group(4) is None else [ch == 'f' for ch in m.group(4)[2:]]
    g = m.group(1)
    # MLP per stage: smlp = sparse in all stages, dmlp = dense in all stages, m<4 letters> = d(ense) or s(parse) per stage
    mlp = 'sparse' if g == 'smlp' else 'dense' if g == 'dmlp' else ['sparse' if ch == 's' else 'dense' for ch in g[1:]]
    return dict(mlp=mlp, forms=[FORM[c] for c in m.group(2)], all_active=m.group(5) is not None, lstm=lstm, down=down)


def configure(model, mlp='sparse', forms=None, all_active=False, debug=False, lstm=None, down=None):
    """The 'active' rule in all 4 stages. forms=None: the plain PyTorch path (the reference arithmetic); else one rt_form per stage (custom operators)."""
    pairs, blocks = pairs_blocks(model)
    b = model.backbone
    b.activity_sparsity_enable = True
    b.activity_sparsity_stages = (1, 2, 3, 4)
    b.activity_rule = 'active'
    b.rt_ops = forms is not None
    b.rt_all_active = bool(all_active)
    for p in pairs:
        p.per_partition_topk = False
    for i, m in enumerate(blocks):  # S1-W, S1-G, S2-W, ...
        m.sparse_mlp = (mlp[i // 2] if isinstance(mlp, (list, tuple)) else mlp) == 'sparse'
        m.rt_form = None if forms is None else forms[i // 2]
        m.rt_debug = bool(debug)
        m.self_attn.m3_profile = False
    for s, stage in enumerate(b.stages):
        stage.rt_lstm = None if lstm is None else lstm[s]
        stage.rt_down = bool(down[s]) if down is not None else False


def build(weights, name=None, debug=False):
    model = build_model(CKPTS.get(weights, weights))
    # plain slices in the LSTM (rnn.py, export_friendly): the same values, no ONNX Loop. The blocks keep
    # export_friendly off (the 'active' rule goes to rt_ops, or to the original PyTorch path).
    from models.layers.rnn import DWSConvLSTM2d
    for m in model.modules():
        if isinstance(m, DWSConvLSTM2d):
            m.export_friendly = True
    if name is None or name == 'dense':
        if name == 'dense':
            model.backbone.activity_sparsity_enable = False
        return model
    cfg = parse_name(name)
    configure(model, cfg['mlp'], cfg['forms'], cfg['all_active'], debug, cfg['lstm'], cfg['down'])
    return model


class SingleFrameDebug(SingleFrame):
    """Outputs of SingleFrame plus the 4 stage masks and the statistics of the 8 blocks (kept tokens, sum of K_p^2,
    largest K_p, partitions with K_p > 0)."""

    def forward(self, x, h1, c1, h2, c2, h3, c3, h4, c4):
        outs = super().forward(x, h1, c1, h2, c2, h3, c3, h4, c4)
        _, blocks = pairs_blocks(self.model)
        return outs + tuple(self.model.backbone.rt_last_masks) + tuple(b.rt_last_stats for b in blocks)


def load_block(path, n=128):
    """Frames of a block, padded (zeros at the bottom and right) to 1 x 20 x 256 x 320 float32."""
    data = np.load(path, mmap_mode='r')
    out = []
    for x in data[:n]:
        f = np.zeros((1, 20, 256, 320), dtype=np.float32)
        f[0, :, :240, :304] = np.asarray(x, dtype=np.float32)
        out.append(f)
    return out


def ref_masks_np(x):
    """Masks of the rule from one padded frame (numpy), as bool arrays (B, h, w)."""
    b, c, h, w = x.shape
    m = np.abs(x).sum(axis=1).reshape(b, h // 4, 4, w // 4, 4).sum(axis=(2, 4)) >= 1.0
    out = [m]
    for _ in range(3):
        p = out[-1]
        out.append(p.reshape(b, p.shape[1] // 2, 2, p.shape[2] // 2, 2).any(axis=(2, 4)))
    return out


def stats_np(mask, window, ph=8, pw=10):
    """(kept tokens, sum of K_p^2, largest K_p, partitions with K_p > 0) of one layer, from a bool mask (1, H, W)."""
    from runtime.rt_ops import partition_perm
    _, H, W = mask.shape
    perm = partition_perm(H, W, ph, pw, window).numpy()
    k = mask.reshape(-1)[perm].sum(axis=1).astype(np.int64)
    return np.array([k.sum(), (k * k).sum(), k.max(), (k > 0).sum()], dtype=np.int64)
