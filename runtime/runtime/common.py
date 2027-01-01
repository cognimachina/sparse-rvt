"""Shared helpers for the ONNX Runtime export.

Builds the RVT-T detector (config of the gen1 tiny experiment, checkpoint loading, select()),
and wraps it as a single-frame module with explicit recurrent state:
    inputs  = padded event frame [1, 20, 256, 320] and the LSTM states (h, c) of the 4 stages
    outputs = detector output [1, 1680, 7] and the 8 new states
Run from the code tree root (PYTHONPATH=.).
"""
import re
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from models.detection.yolox_extension.models.detector import YoloXDetector
from models.layers.maxvit.maxvit import PartitionAttentionCl
from models.detection.recurrent_backbone.maxvit_rnn import MaxVitAttentionPairCl
from utils.padding import InputPadderFromShape

VARIANTS = ['dense', 'global100', 'global50', 'per_partition50', 'global50_mlp', 'per_partition50_mlp']
STATE_NAMES = ['h1', 'c1', 'h2', 'c2', 'h3', 'c3', 'h4', 'c4']
STATE_SHAPES = [(1, 32, 64, 80), (1, 32, 64, 80), (1, 64, 32, 40), (1, 64, 32, 40),
                (1, 128, 16, 20), (1, 128, 16, 20), (1, 256, 8, 10), (1, 256, 8, 10)]
OUT_NAMES = ['det'] + [n + '_out' for n in STATE_NAMES]


def build_model(checkpoint, tree='.'):
    tree = Path(tree)
    cfg = OmegaConf.merge(OmegaConf.load(tree / 'config/model/maxvit_yolox/default.yaml').model,
                          OmegaConf.load(tree / 'config/experiment/gen1/tiny.yaml').model)
    cfg.backbone.in_res_hw = [256, 320]
    cfg.backbone.partition_split_32 = 1
    cfg.backbone.stage.attention.partition_size = [8, 10]
    cfg.head.num_classes = 2
    sp = cfg.backbone.activity_sparsity
    sp.enable, sp.retention, sp.selection, sp.stages = True, .5, 'activity', [1, 2, 3, 4]
    model = YoloXDetector(cfg)
    ck = torch.load(checkpoint, map_location='cpu', weights_only=False)
    model.load_state_dict({k[4:]: v for k, v in ck['state_dict'].items() if k.startswith('mdl.')}, strict=True)
    del ck
    model.eval()
    return model


def pairs_blocks(model):
    pairs = [m for m in model.modules() if isinstance(m, MaxVitAttentionPairCl)]
    blocks = [m for m in model.modules() if isinstance(m, PartitionAttentionCl)]
    assert len(pairs) == 4 and len(blocks) == 8
    return pairs, blocks


def k_of(v):
    """Kept tokens per partition of 80 for a per-partition variant: per_partition50(_mlp) -> 40,
    per_partition_k<K>(_mlp) -> K. None for other variants."""
    m = re.fullmatch(r'per_partition_k(\d+)(_mlp)?', v)
    if m:
        return int(m.group(1))
    return 40 if v.startswith('per_partition50') else None


def select(model, v):
    """The sparsity variants of the PyTorch code, plus the variants per_partition_k<K> and per_partition_k<K>_mlp
    (per-partition Top-K keeping K of the 80 tokens of every partition: retention = K / 80, and the code takes
    k = round(80 * retention) = K in every attention layer of every stage)."""
    pairs, blocks = pairs_blocks(model)
    b = model.backbone
    b.activity_sparsity_enable = v != 'dense'
    m = re.fullmatch(r'per_partition_k(\d+)(_mlp)?', v)
    if m:
        K = int(m.group(1))
        assert 1 <= K <= 80 and round(80 * (K / 80)) == K
        b.activity_sparsity_retention = K / 80
    else:
        assert v in VARIANTS, v
        b.activity_sparsity_retention = 1. if v in ('dense', 'global100') else .5
    for mm in pairs:
        mm.per_partition_topk = v.startswith('per_partition')
    for mm in blocks:
        mm.sparse_mlp = v.endswith('_mlp')
        mm.self_attn.m3_profile = False


def set_export_friendly(model, on):
    """Switch (default off): the export-friendly sparse path (maxvit.py, _forward_export) and
    plain slices in the LSTM (rnn.py)."""
    from models.layers.rnn import DWSConvLSTM2d
    pairs, blocks = pairs_blocks(model)
    model.backbone.export_friendly = bool(on)
    for m in blocks:
        m.export_friendly = bool(on)
    lstms = [m for m in model.modules() if isinstance(m, DWSConvLSTM2d)]
    assert len(lstms) == 4
    for m in lstms:
        m.export_friendly = bool(on)


def set_export_direct(model, on):
    """Switch (default off), on top of export_friendly: gather the kept tokens straight from the
    image layout (maxvit.py, _forward_export_direct)."""
    pairs, blocks = pairs_blocks(model)
    for m in blocks:
        m.export_direct = bool(on)


def set_tie_rule(model, rule):
    """Switch (default 'torch'): how the Top-K breaks ties.
    'torch' = torch.topk as in the original code; 'lowest_index' = stable sort, lower index first among equal
    scores (the ONNX TopK rule)."""
    pairs, blocks = pairs_blocks(model)
    model.backbone.topk_tie_rule = rule
    for m in blocks:
        m.topk_tie_rule = rule


class SingleFrame(torch.nn.Module):
    """One frame with explicit recurrent state. Zero states give the same result as previous_states=None
    (DWSConvLSTM2d makes zero states itself in that case)."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x, h1, c1, h2, c2, h3, c3, h4, c4):
        prev = [(h1, c1), (h2, c2), (h3, c3), (h4, c4)]
        out, _, states = self.model(x, previous_states=prev)
        return (out,) + tuple(t for hc in states for t in hc)


def zero_states_torch():
    return [torch.zeros(s, dtype=torch.float32) for s in STATE_SHAPES]


def zero_states_np():
    return [np.zeros(s, dtype=np.float32) for s in STATE_SHAPES]


def load_frames_torch(npy, n=128):
    data = np.load(npy, mmap_mode='r')
    pad = InputPadderFromShape(desired_hw=(256, 320))
    return [pad.pad_tensor_ev_repr(torch.tensor(x, dtype=torch.float32).unsqueeze(0)) for x in data[:n]]
