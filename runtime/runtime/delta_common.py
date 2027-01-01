"""The models of the stage-1 rule in ONNX Runtime with the custom operators.

Model name: dl_<rule>_<s1>_<conv>
  rule  any | frac25 | top50: the stage masks (any = a token with at least 1 event, the rule of the paper; frac25 =
        the fraction rule; top50 = Top-K on event counts, which also gives the stage-1 flag E);
  s1    live: the stage-1 LSTM operator on every token (rvt.SparseLSTM with a mask of ones), no stage-1 rule;
        e03 / e003: the stage-1 rule with eps_h 0.03 / 0.003 (rvt.RestLSTM: tokens with E, W or R updated, every other
        token gets the rest state);
  conv  4 letters, the downsampling convolution of stages 1 to 4: d = dense (ordinary operators), s = sparse
        (rvt.SparseDown: stage 1 at the tokens with W and the LayerNorm bias elsewhere; stages 2 to 4 at the active
        tokens, 0 elsewhere, exact with the hold), e = event-driven (stage 1 only, rvt.EventConv);
        g = the gather form of the sparse convolution (stages 2 to 4: rvt.PatchGather, then MatMul,
        LayerNormalization and ScatterND as ordinary operators; same values as s).
Fixed for all: attention and MLP on the active tokens only, blocks fused in stages 1-2 and split in 3-4 ("ffss", as
act_smlp_ffss), sparse LSTM (hold) in stages 2 to 4 (fused in stage 2, split in 3 and 4).
The names act_* (without the stage-1 rule) are built by runtime/active_common.py (e.g. the control act_smlp_ffss_lffss_all).
"""
import os
import re

import torch

from runtime.common import build_model, pairs_blocks, SingleFrame
from runtime import active_common

# rest state (h*, c*) of the stage-1 LSTM, made by pytorch/tools/rest_state.py; path from RVT_REST
REST_DEFAULT = os.environ.get('RVT_REST', 'rest_state.pt')
CKPTS = dict(active_common.CKPTS)
BLOCKS = dict(active_common.BLOCKS)
EPS = {'e03': 0.03, 'e003': 0.003}


def parse_name(name):
    m = re.fullmatch(r'dl_(any|frac25|top50)_(live|e03|e003)_([dse])([dsg])([dsg])([dsg])', name)
    assert m, name
    rule, s1 = m.group(1), m.group(2)
    conv = [m.group(i) for i in range(3, 7)]
    assert s1 != 'live' or conv[0] == 'd', 'the live stage-1 LSTM needs the dense stage-1 convolution'
    return dict(rule=rule, s1=s1, eps=EPS.get(s1), conv=conv)


def configure_delta(model, name, rest, debug=False):
    """Switches for model `name` (rest = (h*, c*) for the stage-1 rule)."""
    cfg = parse_name(name)
    # the base: active only + sMLP, blocks ffss, sparse LSTM in stages 2-4 (f, s, s), as act_smlp_ffss_ldfss
    active_common.configure(model, 'sparse', ['fused', 'fused', 'split', 'split'], False, debug,
                            [None, 'fused', 'split', 'split'], [False] * 4)
    b = model.backbone
    b.rt_stage_rule = cfg['rule']
    st1 = b.stages[0]
    if cfg['s1'] == 'live':
        st1.rt_lstm = 'fused_all'
    else:
        st1.rt_lstm = 'rest'
        h, c = rest
        st1.rt_s1 = dict(h_rest=h.detach().float().reshape(-1).clone(), c_rest=c.detach().float().reshape(-1).clone(),
                         eps=cfg['eps'])
        st1.rt_s1_debug = bool(debug)
    b.rt_s1_conv = {'d': 'dense', 's': 'sparse', 'e': 'event'}[cfg['conv'][0]]
    st1.rt_down = cfg['conv'][0] == 's'
    for s in range(1, 4):
        b.stages[s].rt_down = cfg['conv'][s] in ('s', 'g')
        b.stages[s].rt_down_gather = cfg['conv'][s] == 'g'
    return cfg


def load_rest(path=REST_DEFAULT):
    r = torch.load(path, weights_only=False)  # file written by pytorch/tools/rest_state.py
    return r['h_rest'], r['c_rest']


def build(weights, name, debug=False, rest_path=REST_DEFAULT):
    """Model `name` (dl_* or an act_* name) with the weights `weights` (a checkpoint path)."""
    ckpt = CKPTS.get(weights, weights)
    if name.startswith('act_') or name == 'dense':
        model = build_model(ckpt)
        from models.layers.rnn import DWSConvLSTM2d
        for m in model.modules():
            if isinstance(m, DWSConvLSTM2d):
                m.export_friendly = True
        if name == 'dense':
            model.backbone.activity_sparsity_enable = False
            return model
        c = active_common.parse_name(name)
        active_common.configure(model, c['mlp'], c['forms'], c['all_active'], debug, c['lstm'], c['down'])
        return model
    model = build_model(ckpt)
    from models.layers.rnn import DWSConvLSTM2d
    for m in model.modules():
        if isinstance(m, DWSConvLSTM2d):
            m.export_friendly = True
    configure_delta(model, name, load_rest(rest_path), debug)
    return model


DEBUG_NAMES = ['m1', 'm2', 'm3', 'm4', 'w1', 'upd', 'dist'] + [f'stats_{i + 1}' for i in range(8)]


class SingleFrameDebugDelta(SingleFrame):
    """Outputs of SingleFrame plus the 4 stage masks, the flag W, the update flag and the distance to rest of the
    stage-1 rule (ones and zeros for the live LSTM), and the statistics of the 8 blocks."""

    def forward(self, x, h1, c1, h2, c2, h3, c3, h4, c4):
        outs = super().forward(x, h1, c1, h2, c2, h3, c3, h4, c4)
        _, blocks = pairs_blocks(self.model)
        b = self.model.backbone
        st1 = b.stages[0]
        m = b.rt_last_masks
        if st1.rt_lstm == 'rest':
            upd, dist = st1.rt_last_upd, st1.rt_last_dist
        else:
            upd = torch.ones_like(m[0])
            dist = torch.zeros_like(m[0], dtype=torch.float32)
        w = b.rt_last_w if getattr(b, 'rt_last_w', None) is not None else torch.ones_like(m[0])
        return outs + tuple(m) + (w, upd, dist) + tuple(blk.rt_last_stats for blk in blocks)
