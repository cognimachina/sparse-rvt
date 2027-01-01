"""Reference outputs of the PyTorch model on a block of frames, for the correctness gate of the runtime models
(runtime/runtime/gate_delta.py). Plain PyTorch, CPU, batch 1, zero state at frame 0, state carried.

Run from the folder pytorch/:
  PYTHONPATH=. python tools/reference.py CKPT RULE LSTM_STAGES S1_EPS FRAMES_NPY OUT_NPZ [--frames 128]
      [--rest REST_PT] [--w-def pixel|float]
CKPT: checkpoint path (the state dict of the 'mdl.' keys is loaded);
RULE: dense (no selection at all) | any (80:1:1:propagate) | frac25 (80:1:1:frac25) | top50 (80:1:1:top50);
LSTM_STAGES: e.g. 1234, 234 or none (sparse LSTM 'active', hold); S1_EPS: off or eps_h of the stage-1 rule
(needs stage 1 in LSTM_STAGES); REST_PT: torch file with h_rest, c_rest (the same bits as the runtime export).
Per frame: the detector output, the 4 stage activity maps (from gk_stage_selection), and with the stage-1 rule the
flags E, W (pixel), W (float test on the LSTM input), R, the update mask and the distance mean|h_prev - h*| of every
stage-1 token, and the largest |x - beta| of the LSTM input over the tokens without W (must be 0); the 8 states at
frames 0, 32, 64, 96 and 127.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf

STATE_STEPS = [0, 32, 64, 96, 127]


def build_model(checkpoint):
    from models.detection.yolox_extension.models.detector import YoloXDetector
    cfg = OmegaConf.merge(OmegaConf.load('config/model/maxvit_yolox/default.yaml').model,
                          OmegaConf.load('config/experiment/gen1/tiny.yaml').model)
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


def configure(model, rule, lstm_stages, s1_eps, rest=None, w_def='pixel', debug=True):
    from models.layers.maxvit.maxvit import PartitionAttentionCl
    from models.detection.recurrent_backbone.maxvit_rnn import (MaxVitAttentionPairCl, set_grouped_k,
                                                                 set_sparse_lstm, set_stage1_rule)
    if rule == 'dense':
        model.backbone.activity_sparsity_enable = False
        assert lstm_stages == [] and s1_eps is None
        return None
    pairs = [m for m in model.modules() if isinstance(m, MaxVitAttentionPairCl)]
    blocks = [m for m in model.modules() if isinstance(m, PartitionAttentionCl)]
    assert len(pairs) == 4 and len(blocks) == 8
    for p in pairs:
        p.per_partition_topk = True       # variant per_partition50_mlp
    for b in blocks:
        b.sparse_mlp = True
        b.self_attn.m3_profile = False
    lower = {'any': 'propagate', 'frac25': 'frac25', 'top50': 'top50'}[rule]
    assert set_grouped_k(model, dict(cap=80, level=1, thr=1.0, lower=lower, exec='padded')) == 1
    n_on = set_sparse_lstm(model.backbone, 'active' if lstm_stages else None, stages=lstm_stages or (1, 2, 3, 4),
                           skip='hold')
    assert n_on == len(lstm_stages)
    if s1_eps is None:
        return None
    return set_stage1_rule(model.backbone, s1_eps, w_def=w_def, rest=rest, stats=True, debug=debug)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('rule', choices=['dense', 'any', 'frac25', 'top50'])
    ap.add_argument('lstm_stages')
    ap.add_argument('s1_eps')
    ap.add_argument('frames_npy')
    ap.add_argument('out_npz')
    ap.add_argument('--frames', type=int, default=128)
    ap.add_argument('--rest', default='')
    ap.add_argument('--w-def', default='pixel', choices=['pixel', 'float'])
    a = ap.parse_args()
    torch.set_num_threads(int(os.environ.get('NUM_THREADS', 2)))
    from models.detection.recurrent_backbone.maxvit_rnn import RNNDetector
    from models.layers.rnn import DWSConvLSTM2d
    from utils.padding import InputPadderFromShape
    model = build_model(a.ckpt)
    stages = [] if a.lstm_stages == 'none' else [int(c) for c in a.lstm_stages]
    s1_eps = None if a.s1_eps == 'off' else float(a.s1_eps)
    rest = None
    if a.rest:
        r = torch.load(a.rest)
        rest = (r['h_rest'], r['c_rest'])
    rule = configure(model, a.rule, stages, s1_eps, rest=rest, w_def=a.w_def)
    info = {'ckpt': a.ckpt, 'rule': a.rule, 'lstm_stages': stages, 's1_eps': s1_eps, 'w_def': a.w_def,
            'torch': torch.__version__, 'frames_npy': a.frames_npy}
    if rule is not None:
        info.update(mean_abs_h_rest=float(rule['h_rest'].abs().mean()), mean_abs_c_rest=float(rule['c_rest'].abs().mean()),
                    zero_state_distance=float(rule['h_rest'].abs().mean(1).reshape(-1)[0]),
                    rest_from_file=bool(a.rest))
        print('rest state: mean|h*| %.9f, mean|c*| %.9f; distance of the zero state %.9f (eps %g: %s)' % (
            info['mean_abs_h_rest'], info['mean_abs_c_rest'], info['zero_state_distance'], s1_eps,
            'not at rest (R true)' if info['zero_state_distance'] > s1_eps else 'at rest (R false)'), flush=True)
    stage_masks = []
    orig_sel = RNNDetector.gk_stage_selection

    def hooked_sel(self, stage_number, scores, cache):
        sel = orig_sel(self, stage_number, scores, cache)
        stage_masks.append(sel['active'].detach().to(torch.bool).numpy().copy())
        return sel

    RNNDetector.gk_stage_selection = hooked_sel
    st1 = model.backbone.stages[0]
    cap = {}
    orig_fs = DWSConvLSTM2d.forward_sparse

    def hooked_fs(self, x, *args, **kw):
        if self is st1.lstm:
            cap['x'] = x.detach().clone()
        return orig_fs(self, x, *args, **kw)

    DWSConvLSTM2d.forward_sparse = hooked_fs
    beta = st1.downsample_cf2cl.norm.bias.detach().float().view(1, -1, 1, 1)
    data = np.load(a.frames_npy, mmap_mode='r')
    pad = InputPadderFromShape(desired_hw=(256, 320))
    st = None
    out = {}
    dev_max = 0.0
    with torch.inference_mode():
        for i in range(a.frames):
            x = pad.pad_tensor_ev_repr(torch.tensor(np.asarray(data[i]), dtype=torch.float32).unsqueeze(0))
            stage_masks.clear()
            cap.clear()
            det, _, states = model(x, previous_states=st)
            st = states
            out[f'det_{i}'] = det.numpy().copy()
            if a.rule != 'dense':
                assert len(stage_masks) == 4, len(stage_masks)
                for j, m in enumerate(stage_masks):
                    out[f'stage_{i}_{j}'] = m
            if rule is not None:
                d = st1.s1_last
                for k in ('E', 'W', 'W_float', 'R', 'upd'):
                    out[f's1{k}_{i}'] = d[k].numpy().astype(bool)
                out[f's1dist_{i}'] = d['dist'].numpy().astype(np.float32)
                nonw = ~d['W'][0]
                dev = float((cap['x'][0] - beta[0]).abs().amax(0)[nonw].max()) if bool(nonw.any()) else 0.0
                out[f'nonW_dev_{i}'] = np.float32(dev)
                dev_max = max(dev_max, dev)
            if i in STATE_STEPS:
                for j, (h, c) in enumerate(states):
                    out[f'h{j + 1}_{i}'] = h.numpy().copy()
                    out[f'c{j + 1}_{i}'] = c.numpy().copy()
            if i % 32 == 31:
                print('reference', a.rule, a.lstm_stages, a.s1_eps, 'frame', i + 1, flush=True)
    if rule is not None:
        info['stats'] = dict(rule['stats'])
        info['nonW_max_abs_x_minus_beta'] = dev_max
        print('stats', json.dumps(info['stats']), '| largest |x - beta| at tokens without W:', dev_max, flush=True)
    out['info_json'] = np.array(json.dumps(info))
    np.savez_compressed(a.out_npz, **out)
    print('saved', a.out_npz, file=sys.stderr)


if __name__ == '__main__':
    main()
