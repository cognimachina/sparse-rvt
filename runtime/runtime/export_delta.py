"""Export one model (dl_* names, runtime/delta_common.py; or an act_* name) with the custom
operators (single frame, explicit recurrent state, as runtime/export_active.py).

Usage (from the folder runtime/, PYTHONPATH=., the export environment with torch 2.6.0):
  python runtime/export_delta.py NAME WEIGHTS OUT_DIR
WEIGHTS: a checkpoint path. The rest state of the stage-1 LSTM is read from RVT_REST (pytorch/tools/rest_state.py),
the frames of the check from the busy block in RVT_BLOCKS. Writes OUT_DIR/NAME.onnx (inputs x, h1..c4; outputs det, h1_out..c4_out),
OUT_DIR/NAME_debug.onnx (plus m1..m4, w1, upd, dist and stats_1..stats_8) and OUT_DIR/NAME_export.json (operators,
warnings, and a check of 3 frames in ONNX Runtime against the same model in PyTorch, i.e. the plain-PyTorch twins of
the operators; the gate against the PyTorch reference is runtime/gate_delta.py).
"""
import argparse
import json
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from runtime.active_common import load_block, MASK_NAMES, STAT_NAMES, SingleFrameDebug
from runtime.common import SingleFrame, zero_states_torch, OUT_NAMES, STATE_NAMES
from runtime.delta_common import build, BLOCKS, CKPTS, DEBUG_NAMES, SingleFrameDebugDelta
from runtime.export_active import export, ort_session


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('weights')
    ap.add_argument('out_dir')
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    delta = a.name.startswith('dl_')
    frames = [torch.from_numpy(f) for f in load_block(BLOCKS['busy'], n=5)]
    report = {'name': a.name, 'weights': a.weights, 'checkpoint': CKPTS.get(a.weights, a.weights),
              'torch': torch.__version__}
    ref = build(a.weights, a.name, debug=False)       # the same model, run in PyTorch (operator twins)
    st = zero_states_torch()
    with torch.no_grad():
        for x in frames[:2]:
            st = list(SingleFrame(ref)(x, *st)[1:])
    args = (frames[2],) + tuple(st)
    for suffix, debug in (('', False), ('_debug', True)):
        model = build(a.weights, a.name, debug=debug)
        if debug:
            mod = SingleFrameDebugDelta(model) if delta else SingleFrameDebug(model)
            names = OUT_NAMES + (DEBUG_NAMES if delta else MASK_NAMES + STAT_NAMES)
        else:
            mod, names = SingleFrame(model), OUT_NAMES
        mod.eval()
        path = out_dir / f'{a.name}{suffix}.onnx'
        t0 = time.time()
        try:
            rec = export(mod, args, path, names)
        except Exception as e:
            rec = {'ok': False, 'error': f'{type(e).__name__}: {str(e)[:2000]}', 'traceback': traceback.format_exc()[-4000:]}
        rec['seconds'] = round(time.time() - t0, 1)
        report['model' + suffix] = rec
        print(a.name, suffix or '(timed)', 'ok' if rec['ok'] else 'FAILED', rec.get('error', ''), flush=True)
        if rec['ok']:
            print('  ops', rec['ops'])
            for k, v in rec['warnings'].items():
                print('  warn x%d' % v, k)
    if report['model']['ok'] and report['model_debug']['ok']:
        sess = ort_session(out_dir / f'{a.name}.onnx')
        sdbg = ort_session(out_dir / f'{a.name}_debug.onnx')
        st_t = zero_states_torch()
        st_o = [s.numpy() for s in zero_states_torch()]
        st_d = [s.numpy() for s in zero_states_torch()]
        rows = []
        for i, x in enumerate(frames[:3]):
            with torch.no_grad():
                r = SingleFrame(ref)(x, *st_t)
            st_t = list(r[1:])
            o = sess.run(None, {'x': x.numpy(), **dict(zip(STATE_NAMES, st_o))})
            st_o = o[1:9]
            d = sdbg.run(None, {'x': x.numpy(), **dict(zip(STATE_NAMES, st_d))})
            st_d = d[1:9]
            row = {'frame': i, 'det': float(np.abs(o[0] - r[0].numpy()).max()),
                   'states': float(max(np.abs(p - q.numpy()).max() for p, q in zip(o[1:9], r[1:9]))),
                   'debug_vs_timed': float(max(np.abs(p - q).max() for p, q in zip(o[:9], d[:9])))}
            if delta:
                rm = [m.numpy() for m in ref.backbone.rt_last_masks]
                row['masks_equal'] = [bool(np.array_equal(m.astype(bool), q.astype(bool))) for m, q in zip(d[9:13], rm)]
                row['kept_s1_w_upd'] = [int(d[9].sum()), int(d[13].sum()), int(d[14].sum())]
            rows.append(row)
            print('  frame', row, flush=True)
        report['check_3_frames'] = rows
    (out_dir / f'{a.name}_export.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
