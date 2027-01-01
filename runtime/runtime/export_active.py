"""Export one "active only" model of RVT-T with the custom operators of csrc/rvt_ops.cpp (single frame, explicit
recurrent state, as runtime/export_onnx.py).

Usage (from the folder runtime/, PYTHONPATH=., the export environment with torch 2.6.0):
  python runtime/export_active.py NAME WEIGHTS OUT_DIR
NAME: act_<smlp|dmlp>_<forms>[_all] (runtime/active_common.py); WEIGHTS: a checkpoint path.
Writes OUT_DIR/NAME.onnx (inputs x, h1..c4; outputs det, h1_out..c4_out), OUT_DIR/NAME_debug.onnx (plus the 4 stage
masks m1..m4 and the statistics stats_1..stats_8 of the 8 blocks) and OUT_DIR/NAME_export.json (warnings, operators,
a check of 3 frames in ONNX Runtime against the plain PyTorch path of the same rule).
"""
import argparse
import json
import time
import traceback
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from runtime.active_common import (build, configure, parse_name, SingleFrameDebug, load_block, BLOCKS, MASK_NAMES,
                                   STAT_NAMES, CKPTS)
from runtime.common import SingleFrame, zero_states_torch, STATE_NAMES, OUT_NAMES
from runtime import rt_ops


def export(mod, args, path, out_names):
    from runtime.onnx_symbolics import register
    register(17)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter('always')
        torch.onnx.export(mod, args, str(path), input_names=['x'] + STATE_NAMES, output_names=out_names,
                          opset_version=17, do_constant_folding=True, dynamo=False, custom_opsets={'rvt': 1})
    msgs = Counter()
    for x in w:
        msgs[f'{x.category.__name__}: {str(x.message).splitlines()[0][:160]} ({Path(x.filename).name}:{x.lineno})'] += 1
    import onnx
    m = onnx.load(str(path))
    return {'ok': True, 'warnings': dict(msgs), 'ops': dict(sorted(Counter(n.op_type for n in m.graph.node).items())),
            'size_MB': round(path.stat().st_size / 1e6, 2)}


def ort_session(path, threads=2, backend='ort'):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    so.register_custom_ops_library(rt_ops.lib_path())
    so.add_session_config_entry('rvt.threads', str(threads))
    so.add_session_config_entry('rvt.backend', backend)
    return ort.InferenceSession(str(path), so, providers=['CPUExecutionProvider'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('name')
    ap.add_argument('weights')
    ap.add_argument('out_dir')
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    cfg = parse_name(a.name)
    frames = [torch.from_numpy(f) for f in load_block(BLOCKS['quiet'], n=5)]
    report = {'name': a.name, 'weights': a.weights, 'checkpoint': CKPTS.get(a.weights, a.weights), 'torch': torch.__version__,
              'config': cfg}
    # example input: frame 2 of the quiet block with the state after frames 0 and 1 (plain PyTorch path)
    model = build(a.weights, a.name)
    ref = build(a.weights)
    configure(ref, cfg['mlp'], None, cfg['all_active'], lstm=cfg['lstm'])
    st = zero_states_torch()
    with torch.no_grad():
        for x in frames[:2]:
            st = list(SingleFrame(ref)(x, *st)[1:])
    args = (frames[2],) + tuple(st)
    for suffix, debug in (('', False), ('_debug', True)):
        configure(model, cfg['mlp'], cfg['forms'], cfg['all_active'], debug, cfg['lstm'], cfg['down'])
        mod = (SingleFrameDebug(model) if debug else SingleFrame(model)).eval()
        names = OUT_NAMES + (MASK_NAMES + STAT_NAMES if debug else [])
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
    # 3 frames in ONNX Runtime (timed and debug model, own recurrence) against the plain PyTorch path of the rule
    if report['model']['ok'] and report['model_debug']['ok']:
        sess = ort_session(out_dir / f'{a.name}.onnx')
        sdbg = ort_session(out_dir / f'{a.name}_debug.onnx')
        st_t, st_o, st_d = zero_states_torch(), [s.numpy() for s in zero_states_torch()], [s.numpy() for s in zero_states_torch()]
        rows = []
        for i, x in enumerate(frames[:3]):
            with torch.no_grad():
                r = SingleFrame(ref)(x, *st_t)
            st_t = list(r[1:])
            o = sess.run(None, {'x': x.numpy(), **dict(zip(STATE_NAMES, st_o))})
            st_o = o[1:9]
            d = sdbg.run(None, {'x': x.numpy(), **dict(zip(STATE_NAMES, st_d))})
            st_d = d[1:9]
            rm = [m.numpy() for m in ref.backbone.rt_last_masks]
            rows.append({'frame': i, 'det': float(np.abs(o[0] - r[0].numpy()).max()),
                         'states': float(max(np.abs(p - q.numpy()).max() for p, q in zip(o[1:9], r[1:9]))),
                         'debug_vs_timed': float(max(np.abs(p - q).max() for p, q in zip(o[:9], d[:9]))),
                         'masks_equal': [bool(np.array_equal(m.astype(bool), q.astype(bool))) for m, q in zip(d[9:13], rm)],
                         'kept': [int(s[0]) for s in d[13:21]]})
            print('  frame', rows[-1], flush=True)
        report['check_3_frames'] = rows
    (out_dir / f'{a.name}_export.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
