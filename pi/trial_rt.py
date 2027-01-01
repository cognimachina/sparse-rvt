"""One trial of an exported RVT-T model in ONNX Runtime (CPU execution provider, FP32), with carried state, optionally
with the custom-operator library (runtime/csrc/rvt_ops.cpp).

Usage: python trial_rt.py --model M.onnx --label L --out-dir D --frames F.npy [--lib librvt_ops.so]
         [--threads 4] [--spin 1] [--backend ort|omp|serial] [--rvt-threads N] [--no-power] [--dump N]
         [--profile PREFIX] [--opt all]
--dump N saves all outputs of the first N frames of the block (det, states, and the masks and statistics of a
_debug model) to compare with the reference on another machine; --dump runs all 128 frames of the block without timing.
--profile PREFIX: ONNX Runtime's own profiler (per-node times) and the phase timers of the operators.
"""
import argparse
import ctypes
import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parent))
from trial_common import load_frames_np, run_measured  # noqa: E402

STATE_NAMES = ['h1', 'c1', 'h2', 'c2', 'h3', 'c3', 'h4', 'c4']
STATE_SHAPES = [(1, 32, 64, 80), (1, 32, 64, 80), (1, 64, 32, 40), (1, 64, 32, 40),
                (1, 128, 16, 20), (1, 128, 16, 20), (1, 256, 8, 10), (1, 256, 8, 10)]
LEVELS = {'disable': ort.GraphOptimizationLevel.ORT_DISABLE_ALL,
          'basic': ort.GraphOptimizationLevel.ORT_ENABLE_BASIC,
          'extended': ort.GraphOptimizationLevel.ORT_ENABLE_EXTENDED,
          'all': ort.GraphOptimizationLevel.ORT_ENABLE_ALL}


def make_session(a):
    so = ort.SessionOptions()
    so.graph_optimization_level = LEVELS[a.opt]
    so.intra_op_num_threads = a.threads
    so.inter_op_num_threads = 1
    so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    so.add_session_config_entry('session.intra_op.allow_spinning', str(a.spin))
    if a.lib:
        so.register_custom_ops_library(a.lib)
        so.add_session_config_entry('rvt.backend', a.backend)
        so.add_session_config_entry('rvt.threads', str(a.rvt_threads or a.threads))
        if a.profile:
            so.add_session_config_entry('rvt.profile', '1')
    if a.profile:
        so.enable_profiling = True
        so.profile_file_prefix = a.profile
    return ort.InferenceSession(a.model, so, providers=['CPUExecutionProvider'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--label', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--frames', required=True)
    ap.add_argument('--lib', default='')
    ap.add_argument('--opt', default='all', choices=list(LEVELS))
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--spin', type=int, default=1)
    ap.add_argument('--backend', default='ort', choices=['ort', 'omp', 'serial'])
    ap.add_argument('--rvt-threads', type=int, default=0)
    ap.add_argument('--no-power', action='store_true')
    ap.add_argument('--dump', type=int, default=0)
    ap.add_argument('--profile', default='')
    a = ap.parse_args()
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    t_load = time.perf_counter()
    sess = make_session(a)
    load_s = time.perf_counter() - t_load
    names = [o.name for o in sess.get_outputs()]
    state = [np.zeros(s, dtype=np.float32) for s in STATE_SHAPES]

    if a.dump:
        frames = load_frames_np(a.frames, n=a.dump)
        dump = {}
        for i, x in enumerate(frames):
            outs = sess.run(None, {'x': x, **dict(zip(STATE_NAMES, state))})
            state[:] = outs[1:9]
            for n, o in zip(names, outs):
                # the states only at frames 0, 32, 64, 96, 127 (all other outputs at every frame)
                if not (n.endswith('_out') and i not in (0, 32, 64, 96, 127)):
                    dump[f'f{i}_{n}'] = o.copy()
        np.savez_compressed(out_dir / f'{a.label}_dump.npz', **dump)
        print('RESULT', json.dumps({'label': a.label, 'dumped_frames': len(frames), 'outputs': names}), flush=True)
        return

    frames = load_frames_np(a.frames)
    it = {'i': 0, 'out': None}

    def step():
        x = frames[it['i']]
        outs = sess.run(None, {'x': x, **dict(zip(STATE_NAMES, state))})
        state[:] = outs[1:9]
        it['out'] = outs[0]
        it['i'] += 1

    res = run_measured(step, a.out_dir, a.label, monitoring=not a.no_power)
    assert it['i'] == len(frames) and np.isfinite(it['out']).all()
    res.update({'engine': 'onnxruntime', 'ort_version': ort.__version__, 'model': Path(a.model).name,
                'opt': a.opt, 'threads': a.threads, 'spin': a.spin, 'load_s': load_s,
                'lib': Path(a.lib).name if a.lib else '', 'backend': a.backend if a.lib else '',
                'rvt_threads': (a.rvt_threads or a.threads) if a.lib else 0})
    if a.profile:
        res['ort_profile'] = sess.end_profiling()
        if a.lib:
            L = ctypes.CDLL(a.lib)
            buf = ctypes.create_string_buffer(1 << 20)
            L.rvt_profile_dump(buf, len(buf))
            (out_dir / f'{a.label}_phases.txt').write_text(buf.value.decode())
    (out_dir / f'{a.label}_result.json').write_text(json.dumps(res, indent=1))
    print('RESULT', json.dumps(res), flush=True)


if __name__ == '__main__':
    main()
