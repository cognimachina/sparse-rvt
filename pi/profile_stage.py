"""Per layer type and per stage times from ONNX Runtime's own profiler (pi/profile_runs.py: files
ort_<label>_<date>.json) and the phase timers of the custom operators (<label>_phases.txt): mean ms per frame over the
120 profiled frames (20 warm-up + 100; the profiler slows a frame down, so the shares count more than the absolute
times).

Parts: for each stage s = 1 .. 4: conv_s (the downsampling convolution and its LayerNorm, or rvt.SparseDown, or the
convolution part of rvt.EventConv), attn_s (attention half of the two blocks: gather, LayerNorm 1, QKV, attention; for
the ordinary operators also the projection and the first residual), mlp_s (LayerNorm 2, MLP, second residual; for the
fused operator rvt.RaggedBlock also the output projection: its time is split by its phase timers; GELU nodes without
a stage name are given to the stage of their width: 128, 256, 512, 1024), lstm_s (the LSTM with the layout change
before it, or rvt.SparseLSTM / rvt.RestLSTM, or the nodes of the split sparse LSTM); mask (rvt.ActiveMasks,
rvt.StageMasks, the mask part of rvt.EventConv); fpn; head; other (layout reorders and nodes without a stage).
Usage: python3 profile_stage.py PROFILE_DIR [--out NAME]   (writes NAME.json and NAME.md into PROFILE_DIR)
"""
import glob
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HIDDEN = {128: 1, 256: 2, 512: 3, 1024: 4}
SPATIAL = {(64, 80): 1, (32, 40): 2, (16, 20): 3, (8, 10): 4}


def stage_of_shape(shapes):
    """Stage from an output shape: (.., H, W, ..) of a stage map."""
    for sh in shapes:
        dims = list(sh.values())[0] if isinstance(sh, dict) else sh
        for i in range(len(dims) - 1):
            st = SPATIAL.get((dims[i], dims[i + 1]))
            if st:
                return st
    return None


def part(name, op, args):
    if op in ('ActiveMasks', 'StageMasks'):
        return 'mask'
    if op == 'EventConv':
        return 'eventconv'
    if '/fpn/' in name:
        return 'fpn'
    if '/yolox_head/' in name:
        return 'head'
    m = re.search(r'/stages\.(\d)/', name)
    if m:
        s = int(m.group(1)) + 1
        if '/lstm/' in name or op in ('SparseLSTM', 'RestLSTM'):
            return f'lstm_s{s}'
        if '/downsample_cf2cl/' in name or op == 'SparseDown':
            return f'conv_s{s}'
        if '/att_blocks' in name:
            if op == 'RaggedBlock':
                return f'fused_s{s}'
            if any(t in name for t in ('/mlp/', '/norm2/', '/ls2/')):
                return f'mlp_s{s}'
            return f'attn_s{s}'
        return f'lstm_s{s}'
    if op in ('Gelu', 'BiasGelu', 'FastGelu', 'QuickGelu'):
        try:
            w = list(args['output_type_shape'][0].values())[0][-1]
            if w in HIDDEN:
                return f'mlp_s{HIDDEN[w]}'
        except Exception:
            pass
        return 'mlp_unattributed'
    if op in ('ReorderInput', 'ReorderOutput'):
        return 'other'
    st = stage_of_shape(args.get('output_type_shape', []) or [])
    if st and op in ('Reshape', 'Transpose'):
        return f'layout_s{st}'
    return 'other'


def phases(path):
    out = {}
    if not Path(path).exists():
        return out
    for line in Path(path).read_text().splitlines():
        f = line.split()
        name, vals = f[0], [float(v) for v in f[1:]]
        calls = vals[-1]
        out[name] = [v / calls * 1000 for v in vals[:-1]]
    return out


def analyse(path, phase_path):
    ev = json.loads(Path(path).read_text())
    runs = [e for e in ev if e.get('cat') == 'Session' and e['name'] == 'model_run']
    t_start = runs[0]['ts']
    agg = defaultdict(float)
    for e in ev:
        if e.get('cat') == 'Node' and e['name'].endswith('_kernel_time') and e['ts'] >= t_start:
            name = e['name'][:-len('_kernel_time')]
            op = e['args'].get('op_name', '')
            agg[part(name, op, e['args'])] += e['dur']
    n = len(runs)
    r = {k: v / n / 1000 for k, v in agg.items()}
    durs = sorted(x['dur'] for x in runs)
    r['kernel_total'] = sum(agg.values()) / n / 1000
    r['model_run_median'] = durs[len(durs) // 2] / 1000
    r['frames'] = n
    ph = phases(phase_path)
    # the fused block: attention half = phases 0-2 (prep, gather + LayerNorm 1 + QKV, attention), MLP half = phase 3
    # (projection, residual, LayerNorm 2, MLP)
    for s in range(1, 5):
        t = r.pop(f'fused_s{s}', 0.0)
        pp = [v for k, v in ph.items() if f'stages.{s - 1}/' in k and 'RaggedBlock' in k]
        if t and pp:
            a_ = sum(sum(v[:3]) for v in pp)
            m_ = sum(sum(v[3:]) for v in pp)
            r[f'attn_s{s}'] = r.get(f'attn_s{s}', 0.0) + t * a_ / (a_ + m_)
            r[f'mlp_s{s}'] = r.get(f'mlp_s{s}', 0.0) + t * m_ / (a_ + m_)
        elif t:
            r[f'attn_s{s}'] = r.get(f'attn_s{s}', 0.0) + t
    # the event-driven convolution: phase 0 = scan of the input (entries and stage-1 sums), accumulation and
    # LayerNorm (stage-1 convolution); phase 1 = the masks of the stages from the sums (mask)
    t = r.pop('eventconv', 0.0)
    pe = [v for k, v in ph.items() if 'EventConv' in k]
    if t and pe and sum(pe[0]) > 0:
        r['conv_s1'] = r.get('conv_s1', 0.0) + t * pe[0][0] / sum(pe[0])
        r['mask'] = r.get('mask', 0.0) + t * sum(pe[0][1:]) / sum(pe[0])
    elif t:
        r['conv_s1'] = r.get('conv_s1', 0.0) + t
    for s in range(1, 5):  # Reshape / Transpose nodes without a stage name: the layout work of the stage's MLP or LSTM
        lay = r.pop(f'layout_s{s}', 0.0)
        r[f'other_s{s}'] = lay
    for kind in ('conv', 'attn', 'mlp', 'lstm'):
        r[f'{kind}_all'] = sum(r.get(f'{kind}_s{s}', 0.0) for s in range(1, 5))
    r['mlp_all'] += r.get('mlp_unattributed', 0.0)
    for s in range(1, 5):
        r[f'stage_{s}'] = sum(r.get(f'{k}_s{s}', 0.0) for k in ('conv', 'attn', 'mlp', 'lstm', 'other'))
    r['phases_ms'] = ph
    return r


KEYS = (['mask'] + [f'{k}_s{s}' for s in range(1, 5) for k in ('conv', 'attn', 'mlp', 'lstm', 'other')] +
        ['mlp_unattributed', 'fpn', 'head', 'other', 'conv_all', 'attn_all', 'mlp_all', 'lstm_all'] +
        [f'stage_{s}' for s in range(1, 5)] + ['kernel_total', 'model_run_median'])


def main():
    d = Path(sys.argv[1])
    name = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'profile_stage'
    rows = {}
    for f in sorted(glob.glob(str(d / 'ort_prof_*.json'))):
        lab = re.sub(r'^ort_(prof_.*?)_\d{4}-\d\d-\d\d.*', r'\1', Path(f).name)
        rows[lab] = analyse(f, d / f'{lab}_phases.txt')
    (d / f'{name}.json').write_text(json.dumps(rows, indent=1))
    # one table per thread count and block; labels prof_t<threads>_<model>_<block>
    groups = {}
    for lab, r in rows.items():
        m = re.fullmatch(r'prof_t(\d)_(.+)_(quiet|typical|busy)(_a\d)?', lab)
        if not m:
            continue
        groups.setdefault((int(m.group(1)), m.group(3)), {})[m.group(2)] = r  # a repeat (_a2) replaces attempt 1
    lines = []
    for (thr, blk) in sorted(groups, key=lambda k: (-k[0], ['quiet', 'typical', 'busy'].index(k[1]))):
        g = groups[(thr, blk)]
        lines += [f'\n{thr} thread(s), {blk} block (ms per frame, with the profiler)\n',
                  '| Part | ' + ' | '.join(g) + ' |', '|---|' + '---|' * len(g)]
        for k in KEYS:
            if any(abs(r.get(k, 0.0)) > 0.005 for r in g.values()):
                lines.append(f'| {k} | ' + ' | '.join(f"{r.get(k, 0.0):.2f}" for r in g.values()) + ' |')
    (d / f'{name}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
