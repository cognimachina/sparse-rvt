"""Tables of one Pi session folder (pi/session.sh, runs/NAME), made from the raw files
(trials_raw.csv, not summary.csv, so a part that was ended at its deadline is still read).
  - per part (A_t4, B_t1): latency = mean (SD) of the trial medians, energy per frame = mean (SD) of the trial means
    (12 PMIC rails), energy above idle when the part measured the idle minute, the number of valid trials, the
    discarded trials and the largest share of the other processes in a valid trial; differences of the method
    (N1) against the dense model (M0) and the control (M1), and of the other pairs in PAIRS when present;
  - from part P: the time of the convolution of each stage (ONNX Runtime's profiler, profile_stage.py attribution:
    every node under /downsample_cf2cl/, rvt.SparseDown, rvt.PatchGather, the convolution part of rvt.EventConv) and
    the sum of the node times, per model, block and thread count.
Usage: python3 make_tables.py SESSION_DIR [--out NAME]   (writes SESSION_DIR/NAME.md, default tables)
"""
import csv
import glob
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_stage  # noqa: E402

BLOCKS = ['quiet', 'typical', 'busy']
ORDER = ['M0', 'M1', 'N1']
PAIRS = [('N1', 'M0'), ('N1', 'M1')]


def ms(v, d=2):
    if not v:
        return '-'
    return f'{statistics.mean(v):.{d}f} ({statistics.stdev(v):.{d}f})' if len(v) > 1 else f'{v[0]:.{d}f}'


def part_tables(d, part):
    f = d / part / 'trials_raw.csv'
    if not f.exists():
        return []
    rows = list(csv.DictReader(f.open()))
    meta = json.loads((d / part / 'metadata.json').read_text()) if (d / part / 'metadata.json').exists() else {}
    # idle power of the part: only a measurement during which the other processes used less than 1 % of the CPU
    idle = next((x for x in (meta.get('idle_before'), meta.get('idle_after'))
                 if x and x.get('cpu_other_share', 0.0) < 0.01), None)
    valid = [r for r in rows if r['valid'] == '1']
    cfgs = [c for c in ORDER if any(r['config'] == c for r in rows)] + sorted(
        {r['config'] for r in rows} - set(ORDER))
    get = lambda c, b, k: [float(r[k]) for r in valid if r['config'] == c and r['block'] == b]
    out = [f'\n## {part}: {meta.get("threads", "?")} thread(s), {meta.get("rounds", "?")} rounds planned, '
           f'pre-check window {meta.get("precheck_s", "?")} s, start {meta.get("start", "?")}, end {meta.get("end", "not written (ended at the deadline or stopped)")}\n',
           'Latency, ms per frame: mean (SD) of the trial medians; n = valid trials\n',
           '| Model | ' + ' | '.join(BLOCKS) + ' | n (q / t / b) |', '|---|---|---|---|---|']
    for c in cfgs:
        out.append(f'| {c} | ' + ' | '.join(ms(get(c, b, 'median_ms')) for b in BLOCKS) + ' | ' +
                   ' / '.join(str(len(get(c, b, 'median_ms'))) for b in BLOCKS) + ' |')
    out += ['', 'Difference of the mean latency, ms (negative = faster than the reference model)\n',
            '| Pair | ' + ' | '.join(BLOCKS) + ' |', '|---|---|---|---|']
    for n, ref in PAIRS:
        if n in cfgs and ref in cfgs:
            vals = []
            for b in BLOCKS:
                x, y = get(n, b, 'median_ms'), get(ref, b, 'median_ms')
                vals.append(f'{statistics.mean(x) - statistics.mean(y):+.2f}' if x and y else '-')
            out.append(f'| {n} - {ref} | ' + ' | '.join(vals) + ' |')
    out += ['', 'Energy per frame, J (12 PMIC rails): mean (SD) of the trial means' +
            (f'; above idle ({idle["total_W"]:.3f} W)' if idle else ''), '',
            '| Model | ' + ' | '.join(BLOCKS) + (' | ' + ' | '.join(f'{b} above idle' for b in BLOCKS) if idle else '') + ' |',
            '|---|' + '---|' * (6 if idle else 3)]
    for c in cfgs:
        line = f'| {c} | ' + ' | '.join(ms(get(c, b, 'energy_frame_J'), 3) for b in BLOCKS)
        if idle:
            net = []
            for b in BLOCKS:
                v = [(float(r['energy_total_J']) - idle['total_W'] * float(r['duration_s'])) / float(r['frames'])
                     for r in valid if r['config'] == c and r['block'] == b]
                net.append(ms(v, 3))
            line += ' | ' + ' | '.join(net)
        out.append(line + ' |')
    disc = [r['label'] for r in rows if r['valid'] != '1']
    other = max((float(r['cpu_other_share']) for r in valid), default=float('nan'))
    out += ['', f'Trials: {len(rows)} run, {len(valid)} valid; discarded (other processes at 1 % or more, kept in '
            f'trials_raw.csv): {len(disc)}' + (f' ({", ".join(disc)})' if disc else '') +
            f'; largest share of the other processes in a valid trial: {100 * other:.2f} %; wall time of the trials '
            f'{sum(float(r["wall_s"]) for r in rows):.0f} s.']
    return out


def profile_tables(d):
    pd = d / 'P'
    f = pd / 'profile_runs.csv'
    if not f.exists():
        return []
    runs = list(csv.DictReader(f.open()))
    use = {}
    for r in runs:  # the valid run of a (model, block, threads); the last attempt if none is valid
        key = (r['config'], r['block'], r['threads'])
        if key not in use or r['valid'] == '1':
            use[key] = r
    res = {}
    for key, r in use.items():
        files = glob.glob(str(pd / f"ort_{r['label']}_*.json"))
        if files:
            res[key] = (profile_stage.analyse(files[0], pd / f"{r['label']}_phases.txt"), r)
    out = ['\n## P: convolution of each stage (ONNX Runtime profiler, one run per model, block and thread count; ms per '
           'frame, with the profiler)\n']
    for thr in ('4', '1'):
        for b in BLOCKS:
            cf = [c for c in ORDER if (c, b, thr) in res]
            if not cf:
                continue
            out += [f'\n{thr} thread(s), {b} block\n', '| Model | conv S1 (with mask) | conv S2 | conv S3 | conv S4 | '
                    'S3 + S4 | sum of node times | median ms (profiled) | other processes | valid |',
                    '|---|---|---|---|---|---|---|---|---|---|']
            for c in cf:
                x, r = res[(c, b, thr)]
                s1 = x.get('conv_s1', 0) + x.get('mask', 0)
                out.append(f"| {c} | {s1:.2f} | {x.get('conv_s2', 0):.2f} | {x.get('conv_s3', 0):.2f} | "
                           f"{x.get('conv_s4', 0):.2f} | {x.get('conv_s3', 0) + x.get('conv_s4', 0):.2f} | "
                           f"{x['kernel_total']:.2f} | {float(r['median_ms']):.2f} | "
                           f"{100 * float(r['cpu_other_share']):.2f} % | {r['valid']} |")
    return out


def main():
    d = Path(sys.argv[1])
    name = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else 'tables'
    lines = [f'# Tables of {d.name} (make_tables.py)']
    for part in ('A_t4', 'B_t1'):
        lines += part_tables(d, part)
    lines += profile_tables(d)
    (d / f'{name}.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
