"""CPU time of the other processes on the Pi over a window (the rule of the measurements: other processes together
below 1 % of the CPU during a measurement). Reads /proc/stat (all CPUs) and /proc/<pid>/stat of every process at the start and
the end of the window; `ps %cpu` is a lifetime average and is not used.

Usage: python cpu_probe.py SECONDS [OUT_JSON] [--exclude-pid PID ...]
Prints and writes: the share of all CPU time used by everything except this process (and the excluded pids), and the
processes with the most CPU time in the window (pid, user, command, ticks, share of all CPUs).
As a module: wait_quiet(limit, window, give_up) is the check before a trial.
"""
import json
import os
import pwd
import sys
import time

HZ = os.sysconf('SC_CLK_TCK')


def cpu_stat():
    with open('/proc/stat') as f:
        v = [int(t) for t in f.readline().split()[1:]]
    busy = v[0] + v[1] + v[2] + v[5] + v[6] + v[7]
    return busy, busy + v[3] + v[4]


def proc_ticks():
    out = {}
    for d in os.listdir('/proc'):
        if not d.isdigit():
            continue
        try:
            with open(f'/proc/{d}/stat') as f:
                s = f.read()
            comm = s[s.index('(') + 1:s.rindex(')')]
            rest = s[s.rindex(')') + 2:].split()
            uid = os.stat(f'/proc/{d}').st_uid
            out[int(d)] = (comm, uid, int(rest[11]) + int(rest[12]), int(rest[1]))  # utime + stime, ppid
        except (OSError, ValueError, IndexError):
            pass
    return out


def own_ticks():
    with open('/proc/self/stat') as f:
        s = f.read()
    rest = s[s.rindex(')') + 2:].split()
    return sum(int(t) for t in rest[11:15])


def measure(seconds, detail=True):
    p0 = proc_ticks() if detail else None
    c0, o0, t0 = cpu_stat(), own_ticks(), time.time()
    time.sleep(seconds)
    c1, o1, t1 = cpu_stat(), own_ticks(), time.time()
    p1 = proc_ticks() if detail else None
    d_busy, d_total, d_own = c1[0] - c0[0], c1[1] - c0[1], o1 - o0
    res = {'start': time.strftime('%F %T', time.localtime(t0)), 'window_s': t1 - t0, 'busy_ticks': d_busy,
           'total_ticks': d_total, 'own_ticks': d_own,
           'other_share': max(d_busy - d_own, 0) / max(d_total, 1)}
    if detail:
        top = []
        for pid, (comm, uid, tk, ppid) in p1.items():
            # by pid only: a kernel worker changes its name with the work queue it serves (session_main_1 compared
            # the names too, so its top lists counted the whole lifetime of a renamed kworker; the totals from
            # /proc/stat were not affected)
            d = tk - p0[pid][2] if pid in p0 else tk
            if d > 0 and pid != os.getpid():
                try:
                    user = pwd.getpwuid(uid).pw_name
                except KeyError:
                    user = str(uid)
                top.append({'pid': pid, 'user': user, 'comm': comm, 'ticks': d, 'share': d / max(d_total, 1)})
        top.sort(key=lambda r: -r['ticks'])
        res['top_processes'] = top[:20]
        res['ticks_in_listed_processes'] = sum(r['ticks'] for r in top)
    return res


def _log(msg):
    print(msg, flush=True)


def wait_quiet(limit=0.01, window=10.0, give_up=600.0, log=_log):
    """Measure windows of `window` seconds until the other processes used less than `limit` of all CPU time.
    Returns (passed, list of the measured windows). Gives up after `give_up` seconds."""
    t_start = time.time()
    checks = []
    while True:
        r = measure(window, detail=True)
        r['top_processes'] = r['top_processes'][:5]
        checks.append(r)
        log(f"  pre-check {r['start']}: other processes {100 * r['other_share']:.2f} % of the CPU "
            f"(top: {', '.join(p['comm'] + ' ' + str(p['ticks']) for p in r['top_processes'][:3])})")
        if r['other_share'] < limit:
            return True, checks
        if time.time() - t_start > give_up:
            return False, checks


if __name__ == '__main__':
    secs = float(sys.argv[1])
    r = measure(secs)
    print(json.dumps(r, indent=1))
    if len(sys.argv) > 2 and not sys.argv[2].startswith('--'):
        with open(sys.argv[2], 'w') as f:
            json.dump(r, f, indent=1)
