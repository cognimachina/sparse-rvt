"""Build the three benchmark blocks of 128 consecutive frames from the preprocessed Gen1 validation split (stacked
histograms, 50 ms, 10 bins, 20 channels), as used for the runtime check and the Raspberry Pi measurements: the first
20 frames of a block are the warm-up, frames 21 to 120 are measured.

  quiet   : recording 17-12-07_10-51-14_488500000_548500000, frames 1 to 128     (3.9 % active stage-1 tokens*)
  busy    : recording 17-12-07_10-51-14_488500000_548500000, frames 816 to 943   (52.3 %*)
  typical : recording 17-08-29_10-56-11_1464500000_1524500000, frames 891 to 1018 (31.1 %*, near the mean of the
            validation split)
  * mean share of the stage-1 tokens (4 x 4 pixels) with at least 1 event over the 100 measured frames.
Frame numbers count from 1. Output: numpy.save of a uint8 array (128, 20, 240, 304) per block; the sha256 of every
file is checked against the files used for the paper.

Usage: python scripts/make_blocks.py GEN1_ROOT [OUT_DIR]   (OUT_DIR default: blocks)
"""
import hashlib
import sys
from pathlib import Path

import h5py
import hdf5plugin  # noqa: F401  (the compression filter of the event files)
import numpy as np

BLOCKS = {  # file name: (recording, first frame counted from 0, sha256)
    'gen1_pi_benchmark_128.npy': ('17-12-07_10-51-14_488500000_548500000', 0,
                                  'bbc6b2688b28e95a80869403733ad7614aeae279c461462237c450463d221324'),
    'gen1_pi_busy_block_128.npy': ('17-12-07_10-51-14_488500000_548500000', 815,
                                   '8a9bfb87a4c1864eb82dd5dbe66169db550098cdca50deb4159992b397bf513e'),
    'gen1_pi_typical_block_128.npy': ('17-08-29_10-56-11_1464500000_1524500000', 890,
                                      '83fa7bc40ec622785ae33d855f8c54fc25fe57bdc87b715612bb5a65aa94912b'),
}
REPR = 'event_representations_v2/stacked_histogram_dt=50_nbins=10/event_representations.h5'


def main():
    root = Path(sys.argv[1])
    out = Path(sys.argv[2] if len(sys.argv) > 2 else 'blocks')
    out.mkdir(parents=True, exist_ok=True)
    ok = True
    for name, (rec, start, sha) in BLOCKS.items():
        with h5py.File(root / 'val' / rec / REPR, 'r') as h:
            d = h['data'][start:start + 128]
        assert d.dtype == np.uint8 and d.shape == (128, 20, 240, 304), (d.dtype, d.shape)
        np.save(out / name, d)
        got = hashlib.sha256((out / name).read_bytes()).hexdigest()
        pad = np.zeros((128, 20, 256, 320), np.uint8)
        pad[:, :, :240, :304] = d
        act = (pad.reshape(128, 20, 64, 4, 80, 4).sum(axis=(1, 3, 5), dtype=np.int64) > 0).reshape(128, -1).mean(1)
        print(f'{name}: {rec} frames {start + 1} to {start + 128}; active stage-1 tokens in the measured frames '
              f'{100 * act[20:120].mean():.1f} %; sha256 {"OK" if got == sha else "DIFFERENT " + got}')
        ok &= got == sha
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
