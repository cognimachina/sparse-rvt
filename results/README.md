# Results

## accuracy/

One file per evaluation of RVT-T on Gen1 (`scripts/validate.sh`, full split, confidence threshold 0.001): the lines
of `run.log` with the metrics (mAP = `val/AP` or `test/AP`, then AP_50, AP_75, AP_L, AP_M, AP_S) and, for the method,
the share of the stage-1 tokens that the stage-1 LSTM updated.

| File | Weights | Mode | Split |
|---|---|---|---|
| `rvt-t_val_dense.txt` | published RVT-T (`rvt-t.ckpt`) | dense | validation |
| `rvt-t_test_dense.txt` | published RVT-T | dense | test |
| `rvt-t_val_method.txt` | `rvt-t_sparse_ft20k_run1.ckpt` | method | validation |
| `rvt-t_test_method.txt` | `rvt-t_sparse_ft20k_run1.ckpt` | method | test |

RVT-S and RVT-B: to come.

## pi/

To come: the raw files of the Raspberry Pi 5 session of the paper (models M0, M1 and N1; 4 threads and 1 thread;
profiles) and the tables made from them by `pi/make_tables.py`.

## gate/

`gate.md`: the correctness gate of the method N1 (`scripts/gate.sh` with the library built on an x86 PC, and the Pi
build through `pi/prep.sh` and `runtime/runtime/compare_pi_delta.py`): frames with identical detections, with equal
stage masks and stage-1 flags, and the largest differences, per block. Also the mean share of active tokens per
layer.
