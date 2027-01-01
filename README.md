# Sparse RVT: exploiting the sparsity of event cameras in the Recurrent Vision Transformer

This repository holds the code and the measurements of our paper on exploiting the sparsity of event cameras in the
Recurrent Vision Transformer. The reference of the paper will be added here.

The Recurrent Vision Transformer (RVT) detects objects in the frames of an event camera. We make every layer of every
stage work only on the active tokens: a token is active when its area holds at least 1 event. The LSTM of stage 1
skips a token only when its 7 x 7 input window is empty and its state is at the rest state. The model is fine-tuned
in PyTorch for 20,000 steps and runs on a Raspberry Pi 5 as custom operators inside ONNX Runtime.

Authors: Istiaq Ahmed Anik and Amirreza Yousefzadeh. The code builds on RVT by Mathias Gehrig and Davide Scaramuzza
(https://github.com/uzh-rpg/RVT, MIT license).

## Layout of the code

The repository has two code folders, and each holds its own copy of the RVT model code.

- `pytorch/`: training and evaluation (RVT with the token rules as switches; all switches are off by default).
- `runtime/`: the ONNX export with the custom operators (`runtime/csrc/rvt_ops.cpp`) and the correctness gate. Its
  model code has the export switches of the operators instead of the training switches.

We keep the two folders apart because the two model files differ in many places, and each folder was checked on its
own: the PyTorch folder by the evaluations of the paper, and the runtime folder against the PyTorch reference, with
identical detections on every frame of the three benchmark blocks (section 3). A merged model file would need all
these checks again.

```
pytorch/        train.py, evaluation/validate.py, config/, models/, ... ; tools/rest_state.py, tools/reference.py
runtime/        runtime/ (export, gate, operator twins), csrc/rvt_ops.cpp, csrc/build_ops.sh, models/, config/
pi/             measurement scripts for the Raspberry Pi 5 and the table script
scripts/        the commands of the sections below
requirements/   exact package versions of the two Python environments and of the Pi
results/        raw measurements and tables (see results/README.md)
```

## Requirements

- Two Python environments (exact versions in `requirements/`):
  - PyTorch environment (`requirements/pytorch.txt`, Python 3.9, torch 2.0.1): training, evaluation, references.
  - Export environment (`requirements/export.txt`, Python 3.13, torch 2.6.0 CPU, onnx 1.24.0, onnxruntime 1.32.0):
    export and gate.
- A C++17 compiler (g++) and the header folder of ONNX Runtime 1.32.0 (`include/` of the release archive
  `onnxruntime-linux-x64-1.32.0.tgz` from https://github.com/microsoft/onnxruntime/releases). Nothing else of ONNX
  Runtime is linked.
- The preprocessed Gen1 dataset and the published RVT weights, from the RVT repository.
- For training: one GPU (the runs of the paper used one GPU with 8 GB).
- For the measurements: a Raspberry Pi 5 with ONNX Runtime 1.32.0 (`requirements/pi.txt`).

The scripts take their locations from arguments and environment variables with relative defaults. The commands below
run from the repository root and assume:

```
data/gen1/            the preprocessed Gen1 dataset (train/, val/, test/)
downloads/            rvt-t.ckpt (published RVT-T weights) and the release files (RELEASE_FILES.md)
export PY_TORCH=/path/to/pytorch-env/bin/python
export PY_EXPORT=/path/to/export-env/bin/python
```

## 1. Fine-tune RVT-T, RVT-S or RVT-B with the method

```
bash scripts/train.sh tiny downloads/rvt-t.ckpt ft_tiny_1          # small: rvt-s.ckpt, base: rvt-b.ckpt
```

20,000 optimizer steps, batch 4 with 2 accumulation steps, sequence length 21, mixed precision, peak learning rate
2e-5 (all settings are in the header of `scripts/train.sh`). The run goes to `runs/ft_tiny_1/`; the last checkpoint
is `runs/ft_tiny_1/version_0/checkpoints/last_epoch=000-step=20000.ckpt`. The training is not seeded, so every run is
a new sample. A short run on the CPU only checks the setup:
`ACCEL=cpu PRECISION=32 BATCH=2 ACCUM=1 WORKERS=2 VAL_EVERY=2 VAL_BATCHES=1 bash scripts/train.sh tiny downloads/rvt-t.ckpt smoke 2`.

## 2. Evaluate a checkpoint, dense and with the method

```
bash scripts/validate.sh tiny_val_dense  tiny downloads/rvt-t.ckpt dense
bash scripts/validate.sh tiny_val_method tiny downloads/rvt-t_sparse_ft20k_run1.ckpt method
SPLIT=test bash scripts/validate.sh tiny_test_method tiny downloads/rvt-t_sparse_ft20k_run1.ckpt method
```

The evaluation uses the settings of the RVT authors (confidence threshold 0.001, NMS 0.45, COCO mAP). `method` is the
paper's model: attention, MLP and LSTM of all four stages only on the active tokens, and the stage-1 rule with
eps_h = 0.03. The result is at the end of `runs/val_<name>/run.log` (`val/AP` or `test/AP`, with AP_50, AP_75, AP_S,
AP_M, AP_L). `ACCEL=cpu LIMIT=40` evaluates the first 40 batches of the validation split on the CPU.

## 3. Export to ONNX, build the operator library, check the runtime against PyTorch

```
python scripts/make_blocks.py data/gen1 blocks                       # the three benchmark blocks, sha256 checked
bash scripts/reference.sh downloads/rvt-t_sparse_ft20k_run1.ckpt gate   # rest state and PyTorch references
bash runtime/csrc/build_ops.sh /path/to/onnxruntime-linux-x64-1.32.0/include
export RVT_OPS_LIB=runtime/csrc/build/x86_64/librvt_ops.so
bash scripts/export.sh downloads/rvt-t_sparse_ft20k_run1.ckpt downloads/rvt-t.ckpt models
bash scripts/gate.sh models gate
```

- `make_blocks.py` cuts three blocks of 128 frames from two Gen1 validation recordings (quiet, busy, typical; the
  recordings and frame ranges are in the script). The first 20 frames of a block are the warm-up, frames 21 to 120
  are measured.
- `reference.sh` runs `pytorch/` (PyTorch environment): the rest state of the stage-1 LSTM (`gate/rest_state.pt`,
  stored in the exported model as constants) and the outputs of the PyTorch model on every frame of the blocks.
- `build_ops.sh` builds `librvt_ops.so` for the machine it runs on (x86_64 with AVX2 and FMA; aarch64 with
  `-mcpu=cortex-a76`, the Raspberry Pi 5).
- `export.sh` writes `models/dense.onnx` (M0, the dense model with the published weights), `models/act_smlp_ffss_lffss_all.onnx`
  (M1, the control: the fine-tuned weights with every token through the custom operators) and
  `models/dl_any_e03_esgg.onnx` (N1, the method), each with a `_debug.onnx` and an `_export.json`.
- The export, the reference and the gate are set up for RVT-T (model configuration in `runtime/runtime/common.py`
  and `pytorch/tools/reference.py`); RVT-S and RVT-B: to come.
- `gate.sh` runs every model in ONNX Runtime over the 128 frames of each block with its own recurrence and compares
  each frame with the PyTorch reference: stage masks, the stage-1 update flags, and the detections after the
  confidence filter (0.1) and NMS (0.45). The printed line of each block gives `frames_dets_identical` (of 128).

## 4. Measure latency and energy on the Raspberry Pi 5 and make the tables

Copy the repository, `blocks/` and `models/` to the Pi. On the Pi:

```
bash pi/prep.sh /path/to/onnxruntime-1.32.0/include       # build the library on the Pi, dumps for the Pi gate
bash pi/session.sh A_t4 3600 --name s1 --idle             # 4 threads, 5 rounds of M0, M1, N1 on the three blocks
bash pi/session.sh B_t1 5400 --name s1 --idle             # 1 thread, 3 rounds
bash pi/session.sh P 3600 --name s1                       # one profiled run per model, block and thread count
python3 pi/make_tables.py runs/s1                         # writes runs/s1/tables.md
```

Protocol: every trial is its own process and runs 20 warm-up and 100 measured frames of one block; all (model, block)
pairs run in random order in every round; 12 power rails are read with `vcgencmd pmic_read_adc` about every 0.2 s.
Before each trial the script waits until the other processes use less than 1 % of the CPU. A trial during which they
use 1 % or more is repeated at the end of its round and kept in `trials_raw.csv` as invalid. Latency is the mean of the
trial medians; energy per frame is the mean of the trial means. The Pi gate compares the dumps of `pi/prep.sh` with the
references on the PC: `cd runtime && PYTHONPATH=. python runtime/compare_pi_delta.py ../runs/prep/dump ../gate/ref ../gate/pi_vs_ref.json`.

## 5. Raw measurements and tables

`results/README.md` lists the files. In short:

- `results/accuracy/`: the metric lines of the Gen1 evaluations (RVT-T).
- `results/pi/`: to come. The raw files of the Pi session of the paper (every trial: latency per frame, power samples,
  result) and the tables made from them by `pi/make_tables.py`.
- `results/gate/`: the gate results of the method (this PC build and the Pi build).

## Where the numbers of the paper come from

| Paper item | Script | Result file |
|---|---|---|
| Accuracy of RVT-T, dense and with the method (Gen1 validation and test) | `scripts/validate.sh` | `results/accuracy/` |
| Accuracy of RVT-S and RVT-B | `scripts/train.sh`, `scripts/validate.sh` | to come |
| Latency and energy on the Raspberry Pi 5 (M0, M1, N1; 4 threads and 1 thread) | `pi/session.sh`, `pi/make_tables.py` | to come (`results/pi/`) |
| Time per stage and per layer type | `pi/session.sh P`, `pi/profile_stage.py` | to come (`results/pi/`) |
| Runtime equals PyTorch (identical detections) | `scripts/gate.sh`, `pi/prep.sh` | `results/gate/` |
| Share of active tokens per stage and block | `scripts/gate.sh` (`kept_share_*` in the gate files) | `results/gate/` |

## License

MIT (see `LICENSE`). The code is derived from RVT (MIT, Copyright (c) 2023 Mathias Gehrig). Files taken from other
projects through RVT (for example the layers in `models/layers/maxvit/layers/`, YOLOX and the Prophesee evaluation
code) keep their own notices.

## Citation

Please cite RVT:

```
@inproceedings{gehrig2023rvt,
  author    = {Mathias Gehrig and Davide Scaramuzza},
  title     = {Recurrent Vision Transformers for Object Detection With Event Cameras},
  booktitle = {Proc. IEEE/CVF CVPR},
  pages     = {13884--13893},
  year      = {2023}
}
```

and this work:

The BibTeX entry of the paper will be added here.
