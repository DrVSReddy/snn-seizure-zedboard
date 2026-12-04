# Activity-gated event-driven SNN for EEG seizure detection on the ZedBoard

A patient-specific seizure detector for scalp EEG (CHB-MIT), built as a two-layer spiking neural
network (SNN) with 6-bit weights and run on a ZedBoard (Zynq-7020) FPGA accelerator.

- A linear **activity gate** on delta-modulation spike counts sends only about 15% of the 4-s EEG
  windows to the network.
- The **event-driven datapath** processes only non-zero spike inputs.
- A **clock-enable circuit** stops the accelerator between time steps.

The board output matches the integer software model bit for bit.

> This code accompanies a journal paper that is currently under review. The citation will be added here on acceptance.

![Architecture](figures/architecture.png)

## Main results

Data: 24 CHB-MIT patients, 185 seizures and 383.7 h of test data. The protocol is patient-specific
leave-one-record-out, with seizure-free test hours included. All thresholds come from the training
data. Values are mean ± std over five training seeds.

| | SNN, 6-bit (this design) | CNN reference (CosCNN) |
|---|---|---|
| Seizures detected | 91.6 ± 0.8 % | 89.7 ± 1.3 % |
| False alarms per hour | 0.69 ± 0.26 | 0.25 ± 0.06 |

Hardware results on the ZedBoard (Zynq-7020, 100 MHz):

| | Value |
|---|---|
| Windows passed by the activity gate | 14.8 ± 0.1 % |
| Board processing time per 4-s window | 0.28 ms (0.51 ms with the gate bypassed) |
| On-chip energy per window (Vivado, simulated switching activity) | 0.47 mJ (0.87 mJ with the gate bypassed) |
| CNN reference on the same device | 1.82 J per window |
| Resources | 5,363 LUTs; all weights in on-chip BRAM |
| Board vs. software model | bit-exact on all 32,403 test windows (24 patients, one held-out recording each, 5 seeds) |
| Whole-board power (12-V input, header J21) | 2.99 W idle, 3.08 W while processing |

![Per-patient results](figures/per_patient.png)

## Repository layout

| Folder | Contents |
|---|---|
| `training/` | CHB-MIT download and preprocessing, CNN baseline, SNN training, 6-bit quantization-aware training, threshold calibration |
| `hardware/rtl/` | Verilog: LIF layer, SNN core, clock gate and AXI wrapper |
| `hardware/sim/` | XSim testbenches, test-vector export, and one demo vector set (patient chb01, recording chb01_03) |
| `hardware/vivado/` | Tcl scripts that build the ZedBoard design; the prebuilt `out/system.bit` and `out/system.xsa` |
| `hardware/board/` | Scripts that run the design on the board and check the output against the software model |
| `hardware/power/` | Vivado power analysis with simulated switching activity (SAIF) |
| `sw/snn_app/` | Bare-metal ARM program, with its source and the prebuilt `snn_app.elf` |
| `figures/` | Main figures |
| `results/` | Summary results (CNN baseline over 5 seeds, 6-bit SNN over 5 seeds, matched comparison) |

## How to run

The tools used:
- Python 3.13 (`training/requirements-lock.txt` pins the exact package versions)
- Vivado 2025.1 with XSim, and Vitis `xsdb`, for the board
- A ZedBoard

The shell scripts are POSIX `sh`; on Windows they were run in Git Bash.

### 1. Environment

```
python -m venv .venv
.venv\Scripts\activate            # Linux: source .venv/bin/activate
pip install -r training/requirements-lock.txt
```

### 2. Data

The EEG data are not included. Download them from PhysioNet (CHB-MIT Scalp EEG Database,
https://doi.org/10.13026/C2K01R), check every file against the official SHA-256 sums, and preprocess.
Preprocessing makes 4-s windows, band-passes them at 0.5–40 Hz, and keeps 18 bipolar channels at 256 Hz.

```
cd training
python prepare_chbmit.py --download --verify --patients chb01
python prepare_chbmit.py --preprocess --patients chb01
```

### 3. Training (one patient, one seed)

```
python train_baseline.py --patient chb01 --seed 0 --save-probs --run-name cnnp_chb01_seed0
python train_snn.py      --patient chb01 --seed 0 --delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs --run-name snnm_chb01_seed0
python train_snn_qat.py  --patient chb01 --seed 0 --wbits 6 --delta 1.0 --hidden 128 64 --gate-qs 0 1 --save-probs --run-name snnq6_chb01_seed0
```

Add `--device cuda` to train on a GPU. Each run writes `config.json`, `folds.csv` and
`summary.json` under `results/<run-name>/`. The paper reports seeds 0–4 for all 24 patients.

### 4. RTL simulation (no EEG data needed)

The included demo vectors hold the 6-bit weights and the 900 windows of recording chb01_03, plus
the expected output of the integer software model.

```
sh hardware/sim/run_xsim.sh snnq6_chb01_seed0_f0_chb01_03 0    # gate on
sh hardware/sim/run_xsim.sh snnq6_chb01_seed0_f0_chb01_03 1    # gate bypassed
```

Set `VIVADO_BIN` if Vivado is not in `/c/Xilinx/2025.1/Vivado/bin`. To make vectors for your own
trained run, use `python hardware/sim/export_vectors.py --results results --run <run> --fold 0 --rec <recording>`.

### 5. ZedBoard

1. Build the bitstream, or use the prebuilt `hardware/vivado/out/system.bit`:
   `cd hardware/vivado/logs && vivado -mode batch -source ../scripts/build_board.tcl`.
2. Connect the PROG (J17) and UART (J14) USB cables and power on the board.
3. Run the demo and compare the board output with the software model:

```
sh hardware/board/run_board.sh snnq6_chb01_seed0_f0_chb01_03
```

The script programs the FPGA, runs `sw/snn_app/snn_app.elf` on the ARM, reads the outputs back and
reports the number of mismatches. A correct run reports 0.

## License

MIT; see `LICENSE`. The CHB-MIT data are subject to their own PhysioNet license.
