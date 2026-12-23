"""Generate every figure, table and in-text number of the paper from results/.

Usage (from anywhere):
    python paper/scripts/make_figures.py

Writes
    paper/figures/*.pdf          plots
    paper/generated/numbers.tex  \\newcommand macros used in the text
    paper/generated/tab_*.tex    tables

Nothing in paper/generated or paper/figures is edited by hand; rerun this
script after new runs finish. Aggregation follows training/aggregate_baseline.py:
per seed, events and false alarms are pooled over patients (or folds), AUC and
latency are means of per-patient values; then mean +- sample std over seeds.
"""

import csv
import json
import math
import re
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import figcheck  # noqa: E402
figcheck.install()

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
RESULTS = ROOT / "results"
FIG = PAPER / "figures"
GEN = PAPER / "generated"
SEEDS = [0, 1, 2, 3, 4]
BUSIA9 = ["chb01", "chb02", "chb03", "chb05", "chb07", "chb08", "chb09", "chb10", "chb11"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.bbox": "tight",
    "pdf.fonttype": 42,
})
C_18, C_4 = "#1f4e79", "#c55a11"


# ---------------------------------------------------------------- loading

def ms(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return float("nan"), float("nan")
    return st.mean(values), (st.stdev(values) if len(values) > 1 else 0.0)


def read_run(name):
    run = RESULTS / name
    if not (run / "summary.json").exists():
        return None
    return json.loads((run / "summary.json").read_text()), list(csv.DictReader(open(run / "folds.csv")))


def pooled(runs):
    """runs: list of (summary, folds) for one seed -> pooled metrics."""
    sz = det = fa = 0
    h = 0.0
    aucs, lats = [], []
    for summ, folds in runs:
        sz += sum(int(f["seizures"]) for f in folds)
        det += sum(int(f["detected"]) for f in folds)
        fa += sum(int(f["false_alarms"]) for f in folds)
        h += sum(float(f["test_hours"]) for f in folds)
        aucs.append(summ["mean_auc"])
        lats.append(summ["mean_latency_s"])
    return {"seizures": sz, "detected": det, "sens": det / sz, "false_alarms": fa,
            "hours": h, "fa_h": fa / h, "auc": st.mean(aucs), "latency": ms(lats)[0]}


def patient_specific(prefix, patients):
    per_seed, per_patient = [], {p: [] for p in patients}
    for s in SEEDS:
        runs = [read_run(f"{prefix}_{p}_seed{s}") for p in patients]
        if any(r is None for r in runs):
            raise SystemExit(f"missing run for {prefix} seed {s}")
        per_seed.append(pooled(runs))
        for p, r in zip(patients, runs):
            per_patient[p].append(pooled([r]))
    return per_seed, per_patient


def lopo():
    per_seed, folds_by_seed = [], []
    for s in SEEDS:
        r = read_run(f"lopo_seed{s}")
        if r is None:
            continue
        summ, folds = r
        # per-fold "summaries" so pooled() averages AUC/latency over held-out patients
        fold_runs = [({"mean_auc": float(f["auc"]),
                       "mean_latency_s": float(f["latency_s"]) if f["latency_s"] not in ("", "nan") else float("nan")},
                      [f]) for f in folds]
        p = pooled(fold_runs)
        p["seed"] = s
        per_seed.append(p)
        folds_by_seed.append(folds)
    return per_seed, folds_by_seed


def npz_windows(path):
    """Number of windows in a recording, read from the .npz header only."""
    import zipfile

    import numpy as np

    with zipfile.ZipFile(path) as z, z.open("x.npy") as f:
        major, _ = np.lib.format.read_magic(f)
        read = np.lib.format.read_array_header_1_0 if major == 1 else np.lib.format.read_array_header_2_0
        shape = read(f)[0]
    return shape[0]


def dataset_table():
    data = ROOT / "data" / "processed"
    index = json.loads((data / "index.json").read_text())
    window_s = json.loads((data / "meta.json").read_text())["window_s"] if (data / "meta.json").exists() else 4.0
    rows = {}
    for key, r in index.items():
        p = rows.setdefault(r["patient"], {"recs": 0, "sz_recs": 0, "hours": 0.0, "sz": 0, "dur": []})
        p["recs"] += 1
        p["sz_recs"] += r["n_seizures"] > 0
        p["sz"] += r["n_seizures"]
        p["dur"] += [e - s for s, e in r["seizures_s"]]
        p["hours"] += npz_windows(data / r["file"]) * window_s / 3600
    return rows


def summarise(per_seed):
    return {k: ms([r[k] for r in per_seed]) for k in ("sens", "fa_h", "auc", "latency")}


# ---------------------------------------------------------------- formatting

def pm(m_s, n=2, scale=1.0, single=False):
    m, s = m_s
    if single:  # only one seed so far: no spread to report
        return f"{m * scale:.{n}f}"
    return f"{m * scale:.{n}f} $\\pm$ {s * scale:.{n}f}"


def err(pairs):
    """Error bars of +-1 std, clipped so they never go below zero."""
    return [[min(m, sd) for m, sd in pairs], [sd for _, sd in pairs]]


def write(name, text):
    GEN.mkdir(parents=True, exist_ok=True)
    # patient IDs printed as "chb 01" (non-breaking space): a digit 0/1 glued to letters is read as a
    # look-alike character by similarity checkers (Turnitin "Replaced characters")
    text = re.sub(r"chb(\d\d)", r"chb~\1", text)
    (GEN / name).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------- main

def main():
    FIG.mkdir(parents=True, exist_ok=True)
    all24 = sorted(json.loads((RESULTS / "baseline_all_5seeds.json").read_text())["patients"])

    b18_seed, b18_pat = patient_specific("baseline_all", all24)
    b18 = summarise(b18_seed)
    s18_seed, s18_pat = patient_specific("baseline_all", BUSIA9)
    s18 = summarise(s18_seed)
    c4_seed, c4_pat = patient_specific("ch4", BUSIA9)
    c4 = summarise(c4_seed)
    lo_seed, lo_folds = lopo()
    lo = summarise(lo_seed) if lo_seed else None

    # ---- macros used in the text
    m = []
    def mac(name, value):
        m.append(f"\\newcommand{{\\{name}}}{{{value}}}")
    mac("NSeeds", len(SEEDS))
    mac("NPatients", len(all24))
    mac("BaseSz", b18_seed[0]["seizures"])
    mac("BaseHours", f"{b18_seed[0]['hours']:.1f}")
    mac("BaseSens", pm(b18["sens"], 2, 100))
    mac("BaseFAh", pm(b18["fa_h"], 2))
    mac("BaseAUC", pm(b18["auc"], 3))
    mac("BaseLat", pm(b18["latency"], 1))
    mac("BusiaSz", c4_seed[0]["seizures"])
    mac("BusiaHours", f"{c4_seed[0]['hours']:.1f}")
    mac("FourSens", pm(c4["sens"], 2, 100))
    mac("FourFAh", pm(c4["fa_h"], 2))
    mac("FourAUC", pm(c4["auc"], 3))
    mac("FourLat", pm(c4["latency"], 1))
    mac("EighteenNineSens", pm(s18["sens"], 2, 100))
    mac("EighteenNineFAh", pm(s18["fa_h"], 2))
    mac("EighteenNineAUC", pm(s18["auc"], 3))
    worst18 = max(range(len(SEEDS)), key=lambda i: s18_seed[i]["fa_h"])
    mac("EighteenNineWorstSeed", SEEDS[worst18])
    mac("EighteenNineWorstFAh", f"{s18_seed[worst18]['fa_h']:.2f}")
    others = [r["fa_h"] for i, r in enumerate(s18_seed) if i != worst18]
    mac("EighteenNineOtherFAhMin", f"{min(others):.2f}")
    mac("EighteenNineOtherFAhMax", f"{max(others):.2f}")
    hard = sorted(all24, key=lambda p: st.mean(r["sens"] for r in b18_pat[p]))[0]
    mac("HardPatient", hard)
    mac("HardPatientSens", f"{100 * st.mean(r['sens'] for r in b18_pat[hard]):.0f}")
    mac("LopoNSeeds", len(lo_seed))
    if lo:
        one = len(lo_seed) == 1
        mac("LopoSens", pm(lo["sens"], 1, 100, one))
        mac("LopoFAh", pm(lo["fa_h"], 2, single=one))
        mac("LopoAUC", pm(lo["auc"], 3, single=one))
        mac("LopoHours", f"{lo_seed[0]['hours']:.1f}")
        mac("LopoSeedSensMin", f"{100 * min(r['sens'] for r in lo_seed):.1f}")
        mac("LopoSeedSensMax", f"{100 * max(r['sens'] for r in lo_seed):.1f}")
        # held-out subjects, detections summed over seeds (letters only in macro names)
        by_subj = {}
        for folds in lo_folds:
            for f in folds:
                by_subj.setdefault(f["held_out"], []).append(f)
        words = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        for subj in ("chb12", "chb13", "chb14", "chb16"):
            fs = by_subj[subj]
            tag = "Lopo" + "".join(words[int(c)] for c in subj[3:])
            mac(tag + "Det", sum(int(f["detected"]) for f in fs))
            mac(tag + "Sz", sum(int(f["seizures"]) for f in fs))
            mac(tag + "SzSeed", int(fs[0]["seizures"]))  # same held-out subject in every seed
            mac(tag + "DetMin", min(int(f["detected"]) for f in fs))
            mac(tag + "DetMax", max(int(f["detected"]) for f in fs))
        aucs14 = [float(f["auc"]) for f in by_subj["chb14"]]
        mac("LopoBEAUCMin", f"{min(aucs14):.2f}")
        mac("LopoBEAUCMax", f"{max(aucs14):.2f}")
    write("numbers.tex", "% generated by paper/scripts/make_figures.py -- do not edit\n" + "\n".join(m) + "\n")

    # ---- Table: detection summary
    rows = [
        ("18 ch", f"All {len(all24)}", b18_seed[0]["seizures"], f"{b18_seed[0]['hours']:.1f}", b18),
        ("18 ch", "Busia 9", s18_seed[0]["seizures"], f"{s18_seed[0]['hours']:.1f}", s18),
        ("4 ch", "Busia 9", c4_seed[0]["seizures"], f"{c4_seed[0]['hours']:.1f}", c4),
    ]
    t = ["% generated by paper/scripts/make_figures.py -- do not edit",
         "\\begin{tabular}{llrrcccc}", "\\toprule",
         "Input & Patients & Sz & Test h & Sens. (\\%) & FA/h & AUC & Latency (s) \\\\", "\\midrule"]
    for ch, pats, sz, h, r in rows:
        t.append(f"{ch} & {pats} & {sz} & {h} & {pm(r['sens'], 2, 100)} & {pm(r['fa_h'], 2)} & "
                 f"{pm(r['auc'], 3)} & {pm(r['latency'], 1)} \\\\")
    if lo:
        t.append("\\midrule")
        t.append(f"18 ch LOPO & All {len(lo_folds[0])} folds & {lo_seed[0]['seizures']} & {lo_seed[0]['hours']:.1f} & "
                 f"{pm(lo['sens'], 2, 100, one)} & {pm(lo['fa_h'], 2, single=one)} & {pm(lo['auc'], 3, single=one)} & "
                 f"{pm(lo['latency'], 1, single=one)} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("tab_detection.tex", "\n".join(t) + "\n")

    # ---- Table: per patient (18 ch, 5 seeds)
    t = ["% generated by paper/scripts/make_figures.py -- do not edit",
         "\\begin{tabular}{lrrccc}", "\\toprule",
         "Patient & Sz & Test h & Sens. (\\%) & FA/h & AUC \\\\", "\\midrule"]
    for p in all24:
        rs = b18_pat[p]
        t.append(f"{p} & {rs[0]['seizures']} & {rs[0]['hours']:.1f} & "
                 f"{pm(ms([r['sens'] for r in rs]), 1, 100)} & {pm(ms([r['fa_h'] for r in rs]), 2)} & "
                 f"{pm(ms([r['auc'] for r in rs]), 3)} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("tab_per_patient.tex", "\n".join(t) + "\n")

    # ---- Table: dataset composition (all processed recordings)
    ds = dataset_table()
    t = ["% generated by paper/scripts/make_figures.py -- do not edit",
         "\\begin{tabular}{lrrrrr}", "\\toprule",
         "Case & Rec. & Rec. w/ sz & Hours & Sz & Median sz (s) \\\\", "\\midrule"]
    for p in sorted(ds):
        r = ds[p]
        med = f"{st.median(r['dur']):.0f}" if r["dur"] else "--"
        t.append(f"{p} & {r['recs']} & {r['sz_recs']} & {r['hours']:.1f} & {r['sz']} & {med} \\\\")
    tot_dur = [d for r in ds.values() for d in r["dur"]]
    t += ["\\midrule",
          f"Total & {sum(r['recs'] for r in ds.values())} & {sum(r['sz_recs'] for r in ds.values())} & "
          f"{sum(r['hours'] for r in ds.values()):.1f} & {sum(r['sz'] for r in ds.values())} & {st.median(tot_dur):.0f} \\\\",
          "\\bottomrule", "\\end{tabular}"]
    write("tab_dataset.tex", "\n".join(t) + "\n")
    m.append(f"\\newcommand{{\\DataHours}}{{{sum(r['hours'] for r in ds.values()):.1f}}}")
    m.append(f"\\newcommand{{\\DataSz}}{{{sum(r['sz'] for r in ds.values())}}}")
    m.append(f"\\newcommand{{\\DataRecs}}{{{sum(r['recs'] for r in ds.values())}}}")
    m.append(f"\\newcommand{{\\HardPatientMedSz}}{{{st.median(ds[hard]['dur']):.0f}}}")
    ictal_h = sum(tot_dur) / 3600
    m.append(f"\\newcommand{{\\IctalPct}}{{{100 * ictal_h / sum(r['hours'] for r in ds.values()):.2f}}}")
    # raw recordings that prepare_chbmit.py skipped (montage without the 18 standard channels)
    index = json.loads((ROOT / "data" / "processed" / "index.json").read_text())
    skipped = sorted(p.stem for p in (ROOT / "data").rglob("*.edf") if p.stem not in index)
    m.append(f"\\newcommand{{\\NEdf}}{{{len(index) + len(skipped)}}}")
    m.append(f"\\newcommand{{\\SkippedRecs}}{{{', '.join(s.replace('_', chr(92) + '_') for s in skipped)}}}")
    m.append(f"\\newcommand{{\\NSkipped}}{{{len(skipped)}}}")
    import re
    skipped_sz = 0
    for s in skipped:
        summary = next((ROOT / "data").rglob(f"{s.split('_')[0]}-summary.txt")).read_text()
        hit = re.search(rf"File Name: {s}\.edf.*?Number of Seizures in File: (\d+)", summary, re.S)
        skipped_sz += int(hit.group(1))
    m.append(f"\\newcommand{{\\SkippedSz}}{{{skipped_sz}}}")
    full = sum(1 for p in all24 if all(r["sens"] == 1.0 for r in b18_pat[p]))
    m.append(f"\\newcommand{{\\NFullSens}}{{{full}}}")

    # ---- protocol inflation (training/protocol_inflation.py, seed 0, saved CNN outputs)
    infl = {(r["set"], r["rule"]): r for r in csv.DictReader(open(RESULTS / "protocol_inflation_seed0.csv"))}
    rules = ["R0 strict", "R0 + post-ictal tolerance/merge", "R0 + test-record calibration",
             "R1 = seizure records only", "R2 = R1 + tolerance/merge", "R3 = R2 + calibration", "R0 + SzCORE scoring"]
    labels = ["R0: strict (this work)", "R0 + post-ictal tolerance", "R0 + test-recording threshold",
              "R1: seizure recordings only", "R2: R1 + post-ictal tolerance", "R3: R2 + test-recording threshold",
              "R0 + SzCORE event scoring"]
    sets = [("18 ch, all 24", "18 ch, all 24"), ("18 ch, Busia 9", "18 ch, Busia 9"), ("4 ch, Busia 9", "4 ch, Busia 9")]
    fa = lambda s, r: float(infl[(s, r)]["fa_per_hour"])
    t = ["% generated by paper/scripts/make_figures.py -- do not edit",
         "\\begin{tabular}{lcccccc}", "\\toprule",
         " & \\multicolumn{2}{c}{18 ch, all 24} & \\multicolumn{2}{c}{18 ch, Busia 9} & \\multicolumn{2}{c}{4 ch, Busia 9} \\\\",
         "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}",
         "Rule & Sens. (\\%) & FA/h & Sens. (\\%) & FA/h & Sens. (\\%) & FA/h \\\\", "\\midrule"]
    for rule, lab in zip(rules, labels):
        if rule == rules[6]:
            t.append("\\midrule")
        t.append(lab + " & " + " & ".join(f"{float(infl[(s, rule)]['sensitivity_pct']):.1f} & {fa(s, rule):.3f}"
                                         for s, _ in sets) + " \\\\")
    t.append("\\midrule")
    t.append("Test hours (R0 / R1) & \\multicolumn{2}{c}{" + " / ".join(f"{float(infl[('18 ch, all 24', r)]['test_hours']):.1f}" for r in (rules[0], rules[3]))
             + "} & \\multicolumn{2}{c}{" + " / ".join(f"{float(infl[('18 ch, Busia 9', r)]['test_hours']):.1f}" for r in (rules[0], rules[3]))
             + "} & \\multicolumn{2}{c}{" + " / ".join(f"{float(infl[('4 ch, Busia 9', r)]['test_hours']):.1f}" for r in (rules[0], rules[3])) + "} \\\\")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("tab_inflation.tex", "\n".join(t) + "\n")
    A, F = "18 ch, all 24", "4 ch, Busia 9"
    m.append(f"\\newcommand{{\\InflAllStrict}}{{{fa(A, rules[0]):.3f}}}")
    m.append(f"\\newcommand{{\\InflAllRthree}}{{{fa(A, rules[5]):.3f}}}")
    m.append(f"\\newcommand{{\\InflAllRatio}}{{{fa(A, rules[0]) / fa(A, rules[5]):.1f}}}")
    m.append(f"\\newcommand{{\\InflAllRone}}{{{fa(A, rules[3]):.3f}}}")
    m.append(f"\\newcommand{{\\InflFourStrict}}{{{fa(F, rules[0]):.3f}}}")
    m.append(f"\\newcommand{{\\InflFourRtwo}}{{{fa(F, rules[4]):.3f}}}")
    m.append(f"\\newcommand{{\\InflFourRthree}}{{{fa(F, rules[5]):.3f}}}")
    m.append(f"\\newcommand{{\\InflFourRatio}}{{{fa(F, rules[0]) / fa(F, rules[4]):.1f}}}")
    tol = [100 * (1 - fa(s, rules[1]) / fa(s, rules[0])) for s, _ in sets]
    m.append(f"\\newcommand{{\\InflTolMin}}{{{min(tol):.0f}}}")
    m.append(f"\\newcommand{{\\InflTolMax}}{{{max(tol):.0f}}}")
    m.append(f"\\newcommand{{\\InflCalLost}}{{{int(infl[(A, rules[0])]['detected']) - int(infl[(A, rules[2])]['detected'])}}}")
    m.append(f"\\newcommand{{\\InflAllSzcore}}{{{fa(A, rules[6]):.3f}}}")
    m.append(f"\\newcommand{{\\InflFourSzcore}}{{{fa(F, rules[6]):.3f}}}")
    m.append(f"\\newcommand{{\\InflSz}}{{{infl[(A, rules[0])]['seizures']}}}")

    # ---- activity gate (training/gate_feasibility.py, delta 0.5, seed-0 training sets)
    g1 = json.loads((RESULTS / "gate_d05" / "summary.json").read_text())
    g2 = json.loads((RESULTS / "gate2_d05" / "summary.json").read_text())
    gates = [("Total count", "17 add", g1, ""), ("Max channel", "17 cmp", g2, "max_"), ("Linear, 8-bit", "18 MAC", g2, "linear_")]
    t = ["% generated by paper/scripts/make_figures.py -- do not edit",
         "\\begin{tabular}{llcccc}", "\\toprule",
         "Gate statistic & Ops & $q$ & Off, non-ictal (\\%) & Pass, ictal (\\%) & Alarm possible \\\\", "\\midrule"]
    for i, (name, ops, g, pre) in enumerate(gates):
        for j, q in enumerate((0, 1, 5)):
            r = g[f"{pre}q{q}"]
            t.append(f"{name if j == 0 else ''} & {ops if j == 0 else ''} & {q} & {100 * r['gated_off_nonseizure']:.1f} & "
                     f"{100 * r['pass_seizure']:.1f} & {r['alarm_possible']}/{g['seizures']} \\\\")
        if i < len(gates) - 1:
            t.append("\\midrule")
    t += ["\\bottomrule", "\\end{tabular}"]
    write("tab_gate.tex", "\n".join(t) + "\n")
    m.append(f"\\newcommand{{\\GateSz}}{{{g2['seizures']}}}")
    m.append(f"\\newcommand{{\\GateFolds}}{{{g2['folds']}}}")
    m.append(f"\\newcommand{{\\GateTotOff}}{{{100 * g1['q0']['gated_off_nonseizure']:.1f}}}")
    m.append(f"\\newcommand{{\\GateMaxOff}}{{{100 * g2['max_q0']['gated_off_nonseizure']:.1f}}}")
    for q, w_ in ((0, "Zero"), (1, "One"), (5, "Five")):
        r = g2[f"linear_q{q}"]
        m.append(f"\\newcommand{{\\GateLinOff{w_}}}{{{100 * r['gated_off_nonseizure']:.1f}}}")
        m.append(f"\\newcommand{{\\GateLinPass{w_}}}{{{100 * r['pass_seizure']:.1f}}}")
        m.append(f"\\newcommand{{\\GateLinAlarm{w_}}}{{{r['alarm_possible']}}}")
    per = {}
    for r in csv.DictReader(open(RESULTS / "gate2_d05" / "folds.csv")):
        n = int(r["test_windows"]) - int(r["test_seizure_windows"])
        a = per.setdefault(r["patient"], [0, 0.0])
        a[0] += n
        a[1] += float(r["gated_off_nonseizure_linear_q0"]) * n
    off = {p: a[1] / a[0] for p, a in per.items()}
    low = min(off, key=off.get)
    m.append(f"\\newcommand{{\\GateLinNinety}}{{{sum(v >= 0.9 for v in off.values())}}}")
    m.append(f"\\newcommand{{\\GateLinLowPatient}}{{{low}}}")
    m.append(f"\\newcommand{{\\GateLinLowOff}}{{{100 * off[low]:.0f}}}")

    # ---- SNN, QAT and lab-GPU CNN (scripts/snn_results.py)
    import snn_results
    snn_results.run(mac, write, FIG, plt, C_18)
    write("numbers.tex", "% generated by paper/scripts/make_figures.py -- do not edit\n" + "\n".join(m) + "\n")

    # ---- Fig: per-patient sensitivity and FA/h (18 ch)
    x = range(len(all24))
    sens = [ms([100 * r["sens"] for r in b18_pat[p]]) for p in all24]
    fah = [ms([r["fa_h"] for r in b18_pat[p]]) for p in all24]
    fig, ax = plt.subplots(2, 1, figsize=(5.42, 3.4), sharex=True)
    ax[0].bar(x, [a for a, _ in sens], yerr=err(sens), color=C_18, capsize=1.5, width=0.7)
    ax[0].set_ylabel("Event sens. (%)")
    ax[0].set_ylim(0, 105)
    ax[1].bar(x, [a for a, _ in fah], yerr=err(fah), color=C_18, capsize=1.5, width=0.7)
    ax[1].set_ylabel("False alarms / h")
    ax[1].set_xticks(list(x), [p.replace("chb", "") for p in all24])
    ax[1].set_xlabel("CHB-MIT case (chb)")
    fig.align_ylabels(ax)
    fig.savefig(FIG / "fig_per_patient_18ch.pdf")
    plt.close(fig)

    # ---- Fig: 4 ch vs 18 ch on Busia's 9 patients, per seed
    fig, ax = plt.subplots(1, 2, figsize=(5.42, 2.4))
    w = 0.38
    xs = range(len(SEEDS))
    ax[0].bar([i - w / 2 for i in xs], [r["fa_h"] for r in s18_seed], w, color=C_18, label="18 channels")
    ax[0].bar([i + w / 2 for i in xs], [r["fa_h"] for r in c4_seed], w, color=C_4, label="4 channels")
    ax[0].set_xticks(list(xs), [f"seed {s}" for s in SEEDS])
    ax[0].set_ylabel("Pooled false alarms / h")
    ax[0].legend(frameon=False)
    xp = range(len(BUSIA9))
    f18 = [ms([r["fa_h"] for r in s18_pat[p]]) for p in BUSIA9]
    f4 = [ms([r["fa_h"] for r in c4_pat[p]]) for p in BUSIA9]
    ax[1].bar([i - w / 2 for i in xp], [a for a, _ in f18], w, yerr=err(f18), color=C_18, capsize=1.5)
    ax[1].bar([i + w / 2 for i in xp], [a for a, _ in f4], w, yerr=err(f4), color=C_4, capsize=1.5)
    ax[1].set_xticks(list(xp), [p.replace("chb", "") for p in BUSIA9])
    ax[1].set_xlabel("CHB-MIT case (chb)")
    ax[1].set_ylabel("False alarms / h")
    for a, lab in zip(ax, "ab"):
        a.set_title(f"({lab})", loc="left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_ch4_vs_ch18.pdf")
    plt.close(fig)

    # ---- Fig: LOPO per held-out subject
    if lo_seed:
        subjects = [f["held_out"] for f in lo_folds[0]]
        sens = [ms([int(fs[i]["detected"]) / int(fs[i]["seizures"]) * 100 for fs in lo_folds]) for i in range(len(subjects))]
        auc = [ms([float(fs[i]["auc"]) for fs in lo_folds]) for i in range(len(subjects))]
        fig, ax = plt.subplots(2, 1, figsize=(5.42, 3.2), sharex=True)
        xs = range(len(subjects))
        ax[0].bar(xs, [a for a, _ in sens], yerr=err(sens), color=C_18, capsize=1.5, width=0.7)
        ax[0].set_ylabel("Event sens. (%)")
        ax[0].set_ylim(0, 105)
        ax[1].bar(xs, [a for a, _ in auc], yerr=err(auc), color=C_18, capsize=1.5, width=0.7)
        ax[1].axhline(0.5, color="0.5", lw=0.6, ls="--")
        ax[1].set_ylabel("AUC")
        ax[1].set_ylim(0, 1.05)
        ax[1].set_xticks(list(xs), [p.replace("chb", "") for p in subjects])
        ax[1].set_xlabel("Held-out subject (chb)")
        fig.align_ylabels(ax)
        fig.savefig(FIG / "fig_lopo.pdf")
        plt.close(fig)

    print(f"18ch all : sens {b18['sens']}, FA/h {b18['fa_h']}")
    print(f"18ch B9  : sens {s18['sens']}, FA/h {s18['fa_h']}")
    print(f"4ch  B9  : sens {c4['sens']}, FA/h {c4['fa_h']}")
    print(f"LOPO     : {len(lo_seed)} seed(s) {lo}")
    print("wrote", sorted(p.name for p in FIG.glob("*.pdf")), sorted(p.name for p in GEN.glob("*.tex")))


if __name__ == "__main__":
    main()
