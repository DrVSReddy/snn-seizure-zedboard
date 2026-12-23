import csv, sys
from pathlib import Path
R = Path(__file__).resolve().parents[1] / "results"
def load(run):
    return list(csv.DictReader(open(R / run / "folds.csv")))
def pool(rows, det="detected", fa="false_alarms"):
    sz = sum(int(r["seizures"]) for r in rows); d = sum(int(r[det]) for r in rows)
    h = sum(float(r["test_hours"]) for r in rows); f = sum(float(r[fa]) for r in rows)
    return sz, d, h, f
print(f"{'pat':6} {'sz':>3} | {'SNN det':>7} {'FA/h':>6} | {'q0 det':>6} {'FA/h':>6} {'on%':>5} | {'q1 det':>6} {'FA/h':>6} {'on%':>5} | {'CNN det':>7} {'FA/h':>6}")
T = {k: [0, 0, 0.0, 0.0] for k in ("u", "q0", "q1", "c")}; duty = {"q0": 0.0, "q1": 0.0}
for p in [f"chb{i:02d}" for i in range(1, 25)]:
    s = load(f"snnm_{p}_seed0"); c = load(f"baseline_all_{p}_seed0")
    out = {"u": pool(s), "q0": pool(s, "gated_detected_q0", "gated_false_alarms_q0"),
           "q1": pool(s, "gated_detected_q1", "gated_false_alarms_q1"), "c": pool(c)}
    for k, v in out.items():
        for i in range(4): T[k][i] += v[i]
    dq = {}
    for q in ("q0", "q1"):
        dw = sum(float(r[f"gate_duty_{q}"]) * float(r["test_hours"]) for r in s); duty[q] += dw
        dq[q] = 100 * dw / out["u"][2]
    f = lambda k: f"{out[k][1]:>3}/{out[k][0]:<3} {out[k][3]/out[k][2]:6.2f}"
    print(f"{p:6} {out['u'][0]:3} | {f('u')} | {f('q0')} {dq['q0']:5.1f} | {f('q1')} {dq['q1']:5.1f} | {f('c')}")
print("-" * 100)
for k, name in (("u", "SNN no gate"), ("q0", "SNN gate q0"), ("q1", "SNN gate q1"), ("c", "CNN 18ch seed0")):
    sz, d, h, fa = T[k]; extra = f"  SNN on {100*duty[k]/h:.1f}%" if k in duty else ""
    print(f"{name:15} detected {d}/{sz} ({100*d/sz:.1f}%)  FA {fa:.0f} in {h:.1f} h = {fa/h:.3f} FA/h{extra}")
