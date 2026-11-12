"""Consistency checks on Table 2 of PMC12483221 (and the S1 File counts) that need no generator,
plus the checks behind the README's statements about which maps do and do not reproduce.

Run:  python checks.py      (needs only numpy)
"""

import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
rows = list(csv.DictReader(open(HERE / "table2_descriptive_statistics.csv", encoding="utf-8")))
var = [r["Variable"] for r in rows]
mean, std, mn, mx = (np.array([float(r[c]) for r in rows]) for c in ("Mean", "Std", "Min", "Max"))
rng = mx - mn

# the seed-42 stream (np.random.seed(42); np.random.random_sample)
u = np.random.RandomState(42).random_sample(6000)
idx = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14])   # table rows 1-14 -> draw in block


def printed(x, text):
    return [f"{a:.3f}" == t for a, t in zip(x, text)]


min_text = [r["Min"] for r in rows]
max_text = [r["Max"] for r in rows]

print("1. A standard deviation cannot exceed half the range (Popoviciu's inequality).")
for i in range(14):
    if std[i] > rng[i] / 2:
        print(f"   row {i + 1} {var[i]}: Std {std[i]:.3f} > (Max - Min)/2 = {rng[i] / 2:.4f}")
print(f"   {int((std > rng / 2).sum())} of 14 rows violate it; every Mean lies between its Min and Max: "
      f"{bool(((mean >= mn) & (mean <= mx)).all())}.")
print(f"   The sample SD (n - 1) is at most (Max - Min)/sqrt(2) for any n >= 2; rows above even that: "
      + ", ".join(f"row {i + 1} ({std[i]:.3f} > {rng[i] / np.sqrt(2):.3f})" for i in range(14) if std[i] > rng[i] / np.sqrt(2)))

rel = (mean - mn) / rng
print("\n2. Where each Mean sits within its range, (Mean - Min)/(Max - Min):")
print(f"   {rel.min():.3f} to {rel.max():.3f} across the 14 rows (median {np.median(rel):.3f}).")

print("\n3. Which map reproduces the printed Min and Max (3 decimals):")
maps = [
    ("Min = 20*u, draws 30-44", 20 * u[30 + idx], min_text),
    ("Min = 0.01 + 19.99*u (np.random.uniform(0.01, 20)), draws 30-44", 0.01 + 19.99 * u[30 + idx], min_text),
    ("Max = 20 + 80*u (np.random.uniform(20, 100)), draws 45-59", 20 + 80 * u[45 + idx], max_text),
]
for name, g, text in maps:
    ok = printed(g, text)
    print(f"   {name}: {sum(ok)} of 14")
# the screen's block: rows 7-14 of Max at draws 52-59, with the kit's fitted map
kit = 19.997367330237303 + 80.00499473851427 * u[52:60]
rnd = 20 + 80 * u[52:60]
print(f"   rows 7-14 of Max, draws 52-59: kit map 19.9974 + 80.0050*u reproduces {sum(printed(kit, max_text[6:]))} of 8; "
      f"20 + 80*u reproduces {sum(printed(rnd, max_text[6:]))} of 8")
print(f"   Max rows 1-6 at draws 45-50: {sum(printed(20 + 80 * u[45:51], max_text[:6]))} of 6; rows 7-14 at draws 51-58 "
      f"(if draw 51 were printed): {sum(printed(20 + 80 * u[51:59], max_text[6:]))} of 8")

print("\n4. Signs of published - generated:")
gmin, gmax = 0.01 + 19.99 * u[30 + idx], 20 + 80 * u[45 + idx]
d = np.concatenate([mn - gmin, mx - gmax])
okc = np.array(printed(gmin, min_text) + printed(gmax, max_text))
print(f"   23 reproduced cells: {int((d[okc] > 0).sum())} positive, {int((d[okc] < 0).sum())} negative, "
      f"|diff| at most {np.abs(d[okc]).max():.5f}")
print(f"   {int((~okc).sum())} cells not reproduced: all positive, from {d[~okc].min():+.4f} to {d[~okc].max():+.4f} "
      f"({d[~okc].min() / 0.001:.1f} to {d[~okc].max() / 0.001:.1f} units of the last printed digit)")

print("\n5. Mean and Std are not affine images of the same stream (same row-to-draw pattern):")
for name, y, offs in (("Mean", mean, (0,)), ("Std", std, (15,)), ("Mean", mean, range(0, 5900)), ("Std", std, range(0, 5900))):
    best = None
    for o in offs:
        x = u[o + idx]
        A = np.vstack([np.ones(14), x]).T
        c, *_ = np.linalg.lstsq(A, y, rcond=None)
        r = np.abs(A @ c - y).max()
        if best is None or r < best[0]:
            best = (r, o)
    where = f"draws {offs[0]}-{offs[0] + 14}" if len(offs) == 1 else f"best of offsets 0-{offs[-1]} (offset {best[1]})"
    print(f"   {name}, {where}: smallest max |residual| {best[0]:.3f} (a reproduction needs <= 0.0005)")

print("\n6. S1 File ('Minimum data set') label sheets against the text's metrics:")
cnt = {}
for r in csv.DictReader(open(HERE / "s1_file_confusion_counts.csv", encoding="utf-8")):
    cnt.setdefault(r["sheet"], {})[(r["True_Label"], r["Predicted_Label"])] = int(r["rows"])
claims = {"Fig.1": "manufacturing, 14 indicators: Random Forest accuracy 92.00%, precision 86.67%, recall 81.98%, F1 84.26%",
          "Fig.2": "manufacturing, 5 indicators: Random Forest accuracy 87.76%, F1 76.15%",
          "Fig.3": "service, 14 indicators: Random Forest accuracy 93.39%, F1 88.54%",
          "Fig.4": "service, 5 indicators: no Random Forest figure quoted here"}
n_rows = {}
for s in ("Fig.1", "Fig.2", "Fig.3", "Fig.4"):
    c = cnt[s]
    tp, tn = c[("Positive", "Positive")], c[("Negative", "Negative")]
    fp, fn = c[("Negative", "Positive")], c[("Positive", "Negative")]
    n = tp + tn + fp + fn
    n_rows[s] = n
    p, rc = tp / (tp + fp), tp / (tp + fn)
    print(f"   sheet {s}: {n} rows, accuracy {100 * (tp + tn) / n:.2f}%, precision {100 * p:.2f}%, "
          f"recall {100 * rc:.2f}%, F1 {100 * 2 * p * rc / (p + rc):.2f}%  | text ({claims[s]})")
print(f"   rows in the manufacturing (Fig.1) and service (Fig.3) sheets: {n_rows['Fig.1']} + {n_rows['Fig.3']} = "
      f"{n_rows['Fig.1'] + n_rows['Fig.3']}; the text's testing set has 834 samples")
