"""Regenerate the Min and Max columns of Table 2 in PMC12483221 from NumPy's seed-42 stream.

Paper: Yang L. "Predictive modeling of tax compliance risks: A comparative study of machine
learning approaches." PLOS One 2025; 20(9): e0331715. https://doi.org/10.1371/journal.pone.0331715

Table 2 ("Descriptive statistics results.") is transcribed in table2_descriptive_statistics.csv.
The recipe below seeds NumPy's legacy generator with 42, takes 30 draws whose use is unknown,
then 15 uniform draws on [0.01, 20) and 15 on [20, 100). The table prints values 1-6 and 8-15 of
each block, in order, as its 14 rows; the 7th value of each block is not printed.

23 of the 28 Min/Max cells equal the generated values rounded to the printed 3 decimals. The
other 5 (listed in NOT_REPRODUCED) are printed slightly higher than the generated value; they are
written to compare.csv but not claimed. The script exits non-zero if any claimed cell fails, or if
a cell listed as not reproduced turns out to reproduce (so the list stays accurate).

Run:  python replay.py      (needs only numpy)
"""

import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# --- the generating recipe ---------------------------------------------------------------
np.random.seed(42)
np.random.random_sample(30)                  # draws 0-29: use not identified
mins = np.random.uniform(0.01, 20, 15)       # draws 30-44  -> column "Min"
maxs = np.random.uniform(20, 100, 15)        # draws 45-59  -> column "Max"
ROW_TO_INDEX = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12, 13, 14]   # table rows 1-14; index 6 not printed

# cells printed above the generated value by more than the rounding step (table row, column)
NOT_REPRODUCED = {(3, "Min"), (6, "Min"), (10, "Min"), (7, "Max"), (10, "Max")}


def diff(p, g):
    d = p - g
    return "0" if d == 0 else f"{d:.2e}"


rows = list(csv.DictReader(open(HERE / "table2_descriptive_statistics.csv", encoding="utf-8")))
assert len(rows) == 14
out, n_ok, n_claimed, surprises, misses = [], 0, 0, [], []
for r, i in zip(rows, ROW_TO_INDEX):
    row_no = int(r["row"])
    rec = {"row": row_no, "Variable": r["Variable"], "draw_in_block": i + 1}
    for col, gen in (("Min", mins), ("Max", maxs)):
        text = r[col]
        p, g = float(text), float(gen[i])
        decimals = len(text.split(".")[1]) if "." in text else 0
        ok = f"{g:.{decimals}f}" == text
        rec[f"{col}_published"] = text
        rec[f"{col}_generated"] = repr(g)
        rec[f"{col}_diff"] = diff(p, g)
        if (row_no, col) in NOT_REPRODUCED:
            misses.append((row_no, r["Variable"], col, text, g))
            if ok:
                surprises.append((row_no, col))
        else:
            n_claimed += 1
            n_ok += ok
            if not ok:
                print(f"FAIL row {row_no} {col}: published {text}, generated {g!r}")
    out.append(rec)

with open(HERE / "compare.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(out[0]))
    w.writeheader()
    w.writerows(out)

print(f"{'row':>3}  {'Variable':40s} {'Min pub':>8} {'Min gen':>8}   {'Max pub':>8} {'Max gen':>8}")
for rec in out:
    print(f"{rec['row']:>3}  {rec['Variable']:40s} {rec['Min_published']:>8} {float(rec['Min_generated']):8.3f}"
          f"   {rec['Max_published']:>8} {float(rec['Max_generated']):8.3f}")
print(f"\nNot printed in the table: draw 7 of each block, Min {mins[6]:.3f} and Max {maxs[6]:.3f}.")
print("Cells that do not reproduce (published - generated):")
for row_no, var, col, text, g in misses:
    print(f"  row {row_no:>2} {var:40s} {col}: published {text}, generated {g:.4f}, diff {float(text) - g:+.4f}")
for s in surprises:
    print(f"UNEXPECTED: row {s[0]} {s[1]} reproduces but is listed as not reproduced")
print(f"\n{n_ok} of {n_claimed} claimed Min/Max cells of Table 2 reproduced at the printed 3 decimals "
      f"({len(misses)} further cells not reproduced, listed above).")
sys.exit(0 if n_ok == n_claimed and not surprises else 1)
