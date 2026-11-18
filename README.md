# Reproducing data in "Predictive modeling of tax compliance risks: A comparative study of machine learning approaches" with a random number generator

## Summary

- 23 of the 28 Min and Max cells of Table 2 ("Descriptive statistics results.") equal, at the
  printed 3 decimals, uniform draws from NumPy seeded with 42: `np.random.uniform(0.01, 20, 15)`
  for Min and `np.random.uniform(20, 100, 15)` for Max, drawn straight after 30 other draws.
- Each block has 15 values. The table prints values 1–6 and 8–15 of each block, in order, as its
  14 rows; the 7th value of both blocks is missing.
- The paper presents Table 2 as descriptive statistics of tax records "obtained from the tax
  authority of a specific region under the State Taxation Administration of China". It does not
  say any values were simulated.
- The other 5 Min/Max cells are printed slightly *above* the generated value. Mean and Std do
  not reproduce, and the Debt-to-Asset Ratio Std (17.978) exceeds that row's whole range
  (15.475), which no set of values can produce.

## Paper

Lan Yang. "Predictive modeling of tax compliance risks: A comparative study of machine learning
approaches." *PLOS One* 2025; 20(9): e0331715. Received 13 Feb 2025, accepted 19 Aug 2025,
published 30 Sep 2025. [doi:10.1371/journal.pone.0331715](https://doi.org/10.1371/journal.pone.0331715) ·
[Europe PMC](https://europepmc.org/article/PMC/PMC12483221)

## Important

Findings discussed in this README file are presented for informational purposes only. Nothing shown or expressed is intended to be an accusation of misconduct against any party, nor should be used in place of an independent investigation by responsible authorities. We believe the material included here is accurate; however, this material has not been independently verified, audited, or tested. We cannot and do not guarantee that it is error-free. Everything here is based on publicly available information, which may be incomplete or in error. Additional information, such as raw data or clarification by the authors, could affect the information presented and any concerns expressed. So far as we know, none of the authors involved in the production of this material have any financial conflicts of interest with the research or researchers discussed.

## Table

Table 2, "Descriptive statistics results.", has 14 rows, one per model feature, and the columns
Mean, Std, Min and Max, all printed with 3 decimals (`table2_descriptive_statistics.csv`,
transcribed from the article XML and checked against the PDF).

What the paper says about the data and the table:

- Section 3.1, Data source and preprocessing: "The data used in this study were obtained from the
  tax authority of a specific region under the State Taxation Administration of China" and "The
  original dataset contained a total of 3,010 enterprise samples".
- Section 3.2, Indicator selection: "14 key indicators across financial, non-financial,
  behavioral, and time-series dimensions were initially selected as modeling features".
- Section 4.1, Descriptive statistics: "This paper presents descriptive statistics for all
  variables, with results shown in Table 2". It reads them as properties of the firms:
  "Some enterprises have tax burdens exceeding 60%".
- Data availability: "All relevant data are within the manuscript and its Supporting Information
  files." The S1 File ("Minimum data set") holds labels and plotted values for Figs 1–7, but
  no per-firm feature values, so Table 2 cannot be recomputed from it.

The table has no footnote, and nothing in the article says any values were simulated.

## Finding

```python
import numpy as np
np.random.seed(42)
np.random.random_sample(30)                 # 30 earlier draws: use not identified
mins = np.random.uniform(0.01, 20, 15)      # draws 30-44  -> column "Min"
maxs = np.random.uniform(20, 100, 15)       # draws 45-59  -> column "Max"
# Table 2 rows 1-14 = values 1-6 and 8-15 of each block, printed with 3 decimals
```

- **Ranges.** Min is uniform on [0.01, 20) and Max on [20, 100), the same ranges for all 14
  features, from operating revenue "in 10,000 RMB" to firm age in years (Table 1).
- **Stream positions.** The blocks are consecutive (draws 30–44 and 45–59), consistent with one
  program drawing them in order after 30 earlier draws of unknown use.
- **The missing 7th value.** In both blocks the 7th draw (Min 6.099, Max 82.011) is not printed,
  and rows 7–14 take values 8–15, as if 15 variables were generated and 14 printed.
- **Reproduced cells.** Min 11 of 14, Max 12 of 14. Min in rows 3, 6 and 10 and Max in rows 7
  and 10 are printed 0.0011 to 0.0075 above the generated value.

Run `python replay.py`. It regenerates both blocks, writes `compare.csv` and ends with:

```
23 of 23 claimed Min/Max cells of Table 2 reproduced at the printed 3 decimals (5 further cells not reproduced, listed above).
```


### Why the automatic replay kit reproduced only 1 of 7

The screen found only rows 7–14 of Max, as one block at draws 52–59, and fitted its own map
(19.9974 + 80.0050 × draw). Two of those eight rows (7 and 10) are among the five cells printed
above the generated value, and they pulled the fit off the round values. With the round map
`20 + 80 * draw`, 6 of the 8 rows reproduce (`checks.py`, item 3). The screen missed rows 1–6,
which sit at draws 45–50, because draw 51 (the unprinted 7th value) breaks the run. The same gap
so it still reports 1 of 7 and exits non-zero; this repository's `replay.py` supersedes it.

## Published vs generated values

Table 2, Min and Max columns. "Generated" is the recipe's output rounded to the printed 3
decimals; `compare.csv` has the unrounded values and the differences. † marks the five cells that
do not reproduce.

<table>
  <thead>
    <tr>
      <th rowspan="2">Row</th>
      <th rowspan="2">Variable</th>
      <th rowspan="2">Value in block</th>
      <th colspan="2">Min</th>
      <th colspan="2">Max</th>
    </tr>
    <tr>
      <th>published</th><th>generated</th>
      <th>published</th><th>generated</th>
    </tr>
  </thead>
  <tbody>
    <tr><td>1</td><td>Operating Revenue (AR)</td><td>1</td><td>12.155</td><td>12.155</td><td>73.002</td><td>73.002</td></tr>
    <tr><td>2</td><td>Profit Margin (PM)</td><td>2</td><td>3.419</td><td>3.419</td><td>44.937</td><td>44.937</td></tr>
    <tr><td>3</td><td>Tax Burden Ratio (TBR)</td><td>3</td><td>1.316</td><td>1.310 †</td><td>61.605</td><td>61.605</td></tr>
    <tr><td>4</td><td>Current Ratio (CR)</td><td>4</td><td>18.978</td><td>18.978</td><td>63.737</td><td>63.737</td></tr>
    <tr><td>5</td><td>Debt-to-Asset Ratio (DAR)</td><td>5</td><td>19.313</td><td>19.313</td><td>34.788</td><td>34.788</td></tr>
    <tr><td>6</td><td>Filing Frequency (FF)</td><td>6</td><td>16.174</td><td>16.170 †</td><td>97.567</td><td>97.567</td></tr>
    <tr><td>7</td><td>Tax Audit Frequency (TIF)</td><td>8</td><td>1.962</td><td>1.962</td><td>95.164</td><td>95.160 †</td></tr>
    <tr><td>8</td><td>Audit Issue Amount (IIA)</td><td>9</td><td>13.688</td><td>13.688</td><td>91.586</td><td>91.586</td></tr>
    <tr><td>9</td><td>Quarterly Tax Burden Volatility (QTB)</td><td>10</td><td>8.809</td><td>8.809</td><td>67.832</td><td>67.832</td></tr>
    <tr><td>10</td><td>Quarterly Profit Volatility (QPV)</td><td>11</td><td>2.457</td><td>2.450 †</td><td>93.751</td><td>93.750 †</td></tr>
    <tr><td>11</td><td>Revenue Growth Rate (RGR)</td><td>12</td><td>9.909</td><td>9.909</td><td>27.079</td><td>27.079</td></tr>
    <tr><td>12</td><td>Registered Capital (RC)</td><td>13</td><td>0.697</td><td>0.697</td><td>35.679</td><td>35.679</td></tr>
    <tr><td>13</td><td>Number of Employees (NE)</td><td>14</td><td>18.187</td><td>18.187</td><td>23.618</td><td>23.618</td></tr>
    <tr><td>14</td><td>Years Since Establishment (FA)</td><td>15</td><td>5.183</td><td>5.183</td><td>46.026</td><td>46.026</td></tr>
  </tbody>
</table>

## Supporting observations (`python checks.py`)

1. **An impossible standard deviation.** A standard deviation can be at most half the range,
   and a sample SD (n − 1) at most the range divided by √2. The Debt-to-Asset Ratio row has Std
   17.978, above both (Max − Min)/2 = 7.7375 and (Max − Min)/√2 = 10.942. It is the only row that
   breaks either bound. Every Mean lies between its Min and Max.
2. **Means sit near the middle of each range.** (Mean − Min)/(Max − Min) runs from 0.432 to
   0.520 across the 14 rows (median 0.497).
3. **The round ranges are the ones that fit.** Min reproduces 11 of 14 with 0.01 + 19.99 × draw
   (`np.random.uniform(0.01, 20)`) but only 2 of 14 with 20 × draw. Max reproduces 12 of 14 with
   20 + 80 × draw. If rows 7–14 sat at draws 51–58 (no value left out), 0 of 8 would reproduce.
4. **The five misses all point one way.** Among the 23 reproduced cells, published − generated
   is positive 12 times and negative 11 times, never more than 0.00047. All five cells that do
   not reproduce are printed higher than the generated value, by +0.0011 to +0.0075.
5. **Mean and Std are not affine images of the stream.** With the same row-to-draw pattern, the
   best straight-line fit of Mean to draws 0–14 misses by up to 18.8, and of Std to draws 15–29
   by up to 12.5. Over every start position in the first 5,900 draws the best fits still miss by
   5.4 (Mean) and 6.7 (Std); a reproduction needs 0.0005. The `rngdetect` screen of all four
   columns (`screen/`) finds only rows 7–14 of Max.
6. **The S1 File does not give the text's metrics.** Its label sheets for Figs 1–3 (model not
   named) give accuracies of 92.40%, 88.24% and 93.77%; the text reports 92.00%, 87.76% and
   93.39% for Random Forest. The sheets have 408 + 562 = 970 rows; the text's testing set has
   834 samples (`s1_file_confusion_counts.csv`).

## Not explained

- **Five Min/Max cells.** Min in rows 3, 6 and 10 and Max in rows 7 and 10 are printed 0.0011 to
  0.0075 above the generated values. They may have been changed after generation, or computed
  from data generated within these bounds; neither is tested here.
- **Mean and Std.** Nothing tried here reproduces them (checks items 1 and 5).
- **Draws 0–29.** Their use is unknown; the published Mean and Std are not affine images of them.
- **The 7th value of each block.** Why it is not printed is unknown.

## Open checks

- Ask the author and the journal for the per-firm data behind Table 2, and how Min and Max were
  computed.
- A web search found no earlier version of this work (thesis or preprint by the author).
- The original screen of the article's four tables matched only Table 2's Max column.
- The abstract says the study "analyzes 3,232 tax records"; Section 3.1 gives 3,010 enterprise
  samples, of which 2,780 remained after cleaning. Ask which figure Table 2 describes.

## Status

- Found with `rngdetect` version 0.1.0 (Europe PMC table screen, 2026-11-08), then reproduced independently with plain NumPy.
- Reviewer verdict: *pending*.
- The authors and the journal have not been contacted.
- This repository documents a reproducible numerical match and does not establish how or why the
  values entered the paper.

## Technical notes

- `np.random.seed(42)` seeds NumPy's legacy Mersenne Twister; `np.random.uniform(low, high)`
  returns `low + (high - low) * draw`. Stream positions are 0-based draws after seeding.
- MATLAB's `rng(42); rand` gives the same doubles, but seed 42 suggests Python, so no MATLAB
  replay is included here; the kit has one.

## About this reproduction

This repository documents one paper. A short script reproduces values that the paper presents
as data or results exactly from a standard random-number generator with a well-known seed. The
scripts are self-contained (NumPy, and MATLAB/GNU Octave or R where the authors probably used
that language), so you do not need to trust any detection tool: run them and compare the output
with the published values.

The match was replayed independently and reviewed against the paper's text. The scripts and
this write-up were prepared with AI assistance (Claude Opus 5.5); `replay.py` fails unless every
cell it reports as reproduced equals the published value, and any published cell that does not
reproduce is listed under "Not explained".

**Reading it.** A reproduced column shows that the published numbers equal a generator's
output. It does not show how they got there. There can be innocent explanations, such as a
placeholder table left in by mistake, a disclosed simulation we missed, or undisclosed
anonymisation. The sections above state what the paper says about the values and what is still
unexplained.

<!-- rngdetect-kit:start -->
## Generator details

Every block the `rngdetect` screen matched in this paper, with the call that regenerates it.
`rngdetect_replay_kit/` replays each block in a fresh session and checks it cell by cell against the
published values (`published_values.csv` gives each value's sheet and cell). The kit is
written automatically from the screen's fits and covers only those blocks; the sections above
cover the rest of the reproduction.

| block | where | Python (NumPy) | MATLAB / R | stream positions | values reproduced |
|---|---|---|---|---|---|
| F1B1 | Table 2, column 'Max' | `np.random.seed(42)`, then `19.997367330237303 + 80.00499473851427 * np.random.random_sample(60)` | `rng(42)`, then `19.997367330237303 + 80.00499473851427 * rand(60, 1)` | 52–59 | 1 of 7 |

- **Stream positions** are 0-based draws after seeding. A block starting at position *k* takes
  the values that follow the first *k* draws; the code draws through the block's last position
  and keeps the block's slice (see `replay.py`).
- **Consecutive blocks.** Blocks under one seed whose positions follow on from each other are
  consistent with one run of the generator drawing them in order.
- **MATLAB.** `rng(seed); rand` gives the same stream as NumPy's `RandomState(seed).random_sample`;
  `rng('default')` is seed 5489. `replay.m` runs in MATLAB and in GNU Octave (Octave loads the
  MT19937 state file).
<!-- rngdetect-kit:end -->

## Files

| file | contents |
|---|---|
| `README.md` | the paper, the values, the generating recipe, checks, what is not explained, status |
| `table2_descriptive_statistics.csv` | Table 2 as published, all 14 rows and 4 columns |
| `s1_file_confusion_counts.csv` | row counts of the S1 File label sheets Fig.1–Fig.4 |
| `replay.py` | regenerates Min and Max with NumPy and compares every cell; exits non-zero on any failure |
| `checks.py` | consistency checks that need no generator, and the map comparisons |
| `compare.csv` | published, generated (exact output) and diff (published − generated) for Min and Max, written by `replay.py` |
| `screen/` | the `rngdetect` screen of all four Table 2 columns (input CSV and JSON output) |
| `sources/` | the S1 File and Table 2 image from the PMC Open Access bucket; not committed (see `.gitignore`) |
| `rngdetect_replay_kit/` | the `rngdetect` replay kit: `published_values.csv` (each matched value with its sheet and cell), `replay.py`, `replay.m` (MATLAB/Octave), and the `compare.csv` they write |

## Run

```
pip install -r requirements.txt
python replay.py
python checks.py
cd rngdetect_replay_kit && python replay.py && octave --no-gui --quiet replay.m
```

**Funding stated** (Funding statement). "This research was supported by the Basic Science Center of the National Natural Science Foundation of China: Theory and Application of Resource and Environment Management in the Digital Economy Era (Grant No. 72088101). The funders had no role in study design, data collection and analysis, decision to publish, or preparation of the manuscript."
