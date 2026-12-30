# Outreach list stability and retrospective validation

These checks supplement the original notebook and reports. All comparisons are simulations, not observed effects of outreach.

## Reproduce

Use Python 3.12 on Linux, CPU. Download the [UCI OULAD archive](https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip) outside the repository. From this directory in a fresh virtual environment:

```bash
python -m pip install -r requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
python rerun.py /path/to/oulad.zip
python ensemble.py /path/to/oulad.zip
```

The scripts embed the relevant modeling steps and overwrite the aggregate CSVs in the working directory. No student identifiers are published.

## What changes the list?

On 2014J, reserve 216 of 866 places by course size and fill the rest by risk. Replacements are 866 minus the overlap, not the symmetric difference.

* [Paired runs](paired.csv): removing exact activity duplicates at seed 42 replaced 142 names. Both hybrid lists included 334 students who later withdrew. This comparison does not isolate a systematic effect of duplicate records.
* [Seed control](control.csv) and [single runs](single.csv): with records unchanged, 20 seeds (42, then 0 through 18) produced 190 pairs averaging 145.96 replacements. The latter file uses zero-based indices into that seed order.
* [Five-run averages](five.csv): split the same runs into four consecutive groups of five. Average enrollment probabilities before taking each student's highest risk. The six pairs averaged 73.83 replacements. This is one grouping with shared lists, not six independent trials or a test of predictive accuracy.

## Reserve rule

[2014B](validation.csv): train on 2013B and 2013J excluding validation students, within the training pool that already excludes 2014J students. Among five reserve fractions, minimize the course recall gap subject to matching the risk-only count. Only risk alone qualified (188 vs. 183 at 25%).

[2014J](later.csv): risk alone identified 331, compared with 334 at 25% (seed 42). The 25% comparison was exploratory on this cohort. The earlier-term check was retrospective and does not turn this into a prospective validation. Gap is measured in percentage points.
