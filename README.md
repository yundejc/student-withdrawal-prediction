# Who gets an outreach slot?

**Early course withdrawal, educational equity and the allocation of limited support in online learning**

[Read the four-page study](reports/Withdrawal_Study.pdf) · [Portfolio brief](reports/MSEDS_Portfolio.pdf) · [Python notebook](analysis.ipynb) · [Limitations](REVIEW.md) · [Seed, ensemble and earlier-term checks](supplement/)

A university can contact 866 of 8,663 students. Should it rank everyone together, or set aside some places within each course? This retrospective OULAD analysis separates the quality of the score from the consequences of the selection rule.

| Rule | Students who later withdrew among 866 selected | Courses represented | Share in top two courses |
|---|---:|---:|---:|
| Global | 331 | 6/7 | 93.53% |
| Hybrid 25% | 334 | 7/7 | 84.64% |
| Proportional | 304 | 7/7 | 42.38% |

Hybrid 25% sets 216 places aside in proportion to course size and fills 650 globally. Compared with Global, the difference in withdrawals identified was +3 (paired 95% interval −15 to +14). The spread in course recall narrowed by 5.42 percentage points (0.68 to 7.37). The threshold comparison and the allocation exercise use different units: a course enrollment versus a unique student.

![Places and withdrawal identification by representative course](figures/course_support_redistribution.png)

## Three checks that changed the interpretation

- **Composition:** the gender recall difference fell from 18.23 to 2.54 percentage points after standardizing for course mix. That comparison does not settle equity.
- **List stability:** after removing exact repeats and retraining, 142 people on the hybrid list changed, even though both lists identified 334 future withdrawals.
- **Transfer:** mean within-course ROC-AUC fell from 0.614 to 0.566 when course identity and target-course history were withheld. Risk estimates missed course withdrawal rates in both directions.

![Course-mean predictions minus withdrawal rates in percentage points](figures/cross_course_calibration_heatmap.png)

## Reproduce or inspect

Use a fresh Python environment (suggested: 3.11 or 3.12) and run from this directory:

~~~bash
python -m pip install -r requirements.txt
python verify.py
jupyter lab analysis.ipynb
~~~

The fast check needs only NumPy and pandas. It checks the frozen exports; it does not rerun the models. For the full study, run the notebook in order with the working directory set to this folder. The first cell uses local inputs or fetches the [original UCI archive](https://archive.ics.uci.edu/static/public/349/open+university+learning+analytics+dataset.zip). Offline, place studentInfo.csv, studentRegistration.csv, studentAssessment.csv, assessments.csv, courses.csv, vle.csv and studentVle.csv under OULAD/. Allow memory for 10.7 million activity rows and time for two 2,000-draw bootstraps.

The notebook writes to results/ and the working directory. Frozen tables/ and figures/ stay separate. Package versions are not fully recoverable from the original run. Compare refreshed exports before replacing snapshots, and clear notebook outputs before sharing. The simulation measures selection and subsequent withdrawal, not the effect of outreach.

**Source:** The Open University, Open University Learning Analytics Dataset (OULAD), UCI Machine Learning Repository, dataset 349. Raw records are excluded. See [course results](tables/loco_performance.csv), [paired comparisons](tables/paired_allocation_summary.csv) and [list turnover](tables/student_selection_sensitivity.csv).
