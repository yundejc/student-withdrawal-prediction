# Limitations

## What I can conclude

I compared ways to allocate a fixed number of outreach slots. I did not test whether contacting students prevents withdrawal. The results do not establish a causal benefit, financial returns, or performance at another institution.

- **Timing and eligibility.** Of the 27,230 eligible records, I excluded 1,321 historical records because students appeared in both periods. Course start dates alone do not establish that every training outcome was known by the 2014J cutoff. I would need to verify label availability before claiming prospective performance.
- **Enrollments versus students.** I tuned the fixed threshold on out-of-fold training scores. It flagged 4,258 enrollments. The capacity analysis selected 866 students. I cannot compare the two recall values directly because they have different denominators.
- **Attributing students to courses.** I assigned each student to the course with their highest risk score. A student could withdraw from another course. I would check that assumption before using the quotas to assign staff.
- **Policy selection.** I explored the hybrid reserve on the same cohort I used to compare strategies. The intervals hold the fitted scores fixed, so they exclude uncertainty from choosing the policy and refitting the model. I would test the selected policy on an independent future cohort.
- **Duplicate activity records.** I treated deduplication and refitting as a sensitivity check. The archive does not tell me whether identical rows represent separate activities.
- **Transfer to new courses.** Holding out a course also reduced the training sample. I cannot attribute the full performance change to course differences alone. Overestimates in some courses offset underestimates in others, so a mean signed gap near zero can hide large course-level errors.

## What I verified

I checked the notebook and exported summaries statically. **I did not retrain the models from scratch or independently reconstruct the analysis from raw activity logs for this release.** The saved environment reported SHAP 0.54.1 and XGBoost 3.4.1. [requirements.txt](requirements.txt) does not lock the environment. Step 4 checks 16 constructed fields; Step 6 selects 15 model inputs from a different set.

My original notebook had 202 cells (194 code and eight Markdown). All code cells compiled, and I found no stored exceptions. Cells 165 and 166 had no execution counts and matched cell 168 after whitespace normalization. I removed the two duplicates and the final Colab download cell, added headings, cleared outputs and session metadata, shortened raw data previews, and enabled local data reuse. I kept the modeling and selection logic intact.

The original archive passed CRC checks. All 52 CSVs parsed and all 30 PNGs passed file checks; three figures had identical copies. I included 44 CSVs and six figures, excluding financial exports, the detailed gender-by-course table and individual explanations. Student IDs are unnecessary for checking the summaries.

Run `python verify.py` to recompute all 15 interval pairs, selection rates for the two focal strategies, all reported course macro-averages and the list turnover identities. Inspect any regenerated case-level outputs before publishing them.
