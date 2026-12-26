# Review of the supplied analysis

## Scope

The submitted file contained 202 cells (194 code, eight Markdown). All code cells compiled; no stored exception output was present. The two cells with no execution count, at original positions 165 and 166, match cell 168 after whitespace normalization. The review copy removes both and the final Colab-only download cell. It adds section headings, clears outputs, reduces raw previews, strips session metadata and allows local data reuse. It preserves model and selection logic. The original archive passed CRC checks. All 52 CSVs parsed and all 30 PNGs verified; three figures had identical copies. The review package selects 44 CSVs and six figures, omitting financial exports, the granular gender-by-course table and individual explanations.

The notebook and exported summaries were reviewed statically. No end-to-end retraining or independent reconstruction from raw logs was performed. The saved environment reported SHAP 0.54.1 and XGBoost 3.4.1; requirements.txt is not an environment lock. Step 4 checks 16 constructed fields; Step 6 selects 15 model inputs from a different set. These numbers need not match.

## Interpretation and remaining checks

1. The 27,230 eligible records include 1,321 historical records removed for student overlap. Course start order does not guarantee complete training labels by the 2014J cutoff. Verify availability dates before any prospective claim.
2. The fixed threshold was tuned on out-of-fold training scores. It flags 4,258 enrollments, not 866 students. Never compare the two recalls as if they had the same denominator.
3. Course representation follows the highest score. An outcome may occur in another course. Check the representative-course assumption before translating quotas to staffing.
4. The hybrid reserve was explored on the same cohort used for comparison. Intervals condition on fitted scores; policy selection and model refitting uncertainty are excluded. A future validation cohort should be independent.
5. Deduplication includes refitting and is a sensitivity check. The archive cannot tell whether identical rows record distinct activity. Student IDs are not needed to inspect summary evidence.
6. Holding out courses reduces training size. A near-zero mean signed gap is compatible with poor local estimates. These checks do not establish external validity, a causal intervention benefit or financial returns.

Run verify.py to recompute all 15 interval pairs, student selection rates for the two focal strategies, every reported course macro-average, and turnover identities. As with any rerun, check regenerated case-level outputs before publishing.
