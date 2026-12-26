"""Check frozen exports without training. Run with python verify.py."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent
def read(name):
    return pd.read_csv(root / "tables" / (name + ".csv"))

for i, cell in enumerate(json.loads((root / "analysis.ipynb").read_text())["cells"]):
    if cell["cell_type"] == "code":
        compile("".join(cell["source"]), str(i), "exec")
        assert not cell["outputs"]

for key in ["paired_allocation", "predictive_bootstrap"]:
    reps = read(key + "_iterations")
    summary = read(key + "_summary").set_index("Metric")
    assert reps.Iteration.nunique() == len(reps) == 2000
    limits = reps[summary.index].quantile([.025, .975]).T
    np.testing.assert_allclose(limits, summary[["CI_Lower_95", "CI_Upper_95"]], atol=1e-7)
    np.testing.assert_allclose(reps[summary.index].mean(), summary.Bootstrap_Mean, atol=1e-7)

a = read("student_strategy_comparison").set_index("Strategy")
q = read("course_redistribution")
assert (q.Students.sum(), q.Withdrawals.sum()) == (8663, 1629)
for key, name in [("Hybrid", "Hybrid 25%"), ("Global", "Global")]:
    seats, hits = q[key + "_Selected"], q[key + "_Identified"]
    recall = 100 * hits / q.Withdrawals
    assert seats.sum() == 866
    np.testing.assert_allclose(
        [hits.sum(), 100*hits.sum()/866, 100*hits.sum()/1629,
         recall.max()-recall.min(), 100*seats.nlargest(2).sum()/866],
        a.loc[name, ["Identified_Students", "Precision (%)", "Recall (%)",
                     "Recall_Gap_pp", "Top2_Resource_Share"]])
p = read("loco_performance")
assert len(p) == 21 and not p.duplicated(["Model", "Course"]).any()
p["Mean_Absolute_Calibration_Gap_pp"] = p.Calibration_Gap_pp.abs()
macro = read("loco_macro_average").set_index("Model")
for name, g in p.groupby("Model"):
    assert (len(g), g.Enrollments.sum(), g.Withdrawals.sum()) == (7, 9010, 1680)
    np.testing.assert_allclose(g[macro.columns].mean(), macro.loc[name])
s = read("student_selection_sensitivity")
assert (s.Retained_Students + s.Entered_Students == s.Capacity).all()
assert (s.Original_Identified + s.Withdrawals_Gained - s.Withdrawals_Lost == s.Deduplicated_Identified).all()
print("PASS: syntax, bootstrap intervals, allocation, course averages and list turnover.")
