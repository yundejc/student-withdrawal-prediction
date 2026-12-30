# Run: python ensemble.py oulad.zip
import numpy as np, pandas as pd, zipfile, sys
from sklearn.base import clone
from itertools import combinations
def display(*args): pass
with zipfile.ZipFile(sys.argv[1]) as z:
    student_info=pd.read_csv(z.open('studentInfo.csv'),na_values=['?'])
    student_registration=pd.read_csv(z.open('studentRegistration.csv'),na_values=['?'])
    student_vle=pd.concat([d.loc[d.date.between(0,27)] for d in pd.read_csv(z.open('studentVle.csv'),chunksize=300000,na_values=['?'])],ignore_index=True)
# Step 3.1: Merge student information
# and registration records

keys = [
    "id_student",
    "code_module",
    "code_presentation"
]

df = student_info.merge(
    student_registration,
    on=keys,
    how="outer",
    validate="one_to_one",
    indicator=True
)

print(df["_merge"].value_counts())

assert (df["_merge"] == "both").all()

df = df.drop(columns="_merge")

print("Merged dataset shape:", df.shape)

display(df.head())

# Step 3.3: Remove inconsistent records

inconsistent = (
    (df["final_result"] == "Withdrawn")
    !=
    df["date_unregistration"].notna()
)

print("Inconsistent records:", inconsistent.sum())

df_clean = df.loc[~inconsistent].copy()

# Remove unknown registration dates

df_clean = df_clean.dropna(
    subset=["date_registration"]
).copy()

# Handle missing socioeconomic information

df_clean["imd_band"] = (
    df_clean["imd_band"].fillna("Unknown")
)

print("Original records:", len(df))
print("Cleaned records:", len(df_clean))
print("Removed records:", len(df) - len(df_clean))

# Step 3.4: Define the observation window

CUTOFF_DAY = 28

# Students registered by the course start

registered_on_time = (
    df_clean["date_registration"] <= 0
)

# Students who had not withdrawn
# during the first four weeks

still_enrolled = (
    df_clean["date_unregistration"].isna()
    |
    (df_clean["date_unregistration"] >= CUTOFF_DAY)
)

# Create the study cohort

cohort = df_clean.loc[
    registered_on_time & still_enrolled
].copy()

print("Original records:", len(df))
print("Cleaned records:", len(df_clean))
print("Eligible enrollment records:", len(cohort))

print(
    "Unique students:",
    cohort["id_student"].nunique()
)

display(cohort.head())

# Step 3.5: Create the binary target variable

cohort["withdrawal"] = (
    cohort["final_result"] == "Withdrawn"
).astype(int)

target_summary = pd.DataFrame({

    "Count":
        cohort["withdrawal"].value_counts(),

    "Percentage (%)":
        (cohort["withdrawal"]
         .value_counts(normalize=True) * 100).round(2)

})

display(target_summary)

print(
    "Withdrawal rate:",
    f'{cohort["withdrawal"].mean():.2%}'
)

# Step 4.1: Extract learning activities
# from the first four weeks

early_vle = student_vle.loc[
    (student_vle["date"] >= 0) &
    (student_vle["date"] < CUTOFF_DAY) &
    (student_vle["sum_click"] > 0)
].copy()

# Keep eligible enrollments only

early_vle = early_vle.merge(
    cohort[keys],
    on=keys,
    how="inner",
    validate="many_to_one"
)

print("VLE records in date range (before eligibility filters):",
      f"{len(student_vle):,}")

print("First four weeks VLE records:",
      f"{len(early_vle):,}")

print("Minimum day:", early_vle["date"].min())
print("Maximum day:", early_vle["date"].max())

display(early_vle.head())

# Step 4.2: Create engagement features

engagement = early_vle.groupby(keys).agg(

    total_clicks=("sum_click", "sum"),

    active_days=("date", "nunique"),

    unique_resources=("id_site", "nunique"),

    first_active_day=("date", "min"),

    last_active_day=("date", "max")

).reset_index()

print("Engagement dataset shape:",
      engagement.shape)

display(engagement.head())

# Step 4.3: Assign week numbers

early_vle["week"] = (
    early_vle["date"] // 7
) + 1

# Calculate weekly clicks

weekly_clicks = (
    early_vle
    .groupby(keys + ["week"])["sum_click"]
    .sum()
    .unstack(fill_value=0)
    .reindex(columns=[1, 2, 3, 4], fill_value=0)
)

weekly_clicks.columns = [
    "week1_clicks",
    "week2_clicks",
    "week3_clicks",
    "week4_clicks"
]

weekly_clicks = weekly_clicks.reset_index()

display(weekly_clicks.head(10))

# Step 4.4: Merge behavioral features

model_df = cohort.merge(
    engagement,
    on=keys,
    how="left",
    validate="one_to_one"
)

model_df = model_df.merge(
    weekly_clicks,
    on=keys,
    how="left",
    validate="one_to_one"
)

# Identify students without recorded activity

print(
    "Enrollments with no recorded activity:",
    model_df["total_clicks"].isna().sum()
)

# Fill missing activity counts with zero

activity_columns = [
    "total_clicks",
    "active_days",
    "unique_resources",
    "week1_clicks",
    "week2_clicks",
    "week3_clicks",
    "week4_clicks"
]

model_df[activity_columns] = (
    model_df[activity_columns].fillna(0)
)

print("Dataset shape:", model_df.shape)

display(model_df[activity_columns].head())

# Step 4.5: Advanced feature engineering

# 1. Active day ratio

model_df["active_day_ratio"] = (
    model_df["active_days"] / CUTOFF_DAY
)

# 2. Average clicks per active day

model_df["clicks_per_active_day"] = (
    model_df["total_clicks"] /
    model_df["active_days"].replace(0, np.nan)
).fillna(0)

# 3. Days of inactivity at the cutoff

model_df["inactive_days"] = (
    (CUTOFF_DAY - 1) -
    model_df["last_active_day"]
).fillna(CUTOFF_DAY)

# 4. Engagement change

model_df["engagement_change"] = (
    model_df["week4_clicks"] -
    model_df["week1_clicks"]
)

# 5. Weekly engagement variability

week_cols = [
    "week1_clicks",
    "week2_clicks",
    "week3_clicks",
    "week4_clicks"
]

model_df["weekly_click_std"] = (
    model_df[week_cols].std(axis=1, ddof=0)
)

# 6. Number of active weeks

model_df["active_weeks"] = (
    (model_df[week_cols] > 0).sum(axis=1)
)

# 7. No recorded activity indicator

model_df["no_activity"] = (
    model_df["active_days"] == 0
).astype(int)

# 8. Registration lead time

model_df["registration_lead_days"] = (
    -model_df["date_registration"]
)

# 9. First activity timing
# 28 means no recorded activity during the window

model_df["first_active_day"] = (
    model_df["first_active_day"].fillna(CUTOFF_DAY)
)

display(
    model_df[
        [
            "active_day_ratio",
            "clicks_per_active_day",
            "inactive_days",
            "engagement_change",
            "weekly_click_std",
            "active_weeks",
            "no_activity",
            "registration_lead_days"
        ]
    ].head(10)
)

# Step 4.6: Validate engineered features

feature_cols = [
    "total_clicks",
    "active_days",
    "unique_resources",
    "first_active_day",
    "week1_clicks",
    "week2_clicks",
    "week3_clicks",
    "week4_clicks",
    "active_day_ratio",
    "clicks_per_active_day",
    "inactive_days",
    "engagement_change",
    "weekly_click_std",
    "active_weeks",
    "no_activity",
    "registration_lead_days"
]

print("Total enrollment records:",
      len(model_df))

print("Number of selected features:",
      len(feature_cols))

print("Missing feature values:",
      model_df[feature_cols].isna().sum().sum())

# Validate feature ranges

assert len(model_df) == len(cohort)

assert model_df["active_days"].between(0, 28).all()

assert model_df["active_weeks"].between(0, 4).all()

assert model_df["inactive_days"].between(0, 28).all()

assert (
    model_df[week_cols].sum(axis=1)
    == model_df["total_clicks"]
).all()

print("All validation checks passed!")

display(
    model_df[feature_cols].describe().round(2).T
)

# Step 5.1: Reserve the latest presentation
# for out-of-time testing

print(model_df["code_presentation"].value_counts())

test_df = model_df[
    model_df["code_presentation"] == "2014J"
].copy()

train_df = model_df[
    model_df["code_presentation"] != "2014J"
].copy()

# Remove overlapping students from training data

test_student_ids = set(test_df["id_student"])

train_df = train_df[
    ~train_df["id_student"].isin(test_student_ids)
].copy()

assert set(train_df["id_student"]).isdisjoint(
    set(test_df["id_student"])
)

print("Training records:", len(train_df))
print("Testing records:", len(test_df))

eda_df = train_df.copy()

baseline_rate = eda_df["withdrawal"].mean() * 100

print(f"Training withdrawal rate: {baseline_rate:.2f}%")

# Step 6.1: Import machine learning libraries

from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    RocCurveDisplay,
    PrecisionRecallDisplay
)

from xgboost import XGBClassifier

print("Machine learning libraries loaded successfully!")

# Step 6.2: Define feature groups

background_numeric = [
    "num_of_prev_attempts",
    "studied_credits",
    "registration_lead_days"
]

background_categorical = [
    "code_module",
    "highest_education"
]

engagement_features = [
    "total_clicks",
    "active_days",
    "unique_resources",
    "clicks_per_active_day"
]

temporal_features = [
    "first_active_day",
    "inactive_days",
    "engagement_change",
    "weekly_click_std",
    "active_weeks",
    "no_activity"
]

feature_groups = {
    "A: Background": (
        background_numeric
        + background_categorical
    ),

    "B: Background + Engagement": (
        background_numeric
        + background_categorical
        + engagement_features
    ),

    "C: All Features": (
        background_numeric
        + background_categorical
        + engagement_features
        + temporal_features
    )
}

for name, features in feature_groups.items():
    print(f"{name}: {len(features)} features")
    print(features)
    print()

# Step 6.3: Prepare predictors and target

all_features = feature_groups["C: All Features"]

X_train = train_df[all_features].copy()
y_train = train_df["withdrawal"].copy()

X_test = test_df[all_features].copy()
y_test = test_df["withdrawal"].copy()

groups = train_df["id_student"].copy()

# Check for data leakage
forbidden_features = [
    "final_result",
    "date_unregistration",
    "withdrawal",
    "id_student"
]

assert not set(all_features).intersection(
    forbidden_features
)

assert set(train_df["id_student"]).isdisjoint(
    set(test_df["id_student"])
)

print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\nMissing values:")
print(X_train.isna().sum())

print("\nLeakage checks passed!")

# Step 6.4: Build preprocessing pipeline

def create_preprocessor(features):

    numeric_features = [
        col for col in features
        if col not in background_categorical
    ]

    categorical_features = [
        col for col in features
        if col in background_categorical
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="most_frequent"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore"
        ))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_features),
        ("cat", categorical_pipeline,
         categorical_features)
    ])

    return preprocessor


preprocessor = create_preprocessor(all_features)

print("Preprocessing pipeline created successfully!")

display(preprocessor)

# Step 7.1: Define candidate models

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        random_state=42,
        n_jobs=1
    )
}

for name in models:
    print(name)

# Step 8.1: Generate out-of-fold predictions

from sklearn.model_selection import cross_val_predict

best_features = feature_groups["C: All Features"]

best_pipeline = Pipeline([
    ("preprocessor",
     create_preprocessor(best_features)),

    ("model",
     clone(models["XGBoost"]))
])



# Step 12.2: Define allocation strategies

def select_global_top(data, capacity):

    assert 0 <= capacity <= len(data)

    selected = (
        data.sort_values(
            ["Probability", "Tie_Breaker"],
            ascending=[False, True]
        )
        .head(capacity)
        .copy()
    )

    return selected


def select_course_top(data, capacity):

    assert 0 <= capacity <= len(data)

    course_sizes = (
        data.groupby("code_module", observed=True)
        .size()
        .sort_index()
    )

    # Largest remainder allocation
    numerators = course_sizes * capacity

    quotas = (numerators // len(data)).astype(int)

    remainders = numerators % len(data)

    remaining_slots = int(capacity - quotas.sum())

    extra_courses = (
        remainders
        .sort_values(ascending=False, kind="stable")
        .head(remaining_slots)
        .index
    )

    quotas.loc[extra_courses] += 1

    selected_groups = []

    for course, quota in quotas.items():

        course_data = data[
            data["code_module"] == course
        ]

        selected_course = select_global_top(
            course_data,
            int(quota)
        )

        selected_groups.append(selected_course)

    selected = pd.concat(
        selected_groups,
        ignore_index=True
    )

    assert len(selected) == capacity
    assert selected["Enrollment_ID"].is_unique

    return selected, quotas




# Step 12.17: Define hybrid allocation strategy

def select_hybrid_top(
    data,
    capacity,
    reserved_share=0.5
):

    assert 0 <= reserved_share <= 1
    assert 0 <= capacity <= len(data)
    assert data["id_student"].is_unique

    # Number of slots reserved for courses

    reserved_slots = int(
        np.floor(capacity * reserved_share)
    )

    global_slots = capacity - reserved_slots

    # Stage 1: Course-level allocation

    if reserved_slots > 0:

        reserved_selected, _ = select_course_top(
            data,
            reserved_slots
        )

    else:

        reserved_selected = data.iloc[0:0].copy()

    # Exclude students already selected

    remaining_data = data.loc[
        ~data["id_student"].isin(
            reserved_selected["id_student"]
        )
    ].copy()

    # Stage 2: Global allocation

    if global_slots > 0:

        additional_selected = select_global_top(
            remaining_data,
            global_slots
        )

    else:

        additional_selected = data.iloc[0:0].copy()

    # Combine both selections

    selected = pd.concat(
        [
            reserved_selected,
            additional_selected
        ],
        ignore_index=True
    )

    # Validation

    assert len(selected) == capacity

    assert selected["id_student"].is_unique

    return selected
sensitivity_keys=keys
early_vle_dedup=early_vle.drop_duplicates().copy()
dedup_early_clicks=early_vle_dedup.sum_click.sum()
print('filtered',len(early_vle),len(early_vle_dedup))
# Step 13.22: Verify original engagement
# feature construction before sensitivity testing

def rebuild_click_features(vle_data):

    activity = vle_data[
        sensitivity_keys
        + ["date", "sum_click"]
    ].copy()

    activity["Week"] = (
        activity["date"] // 7 + 1
    )

    totals = (
        activity
        .groupby(sensitivity_keys, observed=True)
        .agg(
            total_clicks=("sum_click", "sum"),
            active_days=("date", "nunique")
        )
    )

    weekly = (
        activity
        .groupby(
            sensitivity_keys + ["Week"],
            observed=True
        )["sum_click"]
        .sum()
        .unstack(fill_value=0)
        .reindex(
            columns=[1, 2, 3, 4],
            fill_value=0
        )
    )

    weekly.columns = [
        "week1_clicks",
        "week2_clicks",
        "week3_clicks",
        "week4_clicks"
    ]

    rebuilt = totals.join(weekly)

    rebuilt["clicks_per_active_day"] = (
        rebuilt["total_clicks"]
        / rebuilt["active_days"]
    )

    rebuilt["engagement_change"] = (
        rebuilt["week4_clicks"]
        - rebuilt["week1_clicks"]
    )

    rebuilt["weekly_std_ddof1"] = (
        weekly.std(axis=1, ddof=1)
    )

    rebuilt["weekly_std_ddof0"] = (
        weekly.std(axis=1, ddof=0)
    )

    return rebuilt.reset_index()




# Step 13.23: Rebuild engagement features
# using deduplicated VLE records

dedup_click_features = rebuild_click_features(
    early_vle_dedup
)

dedup_click_features["weekly_click_std"] = (
    dedup_click_features["weekly_std_ddof0"]
)

sensitivity_features = [
    "total_clicks",
    "clicks_per_active_day",
    "engagement_change",
    "weekly_click_std"
]

sensitivity_week_cols = [
    "week1_clicks",
    "week2_clicks",
    "week3_clicks",
    "week4_clicks"
]

replace_features = (
    sensitivity_features
    + sensitivity_week_cols
)

dedup_model_df = (
    model_df
    .drop(columns=replace_features)
    .merge(
        dedup_click_features[
            sensitivity_keys + replace_features
        ],
        on=sensitivity_keys,
        how="left",
        validate="one_to_one",
        sort=False
    )
)

dedup_model_df[replace_features] = (
    dedup_model_df[replace_features]
    .fillna(0)
)

dedup_model_df = dedup_model_df[
    model_df.columns
].copy()

assert dedup_model_df.shape == model_df.shape

assert (
    dedup_model_df["total_clicks"].sum()
    == dedup_early_clicks
)

assert (
    dedup_model_df[
        sensitivity_features
    ].isna().sum().sum() == 0
)

assert (
    dedup_model_df["total_clicks"]
    <= model_df["total_clicks"].to_numpy()
).all()

assert np.array_equal(
    dedup_model_df["withdrawal"].to_numpy(),
    model_df["withdrawal"].to_numpy()
)



# Step 13.25: Preserve the original
# training and testing populations

def match_sensitivity_population(
    reference_df,
    updated_df
):

    matched = (
        reference_df[sensitivity_keys]
        .merge(
            updated_df,
            on=sensitivity_keys,
            how="left",
            validate="one_to_one",
            sort=False,
            indicator=True
        )
    )

    assert matched["_merge"].eq("both").all()

    matched = matched.drop(columns="_merge")

    matched = matched[
        reference_df.columns
    ].copy()

    matched.index = reference_df.index

    return matched


dedup_train_df = match_sensitivity_population(
    train_df,
    dedup_model_df
)

dedup_test_df = match_sensitivity_population(
    test_df,
    dedup_model_df
)

X_train_dedup = (
    dedup_train_df[best_features].copy()
)

X_test_dedup = (
    dedup_test_df[best_features].copy()
)

y_train_dedup = (
    dedup_train_df["withdrawal"].copy()
)

y_test_dedup = (
    dedup_test_df["withdrawal"].copy()
)

assert len(dedup_train_df) == 16899
assert len(dedup_test_df) == 9010

assert y_train_dedup.equals(y_train)
assert y_test_dedup.equals(y_test)

assert set(
    dedup_train_df["id_student"]
).isdisjoint(
    set(dedup_test_df["id_student"])
)

unchanged_features = [
    feature
    for feature in best_features
    if feature not in sensitivity_features
]

for reference, updated in [
    (train_df, dedup_train_df),
    (test_df, dedup_test_df)
]:

    pd.testing.assert_frame_equal(
        reference[
            sensitivity_keys + [
                f for f in unchanged_features
                if f not in sensitivity_keys
            ]
        ],
        updated[
            sensitivity_keys + [
                f for f in unchanged_features
                if f not in sensitivity_keys
            ]
        ],
        check_dtype=False
    )

print("=" * 60)
print("SENSITIVITY DATASET VALIDATION")
print("=" * 60)

print("Training shape:", X_train_dedup.shape)
print("Testing shape:", X_test_dedup.shape)

print(
    "Training withdrawals:",
    y_train_dedup.sum()
)

print(
    "Testing withdrawals:",
    y_test_dedup.sum()
)

print(
    "Unchanged model features:",
    len(unchanged_features)
)

print("Student overlap: 0")
print("Dataset validation passed!")
import xgboost,sklearn
print('VERSION',pd.__version__,xgboost.__version__,sklearn.__version__)
outcomes=test_df.groupby('id_student').withdrawal.max()
assert len(outcomes)==8663 and outcomes.sum()==1629
print('random expectation',866*outcomes.mean())

def score(tr,te,seed):
    return clone(best_pipeline).set_params(model__random_state=seed).fit(tr[best_features],tr.withdrawal).predict_proba(te[best_features])[:,1]
def rank(te,scores):
    r=te[['id_student','code_module']].copy()
    r['Probability']=scores
    r['Tie_Breaker']=np.random.default_rng(42).random(len(te))
    r=r.sort_values(['Probability','Tie_Breaker'],ascending=[False,True]).drop_duplicates('id_student').set_index('id_student',drop=False)
    r['Enrollment_ID']=r.id_student
    r['actual']=te.groupby('id_student').withdrawal.max()
    return r
def metrics(r,q):
    sel=select_hybrid_top(r,len(r)//10,q)
    rec=r.actual.where(r.index.isin(sel.id_student),0).groupby(r.code_module).sum()/r.actual.groupby(r.code_module).sum()
    return dict(reserve=q,identified=sel.actual.sum(),gap=100*(rec.max()-rec.min()),slots=len(sel),students=len(r),withdrawals=r.actual.sum())
seeds=[42,*range(19)]
pred=np.array([score(train_df,test_df,s) for s in seeds])
def ids(a):return set(select_hybrid_top(rank(test_df,a),866,.25).id_student)
single=list(map(ids,pred))
teams=[ids(x.mean(axis=0)) for x in np.split(pred,4)]
def diff(lists):return [len(x-y) for x,y in combinations(lists,2)]
for name,lists in [('single',single),('five',teams)]:
    a=diff(lists)
    print(name,np.mean(a),min(a),max(a),flush=True)
    pd.DataFrame([(i,j,len(lists[i]-lists[j])) for i,j in combinations(range(len(lists)),2)],columns=['group_a','group_b','replacements']).to_csv(name+'.csv',index=False)
print('20',metrics(rank(test_df,pred.mean(axis=0)),.25))
# Retrospective temporal validation using the original single-seed model
val=train_df[train_df.code_presentation=='2014B']
early=train_df[train_df.code_presentation.isin(['2013B','2013J']) & ~train_df.id_student.isin(val.id_student)]
v=rank(val,score(early,val,42))
t=rank(test_df,pred[0])
grid=[0,.25,.50,.75,1.]
a=pd.DataFrame([metrics(v,q) for q in grid])
# minimize recall gap subject to matching or exceeding risk-only count
choice=a[a.identified>=a.identified.iloc[0]].sort_values(['gap','reserve']).iloc[0].reserve
print(a,choice)
b=pd.DataFrame([metrics(t,q) for q in dict.fromkeys([0,choice,.25])])
print(b)
a.to_csv('validation.csv',index=False)
b.to_csv('later.csv',index=False)
