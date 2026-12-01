"""Cost Lab - medical insurance cost dashboard.

Pages: Home, Data Explorer, Model Lab, Predict.
The Predict page can score one person, several people typed into a table, or a
whole CSV. Every result gets a `y_predict` column.

Run from the project root:
    streamlit run app/app.py
"""
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import (RAW_COLUMNS, build_features, load_artifacts,  # noqa: E402
                         predict_charges)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPECTED_COLUMNS = RAW_COLUMNS + ["charges"]
REGIONS = ["northeast", "northwest", "southeast", "southwest"]

ACCENT, SOFT, ACCENT2, GOOD, GREY = "#ef4444", "#94a3b8", "#fb7185", "#34d399", "#8b8b99"
BG, PANEL, TEXT = "#0e0e12", "#1a1a22", "#f4f4f5"

st.set_page_config(page_title="Cost Lab", page_icon="💊", layout="wide")

st.markdown(
    """
    <style>
    .hero {padding: 1.5rem 1.8rem; border-radius: 16px; border: 1px solid #3f3f4a;
           background: linear-gradient(135deg, #1c1c24 0%, #3b0a14 55%, #7f1230 100%);}
    .hero h1 {margin: .5rem 0 0 0; font-size: 2rem; color: #ffffff;}
    .hero p {margin: .4rem 0 0 0; color: #f1f1f4;}
    .badge {display: inline-block; background: #2a1a20; color: #fca5a5; border-radius: 999px;
            padding: .15rem .75rem; font-size: .78rem; border: 1px solid #7f1d1d;}
    .card {background: #1a1a22; border: 1px solid #2f2f3a; border-radius: 12px;
           padding: 1rem 1.1rem; height: 100%;}
    .card b {color: #fca5a5;}
    .status {background: #1f1f28; border: 1px solid #3f3f4a; border-radius: 10px;
             padding: .6rem .8rem; color: #f1f1f4;}
    button[data-testid="stBaseButton-primary"], .stButton button[kind="primary"] {
        background: linear-gradient(90deg, #ef4444, #be123c); border: none;
        color: #ffffff; font-weight: 700;}
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#52525e", "axes.labelcolor": TEXT,
    "xtick.color": TEXT, "ytick.color": TEXT, "text.color": TEXT,
    "legend.facecolor": PANEL, "legend.edgecolor": "#3f3f4a",
})


# ----------------------------------------------------------------- helpers
def hero(badge, title, subtitle):
    st.markdown(
        f'<div class="hero"><span class="badge">{badge}</span>'
        f"<h1>{title}</h1><p>{subtitle}</p></div>",
        unsafe_allow_html=True,
    )
    st.write("")


def show_fig(fig):
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


@st.cache_data
def read_csv_cached(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def find_data_file():
    for p in [ROOT / "data" / "raw" / "insurance.csv",
              ROOT / "data" / "insurance.csv", ROOT / "insurance.csv"]:
        if p.exists():
            return p
    data_dir = ROOT / "data"
    if data_dir.exists():
        for p in data_dir.rglob("*.csv"):
            if "insurance" in p.name.lower() and "processed" not in str(p).lower():
                return p
    return None


def load_data(uploaded):
    """Return (DataFrame or None, source text or error message)."""
    if uploaded is not None:
        df, source = pd.read_csv(uploaded), f"uploaded file: {uploaded.name}"
    else:
        path = find_data_file()
        if path is None:
            return None, "No insurance.csv found. Upload it from the sidebar."
        df, source = read_csv_cached(str(path)), str(path.relative_to(ROOT))
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        return None, f"The file is missing these columns: {missing}"
    return df.drop_duplicates().reset_index(drop=True), source


def load_report(name):
    path = REPORTS_DIR / name
    return pd.read_csv(path) if path.exists() else None


def only_stage(df, stage):
    if df is not None and "Stage" in df.columns:
        return df[df["Stage"] == stage].reset_index(drop=True)
    return df


def short_name(name):
    return name.replace(" (tuned)", "").replace(" Regression", "")


def model_label():
    try:
        name = type(load_artifacts()["model"]).__name__
    except Exception:
        return None
    return "Ridge Regression" if name.startswith("Ridge") else name


def group_of(feature):
    if feature in ("age", "age_sq"):
        return "Age"
    if feature in ("bmi", "bmi_obese"):
        return "BMI"
    if feature in ("smoker_yes", "smoker_obese"):
        return "Smoking"
    if feature == "children":
        return "Children"
    if feature.startswith("sex_"):
        return "Sex"
    if feature.startswith("region_"):
        return "Region"
    return "Other"


def contributions(person):
    """Exact split of a Ridge prediction: intercept + one amount per factor."""
    model = load_artifacts()["model"]
    if not hasattr(model, "coef_"):
        return None
    X = build_features(pd.DataFrame([person]))
    grouped = {}
    for feat, val in zip(X.columns, X.iloc[0].values * np.ravel(model.coef_)):
        grouped[group_of(feat)] = grouped.get(group_of(feat), 0.0) + float(val)
    return float(np.ravel([model.intercept_])[0]), grouped


def final_model_row(after):
    if after is not None:
        rows = after[after["Model"].str.startswith("Ridge")]
        if len(rows):
            return rows.iloc[0]
    return None


# ----------------------------------------------------------------- sidebar
def sidebar():
    with st.sidebar:
        st.title("💊 Cost Lab")
        st.caption("Medical insurance cost dashboard")
        page = st.radio("Navigate", ["🏠 Home", "🔎 Data Explorer",
                                     "🧪 Model Lab", "🎯 Predict"])
        st.divider()
        uploaded = st.file_uploader("Upload insurance.csv (optional)", type=["csv"])
        st.caption("Columns: age, sex, bmi, children, smoker, region, charges")
        if st.button("Reload data & model"):
            st.cache_data.clear()
            load_artifacts.cache_clear()
            st.rerun()
        label = model_label()
        if label:
            path = MODELS_DIR / "best_model.joblib"
            saved = (datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                     if path.exists() else "")
            st.markdown(f'<div class="status"><b>Model:</b> {label}<br>'
                        f"<small>Saved: {saved}</small></div>", unsafe_allow_html=True)
        else:
            st.error("Model files not found in the 'models' folder.")
    return page, uploaded


# ------------------------------------------------------------------- Home
def page_home(df, info, after):
    hero("🏠 Home", "Medical insurance cost, explained",
         "Predict yearly charges from six simple details, and see what drives them.")
    row = final_model_row(after)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("People in the data", f"{len(df):,}" if df is not None else "n/a")
    c2.metric("Input features", len(RAW_COLUMNS))
    c3.metric("Test R²", f"{row['Test R2']:.3f}" if row is not None else "n/a")
    c4.metric("Test RMSE", f"${row['Test RMSE']:,.0f}" if row is not None else "n/a")
    if df is None:
        st.info(info)

    st.subheader("How it works")
    steps = [("1. Clean", "Remove duplicates, check missing values and outliers."),
             ("2. Engineer", "Add `bmi_obese`, `smoker_obese` and `age_sq`."),
             ("3. Model", "Train five models, tune them with cross-validation."),
             ("4. Choose", "Pick the final model by CV, never by the test set.")]
    for col, (title, text) in zip(st.columns(4), steps):
        col.markdown(f'<div class="card"><b>{title}</b><br>{text}</div>',
                     unsafe_allow_html=True)

    st.subheader("What we found")
    st.markdown(
        """
- **Smoking** is the strongest driver of charges, and it matters even more at a high BMI.
- **Age** raises charges, and the rise is curved, not a straight line.
- Sex, region and number of children have small effects.
- After tuning, Random Forest stopped overfitting. Ridge, Gradient Boosting and
  Random Forest are almost equal in cross-validation, so the simplest (Ridge) was chosen.
"""
    )
    st.warning("The data has no medical-history columns, so the model can under-estimate "
               "a few unusually expensive cases. Use the numbers as a guide, not a quote.")


# --------------------------------------------------------- Data Explorer
def page_explorer(df, info):
    hero("🔎 Data Explorer", "Look inside the data",
         "Filter by region and smoking status, then explore charges, BMI and age.")
    if df is None:
        st.error(info)
        return
    st.caption(f"Data source: {info}")

    f1, f2 = st.columns(2)
    regions = f1.multiselect("Region", REGIONS, default=REGIONS)
    smokers = f2.multiselect("Smoker", ["no", "yes"], default=["no", "yes"])
    fdf = df[df["region"].isin(regions) & df["smoker"].isin(smokers)]
    if fdf.empty:
        st.warning("No rows match the filters.")
        return
    st.write(f"Showing **{len(fdf):,}** of {len(df):,} people.")

    t1, t2, t3, t4 = st.tabs(["Data", "Distributions", "Smoking & BMI", "Correlations"])

    with t1:
        with st.expander("Show data"):
            st.dataframe(fdf)
        st.subheader("Summary statistics")
        st.dataframe(fdf.describe())

    with t2:
        feature = st.selectbox("Numeric feature", ["charges", "age", "bmi", "children"])
        bins = st.slider("Number of bins", min_value=5, max_value=50, value=20)
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.hist(fdf[feature], bins=bins, color=SOFT, edgecolor=BG)
        ax.set_xlabel(feature)
        ax.set_ylabel("Count")
        ax.set_title(f"Distribution of {feature}")
        show_fig(fig)

    with t3:
        a, b = st.columns(2)
        with a:
            labels = [s for s in ["no", "yes"] if (fdf["smoker"] == s).any()]
            fig, ax = plt.subplots(figsize=(5, 4))
            bp = ax.boxplot([fdf.loc[fdf["smoker"] == s, "charges"] for s in labels],
                            patch_artist=True)
            for patch, s in zip(bp["boxes"], labels):
                patch.set_facecolor(ACCENT if s == "yes" else SOFT)
                patch.set_alpha(0.7)
            for med in bp["medians"]:
                med.set_color("white")
            ax.set_xticks(range(1, len(labels) + 1))
            ax.set_xticklabels([f"smoker: {s}" for s in labels])
            ax.set_ylabel("charges")
            ax.set_title("Charges by smoking status")
            show_fig(fig)
        with b:
            means = fdf.assign(obese=fdf["bmi"] >= 30).groupby(["smoker", "obese"])["charges"].mean()
            names = [f"{'smoker' if s == 'yes' else 'non-smoker'}\nBMI {'30+' if o else '<30'}"
                     for s, o in means.index]
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.bar(names, means.values,
                   color=[ACCENT if s == "yes" else SOFT for s, _ in means.index])
            ax.set_ylabel("Mean charges")
            ax.set_title("Smoking x obesity")
            show_fig(fig)
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for s, color in [("no", SOFT), ("yes", ACCENT)]:
            part = fdf[fdf["smoker"] == s]
            ax.scatter(part["bmi"], part["charges"], s=14, alpha=0.65, color=color,
                       label=f"smoker: {s}")
        ax.axvline(30, linestyle="--", color=GREY)
        ax.set_xlabel("BMI")
        ax.set_ylabel("charges")
        ax.set_title("BMI vs charges (dashed line: BMI = 30)")
        ax.legend()
        show_fig(fig)

    with t4:
        cdf = fdf[["age", "bmi", "children", "charges"]].copy()
        cdf["smoker (yes=1)"] = (fdf["smoker"] == "yes").astype(int)
        corr = cdf.corr()
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr)))
        ax.set_yticks(range(len(corr)))
        ax.set_xticklabels(corr.columns, rotation=45, ha="right")
        ax.set_yticklabels(corr.columns)
        for i in range(len(corr)):
            for j in range(len(corr)):
                v = corr.values[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        color="black" if abs(v) < 0.5 else "white")
        fig.colorbar(im, ax=ax)
        ax.set_title("Correlation heatmap")
        show_fig(fig)


# ------------------------------------------------------------- Model Lab
def page_lab(before, after, cv):
    hero("🧪 Model Lab", "Compare the models",
         "Results saved from the modeling notebook, before and after tuning.")
    before, after = only_stage(before, "Before tuning"), only_stage(after, "After tuning")
    if before is None or after is None:
        st.error("Result files not found in the 'reports' folder.")
        return
    b = before.assign(key=before["Model"].map(short_name)).set_index("key")
    a = after.assign(key=after["Model"].map(short_name)).set_index("key")
    keys = [k for k in b.index if k in a.index]

    chosen = st.selectbox("Pick a model", keys)
    c1, c2, c3 = st.columns(3)
    c1.metric("Test R²", f"{a.loc[chosen, 'Test R2']:.3f}",
              delta=f"{a.loc[chosen, 'Test R2'] - b.loc[chosen, 'Test R2']:+.3f} vs before")
    c2.metric("Test RMSE", f"{a.loc[chosen, 'Test RMSE']:,.0f}",
              delta=f"{a.loc[chosen, 'Test RMSE'] - b.loc[chosen, 'Test RMSE']:+,.0f} vs before",
              delta_color="inverse")
    gap_b = b.loc[chosen, "Train R2"] - b.loc[chosen, "Test R2"]
    gap_a = a.loc[chosen, "Train R2"] - a.loc[chosen, "Test R2"]
    c3.metric("Train - Test R² gap", f"{gap_a:+.3f}", delta=f"{gap_a - gap_b:+.3f} vs before",
              delta_color="off")
    st.caption("A large positive gap (Train much higher than Test) means overfitting.")

    cols = ["Model", "Train R2", "Test R2", "Train RMSE", "Test RMSE", "Test MAE"]
    t1, t2 = st.tabs(["Before tuning", "After tuning"])
    with t1:
        st.dataframe(before[cols].round(3))
    with t2:
        st.dataframe(after[cols].round(3))

    x, w = np.arange(len(keys)), 0.38
    g1, g2 = st.columns(2)
    with g1:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(x - w / 2, [b.loc[k, "Test RMSE"] for k in keys], w, color=GREY, label="Before")
        ax.bar(x + w / 2, [a.loc[k, "Test RMSE"] for k in keys], w, color=ACCENT, label="After")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=30, ha="right")
        ax.set_ylabel("Test RMSE (lower is better)")
        ax.legend()
        show_fig(fig)
    with g2:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.bar(x - w / 2, [b.loc[k, "Train R2"] - b.loc[k, "Test R2"] for k in keys], w,
               color=GREY, label="Before")
        ax.bar(x + w / 2, [a.loc[k, "Train R2"] - a.loc[k, "Test R2"] for k in keys], w,
               color=ACCENT, label="After")
        ax.axhline(0, color=TEXT, linewidth=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=30, ha="right")
        ax.set_ylabel("Train R² - Test R²")
        ax.set_title("Overfitting gap")
        ax.legend()
        show_fig(fig)

    st.subheader("Cross-validation (used to choose the final model)")
    if cv is None:
        st.info("cv_results.csv not found in the 'reports' folder.")
        return
    mean_cols = [c for c in cv.columns if "mean" in c.lower()]
    std_cols = [c for c in cv.columns if "std" in c.lower()]
    if mean_cols and std_cols:
        cvs = cv.sort_values(mean_cols[0])
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(cvs["Model"], cvs[mean_cols[0]], yerr=cvs[std_cols[0]], capsize=5,
               color=SOFT, error_kw={"ecolor": TEXT})
        ax.set_ylabel("CV RMSE (mean ± std)")
        show_fig(fig)
    st.dataframe(cv.round(1))
    st.caption("The gaps between the top models are much smaller than the spread, so they "
               "are practically equal. Ridge was chosen as the simplest with the lowest CV error.")


# --------------------------------------------------------------- Predict
def page_predict():
    hero("🎯 Predict", "Estimate medical insurance charges",
         "Score one person, several people in a table, or a whole CSV. "
         "Every result gets a `y_predict` column.")
    t_one, t_many, t_csv = st.tabs(["One person", "Several people", "Upload CSV"])

    # ---- one person
    with t_one:
        c1, c2 = st.columns(2)
        age = c1.slider("Age", min_value=18, max_value=64, value=35)
        sex = c2.selectbox("Sex", ["female", "male"])
        bmi = c1.number_input("BMI", min_value=10.0, max_value=60.0, value=27.5, step=0.1)
        smoker = c2.selectbox("Smoker", ["no", "yes"])
        children = c1.number_input("Number of children", min_value=0, max_value=10,
                                   value=0, step=1)
        region = c2.selectbox("Region", REGIONS)
        if st.button("Predict insurance charges", type="primary", key="one"):
            person = {"age": age, "sex": sex, "bmi": float(bmi),
                      "children": int(children), "smoker": smoker, "region": region}
            try:
                result = predict_charges(person)
                as_non = predict_charges({**person, "smoker": "no"})
                as_yes = predict_charges({**person, "smoker": "yes"})
                parts = contributions(person)
            except FileNotFoundError as e:
                st.error(f"Model files not found in the 'models' folder: {e}")
            except ValueError as e:
                st.error(f"Invalid input: {e}")
            else:
                m1, m2, m3 = st.columns(3)
                m1.metric("y_predict (yearly charges)", f"${result:,.0f}")
                m2.metric("Same person, non-smoker", f"${as_non:,.0f}")
                m3.metric("Same person, smoker", f"${as_yes:,.0f}")
                st.dataframe(pd.DataFrame([{**person, "y_predict": round(result, 2)}]))
                if parts is not None:
                    start, grouped = parts
                    order = sorted(grouped, key=lambda k: abs(grouped[k]))
                    vals = [grouped[k] for k in order]
                    fig, ax = plt.subplots(figsize=(7, 3.6))
                    ax.barh(order, vals, color=[ACCENT if v > 0 else GOOD for v in vals])
                    ax.axvline(0, color=GREY, linewidth=0.8)
                    for i, v in enumerate(vals):
                        ax.text(v, i, f" {v:+,.0f}", va="center",
                                ha="left" if v >= 0 else "right")
                    ax.set_xlabel("Effect on y_predict ($ per year)")
                    ax.set_title("Why this price: what pushes it up (red) or down (green)")
                    show_fig(fig)
                    st.caption(f"Starting point ${start:,.0f} (a reference person) plus the "
                               f"effects above equals the estimate. Typical test error is "
                               "about $3,400.")

    # ---- several people
    with t_many:
        st.write("Edit the table, add rows with the **+** at the bottom, then press the button.")
        start = pd.DataFrame({
            "age": [25, 40, 55], "sex": ["female", "male", "male"],
            "bmi": [22.0, 32.5, 29.0], "children": [0, 2, 1],
            "smoker": ["no", "yes", "no"], "region": ["northeast", "southeast", "southwest"]})
        edited = st.data_editor(
            start, num_rows="dynamic", key="people",
            column_config={
                "age": st.column_config.NumberColumn("age", min_value=18, max_value=64, step=1),
                "sex": st.column_config.SelectboxColumn("sex", options=["female", "male"]),
                "bmi": st.column_config.NumberColumn("bmi", min_value=10.0, max_value=60.0,
                                                     step=0.1),
                "children": st.column_config.NumberColumn("children", min_value=0,
                                                          max_value=10, step=1),
                "smoker": st.column_config.SelectboxColumn("smoker", options=["no", "yes"]),
                "region": st.column_config.SelectboxColumn("region", options=REGIONS),
            })
        if st.button("Predict for all rows", type="primary", key="many"):
            rows = edited.dropna(subset=RAW_COLUMNS).copy()
            skipped = len(edited) - len(rows)
            if skipped:
                st.warning(f"{skipped} incomplete row(s) were skipped.")
            if rows.empty:
                st.info("Add at least one complete row.")
            else:
                try:
                    rows["y_predict"] = predict_charges(rows[RAW_COLUMNS]).round(2)
                except ValueError as e:
                    st.error(f"Invalid input: {e}")
                else:
                    rows = rows.reset_index(drop=True)
                    st.dataframe(rows)
                    fig, ax = plt.subplots(figsize=(7, 3.4))
                    ax.bar([f"#{i + 1}" for i in rows.index], rows["y_predict"],
                           color=[ACCENT if s == "yes" else SOFT for s in rows["smoker"]])
                    ax.set_ylabel("y_predict")
                    ax.set_title("Predicted charges per row (red = smoker)")
                    show_fig(fig)
                    st.download_button("Download table with y_predict",
                                       data=rows.to_csv(index=False),
                                       file_name="predictions.csv", mime="text/csv")

    # ---- CSV
    with t_csv:
        st.write("Upload a CSV with the columns: " + ", ".join(RAW_COLUMNS))
        file = st.file_uploader("Upload a CSV to predict", type=["csv"], key="csv")
        if file is not None:
            try:
                data = pd.read_csv(file)
                data["y_predict"] = predict_charges(data[RAW_COLUMNS]).round(2)
            except Exception as e:  # show any problem to the user
                st.error(f"Could not predict for this file: {e}")
            else:
                st.dataframe(data)
                if "charges" in data.columns:
                    m1, m2 = st.columns(2)
                    m1.metric("R² against the real charges",
                              f"{r2_score(data['charges'], data['y_predict']):.3f}")
                    m2.metric("Mean absolute error",
                              f"${mean_absolute_error(data['charges'], data['y_predict']):,.0f}")
                    fig, ax = plt.subplots(figsize=(5.5, 5))
                    ax.scatter(data["charges"], data["y_predict"], s=12, alpha=0.6, color=SOFT)
                    lim = [0, max(data["charges"].max(), data["y_predict"].max())]
                    ax.plot(lim, lim, "--", color=ACCENT)
                    ax.set_xlabel("Real charges")
                    ax.set_ylabel("y_predict")
                    ax.set_title("Real vs y_predict")
                    show_fig(fig)
                    st.caption("Part of this data was used to train the model, so this "
                               "score is a little optimistic. The honest score is the test set.")
                st.download_button("Download predictions", data=data.to_csv(index=False),
                                   file_name="predictions.csv", mime="text/csv")


# -------------------------------------------------------------------- main
page, uploaded = sidebar()
df, info = load_data(uploaded)
before = load_report("results_before_tuning.csv")
after = load_report("results_after_tuning.csv")
cv = load_report("cv_results.csv")

if page.endswith("Home"):
    page_home(df, info, only_stage(after, "After tuning"))
elif page.endswith("Data Explorer"):
    page_explorer(df, info)
elif page.endswith("Model Lab"):
    page_lab(before, after, cv)
else:
    page_predict()

st.divider()
st.caption("Cost Lab · built with Streamlit · Ridge model trained on the Medical Cost dataset.")
