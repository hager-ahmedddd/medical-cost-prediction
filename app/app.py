"""Cost Compass - a personal medical-insurance cost advisor.

Instead of a generic dashboard, the app works around ONE person (the profile in
the sidebar) and answers four questions about them:
  1. What will my insurance probably cost?
  2. Why this price? (exact contribution of each factor, from the Ridge model)
  3. What if I change something? (scenarios + cost by age)
  4. What does the data say? (three short data stories)
plus a tab explaining how the model was built and chosen.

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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.predict import (RAW_COLUMNS, build_features, load_artifacts,  # noqa: E402
                         predict_charges)

MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
EXPECTED_COLUMNS = RAW_COLUMNS + ["charges"]
REGIONS = ["northeast", "northwest", "southeast", "southwest"]

ORANGE, BLUE, GREEN, RED, GREY = "#e8590c", "#2b6cb0", "#2f855a", "#c53030", "#a0968a"
BG = "#fffaf3"

st.set_page_config(page_title="Cost Compass", page_icon="🧭", layout="wide")

st.markdown(
    """
    <style>
    .hero {padding: 1.5rem 1.8rem; border-radius: 16px;
           background: linear-gradient(120deg, #f59e0b 0%, #e8590c 55%, #be185d 100%);}
    .hero h1 {margin: 0; font-size: 2rem; color: #ffffff;}
    .hero p {margin: .4rem 0 0 0; color: #fff7ed; font-size: 1.05rem;}
    .result {background: #ffffff; border-left: 8px solid #e8590c; border-radius: 12px;
             padding: 1.1rem 1.4rem; box-shadow: 0 2px 10px rgba(80,50,10,.10);}
    .result .label {color: #6b5b4b; font-size: .95rem;}
    .result .amount {color: #2b2118; font-size: 2.8rem; font-weight: 700; line-height: 1.1;}
    .result .sub {color: #6b5b4b; font-size: .95rem; margin-top: .3rem;}
    .stTabs [data-baseweb="tab-list"] {gap: 8px; border-bottom: none; flex-wrap: wrap;}
    .stTabs button[role="tab"] {background: #fdebd2; border: 1px solid #f3d0a4;
        border-radius: 999px; padding: .45rem 1.1rem;}
    .stTabs button[role="tab"] p {margin: 0; color: #2b2118;}
    .stTabs button[role="tab"][aria-selected="true"] {background: #e8590c; border-color: #e8590c;}
    .stTabs button[role="tab"][aria-selected="true"] p {color: #ffffff; font-weight: 600;}
    .stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] {display: none;}
    .profile {background: #ffffff; border: 1px dashed #e8590c; border-radius: 10px;
              padding: .55rem .9rem; color: #2b2118; margin-bottom: .8rem;}
    </style>
    """,
    unsafe_allow_html=True,
)

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#6b5b4b", "axes.labelcolor": "#2b2118",
    "xtick.color": "#2b2118", "ytick.color": "#2b2118", "text.color": "#2b2118",
})


# ----------------------------------------------------------------- helpers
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
            return None, "No insurance.csv found. You can upload it from the sidebar."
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


def bmi_category(bmi):
    if bmi < 18.5:
        return "underweight range"
    if bmi < 25:
        return "healthy range"
    if bmi < 30:
        return "overweight range"
    return "obese range (30+)"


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
    parts = X.iloc[0].values * np.ravel(model.coef_)
    grouped = {}
    for feat, val in zip(X.columns, parts):
        grouped[group_of(feat)] = grouped.get(group_of(feat), 0.0) + float(val)
    return float(np.ravel([model.intercept_])[0]), grouped


def ridge_error(after):
    """Typical test error (RMSE) of the final model, for the rough range."""
    if after is not None:
        rows = after[after["Model"].str.startswith("Ridge")]
        if len(rows):
            return float(rows.iloc[0]["Test RMSE"])
    return 3400.0


# ----------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("🧭 Your profile")
    st.caption("Change anything. Every tab updates instantly.")
    age = st.slider("Age", min_value=18, max_value=64, value=35)
    sex = st.radio("Sex", ["female", "male"], horizontal=True)
    bmi = st.slider("BMI", min_value=15.0, max_value=50.0, value=27.5, step=0.1)
    st.caption(f"BMI {bmi:.1f} is in the {bmi_category(bmi)}.")
    children = st.slider("Children covered", min_value=0, max_value=5, value=0)
    is_smoker = st.toggle("I smoke", value=False)
    region = st.selectbox("Region", REGIONS)
    with st.expander("Data & model"):
        uploaded = st.file_uploader("Upload insurance.csv (optional)", type=["csv"])
        if st.button("Reload data & model"):
            st.cache_data.clear()
            load_artifacts.cache_clear()
            st.rerun()
        label = model_label()
        if label:
            st.success(f"Model: {label}")
            path = MODELS_DIR / "best_model.joblib"
            if path.exists():
                st.caption("Saved: " + datetime.fromtimestamp(
                    path.stat().st_mtime).strftime("%Y-%m-%d %H:%M"))
        else:
            st.error("Model files not found in the 'models' folder.")

person = {"age": age, "sex": sex, "bmi": float(bmi), "children": int(children),
          "smoker": "yes" if is_smoker else "no", "region": region}

df, info = load_data(uploaded)
before = only_stage(load_report("results_before_tuning.csv"), "Before tuning")
after = only_stage(load_report("results_after_tuning.csv"), "After tuning")
cv = load_report("cv_results.csv")
rmse = ridge_error(after)

st.markdown(
    '<div class="hero"><h1>🧭 Cost Compass</h1>'
    "<p>What will your medical insurance cost, why, and what could change it?</p></div>",
    unsafe_allow_html=True,
)
st.write("")

try:
    estimate = predict_charges(person)
except FileNotFoundError as e:
    st.error(f"Model files not found in the 'models' folder: {e}")
    st.stop()
except ValueError as e:
    st.error(f"Invalid input: {e}")
    st.stop()

st.markdown(
    f'<div class="profile">Showing results for: <b>{age}</b> years · <b>{sex}</b> · '
    f'BMI <b>{bmi:.1f}</b> ({bmi_category(bmi)}) · <b>{children}</b> children · '
    f'<b>{"smoker" if is_smoker else "non-smoker"}</b> · <b>{region}</b>. '
    "Change them in the sidebar and every tab updates.</div>",
    unsafe_allow_html=True,
)

tab_est, tab_why, tab_if, tab_data, tab_model = st.tabs(
    ["💰 My estimate", "🔍 Why this price", "🔮 What if", "📊 Data stories", "⚙️ Under the hood"]
)

# ------------------------------------------------------------ 1. estimate
with tab_est:
    st.markdown(
        f'<div class="result"><div class="label">Estimated yearly insurance charges</div>'
        f'<div class="amount">${estimate:,.0f}</div>'
        f'<div class="sub">{age} years · BMI {bmi:.1f} ({bmi_category(bmi)}) · '
        f'{"smoker" if is_smoker else "non-smoker"} · {region}</div></div>',
        unsafe_allow_html=True,
    )
    st.write("")
    low, high = max(0.0, estimate - rmse), estimate + rmse
    c1, c2 = st.columns(2)
    c1.metric("Rough range", f"${low:,.0f} - ${high:,.0f}")
    c1.caption(f"Estimate ± the model's typical test error (about ${rmse:,.0f}). "
               "A rough guide only: the model can under-estimate unusually expensive cases.")
    if df is not None:
        peers = df[(df["smoker"] == person["smoker"])
                   & (df["age"].between(age - 5, age + 5))]
        if len(peers) >= 20:
            share = (peers["charges"] < estimate).mean() * 100
            c2.metric("Compared with similar people", f"{share:.0f}% pay less")
            c2.caption(f"Among {len(peers)} people in the data with your smoking "
                       "status and within 5 years of your age.")
        fig, ax = plt.subplots(figsize=(8, 3.4))
        ax.hist(df["charges"], bins=40, color="#f3d9b8", edgecolor="white")
        ax.axvspan(low, high, color=ORANGE, alpha=0.12)
        ax.axvline(estimate, color=ORANGE, linewidth=2.5, label="Your estimate")
        ax.set_xlabel("Yearly charges in the dataset")
        ax.set_ylabel("People")
        ax.set_title("Where your estimate falls among everyone in the data")
        ax.legend()
        show_fig(fig)
    else:
        st.info(info)

    with st.expander("Estimate many people at once (CSV)"):
        st.write("Upload a CSV with these columns: " + ", ".join(RAW_COLUMNS))
        batch = st.file_uploader("CSV file", type=["csv"], key="batch")
        if batch is not None:
            try:
                data = pd.read_csv(batch)
                data["predicted_charges"] = predict_charges(data[RAW_COLUMNS]).round(2)
            except Exception as e:  # show any problem to the user
                st.error(f"Could not predict for this file: {e}")
            else:
                st.dataframe(data)
                st.download_button("Download predictions", data=data.to_csv(index=False),
                                   file_name="predictions.csv", mime="text/csv")

# ------------------------------------------------------------- 2. why
with tab_why:
    st.subheader("Where does the number come from?")
    parts = contributions(person)
    if parts is None:
        st.info("This explanation needs a linear model (like Ridge). "
                "The saved model does not expose coefficients.")
    else:
        start, grouped = parts
        order = sorted(grouped, key=lambda k: abs(grouped[k]))
        vals = [grouped[k] for k in order]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(order, vals, color=[RED if v > 0 else GREEN for v in vals])
        ax.axvline(0, color="#6b5b4b", linewidth=0.8)
        for i, v in enumerate(vals):
            ax.text(v, i, f" {v:+,.0f}", va="center", ha="left" if v >= 0 else "right")
        ax.set_xlabel("Effect on the estimate ($ per year)")
        ax.set_title("What pushes your estimate up (red) or down (green)")
        show_fig(fig)

        top = max(grouped, key=lambda k: abs(grouped[k]))
        direction = "up" if grouped[top] > 0 else "down"
        st.markdown(
            f"**Biggest factor for you: {top}**, pushing the estimate {direction} by "
            f"about **${abs(grouped[top]):,.0f}**."
        )
        st.caption(
            f"The starting point is ${start:,.0f}: a reference person with average age, "
            "BMI and children, female, non-smoker, northeast, not obese. "
            f"Adding the effects above gives ${start + sum(vals):,.0f}, which is exactly "
            "the estimate. This split is exact because the final model is linear (Ridge)."
        )
        st.dataframe(pd.DataFrame({"Factor": order[::-1],
                                   "Effect ($)": [round(v) for v in vals[::-1]]}))

# ------------------------------------------------------------ 3. what if
with tab_if:
    st.subheader("What if something changed?")
    scenarios = {"Your profile": person}
    if is_smoker:
        scenarios["Quit smoking"] = {**person, "smoker": "no"}
    if bmi >= 30:
        scenarios["BMI just under 30"] = {**person, "bmi": 29.9}
    if is_smoker and bmi >= 30:
        scenarios["Both"] = {**person, "smoker": "no", "bmi": 29.9}

    if len(scenarios) == 1:
        st.info("You are already a non-smoker with BMI under 30, so there is nothing "
                "to compare here. The chart below shows how cost grows with age.")
    else:
        names = list(scenarios)
        values = [predict_charges(p) for p in scenarios.values()]
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.bar(names, values, color=[ORANGE] + [BLUE] * (len(names) - 1))
        for i, v in enumerate(values):
            ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom")
        ax.set_ylabel("Estimated yearly charges")
        ax.set_title("Estimated cost under each scenario")
        show_fig(fig)
        cols = st.columns(len(names) - 1)
        for col, name, v in zip(cols, names[1:], values[1:]):
            col.metric(name, f"${v:,.0f}", delta=f"{v - values[0]:+,.0f} per year",
                       delta_color="inverse")
        st.caption("These are differences the model learned from past data. They show "
                   "association, not a guarantee, and this is not medical or financial advice.")

    ages = np.arange(18, 65)
    curves = {"Your profile": predict_charges(
        pd.DataFrame([{**person, "age": int(a)} for a in ages]))}
    if is_smoker:
        curves["As a non-smoker"] = predict_charges(
            pd.DataFrame([{**person, "age": int(a), "smoker": "no"} for a in ages]))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    for (name, ys), color in zip(curves.items(), [ORANGE, BLUE]):
        ax.plot(ages, ys, label=name, color=color, linewidth=2.5)
    ax.axvline(age, color=GREY, linestyle="--")
    ax.set_xlabel("Age")
    ax.set_ylabel("Estimated yearly charges")
    ax.set_title("How the estimate changes with age (other details unchanged)")
    ax.legend()
    show_fig(fig)

# ------------------------------------------------------------ 4. data stories
with tab_data:
    st.subheader("What the data says, with you on the map")
    if df is None:
        st.info(info)
    else:
        st.caption(f"Based on {len(df):,} people (duplicates removed). Source: {info}")
        my_group = "smokers" if is_smoker else "non-smokers"
        obese = bmi >= 30
        med = df.groupby("smoker")["charges"].median()

        st.markdown("#### 1. Smoking is the biggest divider")
        fig, ax = plt.subplots(figsize=(7, 3.6))
        groups = [df.loc[df["smoker"] == s_, "charges"] for s_ in ["no", "yes"]]
        bp = ax.boxplot(groups, patch_artist=True)
        for patch, color in zip(bp["boxes"], [BLUE, ORANGE]):
            patch.set_facecolor(color)
            patch.set_alpha(0.35)
        mine = bp["boxes"][1 if is_smoker else 0]
        mine.set_alpha(0.95)
        mine.set_linewidth(2.5)
        mine.set_edgecolor("#2b2118")
        ax.axhline(estimate, color=RED, linestyle="--", label=f"Your estimate (${estimate:,.0f})")
        ax.set_xticks([1, 2])
        ax.set_xticklabels(["non-smokers", "smokers"])
        ax.set_ylabel("Yearly charges")
        ax.legend()
        show_fig(fig)
        key = "yes" if is_smoker else "no"
        if key in med.index:
            st.caption(f"You are in the **{my_group}** group (outlined box). "
                       f"Their median charge is ${med[key]:,.0f}.")

        st.markdown("#### 2. Weight matters mostly for smokers")
        tmp = df.assign(obese=df["bmi"] >= 30)
        means = tmp.groupby(["smoker", "obese"])["charges"].mean()
        names, mine_idx = [], None
        for i, (s_, o_) in enumerate(means.index):
            me = (s_ == person["smoker"]) and (bool(o_) == obese)
            if me:
                mine_idx = i
            names.append(f"{'smoker' if s_ == 'yes' else 'non-smoker'}, "
                         f"BMI {'30+' if o_ else '<30'}" + (" (you)" if me else ""))
        fig, ax = plt.subplots(figsize=(7, 3.6))
        bars = ax.bar(names, means.values,
                      color=[BLUE if s_ == "no" else ORANGE for s_, _ in means.index],
                      alpha=0.35)
        if mine_idx is not None:
            bars[mine_idx].set_alpha(1)
            bars[mine_idx].set_edgecolor("#2b2118")
            bars[mine_idx].set_linewidth(2.5)
        for i, v in enumerate(means.values):
            ax.text(i, v, f"${v:,.0f}", ha="center", va="bottom")
        ax.set_ylabel("Mean charges")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right")
        show_fig(fig)
        if mine_idx is not None:
            st.caption(f"Your group's average is ${means.values[mine_idx]:,.0f}; "
                       f"your own estimate is ${estimate:,.0f}.")

        st.markdown("#### 3. Costs rise with age")
        fig, ax = plt.subplots(figsize=(7, 3.8))
        for s_, color in [("no", BLUE), ("yes", ORANGE)]:
            part = df[df["smoker"] == s_]
            near = part["age"].between(age - 5, age + 5) & (s_ == person["smoker"])
            ax.scatter(part.loc[~near, "age"], part.loc[~near, "charges"], s=10,
                       alpha=0.25, color=color)
            ax.scatter(part.loc[near, "age"], part.loc[near, "charges"], s=24, alpha=0.9,
                       color=color, edgecolors="#2b2118", linewidths=0.5,
                       label="people like you" if len(part.loc[near]) else None)
        ax.axvline(age, color=GREY, linestyle="--")
        ax.scatter([age], [estimate], marker="*", s=260, color=RED, zorder=5,
                   label="You (estimate)")
        ax.set_xlabel("Age")
        ax.set_ylabel("Yearly charges")
        ax.legend()
        show_fig(fig)
        st.caption("Outlined dots are people with your smoking status within 5 years of your age.")

# ------------------------------------------------------------ 5. under the hood
with tab_model:
    st.subheader("Your profile as the model sees it")
    st.caption("The model only understands numbers. Your inputs are turned into these "
               "values before every prediction.")
    feats = build_features(pd.DataFrame([person]))
    v1, v2 = st.columns(2)
    with v1:
        st.write("**Built from your inputs**")
        st.dataframe(pd.DataFrame({
            "feature": ["bmi_obese", "smoker_obese", "age_sq"],
            "value": [int(bmi >= 30), int(is_smoker and bmi >= 30), age ** 2]}))
    with v2:
        st.write("**Final model input (scaled / encoded)**")
        st.dataframe(feats.T.rename(columns={0: "value"}).round(3))

    st.subheader("How the model was built")
    st.markdown(
        """
1. **Cleaning**: removed duplicate rows, checked missing values and outliers.
2. **Extra features**: `bmi_obese`, `smoker_obese` and `age_sq`.
3. **Preprocessing**: one-hot encoding, scaling, stratified 80/20 split.
4. **Models**: five baselines, then tuning with `RandomizedSearchCV` and 5-fold cross-validation.
5. **Choice**: the final model was picked by cross-validation, **not** by the test set.
"""
    )
    if before is None or after is None:
        st.warning("Result files not found in the 'reports' folder.")
    else:
        b = before.assign(key=before["Model"].map(short_name)).set_index("key")
        a = after.assign(key=after["Model"].map(short_name)).set_index("key")
        keys = [k for k in b.index if k in a.index]
        x, w = np.arange(len(keys)), 0.38
        g1, g2 = st.columns(2)
        with g1:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.bar(x - w / 2, [b.loc[k, "Test RMSE"] for k in keys], w, color=GREY,
                   label="Before tuning")
            ax.bar(x + w / 2, [a.loc[k, "Test RMSE"] for k in keys], w, color=ORANGE,
                   label="After tuning")
            ax.set_xticks(x)
            ax.set_xticklabels(keys, rotation=25, ha="right")
            ax.set_ylabel("Test RMSE (lower is better)")
            ax.legend()
            show_fig(fig)
        with g2:
            fig, ax = plt.subplots(figsize=(6, 3.8))
            ax.bar(x - w / 2, [b.loc[k, "Train R2"] - b.loc[k, "Test R2"] for k in keys],
                   w, color=GREY, label="Before tuning")
            ax.bar(x + w / 2, [a.loc[k, "Train R2"] - a.loc[k, "Test R2"] for k in keys],
                   w, color=ORANGE, label="After tuning")
            ax.axhline(0, color="#6b5b4b", linewidth=0.8)
            ax.set_xticks(x)
            ax.set_xticklabels(keys, rotation=25, ha="right")
            ax.set_ylabel("Train R² minus Test R²")
            ax.set_title("Overfitting gap")
            ax.legend()
            show_fig(fig)
        st.dataframe(after[["Model", "Train R2", "Test R2", "Test RMSE", "Test MAE"]].round(3))

    if cv is not None:
        mean_cols = [c for c in cv.columns if "mean" in c.lower()]
        std_cols = [c for c in cv.columns if "std" in c.lower()]
        if mean_cols and std_cols:
            cvs = cv.sort_values(mean_cols[0])
            fig, ax = plt.subplots(figsize=(7, 3.6))
            ax.bar(cvs["Model"], cvs[mean_cols[0]], yerr=cvs[std_cols[0]], capsize=5,
                   color=ORANGE, alpha=0.85)
            ax.set_ylabel("CV RMSE (mean ± std)")
            ax.set_title("Cross-validation used to choose the model")
            show_fig(fig)
        st.caption("The gaps between the top models are much smaller than the spread, "
                   "so they are practically equal. Ridge was chosen as the simplest "
                   "with the lowest cross-validation error.")
    st.warning("Limits: the data has no medical-history columns, so the model can "
               "under-estimate a few very expensive cases. Use it as a guide, not a quote.")

st.divider()
st.caption("Cost Compass · built with Streamlit · Ridge model trained on the Medical Cost dataset.")
