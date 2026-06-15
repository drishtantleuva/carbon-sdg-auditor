"""Carbon Credit Social-Impact & SDG Auditor.

Built directly on Drishtant Leuva's UTS master's research (Springer chapter on
verifying UN SDG claims in carbon-credit projects). Two halves of that work:
a model that decomposes a project's social-impact index, and the GenAI prompt
ladder that maps project descriptions to UN SDGs.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import shap
import streamlit as st

import branding
from model import SDG_COLS, SDG_NAMES, score, train_model

st.set_page_config(page_title="Carbon Social-Impact & SDG Auditor",
                   page_icon=":material/insights:", layout="wide")
branding.inject()


@st.cache_resource(show_spinner="Training on the research dataset…")
def boot():
    return train_model()


@st.cache_data
def examples():
    raw = json.loads((Path(__file__).parent / "data" / "sdg_examples.json").read_text())
    relabel = {
        "Example 1": "Zero-shot prompt",
        "Example 3 - One shot Prompt": "One-shot prompt",
        "Example : Few Shot": "Few-shot prompt",
        "Example 5 : Chain of Thoughts": "Chain-of-thought",
        "Example 5 : Contrastive Chain of Thoughts": "Contrastive chain-of-thought",
    }
    for e in raw:
        e["label"] = relabel.get(e["technique"], e["technique"])
    return raw


ART = boot()
M = ART["metrics"]
df = ART["df"]

branding.eyebrow("ESG · Explainable ML + GenAI · From Published Research")
st.title("Carbon Credit Social-Impact & SDG Auditor")
st.markdown(
    "<p style='color:#b9cabf;margin-top:-6px;font-size:1.04rem'>From my UTS master's research "
    "(Springer, 2025): quantifying the social impact of carbon-credit projects, and auditing "
    "their UN SDG claims with GenAI. Built on the real dataset of 161 projects I worked on.</p>",
    unsafe_allow_html=True,
)

t_model, t_sdg, t_how = st.tabs(
    ["Social-impact decomposition", "SDG auditor (GenAI)", "How it works & the research"]
)

# ============ TAB 1: model ============
with t_model:
    c1, c2, c3 = st.columns(3)
    c1.metric("Projects", f"{M['n']}")
    c2.metric("Hold-out R²", f"{M['r2_holdout']:.2f}")
    c3.metric("5-fold CV R²", f"{M['r2_cv']:.2f} ± {M['r2_cv_std']:.2f}")

    left, right = st.columns([2, 3], gap="large")
    with left:
        labels = [f"#{i} · {r.region_name} · {r.Scale}" for i, r in df.iterrows()]
        pick = st.selectbox("Inspect a project from the dataset", range(len(df)),
                            format_func=lambda i: labels[i])
        rowdict = df.iloc[pick].to_dict()
        res = score(ART, rowdict)
        pred_idx = float(np.expm1(res["pred"]))
        actual = float(df.iloc[pick]["Social_Impact"])
        st.metric("Modelled social-impact index", f"{pred_idx:.2f}",
                  f"actual {actual:.2f}")
        active = [SDG_NAMES[int(c.split('_')[1])] for c in SDG_COLS if df.iloc[pick][c] == 1]
        st.markdown("**UN SDGs this project claims:** " +
                    (", ".join(active) if active else "none recorded"))
        st.caption(f"Annual emission reduction: {df.iloc[pick]['Annual Emission Reduction']:,.0f} · "
                   f"est. jobs: {int(df.iloc[pick]['Estimated Job Count'])}")

    with right:
        st.subheader("What drives this project's index")
        fig, _ = plt.subplots()
        shap.plots.waterfall(res["explanation"], max_display=11, show=False)
        st.pyplot(branding.darken(plt.gcf()), use_container_width=True)
        plt.close("all")

# ============ TAB 2: SDG auditor ============
with t_sdg:
    st.subheader("Mapping a project to UN SDGs — the prompt ladder")
    st.markdown(
        "The research tested a ladder of prompting strategies to make GPT-4 map a "
        "carbon-credit project description to the UN Sustainable Development Goals it "
        "supports — and, crucially, to *reason* about why. These are the **actual model "
        "outputs** from my research notebooks (cached here, so the demo runs free)."
    )
    st.info("**Worked example — the Rimba Raya Biodiversity Reserve** (Indonesia): "
            "preserving 64,000 hectares of tropical peat-swamp forest to prevent "
            "deforestation and conversion to palm-oil estates.")
    for e in examples():
        with st.expander(e["label"], expanded=(e["label"] == "Contrastive chain-of-thought")):
            branding.sdg_card(e["label"], e["response"])
    st.caption("Progression zero-shot → one-shot → few-shot → chain-of-thought → "
               "contrastive chain-of-thought: each step adds structure that makes the "
               "SDG mapping more grounded and auditable.")

# ============ TAB 3: how it works ============
with t_how:
    st.subheader("From registry data to an auditable impact picture")
    cc = st.columns(4, gap="medium")
    with cc[0]:
        branding.step(1, "Process registry data",
                      "Carbon-registry project records merged with UN SDG data and "
                      "HDI/region tables; SDG claims parsed into 17 binary flags.")
    with cc[1]:
        branding.step(2, "Engineer an impact index",
                      "An SDG Alignment Score, country & methodology factors, job-count "
                      "and emission-reduction proxies compose the Social-Impact index.")
    with cc[2]:
        branding.step(3, "Model & decompose",
                      "XGBoost on a log-transformed target; SHAP shows what drives each "
                      "project's index rather than treating the model as a black box.")
    with cc[3]:
        branding.step(4, "Audit SDG claims",
                      "GPT-4 with a chain-of-thought prompt ladder maps project text to "
                      "SDGs with explicit reasoning — the verification half of the work.")

    st.write("")
    st.subheader("Honest caveats")
    with st.expander("Social-Impact is a constructed index, not a measured outcome", expanded=True):
        st.markdown(
            "The target was *built* in the research from SDG alignment, emission "
            "reduction and proxy variables. So the model **decomposes** that index — it "
            "shows what the index is made of — rather than predicting an external truth. "
            "High in-sample fit partly reflects that internal structure."
        )
    with st.expander("Small, heavy-tailed dataset — generalisation is limited"):
        st.markdown(
            f"With **n = {M['n']}** projects and a heavy-tailed target, an untransformed "
            "model overfits badly (5-fold CV R² went negative). A log transform — used in "
            f"the original research — stabilises it to a CV R² of **{M['r2_cv']:.2f} ± "
            f"{M['r2_cv_std']:.2f}**. Honest, not heroic: this is a research dataset, not a "
            "production scorecard."
        )
    with st.expander("Provenance & reproducibility"):
        st.markdown(
            "Dataset: 161 voluntary carbon-credit projects processed during my UTS Master "
            "of Analytics (Research); underlying project facts are public registry data. "
            "The GenAI outputs are real responses captured from the research notebooks."
        )

    st.write("")
    st.subheader("Read the code")
    st.markdown(
        "| Module | Responsibility |\n|---|---|\n"
        "| [`model.py`](https://github.com/drishtantleuva/carbon-sdg-auditor/blob/main/model.py) | Loads the research dataset, models the log-transformed Social-Impact index, computes SHAP decompositions |\n"
        "| [`app.py`](https://github.com/drishtantleuva/carbon-sdg-auditor/blob/main/app.py) | The interface, and the cached SDG prompt-ladder outputs |\n"
    )

branding.footer("carbon-sdg-auditor")
