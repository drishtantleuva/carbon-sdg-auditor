# Carbon Credit Social-Impact & SDG Auditor

**Two halves of my UTS master's research (Springer chapter, 2025) made interactive: a model that decomposes a carbon-credit project's social-impact index, and the GenAI prompt ladder that audits its UN SDG claims.**

**Live demo: https://drishtant-sdg-auditor.streamlit.app**

Built on the **real dataset of 161 voluntary carbon-credit projects** I worked on during my Master of Analytics (Research).

![Carbon Credit Social-Impact & SDG Auditor](docs/screenshot.png)

## What it shows

- **Social-impact decomposition** — an XGBoost model on a log-transformed Social-Impact index, with SHAP explaining what drives each project's score. The index is *constructed* (from SDG alignment, emission reduction and proxy variables), so the model decomposes it rather than predicting an external outcome — stated plainly in the app.
- **Honest evaluation** — with n=161 and a heavy-tailed target, the untransformed model overfits (5-fold CV R² went negative); a log transform (as in the original research) stabilises it to **CV R² ≈ 0.77**. Reported, not hidden.
- **GenAI SDG auditor** — the actual GPT-4 outputs from my research notebooks, showing a prompt ladder (zero-shot → one-shot → few-shot → chain-of-thought → contrastive chain-of-thought) mapping a project description to UN SDGs *with reasoning*. Cached, so the demo runs free.

## How it works

```
model.py  →  loads the research dataset, models the log-transformed
             Social-Impact index (XGBoost), computes SHAP decompositions
app.py    →  the interface + the cached SDG prompt-ladder outputs
```

## Data & provenance

161 voluntary carbon-credit projects processed during my UTS Master of Analytics (Research); underlying project facts are public registry data. The GenAI responses are real outputs captured from the research notebooks. This work underpins my Springer book chapter on verifying UN SDG claims in carbon-credit projects (2025).

## Run it locally

```bash
git clone https://github.com/drishtantleuva/carbon-sdg-auditor.git
cd carbon-sdg-auditor
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

macOS: XGBoost needs OpenMP — `brew install libomp`.

---

Built by **Drishtant Leuva** — Data Scientist · ESG, explainable ML & GenAI. From my UTS master's research.
[LinkedIn](https://www.linkedin.com/in/drishtant-leuva/) · drishtantl@gmail.com
