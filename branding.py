"""Visual identity for the Carbon Social-Impact & SDG Auditor.

Design language: a research notebook made presentable. Deep green-charcoal, a
Lora serif for headings, emerald and amber accents — academic but alive, fitting
work drawn from a published master's thesis.
"""

import streamlit as st

BG = "#0d1411"
PANEL = "#15201b"
INK = "#e7efe9"
MUTED = "#8ea399"
EMERALD = "#1e6f52"
AMBER = "#e8a33d"
LINE = "#26342c"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Lora:ital,wght@0,500;0,600;0,700;1,500&family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="st-"], [data-testid="stMarkdownContainer"] {
  font-family: 'Inter', -apple-system, sans-serif;
}
[data-testid="stAppViewContainer"] { background: #0d1411; }

h1 { font-family: 'Lora', Georgia, serif !important; font-weight: 700 !important;
     font-size: 2.4rem !important; letter-spacing: -0.01em; color: #f1f7f3 !important; }
h2, h3 { font-family: 'Lora', Georgia, serif !important; font-weight: 600 !important; color: #eaf2ed !important; }

[data-testid="stMetric"] {
  background: #15201b; border: 1px solid #26342c; border-left: 3px solid #1e6f52;
  border-radius: 8px; padding: 14px 18px;
}
[data-testid="stMetricLabel"] { color: #8ea399 !important; }
[data-testid="stMetricValue"] { font-family: 'Lora', serif !important; color: #f1f7f3 !important; }

[data-testid="stSidebar"] { background: #0b120f; border-right: 1px solid #1e2a23; }
[data-testid="stTabs"] button[role="tab"] { font-weight: 600; color: #8ea399; }
[data-testid="stTabs"] button[role="tab"][aria-selected="true"] { color: #1e6f52; }
[data-testid="stIconMaterial"] { font-family: 'Material Symbols Rounded' !important; }
div[data-testid="stExpander"] { border: 1px solid #26342c; border-radius: 8px; background: #111a15; }
.stButton button { border-radius: 8px; border: 1px solid #2c3d33; background: #15201b; color: #c4d4cb; }
.stButton button:hover { border-color: #1e6f52; color: #fff; }

.eyebrow { text-transform: uppercase; letter-spacing: 0.2em; font-size: 0.72rem; color: #e8a33d; font-weight: 600; }
.masthead-rule { height: 2px; width: 56px; background: #1e6f52; margin: 6px 0 4px; }

.dl-step { background: #15201b; border: 1px solid #26342c; border-radius: 8px; padding: 18px; height: 100%; }
.dl-step b { color: #1e6f52; font-family: 'Lora', serif; }
.dl-step .n { font-family: 'Lora', serif; font-weight: 700; color: #e8a33d; font-size: 1.5rem; }

/* SDG prompt-ladder card */
.sdg-card { background: #111a15; border: 1px solid #26342c; border-radius: 8px; padding: 16px 18px; margin: 8px 0; }
.sdg-card .tech { font-family: 'Lora', serif; font-weight: 600; color: #e8a33d; font-size: 1.05rem; }
.sdg-card .resp { color: #cfded5; font-size: 0.92rem; line-height: 1.55; margin-top: 6px; white-space: pre-wrap; }
a { color: #e8a33d; }
table { font-size: 0.9rem; }
</style>
"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def eyebrow(text: str):
    st.markdown(f'<p class="eyebrow">{text}</p><div class="masthead-rule"></div>', unsafe_allow_html=True)


def step(n, title, body):
    st.markdown(
        f'<div class="dl-step"><span class="n">{n:02d}</span><br/>'
        f'<b>{title}</b><br/><span style="color:#9ab0a4;font-size:0.92rem">{body}</span></div>',
        unsafe_allow_html=True,
    )


def sdg_card(technique: str, response: str):
    st.markdown(
        f'<div class="sdg-card"><div class="tech">{technique}</div>'
        f'<div class="resp">{response}</div></div>',
        unsafe_allow_html=True,
    )


def darken(fig):
    import matplotlib.colors as mcolors
    import matplotlib.pyplot as plt
    fig.patch.set_facecolor(PANEL)
    for ax in fig.axes:
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=INK, labelcolor=INK)
        for sp in ax.spines.values():
            sp.set_color(LINE)
        ax.xaxis.label.set_color(INK); ax.yaxis.label.set_color(INK); ax.title.set_color(INK)
    for t in fig.findobj(plt.Text):
        try:
            r, g, b = mcolors.to_rgb(t.get_color())
            if 0.299*r + 0.587*g + 0.114*b < 0.82:
                t.set_color(INK)
        except (ValueError, TypeError):
            pass
    return fig


def footer(repo: str):
    st.divider()
    st.markdown(
        f'<p style="color:#7d9389;font-size:0.85rem">Built by '
        f'<a href="https://drishtantleuva.github.io" target="_blank">'
        f'<b style="font-family:\'Fraunces\',Georgia,serif">Drishtant Leuva</b></a> '
        f'— Data Scientist · from my UTS master\'s research &amp; Springer chapter &nbsp;·&nbsp; '
        f'<a href="https://github.com/drishtantleuva/{repo}" target="_blank">Source on GitHub</a> '
        f'&nbsp;·&nbsp; <a href="https://www.linkedin.com/in/drishtant-leuva/" target="_blank">LinkedIn</a></p>',
        unsafe_allow_html=True,
    )
