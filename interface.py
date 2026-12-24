"""Presentation helpers for the Streamlit app. All components work offline."""
from html import escape

from pathlib import Path
import streamlit as st

ICONS = [
    "M5 3h10l4 4v14H5z M14 3v5h5 M9 12h6 M9 16h4",
    "M3 7l9-4 9 4-9 4z M3 12l9 4 9-4 M3 17l9 4 9-4",
    "M6 4h12v17H6z M9 2h6v4H9z M9 11l2 2 4-4 M9 17h6",
    "M4 20V10h3v10z M11 20V4h3v16z M18 20v-7h3v7z",
    "M3 6a9 3 0 1 0 18 0a9 3 0 1 0-18 0 M3 6v12a9 3 0 0 0 18 0V6 M3 12a9 3 0 0 0 18 0",
]

def setup():
    css = Path(__file__).with_name("interface.css").read_text(encoding="utf-8-sig")
    for i, path in enumerate(ICONS, 1):
        svg = f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='1.7' stroke-linejoin='round' stroke-linecap='round'><path d='{path}'/></svg>"
        css += f"""[data-testid=stSidebar] [role=radiogroup] label:nth-of-type({i})::before{{mask:url("data:image/svg+xml,{svg}") center/contain no-repeat}}"""
    st.markdown(f"<style>{css}</style>",unsafe_allow_html=True)
    st.sidebar.markdown('<div class="brand">EduDiff</div><div class="subbrand">试题难度分析</div>',unsafe_allow_html=True)

# Original pen-and-ink desk vignette. Inline paths keep it available offline.
DESK = """<svg class="desk" aria-hidden="true" viewBox="0 0 340 104" fill="none" stroke="#294e40" stroke-width="1.65" stroke-linecap="round" stroke-linejoin="round">
<ellipse cx="174" cy="90" rx="144" ry="6" fill="#e9eadd" stroke="none"/>
<path d="M6 90h24m6 0h271m8 0h17M51 94h32m133 1h54" stroke-width="1.1"/>
<g transform="translate(23 0)">
<path d="M52 81Q43 55 17 42M42 67Q39 47 44 33M48 74Q30 64 10 66"/>
<path fill="#91ac88" d="M36 58Q15 61 9 38Q28 39 36 58ZM42 53Q31 36 46 24Q53 40 42 53ZM31 66Q20 52 1 62Q14 76 31 66Z"/>
<path fill="#376750" d="M48 72Q42 54 61 45Q64 61 48 72ZM47 75Q34 67 19 79Q36 84 47 75Z"/>
<path stroke-width="1" d="M16 44l20 14m6-6 3-20M9 64l21 2"/>
</g>
<g transform="translate(222 0)">
<path d="M8 75h75q-5 6 0 13H8q-7-6 0-13" fill="#fff9e7"/>
<path d="M85 74H9Q0 81 9 89h77" stroke="#245240" stroke-width="4"/>
<path d="M16 79h57m-46 4h51" stroke-width=".8" stroke="#9b9d7f"/>
<path fill="#ebae52" d="M1 60h73q9 6 0 13H1z"/>
<path d="M8 61v11m4-11v11m51-11v11m4-11v11M26 66h21" stroke-width="1.2"/>
<g class="steam" stroke="#94a899"><path d="M35 26c-11-10 8-10 0-21M46 24c-5-6 6-9 2-14"/></g>
<path d="M60 39q20-6 15 7-3 7-17 7v-5q13 0 12-6l-9 2" fill="#fffdf6"/>
<path d="M21 34q2 25 13 25h15q10 0 13-25Z" fill="#d99058"/>
<ellipse cx="41.5" cy="34" rx="20.5" ry="4.7" fill="#fff6e1"/>
<path d="M26 36q15-6 31 0-14 5-31 0" fill="#604630" stroke="none"/>
<path d="M27 41q1 8 5 11" stroke="#ffdaa7" stroke-width="3"/>
</g>
<path d="M58 84l20-37 74 19 65-20 22 38-81 6q-8 7-16 0Z" fill="#235b48"/>
<path d="M63 82l17-37q40-2 72 14 28-16 63-15l18 38q-37-2-77 6h-10q-36-8-83-6Z" fill="#eae3ca"/>
<path d="M67 78q51-3 83 10 33-14 80-10m-161-4q46-4 81 12 37-15 78-12" stroke-width="1"/>
<path d="M150 85Q121 65 72 71L91 32q37-3 61 20 26-24 58-20l15 39q-44-4-75 14Z" fill="#fffdf4"/>
<path d="M152 52l-2 33M91 32l-8 8-4 13m131-21 6 8 4 16"/>
<g stroke-width="1.3" stroke="#748678">
<path d="M96 42q26 0 43 13M94 48q27 0 44 13M91 54q19-1 32 5M88 61q28-1 47 10"/>
<path d="M165 56q18-14 38-14m-39 21q21-15 40-15m-38 20q18-12 29-12m-23 15q17-9 37-10"/>
</g>
<path d="M94 48q27 0 44 13" stroke="#eec362" stroke-width="5" opacity=".6"/>
<path d="M180 71l7 26 5-6 7 3-8-26Z" fill="#c66e45"/>
<g class="pencil" transform="rotate(-29 137 32)">
<path d="M101 32l14-5h65v10h-65Z" fill="#f0bd56"/>
<path d="M101 32l14-5-2 5 2 5Z" fill="#fff1d6"/>
<path d="M101 32l6-2v4Z" fill="#234934"/>
<path d="M115 32h54m0-5v10m4-10v10"/>
<path d="M174 27h8q4 5 0 10h-8Z" fill="#db855e"/>
</g></svg>""".replace("\n","")

def heading(title,subtitle):
    st.markdown(f'<div class="heading"><div><h1>{title}</h1><span>{subtitle}</span></div>{DESK}</div>',unsafe_allow_html=True)

def gauge(score, name, number, level):
    pct = min(100,max(0,100*score))
    scale = ["0", "25%", "50%", "75%", "100%"] if name == "预计错误率" else ["0", "0.25", "0.50", "0.75", "1"]
    ticks = "".join(f"<span>{t}</span>" for t in scale)
    st.markdown(f"""<div class="reading"><div>{name}<strong>{number}</strong></div><div>预测等级<strong>{escape(level)}</strong></div></div><div class="ruler"><div style="width:{pct}%"></div><i style="left:{pct}%"></i></div><div class="scale">{ticks}</div>""", unsafe_allow_html=True)

def probabilities(names, probs):
    bars = "".join(f'<div class="prob"><span>{escape(str(n))}</span><div><i style="width:{float(v)*100:.2f}%"></i></div><b>{float(v):.1%}</b></div>' for n,v in zip(names,probs))
    st.markdown(f'<div class="probs">{bars}</div>',unsafe_allow_html=True)

def metrics(items):
    cells = "".join(f'<div><small>{escape(str(k))}</small><strong>{escape(str(v))}</strong></div>' for k,v in items)
    st.markdown(f'<div class="stats">{cells}</div>',unsafe_allow_html=True)

