import streamlit as st 
import pandas as pd 
import numpy as np 
import os 
import joblib 
import matplotlib .pyplot as plt 
import seaborn as sns 
from sklearn .metrics import mean_absolute_error ,mean_squared_error ,r2_score 


st .set_page_config (
page_title ="Student Performance Predictor ",
page_icon ="🎓",
layout ="wide",
initial_sidebar_state ="expanded"
)


st .markdown ("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700;800&family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');

    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Outfit', sans-serif;
    }

    
    div[data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 50% 0%, #111827 0%, #070a12 100%) !important;
    }

    
    section[data-testid="stSidebar"], div[data-testid="stSidebar"] {
        background-color: #090d16 !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.05) !important;
    }

    section[data-testid="stSidebar"] div[data-testid="stSidebarUserContent"] {
        background-color: #090d16 !important;
    }

    
    .sidebar-logo-container {
        display: inline-flex;
        justify-content: center;
        align-items: center;
        width: 72px;
        height: 72px;
        border-radius: 16px;
        background: rgba(255, 255, 255, 0.02);
        border: 1px solid rgba(255, 255, 255, 0.04);
        margin-bottom: 5px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .sidebar-logo-svg {
        width: 42px;
        height: 42px;
        stroke: #94A3B8;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
    }
    .sidebar-logo-container:hover {
        background: rgba(139, 92, 246, 0.08);
        border-color: rgba(139, 92, 246, 0.35);
        transform: scale(1.06) rotate(-3deg);
        box-shadow: 0 8px 20px rgba(139, 92, 246, 0.15);
    }
    .sidebar-logo-container:hover .sidebar-logo-svg {
        stroke: #C084FC;
        filter: drop-shadow(0 0 8px rgba(192, 132, 252, 0.6));
    }

    
    .block-container, [data-testid="stAppViewBlockContainer"] {
        padding-top: 2.5rem !important;
        padding-bottom: 2.5rem !important;
        padding-left: 3.5rem !important;
        padding-right: 3.5rem !important;
        max-width: 1240px !important;
        margin: 0 auto !important;
    }

    @media (max-width: 768px) {
        .block-container, [data-testid="stAppViewBlockContainer"] {
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
            padding-top: 1.5rem !important;
        }
    }

    
    [data-testid="stVerticalBlock"] {
        gap: 1.2rem !important;
    }
    [data-testid="stHorizontalBlock"] {
        gap: 1.2rem !important;
    }

    
    h1, h2, h3, h4, h5, h6 {
        margin-top: 0.6rem !important;
        margin-bottom: 0.6rem !important;
        padding-top: 0px !important;
        padding-bottom: 0px !important;
        color: #F8FAFC !important;
    }
    
    p {
        margin-top: 0.2rem !important;
        margin-bottom: 0.4rem !important;
        color: #94A3B8 !important;
    }

    
    .header-title {
        background: linear-gradient(135deg, #C084FC 0%, #8B5CF6 50%, #14B8A6 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 2.8rem;
        font-weight: 800;
        margin-bottom: 6px;
        letter-spacing: -0.02em;
    }
    
    
    .glass-card {
        background: rgba(17, 24, 39, 0.55);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border-radius: 12px;
        border: 1px solid rgba(255, 255, 255, 0.05);
        padding: 20px 24px;
        margin-bottom: 16px;
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        box-shadow: 0 4px 24px rgba(0, 0, 0, 0.25);
    }
    .glass-card:hover {
        transform: translateY(-2px);
        border-color: rgba(99, 102, 241, 0.35);
        box-shadow: 0 10px 25px -5px rgba(139, 92, 246, 0.12), 0 0 15px -3px rgba(20, 184, 166, 0.12);
    }
    
    
    .pro-metric-value {
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(135deg, #F8FAFC 0%, #CBD5E1 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        line-height: 1.1;
    }
    .pro-metric-label {
        font-size: 0.75rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
        margin-bottom: 6px;
    }
    
    
    .status-pill {
        display: inline-flex;
        align-items: center;
        padding: 4px 12px;
        border-radius: 9999px;
        font-size: 0.75rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .status-pass {
        background-color: rgba(20, 184, 166, 0.12);
        color: #14B8A6;
        border: 1px solid rgba(20, 184, 166, 0.25);
    }
    .status-fail {
        background-color: rgba(244, 63, 94, 0.12);
        color: #FB7185;
        border: 1px solid rgba(244, 63, 94, 0.25);
    }
    
    
    .comp-table {
        width: 100%;
        border-collapse: collapse;
        margin-top: 12px;
        margin-bottom: 12px;
    }
    .comp-table th {
        color: #94A3B8;
        font-size: 0.78rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        border-bottom: 1.5px solid rgba(255, 255, 255, 0.08);
        padding: 10px 16px !important;
    }
    .comp-table td {
        border-bottom: 1px solid rgba(255, 255, 255, 0.05);
        font-size: 0.88rem;
        padding: 10px 16px !important;
        color: #E2E8F0;
    }

    
    .comp-table th:first-child,
    .comp-table td:first-child {
        text-align: left !important;
        padding-left: 12px !important;
        width: 40% !important;
    }
    .comp-table th:not(:first-child),
    .comp-table td:not(:first-child) {
        text-align: right !important;
        padding-right: 28px !important;
        width: 20% !important;
    }
    
    .val-better {
        color: #14B8A6;
        font-weight: 600;
    }
    .val-worse {
        color: #FB7185;
        font-weight: 600;
    }
    .val-neutral {
        color: #CBD5E1;
    }
    
    
    div[data-testid="stForm"] {
        background: rgba(17, 24, 39, 0.4);
        border: 1px solid rgba(255, 255, 255, 0.05);
        border-radius: 12px;
        padding: 20px 24px !important;
    }

    
    div[data-testid="stSlider"] {
        margin-bottom: -6px !important;
        padding-bottom: 0px !important;
    }

    
    div[data-testid="stRadio"] > label {
        display: none !important;
    }
    div[data-testid="stRadio"] [role="radiogroup"] {
        display: flex;
        flex-direction: column;
        gap: 8px;
        padding-top: 10px;
    }
    
    
    div[data-testid="stRadio"] label[data-baseweb="radio"] > div:first-child {
        display: none !important;
    }
    div[data-testid="stRadio"] [role="radiogroup"] input[type="radio"],
    div[data-testid="stRadio"] [role="radiogroup"] div[data-testid="stRadioButtonOuter"] {
        display: none !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] > label {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        box-sizing: border-box !important;
        padding: 12px 16px !important;
        background: rgba(255, 255, 255, 0.02) !important;
        border: 1px solid rgba(255, 255, 255, 0.04) !important;
        border-radius: 8px !important;
        cursor: pointer !important;
        transition: all 0.25s cubic-bezier(0.4, 0, 0.2, 1) !important;
        box-shadow: none !important;
    }
    
    
    div[data-testid="stRadio"] [role="radiogroup"] > label div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stRadio"] [role="radiogroup"] > label div[data-testid="stMarkdownContainer"] span,
    div[data-testid="stRadio"] [role="radiogroup"] > label div[data-testid="stMarkdownContainer"] {
        color: #94A3B8 !important;
        font-weight: 500 !important;
        font-size: 0.92rem !important;
        transition: color 0.25s ease !important;
        margin: 0 !important;
        padding: 0 !important;
    }
    
    
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover {
        background: rgba(139, 92, 246, 0.12) !important;
        border-color: rgba(139, 92, 246, 0.4) !important;
        transform: translateX(6px) !important;
        box-shadow: 0 4px 12px rgba(139, 92, 246, 0.1) !important;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover div[data-testid="stMarkdownContainer"] span,
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover div[data-testid="stMarkdownContainer"] {
        color: #F8FAFC !important;
    }
    
    
    div[data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"],
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) {
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.22) 0%, rgba(20, 184, 166, 0.08) 100%) !important;
        border-color: rgba(139, 92, 246, 0.6) !important;
        box-shadow: 0 4px 15px rgba(139, 92, 246, 0.15) !important;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"] div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"] div[data-testid="stMarkdownContainer"] span,
    div[data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"] div[data-testid="stMarkdownContainer"],
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) div[data-testid="stMarkdownContainer"] p,
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) div[data-testid="stMarkdownContainer"] span,
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked) div[data-testid="stMarkdownContainer"] {
        color: #F8FAFC !important;
        font-weight: 600 !important;
    }
    
    div[data-testid="stRadio"] [role="radiogroup"] [data-testid="stMarkdownContainer"] {
        padding-left: 0px !important;
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label::before {
        content: "";
        display: inline-block;
        width: 18px;
        height: 18px;
        margin-right: 12px;
        background-size: contain;
        background-repeat: no-repeat;
        background-position: center;
        transition: all 0.25s ease;
        opacity: 0.65;
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:hover::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:has(input:checked)::before {
        opacity: 1;
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2394A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect><rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>');
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1)[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(1):has(input:checked)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%238B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"></rect><rect x="14" y="3" width="7" height="7"></rect><rect x="14" y="14" width="7" height="7"></rect><rect x="3" y="14" width="7" height="7"></rect></svg>');
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2394A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.34 18.66a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.21 1.21 0 0 0 1.72 0L21.64 5.36a1.21 1.21 0 0 0 0-1.72Z"></path><path d="m14 7 3 3"></path><path d="M5 6v1M19 17v1M20 8l-1 1M4 15l-1 1M10 2l1 1M14 20l-1 1"></path></svg>');
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2)[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(2):has(input:checked)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%238B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m21.64 3.64-1.28-1.28a1.21 1.21 0 0 0-1.72 0L2.34 18.66a1.21 1.21 0 0 0 0 1.72l1.28 1.28a1.21 1.21 0 0 0 1.72 0L21.64 5.36a1.21 1.21 0 0 0 0-1.72Z"></path><path d="m14 7 3 3"></path><path d="M5 6v1M19 17v1M20 8l-1 1M4 15l-1 1M10 2l1 1M14 20l-1 1"></path></svg>');
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2394A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>');
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3)[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(3):has(input:checked)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%238B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="11" cy="11" r="8"></circle><line x1="21" y1="21" x2="16.65" y2="16.65"></line></svg>');
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(4)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2394A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>');
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(4)[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(4):has(input:checked)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%238B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"></line><line x1="12" y1="20" x2="12" y2="4"></line><line x1="6" y1="20" x2="6" y2="14"></line></svg>');
    }

    
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(5)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%2394A3B8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"></line><line x1="4" y1="10" x2="4" y2="3"></line><line x1="12" y1="21" x2="12" y2="12"></line><line x1="12" y1="8" x2="12" y2="3"></line><line x1="20" y1="21" x2="20" y2="16"></line><line x1="20" y1="12" x2="20" y2="3"></line><line x1="1" y1="14" x2="7" y2="14"></line><line x1="9" y1="8" x2="15" y2="8"></line><line x1="17" y1="16" x2="23" y2="16"></line></svg>');
    }
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(5)[data-checked="true"]::before,
    div[data-testid="stRadio"] [role="radiogroup"] > label:nth-child(5):has(input:checked)::before {
        background-image: url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke="%238B5CF6" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"></line><line x1="4" y1="10" x2="4" y2="3"></line><line x1="12" y1="21" x2="12" y2="12"></line><line x1="12" y1="8" x2="12" y2="3"></line><line x1="20" y1="21" x2="20" y2="16"></line><line x1="20" y1="12" x2="20" y2="3"></line><line x1="1" y1="14" x2="7" y2="14"></line><line x1="9" y1="8" x2="15" y2="8"></line><line x1="17" y1="16" x2="23" y2="16"></line></svg>');
    }
</style>""",unsafe_allow_html =True )


def clean_html (html_str ):
    return "".join (line .strip ()for line in html_str .split ("\n"))


def set_plot_style ():
    plt .style .use ('dark_background')
    plt .rcParams ['figure.facecolor']='#070a12'
    plt .rcParams ['axes.facecolor']='#111827'
    plt .rcParams ['grid.color']='#1f2937'
    plt .rcParams ['text.color']='#F8FAFC'
    plt .rcParams ['axes.labelcolor']='#F8FAFC'
    plt .rcParams ['xtick.color']='#CBD5E1'
    plt .rcParams ['ytick.color']='#CBD5E1'
    plt .rcParams ['axes.edgecolor']='#374151'
    plt .rcParams ['font.family']='sans-serif'


def render_gauge_html (score ,category ):
    dash_array =439.8 

    dash_offset =dash_array *(1 -score /100.0 )


    if score >85 :
        color ="#00D176"
        bg_color ="rgba(20, 184, 166, 0.08)"
    elif score >=75 and score < 85:
        color ="#5B00C3"
        bg_color ="rgba(139, 92, 246, 0.08)"
    elif score >=60 and score < 75:
        color ="#D6A800"
        bg_color ="rgba(245, 158, 11, 0.08)"
    else :
        color ="#CE2E38"
        bg_color ="rgba(251, 113, 133, 0.08)"

    gauge_html =f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; margin: 15px 0;">
        <div style="position: relative; width: 190px; height: 190px;">
            <svg width="190" height="190" viewBox="0 0 190 190">
                <circle cx="95" cy="95" r="70" stroke="rgba(255, 255, 255, 0.03)" stroke-width="10" fill="transparent" />
                <circle cx="95" cy="95" r="70" stroke="{color}" stroke-width="10" fill="transparent"
                        stroke-dasharray="{dash_array}" stroke-dashoffset="{dash_offset}" stroke-linecap="round"
                        transform="rotate(-90 95 95)" style="transition: stroke-dashoffset 1.2s cubic-bezier(0.4, 0, 0.2, 1);" />
            </svg>
            <div style="position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%); text-align: center;">
                <span style="font-size: 2.8rem; font-weight: 800; color: #F8FAFC; font-family: 'Outfit', sans-serif; letter-spacing: -0.04em;">{score:.1f}</span>
                <br/>
                <span style="font-size: 0.65rem; color: #64748B; font-weight: 700; text-transform: uppercase; letter-spacing: 0.1em;">Final Score</span>
            </div>
        </div>
        <div style="margin-top: 15px; padding: 6px 16px; border-radius: 9999px; font-size: 0.8rem; font-weight: 800; text-transform: uppercase; letter-spacing: 0.06em; background-color: {bg_color}; color: {color}; border: 1px solid {color}33;">
            Category: {category}
        </div>
    </div>
    """
    return clean_html (gauge_html )


@st .cache_data 
def load_data ():
    dataset_path =os .path .join (os .path .dirname (os .path .abspath (__file__ )),'dataset.csv')
    if os .path .exists (dataset_path ):
        return pd .read_csv (dataset_path )
    return None 


def load_model ():
    model_path =os .path .join (os .path .dirname (os .path .abspath (__file__ )),'model.pkl')
    if os .path .exists (model_path ):
        try :
            return joblib .load (model_path )
        except Exception as e :
            st .error (f"Error loading model: {e}")
            return None 
    return None 


df =load_data ()
model =load_model ()


st .sidebar .markdown (
"""
    <div style="text-align: center; padding: 15px 0 10px 0;">
        <div class="sidebar-logo-container">
            <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" class="sidebar-logo-svg">
                <path d="M22 10v6M2 10l10-5 10 5-10 5z"></path>
                <path d="M6 12v5c0 2 2 3 6 3s6-1 6-3v-5"></path>
            </svg>
        </div>
    </div>
    """,
unsafe_allow_html =True 
)
st .sidebar .markdown ("<h2 style='text-align: center; font-weight: 800; font-family: Outfit; letter-spacing: -0.02em; background: linear-gradient(135deg, #C084FC 0%, #8B5CF6 100%); -webkit-background-clip: text; -webkit-text-fill-color: transparent; margin-bottom: 0px;'>Performance Predictor</h2>",unsafe_allow_html =True )
st .sidebar .markdown ("<p style='text-align: center; color: #64748B; font-size: 0.85rem; font-weight: 500; line-height: 1.3; margin-top: 4px; margin-bottom: 15px;'>Predict final grades and identify target goal factors.</p>",unsafe_allow_html =True )
st .sidebar .markdown ("<hr style='margin: 10px 0; border-color: rgba(255,255,255,0.05);'/>",unsafe_allow_html =True )


page =st .sidebar .radio (
"Navigation Menu",
[
"Overview",
"Prediction Simulator",
"Data Explorer",
"Visualizations",
"Model Analytics"
]
)

st .sidebar .markdown ("<hr style='margin: 15px 0; border-color: rgba(255,255,255,0.05);'/>",unsafe_allow_html =True )


if df is not None :
    avg_study =float (df ['Study_Hours'].mean ())
    avg_attendance =float (df ['Attendance_Percentage'].mean ())
    avg_assignments =float (df ['Assignments_Completed'].mean ())
    avg_prev =float (df ['Previous_Exam_Score'].mean ())
    avg_final =float (df ['Final_Score'].mean ())


if page =="Overview":
    st .markdown ('<h1 class="header-title">Student Performance Dashboard</h1>',unsafe_allow_html =True )
    st .write (
    "Analyze class trends and forecast academic metrics using a predictive Random Forest Model."
    )

    if df is not None :
        total_students =len (df )
        pass_75_count =(df ['Final_Score']>=75 ).sum ()
        pass_75_rate =(pass_75_count /total_students )*100 


        col1 ,col2 ,col3 ,col4 =st .columns (4 )

        with col1 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #8B5CF6; background: linear-gradient(180deg, rgba(139, 92, 246, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Total Student Pool</div>'
            f'<div class="pro-metric-value">{total_students:,}</div>'
            f'</div>',
            unsafe_allow_html =True 
            )

        with col2 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #C084FC; background: linear-gradient(180deg, rgba(192, 132, 252, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Avg Weekly Study</div>'
            f'<div class="pro-metric-value">{avg_study:.1f} hrs</div>'
            f'</div>',
            unsafe_allow_html =True 
            )

        with col3 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #14B8A6; background: linear-gradient(180deg, rgba(20, 184, 166, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Avg Attendance</div>'
            f'<div class="pro-metric-value">{avg_attendance:.1f}%</div>'
            f'</div>',
            unsafe_allow_html =True 
            )

        with col4 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #10B981; background: linear-gradient(180deg, rgba(16, 185, 129, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Goal Completion Rate (>=75)</div>'
            f'<div class="pro-metric-value" style="color: #10B981;">{pass_75_rate:.1f}%</div>'
            f'</div>',
            unsafe_allow_html =True 
            )

        st .write ("---")


        st .subheader ("Class Grade Category Distribution")

        categories =pd .cut (
        df ['Final_Score'],
        bins =[0 ,60 ,75 ,85 ,100 ],
        labels =['Needs Improvement (<60)','Average (60-75)','Good (75-85)','Excellent (>85)']
        )
        cat_counts =categories .value_counts ().reindex (['Excellent (>85)','Good (75-85)','Average (60-75)','Needs Improvement (<60)'])

        c1 ,c2 ,c3 ,c4 =st .columns (4 )
        with c1 :
            st .metric ("Excellent (>85)",f"{cat_counts.iloc[0]} students",f"{cat_counts.iloc[0]/total_students*100:.1f}% of pool")
        with c2 :
            st .metric ("Good (75-85)",f"{cat_counts.iloc[1]} students",f"{cat_counts.iloc[1]/total_students*100:.1f}% of pool")
        with c3 :
            st .metric ("Average (60-75)",f"{cat_counts.iloc[2]} students",f"{cat_counts.iloc[2]/total_students*100:.1f}% of pool")
        with c4 :
            st .metric ("Needs Improvement (<60)",f"{cat_counts.iloc[3]} students",f"-{cat_counts.iloc[3]/total_students*100:.1f}% of pool",delta_color ="inverse")


        st .markdown (
        """
            <div class="glass-card" style="margin-top: 25px; border-left: 6px solid #6C63FF; background: rgba(108, 99, 255, 0.04);">
                <span style="font-weight: 700; color: #818CF8; font-size: 1.1rem; display: flex; align-items: center; gap: 8px; margin-bottom: 6px;">
                    <svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#818CF8" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A5 5 0 0 0 8 8c0 1.3.5 2.6 1.5 3.5.8.8 1.3 1.5 1.5 2.5"></path><path d="M9 18h6"></path><path d="M10 22h4"></path></svg>
                    <span>Predictive Intelligence Context</span>
                </span>
                Our algorithm measures a student's final exam capability by correlating attendance, assignment completion frequency, 
                and weekly independent study focus. The baseline pass marks target of 75 acts as a pivotal grade milestone.
            </div>
            """,
        unsafe_allow_html =True 
        )
    else :
        st .markdown (clean_html ("""
        <div class="glass-card" style="border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.04); display: flex; align-items: center; gap: 12px; padding: 14px 20px;">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
            <div style="color: #FBBF24; font-size: 0.9rem; font-weight: 500;">Dataset file not found! Please run the training script <code>train_model.py</code> first to generate the dataset.</div>
        </div>
        """),unsafe_allow_html =True )


elif page =="Data Explorer":
    st .markdown ('<h1 class="header-title">Interactive Data Explorer</h1>',unsafe_allow_html =True )
    st .write ("Browse, query, and download records from the underlying dataset pool.")

    if df is not None :
        col1 ,col2 ,col3 =st .columns ([1 ,1 ,1 ])

        with col1 :
            study_max =float (df ['Study_Hours'].max ())
            study_range =st .slider ("Filter Study Hours (Weekly)",0.0 ,study_max ,(0.0 ,study_max ))
        with col2 :
            attendance_max =float (df ['Attendance_Percentage'].max ())
            attendance_range =st .slider ("Filter Attendance %",0.0 ,100.0 ,(0.0 ,100.0 ))
        with col3 :
            assign_max =int (df ['Assignments_Completed'].max ())
            assign_range =st .slider ("Filter Completed Assignments",0 ,assign_max ,(0 ,assign_max ))


        filtered_df =df [
        (df ['Study_Hours']>=study_range [0 ])&(df ['Study_Hours']<=study_range [1 ])&
        (df ['Attendance_Percentage']>=attendance_range [0 ])&(df ['Attendance_Percentage']<=attendance_range [1 ])&
        (df ['Assignments_Completed']>=assign_range [0 ])&(df ['Assignments_Completed']<=assign_range [1 ])
        ]

        st .write (f"Matches found: **{len(filtered_df)}** of **{len(df)}** total student profiles.")
        st .dataframe (filtered_df ,use_container_width =True )


        csv =filtered_df .to_csv (index =False ).encode ('utf-8')
        st .download_button (
        label ="Download Filtered Data (CSV)",
        data =csv ,
        file_name ="filtered_student_data.csv",
        mime ="text/csv"
        )

        st .markdown ("### Descriptive Group Statistics")
        st .dataframe (filtered_df .describe ().T ,use_container_width =True )
    else :
        st .markdown (clean_html ("""
        <div class="glass-card" style="border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.04); display: flex; align-items: center; gap: 12px; padding: 14px 20px;">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
            <div style="color: #FBBF24; font-size: 0.9rem; font-weight: 500;">Dataset file not found! Run <code>train_model.py</code> to create the dataset.</div>
        </div>
        """),unsafe_allow_html =True )


elif page =="Visualizations":
    st .markdown ('<h1 class="header-title">Data Visualizations</h1>',unsafe_allow_html =True )
    st .write ("Generate interactive analytical plots and inspect correlations.")

    if df is not None :
        set_plot_style ()

        tab_static ,tab_dynamic =st .tabs (["Standard Distribution Plots","Interactive Scatter Plotter"])

        with tab_static :
            col1 ,col2 =st .columns (2 )
            with col1 :
                st .subheader ("Final Exam Scores Distribution")
                fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))

                sns .histplot (df ['Final_Score'],bins =15 ,kde =True ,color ='#6C63FF',edgecolor =(1 ,1 ,1 ,0.15 ),alpha =0.8 ,ax =ax )
                avg_score =df ['Final_Score'].mean ()
                ax .axvline (avg_score ,color ='#F59E0B',linestyle ='-.',linewidth =2 ,label =f'Class Average ({avg_score:.1f})')
                ax .axvline (75 ,color ='#14B8A6',linestyle ='--',linewidth =2.5 ,label ='Pass Target (75.0)')
                ax .set_xlabel ("Final Score",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .set_ylabel ("Student Count",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .tick_params (colors ='#94A3B8',labelsize =9 )
                ax .grid (True ,linestyle =':',alpha =0.15 ,color ='#94A3B8')
                ax .legend (facecolor ='#111827',edgecolor =(1 ,1 ,1 ,0.1 ),labelcolor ='#F8FAFC',fontsize =8.5 ,loc ='upper left')
                for spine in ax .spines .values ():
                    spine .set_edgecolor ((1 ,1 ,1 ,0.08 ))
                plt .tight_layout ()
                st .pyplot (fig )

            with col2 :
                st .subheader ("Attendance Densities")
                fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))
                sns .histplot (df ['Attendance_Percentage'],bins =15 ,kde =True ,color ='#0D9488',edgecolor =(1 ,1 ,1 ,0.15 ),alpha =0.8 ,ax =ax )
                avg_attend =df ['Attendance_Percentage'].mean ()
                ax .axvline (avg_attend ,color ='#F59E0B',linestyle ='-.',linewidth =2 ,label =f'Class Average ({avg_attend:.1f}%)')
                ax .set_xlabel ("Attendance Percentage (%)",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .set_ylabel ("Student Count",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .tick_params (colors ='#94A3B8',labelsize =9 )
                ax .grid (True ,linestyle =':',alpha =0.15 ,color ='#94A3B8')
                ax .legend (facecolor ='#111827',edgecolor =(1 ,1 ,1 ,0.1 ),labelcolor ='#F8FAFC',fontsize =8.5 ,loc ='upper left')
                for spine in ax .spines .values ():
                    spine .set_edgecolor ((1 ,1 ,1 ,0.08 ))
                plt .tight_layout ()
                st .pyplot (fig )

            col3 ,col4 =st .columns (2 )
            with col3 :
                st .subheader ("Academic Correlation Heatmap")
                fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))
                corr =df .corr ()
                clean_labels =[col .replace ('_',' ').title ()for col in corr .columns ]
                sns .heatmap (
                corr ,
                annot =True ,
                cmap ="coolwarm",
                fmt =".2f",
                vmin =-1 ,
                vmax =1 ,
                ax =ax ,
                cbar =True ,
                linewidths =1.0 ,
                linecolor ='#070a12',
                xticklabels =clean_labels ,
                yticklabels =clean_labels ,
                annot_kws ={"size":9 ,"weight":"bold"}
                )
                ax .tick_params (colors ='#CBD5E1',labelsize =8.5 )
                plt .xticks (rotation =20 ,ha ='right')
                plt .yticks (rotation =0 )
                plt .tight_layout ()
                st .pyplot (fig )

            with col4 :
                st .subheader ("Assignments Completed vs Final Score")
                fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))
                sns .boxplot (data =df ,x ='Assignments_Completed',y ='Final_Score',hue ='Assignments_Completed',palette ='mako',legend =False ,ax =ax ,linewidth =1.2 ,fliersize =3 )
                ax .set_xlabel ("Assignments Completed (Out of 10)",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .set_ylabel ("Final Score",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
                ax .tick_params (colors ='#94A3B8',labelsize =9 )
                ax .grid (True ,linestyle =':',alpha =0.15 ,color ='#94A3B8')
                for spine in ax .spines .values ():
                    spine .set_edgecolor ((1 ,1 ,1 ,0.08 ))
                plt .tight_layout ()
                st .pyplot (fig )

        with tab_dynamic :
            st .subheader ("Custom Bivariate Scatter Plotter")
            st .write ("Configure axes and color scales to visualize custom relationships in real-time.")

            c_x ,c_y ,c_col =st .columns (3 )
            with c_x :
                x_choice =st .selectbox ("X-Axis Variable",df .columns ,index =0 )
            with c_y :
                y_choice =st .selectbox ("Y-Axis Variable",df .columns ,index =4 )
            with c_col :
                col_choice =st .selectbox ("Color Mapping Variable",df .columns ,index =1 )

            fig ,ax =plt .subplots (figsize =(9.5 ,5.5 ))
            scatter =ax .scatter (
            df [x_choice ],
            df [y_choice ],
            c =df [col_choice ],
            cmap ='plasma',
            alpha =0.85 ,
            s =50 ,
            edgecolors =(1 ,1 ,1 ,0.1 ),
            linewidths =0.5 ,
            zorder =3 
            )
            ax .grid (True ,linestyle ='--',alpha =0.15 ,color ='#94A3B8',zorder =1 )
            ax .set_xlabel (x_choice .replace ('_',' ').title (),fontsize =11 ,fontweight ='bold',color ='#F8FAFC',labelpad =10 )
            ax .set_ylabel (y_choice .replace ('_',' ').title (),fontsize =11 ,fontweight ='bold',color ='#F8FAFC',labelpad =10 )
            ax .tick_params (colors ='#CBD5E1',labelsize =10 )

            try :
                x_vals =df [x_choice ].astype (float )
                y_vals =df [y_choice ].astype (float )
                mask =~np .isnan (x_vals )&~np .isnan (y_vals )
                m ,b =np .polyfit (x_vals [mask ],y_vals [mask ],1 )
                x_sorted =np .sort (x_vals [mask ])
                ax .plot (x_sorted ,m *x_sorted +b ,color ='#14B8A6',linestyle ='-',linewidth =2.5 ,label =f'Trend (Slope: {m:.2f})',zorder =4 )
                ax .legend (facecolor ='#111827',edgecolor =(1 ,1 ,1 ,0.1 ),labelcolor ='#F8FAFC',loc ='upper left')
            except Exception :
                pass 

            cbar =fig .colorbar (scatter ,ax =ax )
            cbar .set_label (col_choice .replace ('_',' ').title (),color ='#F8FAFC',fontsize =10 ,fontweight ='bold',labelpad =12 )
            cbar .ax .tick_params (colors ='#CBD5E1',labelsize =9 )

            for spine in ax .spines .values ():
                spine .set_edgecolor ((1.0 ,1.0 ,1.0 ,0.08 ))

            plt .tight_layout ()
            st .pyplot (fig )

    else :
        st .markdown (clean_html ("""
        <div class="glass-card" style="border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.04); display: flex; align-items: center; gap: 12px; padding: 14px 20px;">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
            <div style="color: #FBBF24; font-size: 0.9rem; font-weight: 500;">Dataset file not found! Run <code>train_model.py</code> first.</div>
        </div>
        """),unsafe_allow_html =True )


elif page =="Model Analytics":
    st .markdown ('<h1 class="header-title">Model Evaluation & Metrics</h1>',unsafe_allow_html =True )
    st .write ("Review regression performance metrics and mathematical model attributes.")

    if df is not None and model is not None :
        X =df .drop (columns =['Final_Score'])
        y =df ['Final_Score']


        from sklearn .model_selection import train_test_split 
        _ ,X_test ,_ ,y_test =train_test_split (X ,y ,test_size =0.2 ,random_state =42 )
        y_pred =model .predict (X_test )

        mae =mean_absolute_error (y_test ,y_pred )
        rmse =np .sqrt (mean_squared_error (y_test ,y_pred ))
        r2 =r2_score (y_test ,y_pred )


        m1 ,m2 ,m3 =st .columns (3 )
        with m1 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #FB7185; background: linear-gradient(180deg, rgba(251, 113, 133, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Mean Absolute Error (MAE)</div>'
            f'<div class="pro-metric-value">{mae:.4f}</div>'
            f'</div>',
            unsafe_allow_html =True 
            )
        with m2 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #F43F5E; background: linear-gradient(180deg, rgba(244, 63, 94, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">Root Mean Squared Error (RMSE)</div>'
            f'<div class="pro-metric-value">{rmse:.4f}</div>'
            f'</div>',
            unsafe_allow_html =True 
            )
        with m3 :
            st .markdown (
            f'<div class="glass-card" style="border-left: 4px solid #14B8A6; background: linear-gradient(180deg, rgba(20, 184, 166, 0.02) 0%, rgba(17, 24, 39, 0.55) 100%);">'
            f'<div class="pro-metric-label">R-squared (R² Variance Expl.)</div>'
            f'<div class="pro-metric-value" style="color: #14B8A6;">{r2*100:.2f}%</div>'
            f'</div>',
            unsafe_allow_html =True 
            )

        st .write ("---")
        set_plot_style ()
        col1 ,col2 =st .columns (2 )

        with col1 :
            st .subheader ("Feature Relative Importance")
            importances =model .feature_importances_ 
            forest_importances =pd .Series (importances ,index =X .columns ).sort_values (ascending =False )

            fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))
            clean_feat_names =[name .replace ('_',' ').title ()for name in forest_importances .index ]
            sns .barplot (x =forest_importances .values ,y =clean_feat_names ,hue =clean_feat_names ,palette ="mako",legend =False ,ax =ax )
            ax .set_xlabel ("Relative Importance Weight Score",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
            ax .tick_params (colors ='#94A3B8',labelsize =9 )
            ax .grid (True ,linestyle =':',alpha =0.15 ,color ='#94A3B8',axis ='x')
            for spine in ax .spines .values ():
                spine .set_edgecolor ((1 ,1 ,1 ,0.08 ))
            plt .tight_layout ()
            st .pyplot (fig )

        with col2 :
            st .subheader ("Prediction Deviations Scatter")
            fig ,ax =plt .subplots (figsize =(6.5 ,4.5 ))
            ax .scatter (y_test ,y_pred ,color ='#8B5CF6',alpha =0.6 ,s =30 ,edgecolors =(1 ,1 ,1 ,0.08 ),linewidths =0.5 ,zorder =3 )
            limits =[min (y_test .min (),y_pred .min ()),max (y_test .max (),y_pred .max ())]
            ax .plot (limits ,limits ,color ='#EF4444',linestyle ='--',linewidth =2 ,label ="Identity (Perfect Match)",zorder =4 )
            ax .set_xlabel ("Actual Exam Marks",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
            ax .set_ylabel ("Predicted Exam Marks",fontsize =10 ,fontweight ='bold',color ='#CBD5E1',labelpad =8 )
            ax .tick_params (colors ='#94A3B8',labelsize =9 )
            ax .grid (True ,linestyle =':',alpha =0.15 ,color ='#94A3B8',zorder =1 )
            ax .legend (facecolor ='#111827',edgecolor =(1 ,1 ,1 ,0.1 ),labelcolor ='#F8FAFC',fontsize =8.5 ,loc ='upper left')
            for spine in ax .spines .values ():
                spine .set_edgecolor ((1 ,1 ,1 ,0.08 ))
            plt .tight_layout ()
            st .pyplot (fig )
    else :
        st .markdown (clean_html ("""
        <div class="glass-card" style="border-left: 4px solid #F59E0B; background: rgba(245, 158, 11, 0.04); display: flex; align-items: center; gap: 12px; padding: 14px 20px;">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#F59E0B" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
            <div style="color: #FBBF24; font-size: 0.9rem; font-weight: 500;">Files unavailable. Train the model using <code>train_model.py</code> first.</div>
        </div>
        """),unsafe_allow_html =True )


elif page =="Prediction Simulator":
    st .markdown ('<h1 class="header-title">Prediction & Scenario Simulator</h1>',unsafe_allow_html =True )
    st .write ("Input custom student metrics, compare with the class, and run what-if simulation scenarios.")

    if model is None :
        st .markdown (clean_html ("""
        <div class="glass-card" style="border-left: 4px solid #EF4444; background: rgba(239, 68, 68, 0.04); display: flex; align-items: center; gap: 12px; padding: 14px 20px;">
            <svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#EF4444" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><circle cx="12" cy="12" r="10"></circle><line x1="15" y1="9" x2="9" y2="15"></line><line x1="9" y1="9" x2="15" y2="15"></line></svg>
            <div style="color: #F87171; font-size: 0.9rem; font-weight: 500;">Model file (<code>model.pkl</code>) is missing. Please run <code>train_model.py</code> to train the model first.</div>
        </div>
        """),unsafe_allow_html =True )
    else :
        col_form ,col_output =st .columns ([1 ,1 ])

        if 'prediction_history'not in st .session_state :
            st .session_state ['prediction_history']=[]

        with col_form :
            st .subheader ("Student Metric Inputs")
            with st .form ("prediction_form"):
                study_val =st .slider ("Weekly Independent Study (Hours)",0.0 ,20.0 ,10.0 ,0.5 )
                attend_val =st .slider ("Class Attendance Rate (%)",0.0 ,100.0 ,85.0 ,0.5 )
                assign_val =st .slider ("Completed Course Assignments (out of 10)",0 ,10 ,7 ,1 )
                prev_val =st .slider ("Previous Term Exam Score",0.0 ,100.0 ,70.0 ,0.5 )

                submit_predict =st .form_submit_button ("Submit & Predict")

        with col_output :
            st .subheader ("Prediction Analytics")
            if submit_predict :

                input_record =pd .DataFrame ({
                'Study_Hours':[study_val ],
                'Attendance_Percentage':[attend_val ],
                'Assignments_Completed':[assign_val ],
                'Previous_Exam_Score':[prev_val ]
                })


                pred =model .predict (input_record )[0 ]
                pred_score =float (np .round (pred ,1 ))


                if pred_score >85 :
                    cat ="Excellent"
                elif pred_score >=75 :
                    cat ="Good"
                elif pred_score >=60 :
                    cat ="Average"
                else :
                    cat ="Needs Improvement"


                is_pass ="YES"if pred_score >=75 else "NO"
                status_class ="status-pass"if is_pass =="YES"else "status-fail"


                if is_pass =="YES":
                    alert_html ="""
                    <div style="background-color: rgba(16, 185, 129, 0.08); border: 1px solid rgba(16, 185, 129, 0.2); padding: 10px 14px; border-radius: 10px; color: #34D399; font-size: 0.82rem; line-height: 1.4; text-align: center; display: flex; align-items: center; justify-content: center; gap: 8px;">
                        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#34D399" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"></path><polyline points="22 4 12 14.01 9 11.01"></polyline></svg>
                        <span><strong>Pass profile!</strong> Keep up the good work.</span>
                    </div>
                    """
                else :
                    alert_html ="""
                    <div style="background-color: rgba(248, 113, 113, 0.08); border: 1px solid rgba(248, 113, 113, 0.2); padding: 10px 14px; border-radius: 10px; color: #FCA5A5; font-size: 0.82rem; line-height: 1.4; text-align: center; display: flex; align-items: center; justify-content: center; gap: 8px;">
                        <svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#FCA5A5" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink: 0;"><path d="M10.29 3.86L1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"></path><line x1="12" y1="9" x2="12" y2="13"></line><line x1="12" y1="17" x2="12.01" y2="17"></line></svg>
                        <span><strong>Action recommended!</strong> Check simulations.</span>
                    </div>
                    """


                avg_study =float (df ['Study_Hours'].mean ())
                avg_attendance =float (df ['Attendance_Percentage'].mean ())
                avg_assignments =float (df ['Assignments_Completed'].mean ())
                avg_prev =float (df ['Previous_Exam_Score'].mean ())


                def format_comparison (value ,average ,suffix =""):
                    diff =value -average 
                    sign ="+"if diff >=0 else ""

                    if diff >=0 :
                        return f"<span class='val-better'>{sign}{diff:.1f}{suffix}</span>"
                    else :
                        return f"<span class='val-worse'>{diff:.1f}{suffix}</span>"

                comp_rows =f"""
                <tr>
                    <td style="font-weight: 500; text-align: left; padding-left: 8px;">Study Hours (Weekly)</td>
                    <td style="text-align: right; padding-right: 20px;">{study_val:.1f} hrs</td>
                    <td style="text-align: right; padding-right: 20px;">{avg_study:.1f} hrs</td>
                    <td style="text-align: right; padding-right: 20px;">{format_comparison(study_val, avg_study, suffix=" hrs")}</td>
                </tr>
                <tr>
                    <td style="font-weight: 500; text-align: left; padding-left: 8px;">Attendance Percentage</td>
                    <td style="text-align: right; padding-right: 20px;">{attend_val:.1f}%</td>
                    <td style="text-align: right; padding-right: 20px;">{avg_attendance:.1f}%</td>
                    <td style="text-align: right; padding-right: 20px;">{format_comparison(attend_val, avg_attendance, suffix="%")}</td>
                </tr>
                <tr>
                    <td style="font-weight: 500; text-align: left; padding-left: 8px;">Assignments Completed</td>
                    <td style="text-align: right; padding-right: 20px;">{assign_val}/10</td>
                    <td style="text-align: right; padding-right: 20px;">{avg_assignments:.1f}/10</td>
                    <td style="text-align: right; padding-right: 20px;">{format_comparison(assign_val, avg_assignments, suffix="/10")}</td>
                </tr>
                <tr>
                    <td style="font-weight: 500; text-align: left; padding-left: 8px;">Previous Exam Score</td>
                    <td style="text-align: right; padding-right: 20px;">{prev_val:.1f}</td>
                    <td style="text-align: right; padding-right: 20px;">{avg_prev:.1f}</td>
                    <td style="text-align: right; padding-right: 20px;">{format_comparison(prev_val, avg_prev)}</td>
                </tr>
                """


                scenarios =[
                ('Boost Study (+3 hrs/wk)',min (20.0 ,study_val +3.0 ),attend_val ,assign_val ,prev_val ),
                ('Perfect Coursework (10/10)',study_val ,attend_val ,10 ,prev_val ),
                ('Enhance Attendance (to 95%)',study_val ,max (95.0 ,attend_val ),assign_val ,prev_val ),
                ('Maximize Potential (All updates combined)',min (20.0 ,study_val +3.0 ),max (95.0 ,attend_val ),10 ,prev_val )
                ]

                sc_df_list =[]
                for label ,s_study ,s_attend ,s_assign ,s_prev in scenarios :
                    s_input =pd .DataFrame ({
                    'Study_Hours':[s_study ],
                    'Attendance_Percentage':[s_attend ],
                    'Assignments_Completed':[s_assign ],
                    'Previous_Exam_Score':[s_prev ]
                    })
                    s_pred =float (np .round (model .predict (s_input )[0 ],1 ))
                    delta =s_pred -pred_score 
                    sc_df_list .append ({
                    'Simulation Scenario':label ,
                    'Predicted Final Score':s_pred ,
                    'Expected Increase':f"+{delta:.1f} marks"if delta >0 else "0.0 marks (Maximized)",
                    'Passes Target? (>=75)':"Yes"if s_pred >=75 else "No"
                    })

                sim_rows =""
                for row in sc_df_list :
                    pass_badge ="<span class='status-pill status-pass' style='font-size: 0.75rem; padding: 2px 8px;'>YES</span>"if "Yes"in row ['Passes Target? (>=75)']else "<span class='status-pill status-fail' style='font-size: 0.75rem; padding: 2px 8px;'>NO</span>"
                    sim_rows +=f"""
                    <tr>
                        <td style="font-weight: 500; font-size: 0.82rem; text-align: left; padding-left: 8px;">{row['Simulation Scenario']}</td>
                        <td style="font-weight: 700; color: #F8FAFC; font-size: 0.82rem; text-align: right; padding-right: 20px;">{row['Predicted Final Score']:.1f}</td>
                        <td style="color: #60A5FA; font-size: 0.82rem; font-weight: 600; text-align: right; padding-right: 20px;">{row['Expected Increase']}</td>
                        <td style="font-size: 0.82rem; text-align: right; padding-right: 20px;">{pass_badge}</td>
                    </tr>
                    """


                panel_html =f"""
                <div class="glass-card" style="margin-bottom: 0px; padding: 14px 18px;">
                    <!-- Gauge and Key Metrics -->
                    <div style="display: flex; align-items: center; justify-content: center; flex-wrap: wrap; gap: 16px; margin-bottom: 10px; border-bottom: 1px solid rgba(255, 255, 255, 0.05); padding-bottom: 10px;">
                        {render_gauge_html(pred_score, cat)}
                        <div style="display: flex; flex-direction: column; gap: 8px; min-width: 180px; flex: 1;">
                            <div class="glass-card" style="padding: 10px 12px; margin-bottom: 0px; text-align: center; background: rgba(255, 255, 255, 0.02); border-color: rgba(255, 255, 255, 0.04);">
                                <div class="pro-metric-label" style="font-size: 0.65rem; margin-bottom: 3px;">Passes Goal Threshold? (>=75)</div>
                                <div class="status-pill {status_class}" style="font-size: 0.75rem; padding: 3px 10px; width: 100%; box-sizing: border-box; display: inline-block; text-align: center;">{is_pass}</div>
                            </div>
                            {alert_html}
                        </div>
                    </div>
                    
                    <!-- Class comparison -->
                    <h4 style="margin-top: 8px; margin-bottom: 4px; font-weight: 700; color: #F8FAFC; font-size: 0.9rem; font-family: 'Outfit';">Comparative Performance Profile</h4>
                    <table class="comp-table" style="margin-bottom: 10px;">
                        <thead>
                            <tr>
                                <th style="text-align: left; padding-left: 8px;">Feature Name</th>
                                <th style="text-align: right; padding-right: 20px;">Input Metric</th>
                                <th style="text-align: right; padding-right: 20px;">Class Average</th>
                                <th style="text-align: right; padding-right: 20px;">Status Delta</th>
                            </tr>
                        </thead>
                        <tbody>
                            {comp_rows}
                        </tbody>
                    </table>
                    
                    <!-- Scenarios simulations -->
                    <h4 style="margin-top: 8px; margin-bottom: 4px; font-weight: 700; color: #F8FAFC; font-size: 0.9rem; font-family: 'Outfit';">What-If Scenario Simulations</h4>
                    <table class="comp-table">
                        <thead>
                            <tr>
                                <th style="text-align: left; padding-left: 8px;">Simulation Scenario</th>
                                <th style="text-align: right; padding-right: 20px;">Predicted Score</th>
                                <th style="text-align: right; padding-right: 20px;">Expected Increase</th>
                                <th style="text-align: right; padding-right: 20px;">Passes Target?</th>
                            </tr>
                        </thead>
                        <tbody>
                            {sim_rows}
                        </tbody>
                    </table>
                </div>
                """
                st .markdown (clean_html (panel_html ),unsafe_allow_html =True )


                st .session_state ['prediction_history'].append ({
                'Study_Hours':study_val ,
                'Attendance_Percentage':attend_val ,
                'Assignments_Completed':assign_val ,
                'Previous_Exam_Score':prev_val ,
                'Predicted_Score':pred_score ,
                'Category':cat ,
                'Passes_Threshold_75':is_pass 
                })

            else :
                awaiting_html ="""
                <div class="glass-card" style="height: 100%; display: flex; flex-direction: column; justify-content: center; align-items: center; text-align: center; padding: 40px 20px; min-height: 405px; box-sizing: border-box; margin-bottom: 0px;">
                    <div style="margin-bottom: 16px; display: flex; justify-content: center;">
                        <svg xmlns="http://www.w3.org/2000/svg" width="48" height="48" viewBox="0 0 24 24" fill="none" stroke="#8B5CF6" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" style="filter: drop-shadow(0 0 10px rgba(139, 92, 246, 0.35));">
                            <path d="m12 3-1.912 5.813a2 2 0 0 1-1.275 1.275L3 12l5.813 1.912a2 2 0 0 1 1.275 1.275L12 21l1.912-5.813a2 2 0 0 1 1.275-1.275L21 12l-5.813-1.912a2 2 0 0 1-1.275-1.275L12 3Z"></path>
                            <path d="m5 3 1 2.5L8.5 6 6 7 5 9.5 4 7 1.5 6 4 5 5 3Z" opacity="0.65" stroke="#14B8A6"></path>
                            <path d="m19 17 1 2.5 2.5.5-2.5 1-1 2.5-1-2.5-2.5-1 2.5-1 1-2.5Z" opacity="0.65" stroke="#14B8A6"></path>
                        </svg>
                    </div>
                    <h3 style="margin-bottom: 8px; font-weight: 700; color: #F8FAFC; font-size: 1.2rem; font-family: 'Outfit';">Awaiting Scenario Inputs</h3>
                    <p style="color: #94A3B8; font-size: 0.85rem; max-width: 300px; margin: 0 auto; line-height: 1.5;">
                        Adjust the student metric sliders in the form on the left and click <strong>Submit & Predict</strong> to run the predictive intelligence models.
                    </p>
                </div>
                """
                st .markdown (clean_html (awaiting_html ),unsafe_allow_html =True )


        st .write ("---")
        st .subheader ("Prediction Log History")
        if len (st .session_state ['prediction_history'])>0 :
            history_df =pd .DataFrame (st .session_state ['prediction_history'])
            st .dataframe (history_df ,use_container_width =True )


            hist_csv =history_df .to_csv (index =False ).encode ('utf-8')
            col_csv, col_clear, _ = st.columns([3.0, 2.3, 9.7])
            with col_csv :
                st .download_button ("Export Predictions Log (CSV)",data =hist_csv ,file_name ="student_predictions_history.csv",mime ="text/csv")
            with col_clear :
                if st .button ("Clear predictions log"):
                    st .session_state ['prediction_history']=[]
                    st .rerun ()
        else :
            st .caption ("No records stored in session log history.")
