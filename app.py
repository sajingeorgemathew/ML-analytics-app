import streamlit as st
import pandas as pd
from pathlib import Path
from modules.theme import load_theme
import hashlib
import base64

# ---------------------------------------------------
# 1. INITIAL CONFIG
# ---------------------------------------------------
st.set_page_config(page_title="InsightCure Portal", layout="wide")

# ---------------------------------------------------
# 2. Admin Password Hash
# ---------------------------------------------------
ADMIN_PASSWORD_HASH = hashlib.sha256("yourpassword123".encode()).hexdigest()

# ---------------------------------------------------
# 3. Session Initialization
# ---------------------------------------------------
if "admin_logged_in" not in st.session_state:
    st.session_state.admin_logged_in = False

if "datasets" not in st.session_state:
    st.session_state.datasets = {}

# ---------------------------------------------------
# 4. Global Click Sound
# ---------------------------------------------------
st.markdown(
    """
    <script>
    document.addEventListener("click", function() {
        var audio = new Audio("/static/click.mp3");
        audio.volume = 0.45;
        audio.play();
    });
    </script>
    """,
    unsafe_allow_html=True
)

# ---------------------------------------------------
# 5. LOGIN PAGE (Background Image + Styled Input)
# ---------------------------------------------------
if not st.session_state.admin_logged_in:

    # Load background image
    img_path = Path("static/login_bg.jpg")
    if img_path.exists():
        with open(img_path, "rb") as f:
            img_bytes = f.read()
        img_b64 = base64.b64encode(img_bytes).decode()

        st.markdown(
            f"""
            <style>

            /* ---------------------------
               GLOBAL CLEANUP (remove ribbon)
            ----------------------------*/
            header {{visibility: hidden !important;}}
            #MainMenu {{visibility: hidden !important;}}
            div[data-testid="stToolbar"] {{visibility: hidden !important;}}
            div[data-testid="stDecoration"] {{display:none !important;}}

            /* ---------------------------
               LOGIN PAGE BACKGROUND
            ----------------------------*/
            body {{
                background-image: url("data:image/jpeg;base64,{img_b64}");
                background-size: cover !important;
                background-position: center !important;
                background-repeat: no-repeat !important;
                background-attachment: fixed !important;
            }}

            .stApp {{
                background: transparent !important;
                margin-top: 0 !important;
                padding-top: 0 !important;
            }}

            .login-overlay {{
                position: fixed;
                width: 100%; height: 100%;
                top: 0; left: 0;
                background: rgba(255,255,255,0.65);
                z-index: 0;
            }}

            .login-container {{
                z-index: 2;
                position: relative;
                padding-top: 140px;
                max-width: 420px;
                margin: 0 auto;
                background: rgba(255,255,255,0.88);
                border: 1px solid rgba(200,215,242,0.9);
                border-radius: 16px;
                padding: 36px 32px;
                box-shadow: 0 14px 32px rgba(25,60,120,0.12);
            }}

            /* ---------------------------
               FIX LABEL COLOR (Enter Password)
            ----------------------------*/
            label, .stTextInput label {{
                color: #0b1a2b !important;
                font-weight: 600 !important;
            }}

            /* ---------------------------
               STYLE PASSWORD INPUT BOX
            ----------------------------*/
            .stTextInput > div > div > input {{
                color: #0b1a2b !important;
                background-color: #ffffff !important;
                border: 1px solid #c8d7f2 !important;
                border-radius: 10px !important;
                padding: 10px !important;
            }}

            input::placeholder {{
                color: #5b6b80 !important;
                opacity: 1 !important;
            }}

            /* Hide sidebar during login */
            section[data-testid="stSidebar"] {{
                display: none !important;
            }}

            </style>

            <div class="login-overlay"></div>
            """,
            unsafe_allow_html=True
        )

    # LOGIN FORM
    st.markdown("<div class='login-container'>", unsafe_allow_html=True)
    st.markdown(
        "<h1 style='text-align:center; color:#2f6fe4;'>Admin Login</h1>",
        unsafe_allow_html=True
    )

    password = st.text_input("Enter Password", type="password")

    if st.button("Login"):
        if hashlib.sha256(password.encode()).hexdigest() == ADMIN_PASSWORD_HASH:
            st.session_state.admin_logged_in = True
            st.rerun()
        else:
            st.error("Incorrect password")

    st.markdown("</div>", unsafe_allow_html=True)
    st.stop()

# ---------------------------------------------------
# 6. MAIN APP (AFTER LOGIN)
# ---------------------------------------------------

load_theme()

# Cleanup UI
st.markdown(
    """
    <style>
    div[data-testid="stNotification"] {display:none !important;}
    footer {visibility: hidden !important;}
    header {visibility: hidden !important;}

    /* Sidebar custom light theme */
    section[data-testid="stSidebar"] {
        background-color: #ffffff !important;
        border-right: 1px solid #c8d7f2 !important;
    }
    section[data-testid="stSidebar"] * {
        color: #0b1a2b !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar
st.sidebar.title("InsightCure FPP Portal")
st.sidebar.markdown("Your AI-powered analytics workspace.")

if Path("static/logo.png").exists():
    st.sidebar.image("static/logo.png", use_column_width=True)

st.sidebar.markdown(
    """
    ### Navigation (top-left page selector)
    - Upload Data
    - Model Training
    - Visualizations
    - AI Insights
    - Datasets Overview
    """
)

# Dashboard
st.title("Enterprise Analytics Dashboard")

total_files = len(st.session_state.datasets)
total_rows = sum(df.shape[0] for df in st.session_state.datasets.values())
total_columns = (
    len(set().union(*[set(df.columns) for df in st.session_state.datasets.values()]))
    if total_files > 0 else 0
)

col1, col2, col3 = st.columns(3)
with col1:
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Datasets Loaded</div>
            <div class="card-value">{total_files}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col2:
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Total Rows</div>
            <div class="card-value">{total_rows}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

with col3:
    st.markdown(
        f"""
        <div class="card">
            <div class="card-title">Unique Columns</div>
            <div class="card-value">{total_columns}</div>
        </div>
        """,
        unsafe_allow_html=True
    )

st.markdown("---")

if total_files == 0:
    st.info("No datasets loaded yet. Go to **Upload Data** page.")
else:
    st.subheader("Loaded Datasets")
    for name, df in st.session_state.datasets.items():
        st.markdown(f"**{name}** - {df.shape[0]} rows, {df.shape[1]} columns")
