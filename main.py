import os
import streamlit as st
from pathlib import Path

# ====================================================
# SYSTEM LOGGER INITIALIZATION AND GLOBAL STATES
# ====================================================

ss = st.session_state # alias for convenience

if "paths" not in ss:
    ss.paths = {}

if "global_zoom" not in ss:
    ss.global_zoom = 22 # Default font size in pixels

def sync_zoom(slider_key):
    """Callback to update the global zoom whenever ANY of the local sliders are moved."""
    for slider in ["zoom_step1", "zoom_step2"]:
        if slider != slider_key:
            ss[slider] = ss[slider_key]
            ss.global_zoom = ss[slider_key]


# ====================================================
# OLLAMA STATES
# ====================================================

CONTEXT_LENGTHS = {
    "1K": 1_024,
    "2K": 2_048,
    "4K": 4_096,
    "8K": 8_192,
    "16K": 16_384,
    "24K": 24_576,
    "32K": 32_768,
    "48K": 49_152,
    "64K": 65_536,
    "80K": 81_920,
    "96K": 98_304,
    "112K": 114_688,
    "128K": 131_072,
}

if "context_lengths" not in ss:
    ss.context_lenghts = CONTEXT_LENGTHS

# OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_HOST = st.text_input("Ollama main URL", value="http://127.0.0.1:11434")
if "ollama_host" not in ss:
    ss.ollama_host = OLLAMA_HOST  


if "thinking_text" not in ss:
    ss.thinking_text = ""
    
if "edit_text" not in ss:
    ss.edit_text = False

if "prompts_dict" not in ss:
    ss.prompts_dict = {}

if "ollama_process" not in ss:
    ss.ollama_process = None

if "ollama_started_by_app" not in ss:
    ss.ollama_started_by_app = False

if "context_length" not in ss:
    ss.context_length = 4096

if "ollama_models" not in ss:
    ss.ollama_models = []

if "ollama_host" not in ss:
    ss.ollama_host = ""


# =========================================================
# PARSING STATE
# =========================================================

if "is_parsing" not in ss:
    ss.is_parsing = False

if "OCR_model_loaded" not in ss:
    ss.OCR_model_loaded = False

# =========================================================
# CHAT SESSION STATE
# =========================================================

if "chat_start" not in ss:
    ss.chat_start = False

if "chat_active" not in ss:
    ss.chat_active = False

if "chat_messages" not in ss:
    ss.chat_messages = []

if "chat_started_at" not in ss:
    ss.chat_started_at = None

# IMPORTANT:
# Store a snapshot of the system prompt used by this chat.
#
# We do NOT want the saved chat to depend on whichever
# prompt happens to be selected later in the sidebar.
if "chat_system_prompt" not in ss:
    ss.chat_system_prompt = ""

# Optional but useful: remember which model started the chat.
if "chat_model" not in ss:
    ss.chat_model = ""
 
with st.sidebar:
    st.subheader("Global Zoom")
    st.slider("Adjust Global Zoom", min_value=10, max_value=40, value=ss.global_zoom, key="zoom_step1", on_change=sync_zoom, args=("zoom_step1",))

# ==========================================
# MAGIC CSS INJECTION (Globally Scaled)
st.markdown(f"""
    <style>
        .stTextArea textarea {{ font-size: {ss.global_zoom}px !important; line-height: 1.5 !important; }}
        .stMarkdown p, .stMarkdown li {{ font-size: {ss.global_zoom}px !important; line-height: 1.5 !important; }}
        .stRadio p, .stCheckbox p, .stAlert p {{ font-size: {ss.global_zoom}px !important; line-height: 1.5 !important; }}
    </style>""", 
    unsafe_allow_html=True)
# ==========================================

# ==========================================
# MULTI-PAGE SETUP
# ==========================================
pg = st.navigation([
    # st.Page("./pages/welcome.py", title="Welcome", icon="👋"),
    st.Page("./pages/todo.py", title="ToDOs", icon="📝"),
    st.Page("./pages/settings.py", title="Settings", icon="⚙️"),
    st.Page("./pages/ollamachat.py", title="Ollama Chat", icon="🦙"), 
    st.Page("./pages/youtube.py", title="YouTube", icon="🎞️"),
    st.Page("./pages/dockling.py", title="Parsing", icon="🪬"),
    st.Page("./pages/zotero.py", title="Zotero (5 percent done)", icon="📜"),
    st.Page("./pages/quiz.py", title="Quiz Time", icon="❓"),
    st.Page("./pages/rag.py", title="RAG", icon="🛸"),
    st.Page("./pages/webcrawler.py", title="Web Crawler", icon="🕷️"),
    st.Page("./pages/test.py", title="test", icon="🧪")
    ])
pg.run()

# =========================================================
# FOLDERS AND PATHS SETTINGS
# =========================================================
with st.sidebar:
    st.markdown("# Folders and Paths management")
    with st.container(border=False):
        with st.expander("📁 Folder paths management", expanded=False):
            # pdf folder
            PDF_FOLDER = st.text_input("PDF Files folder", value="./data/pdfs")
            os.makedirs(PDF_FOLDER, exist_ok=True)
            ss.paths["PDF_FOLDER"] = PDF_FOLDER

            # md folder
            MD_FOLDER = st.text_input("MD Files Folder", value="./data/mds")
            os.makedirs(MD_FOLDER, exist_ok=True)
            ss.paths["MD_FOLDER"] = MD_FOLDER

            # database folder
            DB_FOLDER = st.text_input("vector DATABASE Folder", value="./data/chroma_db")
            os.makedirs(DB_FOLDER, exist_ok=True)
            ss.paths["DB_FOLDER"] = DB_FOLDER

            # chat folder
            CHAT_FOLDER = st.text_input("CHAT storage folder", value=f"./data/mds/chats/")
            os.makedirs(CHAT_FOLDER, exist_ok=True)
            ss.paths["CHAT_FOLDER"] = CHAT_FOLDER
            
            # video folder
            VIDEO_FOLDER = st.text_input("VIDEO notes folder", value=f"./data/mds/videos/")
            os.makedirs(VIDEO_FOLDER, exist_ok=True)
            ss.paths["VIDEO_FOLDER"] = VIDEO_FOLDER

            PROMPTS_FILE = st.text_input("PROMPTS file path", value="./prompts.json")
            ss.paths["PROMPTS_FILE"] = PROMPTS_FILE


            OCR_IMAGES = Path(
                st.text_input(
                    "Images folder for parsing",
                    value="./data/pdfs/extracted_pages",
                    help="Folder where extracted page images are temporarily stored before parsing."
                )
            ).expanduser().resolve()
            ss.paths["OCR_IMAGES"] = OCR_IMAGES

            PARSED = Path(
                st.text_input(
                    "Parsed documents folder",
                    value="./data/mds/parsed_documents",
                    help="Folder where parsed document files are stored."
                )
            ).expanduser().resolve()
            ss.paths["PARSED"] = PARSED