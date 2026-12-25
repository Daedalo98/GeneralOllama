import os
import base64
from chromadb.serde import T
import requests
from pdf2image import convert_from_path
import json
import streamlit as st
import subprocess
import signal
import time
from pathlib import Path
from traitlets import Bool

ss = st.session_state # alias for convenience

# ---------------------------------------------------------
# system functions management
# ---------------------------------------------------------

def list_of_filetype(source_dir: Path, filetype: str) -> list[Path]:
    """Find PDF files, optionally limiting how deep the scan goes."""
    if not source_dir.is_dir():
        return []

    candidates = source_dir.rglob("*")
    fileoftype: list[Path] = []

    for path in candidates:
        if path.is_file() and f"{filetype}".lower() in path.suffix.lower():
            fileoftype.append(path)

    return sorted(fileoftype, key=lambda path: str(path.relative_to(source_dir)).lower())

def load_json_as_booldict(selection_file: Path) -> dict[str, bool]:
    """Load saved per-file selections. Return an empty mapping if unavailable."""
    try:
        if selection_file.exists():
            data = json.loads(selection_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(key): bool(value) for key, value in data.items()}
    except (OSError, json.JSONDecodeError):
        pass

    return {}

def save_booldict_as_json(selection_filepath: Path, selection: dict[str, bool]) -> None:
    """Persist selected files as JSON."""
    try:
        selection_filepath.parent.mkdir(parents=True, exist_ok=True)
        selection_filepath.write_text(
            json.dumps(selection, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    except OSError as exc:
        st.warning(f"Could not save the selection: {exc}")

# ---------------------------------------------------------
# Ollama process management
# ---------------------------------------------------------

def ollama_is_running(OLLAMA_HOST: str, verbose: bool) -> bool:
    """Check whether an Ollama server is responding."""
    try:
        response = requests.get(
            f"{OLLAMA_HOST}/api/tags",
            timeout=1,
        )
        return response.status_code == 200

    except requests.RequestException as e:
        if verbose:
            st.warning(f"Error checking Ollama status on {OLLAMA_HOST}")
            st.warning(f"Error: {str(e)}")
        return False


def start_ollama(OLLAMA_HOST: str, OLLAMA_CONTEXT_LENGTH: int):
    """
    Start Ollama with the requested context length.

    Equivalent to:
        OLLAMA_CONTEXT_LENGTH=N ollama serve
    """
    if ollama_is_running(OLLAMA_HOST=OLLAMA_HOST, verbose=False):
        print("Ollama is already running.")
        return None

    env = os.environ.copy()

    # This is equivalent to:
    # OLLAMA_CONTEXT_LENGTH=1024 ollama serve
    env["OLLAMA_CONTEXT_LENGTH"] = str(OLLAMA_CONTEXT_LENGTH)

    process = subprocess.Popen(
        ["ollama", "serve"],
        env=env,
        # Prevent Ollama output from filling Streamlit's process output.
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,

        # Give us a separate process group so it can be reliably terminated later.
        start_new_session=True,
    )

    # Wait for Ollama to become available.
    for _ in range(50):
        if ollama_is_running(OLLAMA_HOST, verbose=False):
            print(f"Ollama is now running with context lenght {OLLAMA_CONTEXT_LENGTH}")
            return process

        # Detect immediate startup failure.
        if process.poll() is not None:
            raise RuntimeError(
                f"Ollama exited immediately with code "
                f"{process.returncode}"
            )

        time.sleep(0.2)

    # Timed out.
    try:
        os.killpg(os.getpgid(process.pid), signal.SIGTERM)
    except ProcessLookupError:
        pass

    raise RuntimeError(
        "Ollama did not become available within the expected time, process killed. " \
        "Check that Ollama is installed and available in your PATH."
    )



def stop_ollama(OLLAMA_HOST: str, process: subprocess.Popen):
    """
    Reliably stop the Ollama process started by this app.
    """
    if process is None:
        return
    # Already exited.
    if process.poll() is not None:
        return
    try:
        # Kill the entire process group.
        os.killpg(
            os.getpgid(process.pid),
            signal.SIGTERM,
        )
    except ProcessLookupError:
        return

    # Wait for Ollama to disappear.
    for _ in range(50):
        if not ollama_is_running(OLLAMA_HOST, verbose=True):
            return
        time.sleep(0.1)

    # Still alive -> force kill.
    try:
        os.killpg(
            os.getpgid(process.pid),
            signal.SIGKILL,
        )
    except ProcessLookupError:
        pass

    # Verify.
    for _ in range(20):
        if not ollama_is_running(OLLAMA_HOST):
            print("Ollama force-stopped.")
            return

        time.sleep(0.1)

    raise RuntimeError(
        "Could not stop Ollama. "
        "An independently started Ollama process may still be running."
    )


def check_ollama(OLLAMA_HOST):
    """
    Check whether Ollama is reachable.

    This makes debugging much easier than discovering later
    that Python cannot connect to localhost:11434.
    """

    print("Checking Ollama...")
    try:
        response = requests.get(
            f"{OLLAMA_HOST}/api/tags", timeout=10)

        response.raise_for_status()

    except requests.exceptions.ConnectionError:
        raise RuntimeError(
            "Could not connect to Ollama at "
            f"{OLLAMA_HOST}\n\n"
            "Make sure Ollama is running.\n"
            "For example:\n"
            "ollama serve"
        )

    except requests.exceptions.RequestException as e:
        raise RuntimeError(
            f"Ollama is reachable, but the request failed:\n{e}"
        )

    print("✓ Ollama is running")
    return True


# ============================================================
# CHECK THAT THE MODEL EXISTS
# ============================================================

def check_model(OLLAMA_HOST: str, model_name: str):
    """
    Verify that the requested model is installed.
    """

    print(f"Checking model: {model_name}")
    try:
        response = requests.get(
            f"{OLLAMA_HOST}/api/tags", timeout=10)

        response.raise_for_status()
        data = response.json()

    except Exception as e:
        raise RuntimeError(
            f"Could not retrieve Ollama model list: {e}"
        )

    models = data.get("models", [])

    installed_models = [
        model.get("name", "")
        for model in models
    ]

    if model_name not in installed_models:
        print("\nInstalled models:")

        for name in installed_models:
            print(f"  - {name}")

        raise RuntimeError(
            f"\nModel '{model_name}' is not installed.\n\n"
            f"Install it with:\n"
            f"   ollama pull {model_name}"
        )

    print(f"✓ Model '{model_name}' is installed")
    return True


# ============================================================
# IMAGE → BASE64
# ============================================================

def image_to_base64(image_path: str) -> str:
    """
    Read an image from disk and convert it to a base64 string.

    Ollama expects the image inside the 'images' field as
    base64-encoded data.
    """

    with open(image_path, "rb") as image_file:
        image_bytes = image_file.read()

    image_base64 = base64.b64encode(image_bytes).decode("utf-8")
    return image_base64

# ============================================================
# SEND IMAGE TO GLM-OCR
# ============================================================

import codecs
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import pymupdf
from PIL import Image, ImageDraw, ImageFont

try:                                  # Pillow ≥ 9.1
    _RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:                # older Pillow
    _RESAMPLE = Image.LANCZOS

IMAGE_EXTS  = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
OFFICE_EXTS = {".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls",
               ".odt", ".odp", ".ods", ".rtf"}
TEXT_EXTS   = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json",
               ".xml", ".yaml", ".yml", ".log", ".html", ".htm"}


class UnsupportedDocument(RuntimeError):
    """Raised when the document cannot be turned into page images."""


# --------------------------------------------------------------------------- #
# Public entry point
# --------------------------------------------------------------------------- #

def extract_page_images(
    document_path: str | Path,
    output_folder: str | Path,
    resolution: int = 150,
) -> list[Path]:
    """
    Extract an image of every page from any supported document.

    Parameters
    ----------
    document_path : str | Path
        Path to the document. Type is detected from the file extension.
        Supported: PDF, common image formats (PNG/JPG/TIFF/…), Office
        (DOCX/DOC/PPTX/PPT/XLSX/XLS/ODT/ODP/ODS/RTF — requires LibreOffice),
        and plain text/markdown/CSV/JSON/XML/YAML/HTML.
    output_folder : str | Path
        Folder to write PNGs into. Created if it does not exist.
        Existing files with the same name are overwritten.
    resolution : int, default 150
        DPI for rendered pages. Must be between 30 and 600.

    Returns
    -------
    list[Path]
        Paths of the written PNGs, in page order. Empty list only if the
        document contains zero pages (which is treated as an error).

    Raises
    ------
    UnsupportedDocument
        The file type is unknown, LibreOffice is missing for an Office
        file, the PDF is password-protected, or the document produced
        no pages.
    """
    doc_path = Path(document_path).expanduser().resolve()
    out_dir  = Path(output_folder).expanduser().resolve()

    if not doc_path.is_file():
        raise UnsupportedDocument(f"Not a file: {doc_path}")
    if not (30 <= resolution <= 600):
        raise ValueError(f"resolution must be 30–600 DPI, got {resolution}")

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = doc_path.suffix.lower()

    # ---- Dispatcher ------------------------------------------------------ #
    if suffix == ".pdf":
        written = _pdf_to_pages(doc_path, out_dir, resolution)

    elif suffix in IMAGE_EXTS:
        written = _image_to_pages(doc_path, out_dir, resolution)

    elif suffix in TEXT_EXTS:
        written = _text_to_pages(doc_path, out_dir, resolution)

    else:
        # Office formats and anything else LibreOffice can open.
        pdf = _office_to_pdf(doc_path)
        if pdf is None:
            raise UnsupportedDocument(
                f"Unsupported file type '{suffix or '(none)'}' for "
                f"'{doc_path.name}'. Install LibreOffice for Office formats, "
                "or convert to PDF first."
            )
        try:
            written = _pdf_to_pages(pdf, out_dir, resolution)
        finally:
            # Clean up the temporary conversion directory.
            shutil.rmtree(pdf.parent, ignore_errors=True)

    if not written:
        raise UnsupportedDocument(f"'{doc_path.name}' produced zero pages.")
    return written


# --------------------------------------------------------------------------- #
# Renderers — one per format family
# --------------------------------------------------------------------------- #

def _pdf_to_pages(pdf_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    """Render every page of a PDF at `dpi` using PyMuPDF."""
    stem    = pdf_path.stem
    written: list[Path] = []

    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise UnsupportedDocument(f"Cannot open PDF '{pdf_path.name}': {exc}") from exc

    try:
        if doc.needs_pass:
            raise UnsupportedDocument(f"PDF is password-protected: {pdf_path.name}")
        zoom = dpi / 72.0                            # PyMuPDF uses 72 DPI points
        for page_no, page in enumerate(doc, start=1):
            pix  = page.get_pixmap(matrix=pymupdf.Matrix(zoom, zoom), alpha=False)
            path = out_dir / f"{stem}_page_{page_no:03d}.png"
            pix.save(str(path))
            written.append(path)
    finally:
        doc.close()

    return written


def _image_to_pages(img_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    """One PNG per frame (multi-frame TIFFs handled). Downscale-only."""
    stem     = img_path.stem
    max_side = int(11.69 * dpi)                     # A4 height in pixels at this DPI
    written: list[Path] = []

    try:
        with Image.open(img_path) as im:
            n_frames = getattr(im, "n_frames", 1)
            for frame in range(n_frames):
                im.seek(frame)
                page = im.copy()

                # Never upscale; only shrink if larger than an A4 page at this DPI.
                if max(page.size) > max_side:
                    ratio = max_side / max(page.size)
                    page = page.resize(
                        (max(1, int(page.width  * ratio)),
                         max(1, int(page.height * ratio))),
                        _RESAMPLE,
                    )

                if page.mode != "RGB":
                    page = page.convert("RGB")

                path = out_dir / f"{stem}_page_{frame + 1:03d}.png"
                page.save(path, format="PNG", optimize=True)
                written.append(path)
    except UnsupportedDocument:
        raise
    except Exception as exc:
        raise UnsupportedDocument(
            f"Cannot read image '{img_path.name}': {exc}"
        ) from exc

    return written


def _text_to_pages(txt_path: Path, out_dir: Path, dpi: int) -> list[Path]:
    """Lay plain text / HTML onto A4 pages and render them at `dpi`."""
    text = _read_text(txt_path)
    if txt_path.suffix.lower() in {".html", ".htm"}:
        text = _strip_html(text)
    return _render_text_as_pages(text, out_dir, txt_path.stem, dpi)


# --------------------------------------------------------------------------- #
# Office → PDF (LibreOffice headless)
# --------------------------------------------------------------------------- #

def _office_to_pdf(doc_path: Path) -> Path | None:
    """Convert via LibreOffice; return the temp PDF path or None on failure."""
    soffice = shutil.which("soffice") or shutil.which("libreoffice")
    if soffice is None:
        return None

    tmpdir = Path(tempfile.mkdtemp(prefix="ocr_conv_"))
    cmd = [
        soffice, "--headless", "--norestore",
        "--convert-to", "pdf",
        "--outdir", str(tmpdir),
        str(doc_path),
    ]
    try:
        subprocess.run(
            cmd, capture_output=True, text=True, timeout=300, check=False
        )
    except subprocess.TimeoutExpired:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return None

    pdfs = sorted(tmpdir.glob("*.pdf"))
    if not pdfs:
        shutil.rmtree(tmpdir, ignore_errors=True)
        return None
    return pdfs[0]


# --------------------------------------------------------------------------- #
# Text rendering helpers
# --------------------------------------------------------------------------- #

def _read_text(path: Path) -> str:
    """Decode text files, honouring UTF-8 / UTF-16 BOMs."""
    raw = path.read_bytes()
    if raw.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return raw.decode("utf-16", errors="replace")
    if raw.startswith(codecs.BOM_UTF8):
        return raw.decode("utf-8-sig", errors="replace")
    return raw.decode("utf-8", errors="replace")


def _strip_html(text: str) -> str:
    text = re.sub(r"<script.*?</script>|<style.*?</style>", "", text,
                  flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"[ \t]{2,}", " ", text)


def _load_font(size: int) -> ImageFont.ImageFont:
    """First TrueType font that exists on this system, else Pillow default."""
    candidates = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/Library/Fonts/Arial.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    try:
        return ImageFont.load_default(size=size)
    except TypeError:                                   # older Pillow
        return ImageFont.load_default()


def _render_text_as_pages(
    text: str, out_dir: Path, stem: str, dpi: int
) -> list[Path]:
    page_w = int(8.27  * dpi)                           # A4 width
    page_h = int(11.69 * dpi)                           # A4 height
    margin = int(0.5   * dpi)
    font_size   = max(12, int(11 * dpi / 72))           # 11 pt at this DPI
    line_height = int(font_size * 1.35)
    font = _load_font(font_size)

    # Wrap each source line to fit the printable width.
    chars_per_line = max(20, int((page_w - 2 * margin) / (font_size * 0.55)))
    lines: list[str] = []
    for raw in text.replace("\r\n", "\n").split("\n"):
        if not raw.strip():
            lines.append("")
        else:
            lines.extend(textwrap.wrap(raw, width=chars_per_line) or [""])
    if not lines:
        lines = [""]

    per_page = max(1, (page_h - 2 * margin) // line_height)
    written: list[Path] = []
    for page_no, start in enumerate(range(0, len(lines), per_page), start=1):
        chunk = lines[start:start + per_page]
        img   = Image.new("RGB", (page_w, page_h), "white")
        draw  = ImageDraw.Draw(img)
        for i, line in enumerate(chunk):
            draw.text((margin, margin + i * line_height),
                      line, fill="black", font=font)
        path = out_dir / f"{stem}_page_{page_no:03d}.png"
        img.save(path, format="PNG", optimize=True)
        written.append(path)
    return written


def ocr_image(
        image_path: str, 
        model_name: str,
        OCR_PROMPT: str,
        TEMPERATURE: float,
        MAX_TOKENS: int,
        OLLAMA_URL: str,
        REQUEST_TIMEOUT: int
        ) -> str:
    """
    Send one image to GLM-OCR through Ollama using streaming.
    Detects repeating lines caused by GLM-OCR's missing EOS token and stops early.
    """
    print(f"Sending image to Ollama: {image_path}")
    image_base64 = image_to_base64(image_path)

    payload = {
        "model": model_name,
        "prompt": OCR_PROMPT,
        "images": [image_base64],
        "stream": True,
        "options": {
            "temperature": TEMPERATURE,
            "num_predict": MAX_TOKENS,
            #"num_ctx": 16384,
            #"repeat_penalty": 1.2,
        }
    }

    try:
        response = requests.post(
            OLLAMA_URL,
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        #response.raise_for_status()

        if not response.ok:
            detail = response.text
            response.close()
            raise RuntimeError(
                f"Ollama returned HTTP {response.status_code}: {detail}"
            )
        
    except requests.exceptions.RequestException as e:
        raise RuntimeError(f"HTTP request failed: {e}")

    extracted_lines = []
    seen_line_counts = {}
    MAX_ALLOWED_REPETITIONS = 3  # Stop if the exact same line repeats 3 times

    for line in response.iter_lines():
        if not line:
            continue
        
        try:
            chunk = json.loads(line.decode("utf-8"))
            token = chunk.get("response", "")

        except json.JSONDecodeError:
            continue

        # Accumulate tokens into text
        if token:
            # Append token to current text block
            if not extracted_lines:
                extracted_lines.append("")
            
            extracted_lines[-1] += token

            # If a newline occurs, evaluate the finished line for repeating patterns
            if "\n" in token:
                last_completed_line = extracted_lines[-1].strip()
                extracted_lines.append("")  # Start a new line buffer

                if last_completed_line:
                    seen_line_counts[last_completed_line] = seen_line_counts.get(last_completed_line, 0) + 1
                    
                    # If GLM-OCR gets stuck in an infinite repetition loop, abort generation manually
                    if seen_line_counts[last_completed_line] >= MAX_ALLOWED_REPETITIONS:
                        print(f"\n[INFO] Repetition loop detected for line: '{last_completed_line[:30]}...' - Halting generation.")
                        response.close()  # Force close the HTTP stream
                        break

    final_text = "".join(extracted_lines).strip()

    if not final_text:
        raise RuntimeError("GLM-OCR returned an empty response.")

    return final_text


# ============================================================
# PDF → MARKDOWN
# ============================================================

def parse_pdf_with_ollama(
    pdf_path: str,
    output_md_path: str,
    first_page_only: bool,
    PDF_DPI: int,
    OLLAMA_MODEL: str,
    OCR_PROMPT: str,
    OCR_TEMPERATURE: float,
    OCR_MAX_TOKENS: int,
    OCR_OLLAMA_URL: str,
    OCR_REQUEST_TIMEOUT: int
):
    """
    Convert PDF pages to images and OCR each page with GLM-OCR.

    Parameters
    ----------
    pdf_path:
        Path to input PDF.

    output_md_path:
        Path where Markdown will be written.

    first_page_only:
        True  = test only first page.
        False = process entire PDF.
    """

    # Validate PDF path, Ollama, and model.
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(
            f"PDF file not found:\n{pdf_path}"
        )

    check_model(OLLAMA_MODEL)


    print("\nConverting PDF to images...")
    pages = convert_from_path(
        pdf_path,
        dpi=PDF_DPI, # Resolution.
        fmt="png", # memento, PNG is lossless and works well for OCR.
        thread_count=4         # Convert several pages in parallel.
    )

    print(f"✓ PDF contains {len(pages)} page(s)")

    all_markdown = []

    # process each page
    for page_number, page in enumerate(pages, start=1):

        print(f"\n{'=' * 60}")

        print(
            f"Processing page "
            f"{page_number}/{len(pages)}")

        print(f"{'=' * 60}")

        # Create temporary image filename.
        temp_dir = "./temp_imgs"
        os.makedirs(temp_dir, exist_ok=True)
        temp_image = (f"./temp_imgs/glm_ocr_page_{page_number}.png")

        try:
            page.save(temp_image, format="PNG")

            print(
                f"✓ Saved page image: "
                f"{temp_image}"
            )


            markdown = ocr_image(
                temp_image,
                OLLAMA_MODEL,
                OCR_PROMPT,
                OCR_TEMPERATURE,
                OCR_MAX_TOKENS,
                OCR_OLLAMA_URL,
                OCR_REQUEST_TIMEOUT
            )

            print(f"\n--- PAGE {page_number} ---\n")

            print(markdown)

            print(f"\n--- END PAGE {page_number} ---")

            # Add page heading.
            page_markdown = (
                f"<!-- Page {page_number} -->\n\n"
                f"{markdown}")

            all_markdown.append(page_markdown)

        except Exception as e:

            # ------------------------------------------------
            # Don't kill the entire PDF if one page fails.
            # ------------------------------------------------

            print(
                f"\nERROR processing page "
                f"{page_number}:"
            )

            print(str(e))

            all_markdown.append(
                f"<!-- ERROR ON PAGE "
                f"{page_number}: {e} -->"
            )

        finally:
            # remove temporary image.
            if os.path.exists(temp_image):
                os.remove(temp_image)
                print(f"✓ Removed temporary image")

        # ----------------------------------------------------
        # TEST MODE
        # Set first_page_only=True to stop after page 1.
        # ----------------------------------------------------
        if first_page_only:
            print("\nFirst-page test complete.")
            break

    # ========================================================
    # COMBINE MARKDOWN
    # ========================================================

    print("\nCombining Markdown...")

    combined_markdown = (
        "\n\n---\n\n"
        .join(all_markdown)
    )

    # ========================================================
    # WRITE OUTPUT FILE
    # ========================================================

    with open(
        output_md_path,
        "w",
        encoding="utf-8"
    ) as output_file:

        output_file.write(
            combined_markdown
        )

    print(f"\n✓ Extraction complete.")

    print(
        f"✓ Output written to:\n"
        f"{output_md_path}")


## --- SHARED UTILS ---

def format_timestamp(seconds) -> str:
    """Helper function to format seconds into MM:SS format."""
    try:
        sec_float = float(seconds)
        mins = int(sec_float // 60)
        secs = int(sec_float % 60)
        return f"{mins:02d}:{secs:02d}"
    except (ValueError, TypeError):
        return "00:00"

def load_prompts(filepath: str) -> dict:
    """Loads system prompts. Creates default Obsidian and Quiz prompts if missing."""

    if os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                prompts = json.load(f)
                return prompts
        except Exception:
            pass
    # If file doesn't exist or is corrupted, return an error
    st.warning("⚠️ System prompts file missing or unreadable. Please fill it with valid JSON prompts.")
    return {}

def save_prompt(filepath: str, name: str, prompt_text: str):
    """Saves a new or updated prompt to the JSON file."""
    prompts = {}
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            prompts = json.load(f)
    prompts[name] = prompt_text
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=4)



# ============================================================
# chatting-related functions
# ============================================================
from pathlib import Path
from datetime import datetime

def save_chat_as_markdown(messages, chat_started_at, chat_filepath):
    """
    Save the current chat conversation as a Markdown file.
    """

    if not messages:
        return None

    if chat_started_at:
        timestamp = chat_started_at.strftime("%Y-%m-%d_%H-%M-%S")
    else:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    lines = []

    lines.append("# Chat Conversation")
    lines.append("")
    lines.append(
        f"**Started:** "
        f"{chat_started_at.strftime('%Y-%m-%d %H:%M:%S') if chat_started_at else 'Unknown'}"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    for message in messages:

        role = message["role"]
        content = message["content"]

        if role == "user":
            lines.append("## 👤 User")
        elif role == "assistant":
            lines.append("## 🤖 Assistant")
        elif role == "system":
            lines.append("## ⚙️ System")
        else:
            lines.append(f"## {role.title()}")

        lines.append("")
        lines.append(content)
        lines.append("")
        lines.append("---")
        lines.append("")

    chat_filepath = Path(chat_filepath)
    chat_filepath.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )

    return chat_filepath

def stream_ollama_chat(
    messages: list,
    ollama_url: str,
    model: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
    top_p: float,
    top_k: int,
    thinking: Bool,
):
    """
    Stream a chat response from Ollama.

    Yields dictionaries with one of these types:

        {"type": "thinking", "content": "..."}
        {"type": "content", "content": "..."}
        {"type": "done"}

    Thinking and final answer are deliberately separated.
    """

    # -----------------------------------------------------
    # Ollama generation options
    # -----------------------------------------------------

    options = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "num_predict": max_tokens,
    }

    # -----------------------------------------------------
    # Request payload
    # -----------------------------------------------------

    payload = {
        "model": model,
        "messages": messages,

        # We MUST stream from Ollama in order to receive
        # thinking chunks as they are generated.
        "stream": True,

        # Ask a thinking-capable model to produce thinking.
        #
        # Models that don't support thinking may simply
        # return no "thinking" field.
        "think": thinking,

        "options": options,
    }

    # -----------------------------------------------------
    # Open streaming HTTP connection
    # -----------------------------------------------------

    response = requests.post(
        ollama_url,
        json=payload,
        stream=True,
        timeout=timeout,
    )

    response.raise_for_status()

    # -----------------------------------------------------
    # Ollama returns newline-delimited JSON.
    #
    # Each line represents one partial response.
    # -----------------------------------------------------

    for line in response.iter_lines(decode_unicode=True):

        if not line:
            continue

        try:
            chunk = json.loads(line)

        except json.JSONDecodeError:
            # Ignore malformed/empty lines rather than
            # killing the entire conversation.
            continue

        # -------------------------------------------------
        # Ollama may return an error object.
        # -------------------------------------------------

        if "error" in chunk:
            raise RuntimeError(chunk["error"])

        message = chunk.get("message", {})

        # -------------------------------------------------
        # Thinking/reasoning chunk
        # -------------------------------------------------

        thinking_text = message.get("thinking")

        if thinking_text:
            yield {
                "type": "thinking",
                "content": thinking_text,
            }

        # -------------------------------------------------
        # Normal answer chunk
        # -------------------------------------------------

        content_text = message.get("content")

        if content_text:
            yield {
                "type": "content",
                "content": content_text,
            }

        # -------------------------------------------------
        # Final chunk
        # -------------------------------------------------

        if chunk.get("done"):
            yield {
                "type": "done",
            }

## --- YOUTUBE UTILS ---

from youtube_transcript_api import YouTubeTranscriptApi
import re

def extract_video_id(url: str) -> str:
    """Extracts the YouTube Video ID from any standard, shortened, live, or shorts URL."""
    # Strip any accidental spaces the user might have copied
    url = url.strip()
    
    # This Regex pattern hunts for the 11-character ID in almost any YouTube URL variation
    regex_pattern = r"(?:youtube\.com\/(?:[^\/]+\/.+\/|(?:v|e(?:mbed)?)\/|.*[?&]v=)|youtu\.be\/|youtube\.com\/shorts\/|youtube\.com\/live\/)([^\"&?\/\s]{11})"
    
    match = re.search(regex_pattern, url)
    
    if match:
        return match.group(1)
        
    st.error(f"❌ Error: Could not find a valid 11-character video ID in the URL: {url}")
    return ""

def fetch_youtube_metadata(video_url: str) -> dict:
    """Fetches video details via oEmbed and scrapes the HTML for the Upload Date."""
    meta_data = {
        "video_url": video_url, 
        "title": "Unknown Title", 
        "author_name": "Unknown Channel", 
        "author_url": "", 
        "thumbnail_url": "",
        "upload_date": "Unknown Date"
    }
    
    try:
        # 1. Get Title and Author safely from oEmbed
        oembed_url = f"https://www.youtube.com/oembed?url={video_url}&format=json"
        resp = requests.get(oembed_url, timeout=5)
        if resp.status_code == 200:
            meta = resp.json()
            meta_data["title"] = meta.get("title", "Unknown Title")
            meta_data["author_name"] = meta.get("author_name", "Unknown Channel")
            meta_data["author_url"] = meta.get("author_url", "")
            meta_data["thumbnail_url"] = meta.get("thumbnail_url", "")
        # 2. Scrape the raw YouTube page for the exact upload date
        html_resp = requests.get(video_url, timeout=5)
        
        # Regex hunts for: <meta itemprop="uploadDate" content="2023-10-25T...">
        date_match = re.search(r'<meta itemprop="uploadDate" content="(.*?)">', html_resp.text)
        if date_match:
            # Split by "T" to just get the YYYY-MM-DD part
            meta_data["upload_date"] = date_match.group(1).split("T")[0] 
            
    except Exception as e:
        st.warning(f"Could not fetch complete metadata: {e}")
    
    return meta_data

def fetch_transcript_with_logs(url: str, video_id: str) -> dict:
    """
    Fetches transcript using the free youtube-transcript-api 
    and grabs metadata using YouTube's free oEmbed endpoint.
    """
    st.write(f"🔍 Starting extraction for video ID: `{video_id}`...")
    
    # --- 1. Fetch Metadata (oEmbed) ---
    st.write("📊 Fetching video metadata (title, author)...")
    metadata = {
        "title": "Unknown Title",
        "author_name": "Unknown Channel",
        "video_url": url,
        "upload_date": "Unknown"
    }
    
    try:
        oembed_url = f"https://www.youtube.com/oembed?url={url}&format=json"
        response = requests.get(oembed_url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            metadata["title"] = data.get("title", metadata["title"])
            metadata["author_name"] = data.get("author_name", metadata["author_name"])
            st.write(f"✅ Found video: **{metadata['title']}**")
        else:
            st.warning("⚠️ Could not fetch complete metadata, proceeding with defaults.")
    except Exception as e:
        st.warning(f"⚠️ Metadata fetch error: {e}")

    # --- 2. Fetch Transcript ---
    st.write("🌐 Calling free YouTube Transcript API...")
    try:
        yt_api = YouTubeTranscriptApi()
        raw_transcript = yt_api.fetch(video_id)
        
        segments = []
        for item in raw_transcript:
            segments.append({
                # CHANGED: We now access these as object attributes instead of dict keys
                "start": getattr(item, "start", 0.0), 
                "text": getattr(item, "text", "")
            })
        
        st.success(f"✅ Successfully extracted {len(segments)} transcript segments!")
        return {
            "segments": segments,
            "metadata": metadata
        }
        
    except Exception as e:
        # Pushing the exact error to the UI so the user can read it
        st.error(f"❌ Transcript extraction failed! Error: {e}")
        st.info("💡 Hint: This usually happens if the video has subtitles disabled by the creator, is age-restricted, or is a live stream.")
        return {}
    

def format_transcript_for_copy(transcript_data: list) -> str:
    """Compiles the edited transcript segments into a single, clean text block."""
    return "\n\n".join([segment.get('text', '') for segment in transcript_data])

def get_cached_videos(cache_dir: str) -> dict:
    """
    Scans the cache directory for saved video JSON files.
    Returns a dictionary mapping 'video_id' to its 'title'.
    This is used to populate the dropdown menu in the UI.
    """
    cached_videos = {}
    
    if not os.path.exists(cache_dir):
        return cached_videos
        
    for filename in os.listdir(cache_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(cache_dir, filename)
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    
                # Extract the video ID from the filename (remove .json)
                video_id = filename.replace(".json", "")
                
                # Try to get the title from metadata, default to the ID if not found
                title = data.get("metadata", {}).get("title", f"Unknown Title ({video_id})")
                
                cached_videos[video_id] = title
            except Exception as e:
                print(f"Error reading {filename}: {e}")
                
    return cached_videos

def load_cached_video(cache_dir: str, video_id: str) -> dict:
    """
    Reads a specific video's JSON file from disk and returns the dictionary.
    """
    filepath = os.path.join(cache_dir, f"{video_id}.json")
    if os.path.exists(filepath):
        with open(filepath, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_edits_to_disk(CACHE_DIR: str):
    """Saves the current session state transcript back to the local JSON file."""
    if not ss.get("video_id"):
        return

    cache_filepath = os.path.join(CACHE_DIR, f"{ss.video_id}.json")
    
    # Reconstruct the full data dictionary
    full_data = {
        "metadata": ss.metadata,
        "segments": ss.transcript
    }
    
    try:
        with open(cache_filepath, "w", encoding="utf-8") as f:
            json.dump(full_data, f, ensure_ascii=False, indent=4)
    except Exception as e:
        st.error(f"⚠️ Failed to save changes: {e}")



## --- RAG UTILS ---

import hashlib

def render_chunk_ui(
        doc: str, 
        score: float, 
        meta: str, 
        citation: str, 
        filename: str, 
        c_idx: int):
    # Generate a universally unique ID based on the chunk's actual text content
    unique_hash = hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()[:8]
    txt_key = f"chunk_txt_{unique_hash}_{c_idx}"
    chk_key = f"chk_apprv_{unique_hash}_{c_idx}"
    
    col_chunk, col_meta = st.columns([3, 1])
    
    with col_chunk:
        score_label = "Vector Relevance"
        st.caption(f"**Chunk #{c_idx + 1}** | {score_label}: `{score:.4f}`")
        
        edited_chunk = st.text_area(
            "Edit this chunk before final context insertion:", 
            value=doc.page_content, 
            height=150, 
            key=txt_key,
            label_visibility="collapsed"
        )
        
        is_approved = st.checkbox(f"✅ Approve Chunk #{c_idx + 1} for Final Synthesis", key=chk_key)
        
    with col_meta:
        st.info("**Extracted Citation:**")
        st.markdown(citation)
        with st.expander("View Raw metadata.json"):
            st.json(meta)

    # Save to State if Approved
    if is_approved:
        ss.curated_contexts[c_idx] = {
            "text": edited_chunk,
            "citation": citation,
            "source": filename
        }
    else:
        ss.curated_contexts.pop(c_idx, None)

## ============================================================
## --- QUIZ  utils ---
## ============================================================

def validate_questions(raw_response):
    """
    Convert an LLM response into a validated list of questions.

    Raises an exception if the response is not valid JSON
    or does not contain the expected question structure.
    """

    # Stage 1: Verify that the entire response is valid JSON.
    data = json.loads(raw_response)

    # Stage 2: The top-level object must be a list.
    if not isinstance(data, list):
        # raise ValueError("Expected a JSON list of questions.")
        return None

    # An empty list is not a useful result for this application.
    if not data:
        # raise ValueError("The model returned no questions.")
        return None

    for index, item in enumerate(data, start=1):

        # Each question must be represented by an object.
        if not isinstance(item, dict):
            return None

        # Each object must contain a nonempty question string.
        question = item.get("question")

        if not isinstance(question, str) or not question.strip():
            return None

    # Return the validated data rather than the raw text.
    return data

def evaluate_user_answer(
    source_text: str,
    question: str,
    user_answer: str,
    model: str,
    system_prompt: str,
    ollama_url: str,
    temperature: float,
    max_tokens: int,
    timeout: int,
) -> str:
    """
    Ask the local Ollama model to grade the user's answer strictly against
    the provided source document.
    """

    user_prompt = (
        f"--- START SOURCE DOCUMENT ---\n{source_text}\n--- END SOURCE DOCUMENT ---\n\n"
        f"Question: {question}\n\n"
        f"Answer: {user_answer}\n\n"
        f"Evaluate the answer based on the source document above."
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "stream": False,  # Non-streaming is simpler and cleaner for per-question grading
        "options": {
            "temperature": temperature,
            "num_predict": max_tokens,
        },
    }

    response = requests.post(ollama_url, json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()["message"]["content"]



