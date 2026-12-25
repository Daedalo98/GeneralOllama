from __future__ import annotations

from pathlib import Path
from typing import Callable, Any, Dict, List, Tuple
from datetime import datetime, timedelta
from PIL import Image, ImageDraw

import time
import io   

import re
import gc
import shutil
import subprocess
import tempfile
import pymupdf  # PyMuPDF: supports PDF, EPUB, XPS, FB2, CBZ, etc.

import pandas as pd
import streamlit as st
ss = st.session_state # alias for convenience

import os
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")

import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig
from docling_core.transforms.deserializer.doclang import DocLangDocDeserializer
from docling_core.types.doc import CoordOrigin, ImageRef, ImageRefMode

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


# --------------------------------------------------------------------------- #
# Helper functions - single file extraction
# --------------------------------------------------------------------------- #


def sanitize_stem(filename: str) -> str:
    """Convert an uploaded filename into a safe subfolder name without extension."""
    stem = Path(filename).stem
    # Replace path separators or null bytes so folder creation stays inside output_dir
    safe_stem = "".join(ch if ch not in '/\\:*?"<>|\x00' else "_" for ch in stem).strip()
    return safe_stem or "uploaded_document"


def save_pil_image_300dpi(image: Image.Image, target_path: Path) -> Path:
    """Save a PIL image as a PNG with 300 DPI metadata."""
    # Convert palette/CMYK/RGBA modes cleanly for consistent PNG rendering
    if image.mode not in ("RGB", "RGBA", "L"):
        image = image.convert("RGB")
    image.save(target_path, format="PNG", dpi=(300, 300))
    return target_path


def render_mupdf_document_to_pngs(
    source_path: Path,
    doc_output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """Render any document supported by PyMuPDF (PDF, EPUB, FB2, XPS, CBZ) to page_N.png."""
    saved_paths: List[Path] = []

    # Open the document from disk using PyMuPDF
    with pymupdf.open(source_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            # Render each page at 300 DPI (PyMuPDF embeds the DPI metadata automatically)
            pix = page.get_pixmap(dpi=dpi)
            out_file = doc_output_dir / f"page_{page_index}.png"
            pix.save(out_file)
            saved_paths.append(out_file)

    return saved_paths


def extract_pages_from_mupdf_doc(
    file_bytes: bytes,
    filename: str,
    doc_output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """Write uploaded bytes to a temp file and render pages via PyMuPDF."""
    suffix = Path(filename).suffix.lower()
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_input = Path(tmp_dir) / f"input{suffix}"
        tmp_input.write_bytes(file_bytes)
        return render_mupdf_document_to_pngs(tmp_input, doc_output_dir, dpi=dpi)


def extract_pages_from_image(
    file_bytes: bytes,
    filename: str,
    doc_output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """Extract single or multi-frame (e.g., TIFF) image files into page_N.png at 300 DPI."""
    saved_paths: List[Path] = []
    suffix = Path(filename).suffix.lower()

    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_input = Path(tmp_dir) / f"input{suffix}"
        tmp_input.write_bytes(file_bytes)

        with Image.open(tmp_input) as img:
            # Check how many frames/pages exist (1 for standard PNG/JPG, >1 for multi-page TIFF)
            frame_count = getattr(img, "n_frames", 1)
            for frame_idx in range(frame_count):
                img.seek(frame_idx)
                out_file = doc_output_dir / f"page_{frame_idx + 1}.png"
                # Copy frame so seeking does not mutate reference before saving
                save_pil_image_300dpi(img.copy(), out_file)
                saved_paths.append(out_file)

    return saved_paths


def convert_office_or_text_to_pdf(file_bytes: bytes, filename: str, work_dir: Path) -> Path:
    """Convert Office/text/markup files (DOCX, PPTX, XLSX, ODT, TXT, MD, etc.) to PDF via LibreOffice."""
    soffice_bin = shutil.which("soffice") or shutil.which("libreoffice")
    if not soffice_bin:
        raise RuntimeError(
            "LibreOffice ('soffice') was not found on PATH. Install LibreOffice to render "
            "DOCX, PPTX, XLSX, ODT, RTF, or text/markup documents into page images."
        )

    suffix = Path(filename).suffix.lower()
    input_path = work_dir / f"source{suffix}"
    input_path.write_bytes(file_bytes)

    # Convert input document into a PDF inside work_dir
    subprocess.run(
        [
            soffice_bin,
            "--headless",
            "--convert-to",
            "pdf",
            "--outdir",
            str(work_dir),
            str(input_path),
        ],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    pdf_path = work_dir / "source.pdf"
    if not pdf_path.exists():
        raise RuntimeError(f"LibreOffice did not produce a PDF for '{filename}'.")

    return pdf_path


def extract_pages_from_office_or_text(
    file_bytes: bytes,
    filename: str,
    doc_output_dir: Path,
    dpi: int = 300,
) -> List[Path]:
    """Convert non-PDF/non-eBook documents to PDF via LibreOffice, then render pages at 300 DPI."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        pdf_path = convert_office_or_text_to_pdf(file_bytes, filename, Path(tmp_dir))
        return render_mupdf_document_to_pngs(pdf_path, doc_output_dir, dpi=dpi)


# Extension-to-handler dispatch table for clean extensibility
EXTENSION_HANDLERS: dict[str, Callable[[bytes, str, Path, int], List[Path]]] = {
    # Native PDF & eBook / comic formats supported directly by PyMuPDF
    ".pdf": extract_pages_from_mupdf_doc,
    ".epub": extract_pages_from_mupdf_doc,
    ".fb2": extract_pages_from_mupdf_doc,
    ".xps": extract_pages_from_mupdf_doc,
    ".oxps": extract_pages_from_mupdf_doc,
    ".cbz": extract_pages_from_mupdf_doc,
    # Image formats (single-page and multi-frame)
    ".png": extract_pages_from_image,
    ".jpg": extract_pages_from_image,
    ".jpeg": extract_pages_from_image,
    ".webp": extract_pages_from_image,
    ".bmp": extract_pages_from_image,
    ".tif": extract_pages_from_image,
    ".tiff": extract_pages_from_image,
    # Office, text & markup formats rendered via LibreOffice -> PDF -> PNG
    ".docx": extract_pages_from_office_or_text,
    ".doc": extract_pages_from_office_or_text,
    ".pptx": extract_pages_from_office_or_text,
    ".ppt": extract_pages_from_office_or_text,
    ".xlsx": extract_pages_from_office_or_text,
    ".xls": extract_pages_from_office_or_text,
    ".odt": extract_pages_from_office_or_text,
    ".odp": extract_pages_from_office_or_text,
    ".ods": extract_pages_from_office_or_text,
    ".rtf": extract_pages_from_office_or_text,
    ".txt": extract_pages_from_office_or_text,
    ".md": extract_pages_from_office_or_text,
    ".csv": extract_pages_from_office_or_text,
    ".html": extract_pages_from_office_or_text,
    ".htm": extract_pages_from_office_or_text,
}


def extract_document_pages_to_images(
    uploaded_file,
    output_folder_path: str | Path,
    dpi: int = 300,
) -> List[Path]:
    """
    Main entry point for a Streamlit UploadedFile.

    Creates `<output_folder_path>/<filename_stem>/` and saves pages as `page_1.png`,
    `page_2.png`, ... at `dpi` (default 300). Returns the ordered list of saved image paths.
    """
    if uploaded_file is None:
        raise ValueError("uploaded_file cannot be None.")

    filename = getattr(uploaded_file, "name", "document")
    file_bytes = uploaded_file.getvalue()
    if not file_bytes:
        raise ValueError(f"Uploaded file '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    handler = EXTENSION_HANDLERS.get(ext)
    if handler is None:
        supported = ", ".join(sorted(EXTENSION_HANDLERS.keys()))
        raise ValueError(f"Unsupported file extension '{ext}'. Supported types: {supported}")

    # Create `<main_output_folder>/<filename_stem>/`
    base_out = Path(output_folder_path)
    doc_folder = base_out / sanitize_stem(filename)
    doc_folder.mkdir(parents=True, exist_ok=True)

    # Extract and save page_1.png, page_2.png, ...
    return handler(file_bytes, filename, doc_folder, dpi)



# --------------------------------------------------------------------------- #
# Helper functions - folder of files extraction
# --------------------------------------------------------------------------- #

from dataclasses import dataclass

@dataclass
class ExtractedDocResult:
    """Tracks extraction outcome for a single file in a batch run."""

    source_path: Path
    output_dir: Path
    page_paths: List[Path]
    warnings: List[str]
    error: str | None = None


def resolve_unique_output_dir(
    base_output_dir: Path,
    relative_parent: Path,
    doc_stem: str,
) -> tuple[Path, str | None]:
    """
    Build `<base_output_dir>/<relative_parent>/<doc_stem>`.

    If that folder already exists and contains files/subfolders, increment a suffix
    `_(2)`, `_(3)`, ... until an unused folder name is found, returning a warning message.
    """
    # Preserve nested folder structure relative to the pasted input root folder
    target_parent = base_output_dir / relative_parent if str(relative_parent) != "." else base_output_dir
    initial_dir = target_parent / doc_stem

    # No collision if directory does not exist yet or is completely empty
    if not initial_dir.exists() or not any(initial_dir.iterdir()):
        return initial_dir, None

    # Collision detected: append _(2), _(3), ... until free
    counter = 2
    while True:
        candidate = target_parent / f"{doc_stem}_({counter})"
        if not candidate.exists() or not any(candidate.iterdir()):
            warning_msg = (
                f"Output folder '{initial_dir}' already exists; "
                f"saving to '{candidate}' instead."
            )
            return candidate, warning_msg
        counter += 1


def extract_bytes_to_dir(
    file_bytes: bytes,
    filename: str,
    doc_output_dir: Path,
    dpi: int = 300,
    extension_handlers: dict[str, Callable[[bytes, str, Path, int], List[Path]]] = EXTENSION_HANDLERS,
) -> List[Path]:
    """
    Core byte-level dispatcher shared by both single-file upload and folder batch extraction.
    Ensures `doc_output_dir` exists and invokes the matching handler from EXTENSION_HANDLERS.
    """
    if not file_bytes:
        raise ValueError(f"File '{filename}' is empty.")

    ext = Path(filename).suffix.lower()
    handler = extension_handlers.get(ext)
    if handler is None:
        supported = ", ".join(sorted(extension_handlers.keys()))
        raise ValueError(f"Unsupported file extension '{ext}'. Supported types: {supported}")

    doc_output_dir.mkdir(parents=True, exist_ok=True)
    return handler(file_bytes, filename, doc_output_dir, dpi)


def extract_folder_pages_to_images(
    input_folder_path: str | Path,
    output_folder_path: str | Path,
    dpi: int = 300,
    recursive: bool = True,
    extension_handlers: dict[str, Callable[[bytes, str, Path, int], List[Path]]] = EXTENSION_HANDLERS,
) -> List[ExtractedDocResult]:
    """
    Scan `input_folder_path` for supported documents, preserve relative subfolder structure
    under `output_folder_path`, and save `page_N.png` files at `dpi` (default 300).

    Warns and appends `_(2)` (etc.) when a target document output folder already exists.
    """
    input_root = Path(input_folder_path).expanduser().resolve()
    output_root = Path(output_folder_path).expanduser().resolve()

    if not input_root.exists() or not input_root.is_dir():
        raise NotADirectoryError(f"Input folder does not exist or is not a directory: {input_root}")

    output_root.mkdir(parents=True, exist_ok=True)

    # Collect files recursively or only top-level depending on `recursive`
    iterator = input_root.rglob("*") if recursive else input_root.glob("*")
    files = sorted(p for p in iterator if p.is_file())

    results: List[ExtractedDocResult] = []

    for file_path in files:
        # Skip hidden/system files (e.g., .DS_Store, ~$temp.docx)
        if file_path.name.startswith((".", "~$")):
            continue

        ext = file_path.suffix.lower()
        # Skip unsupported extensions quietly during folder scans so unrelated files don't break runs
        if ext not in extension_handlers:
            continue

        # Compute relative subfolder path (e.g., "reports/2026" or "." if directly in input_root)
        relative_parent = file_path.parent.relative_to(input_root)
        doc_stem = sanitize_stem(file_path.name)

        # Resolve target folder and generate warning if `_(2)` naming is triggered
        doc_output_dir, collision_warning = resolve_unique_output_dir(
            base_output_dir=output_root,
            relative_parent=relative_parent,
            doc_stem=doc_stem,
        )
        warnings = [collision_warning] if collision_warning else []

        try:
            file_bytes = file_path.read_bytes()
            page_paths = extract_bytes_to_dir(
                file_bytes=file_bytes,
                filename=file_path.name,
                doc_output_dir=doc_output_dir,
                dpi=dpi,
                extension_handlers=extension_handlers,
            )
            results.append(
                ExtractedDocResult(
                    source_path=file_path,
                    output_dir=doc_output_dir,
                    page_paths=page_paths,
                    warnings=warnings,
                )
            )
        except Exception as exc:
            # Record per-file failure without aborting remaining files in the folder
            results.append(
                ExtractedDocResult(
                    source_path=file_path,
                    output_dir=doc_output_dir,
                    page_paths=[],
                    warnings=warnings,
                    error=str(exc),
                )
            )

    return results


# ---------------------------------------------------------------------------
# second page functions
# ---------------------------------------------------------------------------


def _natural_page_sort_key(path: Path) -> Tuple[int, int, str]:
    """Sort page files naturally (e.g., page_2.png before page_10.png)."""
    match = re.search(r"(\d+)", path.stem)
    if match:
        return (0, int(match.group(1)), path.name.lower())
    return (1, 0, path.name.lower())


def list_page_images(folder: Path) -> List[Path]:
    """Return sorted image files directly inside `folder`."""
    if not folder.exists() or not folder.is_dir():
        return []
    return sorted(
        (
            item
            for item in folder.iterdir()
            if item.is_file()
            and not item.name.startswith(".")
            and item.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=_natural_page_sort_key,
    )


def get_expected_output_dir(
    input_root: Path,
    input_folder: Path,
    output_root: Path,
) -> Path:
    """
    Mirror the exact relative position of `input_folder` under `output_root`.

    Example:
        input_root   = ./extracted_pages
        input_folder = ./extracted_pages/books/2026/my_doc
        output_root  = ./parsed_documents
        result       = ./parsed_documents/books/2026/my_doc
    """
    rel_path = input_folder.relative_to(input_root)
    if str(rel_path) == ".":
        return output_root / input_folder.name
    return output_root / rel_path


def check_already_parsed(output_folder: Path) -> bool:
    """
    Check whether a document appears already parsed by verifying ALL three exist:
      1. The output folder itself (`output_folder` is a directory)
      2. At least one `.md` file inside `output_folder` (e.g., `<doc_name>.md`)
      3. An `images` subfolder inside `output_folder`
    """
    if not output_folder.exists() or not output_folder.is_dir():
        return False

    has_markdown = any(
        item.is_file() and item.suffix.lower() == ".md"
        for item in output_folder.iterdir()
    )
    images_dir = output_folder / "images"
    has_images_folder = images_dir.exists() and images_dir.is_dir()

    return has_markdown and has_images_folder


def build_documents_table_df(
    extracted_pages_root: str | Path = "./extracted_pages",
    output_root: str | Path = "./parsed_documents",
) -> pd.DataFrame:
    """
    Scan `extracted_pages_root` (including nested subfolders) for folders containing
    page images and build the initial DataFrame for Streamlit's `st.data_editor`.
    """
    in_root = Path(extracted_pages_root).expanduser()
    out_root = Path(output_root).expanduser()

    if not in_root.exists() or not in_root.is_dir():
        return pd.DataFrame(
            columns=[
                "input_folder",
                "page_count",
                "output_folder",
                "already_parsed",
                "parse_now",
                "DOI",
                "URL",
            ]
        )

    # Collect root + all nested subfolders in deterministic order
    candidate_folders = [in_root] + sorted(
        (p for p in in_root.rglob("*") if p.is_dir() and not p.name.startswith(".")),
        key=lambda p: str(p.relative_to(in_root)).lower(),
    )

    rows: List[Dict[str, Any]] = []
    for folder in candidate_folders:
        pages = list_page_images(folder)
        if not pages:
            # Only include folders that actually contain page images
            continue

        expected_out_dir = get_expected_output_dir(in_root, folder, out_root)
        already_done = check_already_parsed(expected_out_dir)

        rel_in = folder.relative_to(in_root)
        rel_out = expected_out_dir.relative_to(out_root) if expected_out_dir.is_relative_to(out_root) else expected_out_dir

        rows.append(
            {
                # Relative paths preserve exact nested hierarchy and remain readable in the table
                "input_folder": folder.name if str(rel_in) == "." else str(rel_in),
                "page_count": len(pages),
                "output_folder": str(rel_out),
                "already_parsed": already_done,
                # Default to parsing items that haven't been parsed yet
                "parse_now": not already_done,
                "DOI": "",
                "URL": "",
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# parsing functions
# ---------------------------------------------------------------------------


# --- Auto-scale bounding boxes ---
def infer_grid_extent(document, page_no: int, img_w: int, img_h: int) -> tuple[float, float]:
    page = document.pages.get(page_no) if document.pages else None
    coords = []
    for item, _ in document.iterate_items():
        for prov in getattr(item, "prov", []) or []:
            if prov.page_no == page_no:
                bb = prov.bbox
                coords.append((bb.l, bb.r, bb.t, bb.b))

    if not coords:
        return (float(img_w), float(img_h))

    max_x = max(max(abs(c[0]), abs(c[1])) for c in coords)
    max_y = max(max(abs(c[2]), abs(c[3])) for c in coords)

    if max(max_x, max_y) <= 1.05 and max(img_w, img_h) > 10:
        return (1.0, 1.0)
    if page and page.size and page.size.width and page.size.height:
        pw, ph = float(page.size.width), float(page.size.height)
        if max_x <= pw * 1.05 and max_y <= ph * 1.05:
            return (pw, ph)
    if max(max_x, max_y) <= 1000.0 and (img_w > 1200 or img_h > 1200):
        return (1000.0, 1000.0)
    return (float(img_w), float(img_h))


def bbox_to_pixels(bbox, img_w: int, img_h: int, src_w: float, src_h: float) -> tuple[int, int, int, int]:
    l, t, r, b = float(bbox.l), float(bbox.t), float(bbox.r), float(bbox.b)

    origin = getattr(bbox, "coord_origin", CoordOrigin.TOPLEFT)
    if origin == CoordOrigin.BOTTOMLEFT:
        y0, y1 = src_h - t, src_h - b
    else:
        y0, y1 = t, b

    x0, x1 = min(l, r), max(l, r)
    y0, y1 = min(y0, y1), max(y0, y1)

    sx, sy = img_w / src_w, img_h / src_h
    return (
        max(0, min(img_w, int(round(x0 * sx)))),
        max(0, min(img_h, int(round(y0 * sy)))),
        max(0, min(img_w, int(round(x1 * sx)))),
        max(0, min(img_h, int(round(y1 * sy)))),
    )


def _fmt_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "calculating..."
    return str(timedelta(seconds=int(round(seconds))))




REQUIRED_EDIT_COLS = {"input_folder", "parse_now", "DOI", "URL"}

def _to_bool(val) -> bool:
    """Safely normalize CSV/JSON boolean representations (True/False, 1/0, 'true'/'yes')."""
    if isinstance(val, bool):
        return val
    if pd.isna(val):
        return False
    if isinstance(val, (int, float)):
        return bool(val)
    return str(val).strip().lower() in {"true", "1", "yes", "y", "t"}


def load_saved_edits_from_upload(uploaded_file) -> tuple[dict[str, dict], list[str]]:
    """
    Validate an uploaded table and convert it into the `ss.step1_edits` mapping.
    Returns (edits_by_folder, warnings).
    """
    warnings: list[str] = []

    # 1. Parse file by extension
    name = uploaded_file.name.lower()
    if name.endswith(".csv"):
        df = pd.read_csv(uploaded_file, dtype={"DOI": "string", "URL": "string"})
    elif name.endswith(".json"):
        df = pd.read_json(uploaded_file)
    else:
        raise ValueError("Unsupported format. Please upload a .csv or .json file.")

    # 2. Schema check: must contain the join key + editable columns
    missing = REQUIRED_EDIT_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(sorted(missing))}")

    # 3. Clean keys and warn on duplicates (keep first occurrence)
    df["input_folder"] = df["input_folder"].fillna("").astype(str).str.strip()
    empty_keys = int((df["input_folder"] == "").sum())
    if empty_keys:
        warnings.append(f"Skipped {empty_keys} row(s) with an empty `input_folder`.")
    df = df[df["input_folder"] != ""]

    dupes = int(df["input_folder"].duplicated().sum())
    if dupes:
        warnings.append(f"Found {dupes} duplicate `input_folder` row(s); kept the first.")
        df = df.drop_duplicates(subset=["input_folder"], keep="first")

    # 4. Normalize values into the exact shape expected by `ss.step1_edits`
    restored: dict[str, dict] = {}
    for _, row in df.iterrows():
        key = row["input_folder"]
        doi = "" if pd.isna(row["DOI"]) else str(row["DOI"]).strip()
        url = "" if pd.isna(row["URL"]) else str(row["URL"]).strip()
        restored[key] = {
            "parse_now": _to_bool(row["parse_now"]),
            "DOI": doi,
            "URL": url,
        }

    return restored, warnings


def _unload_docling_model() -> None:
    """Release any previously loaded Docling model/processor from session_state and VRAM."""
    for key in ("model", "processor", "model_id"):
        if key in ss:
            obj = ss.pop(key)
            del obj

    ss.OCR_model_loaded = False
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def _load_docling_model(model_id: str = "ibm-granite/granite-docling-v2-2b") -> None:
    """Unload any prior model, load fresh weights, and persist references in session_state."""
    _unload_docling_model()

    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cuda",
    )

    ss.model_id = model_id
    ss.processor = processor
    ss.model = model
    ss.OCR_model_loaded = True


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.header("⚙️ Settings")

    output_imgs_path = Path(
            st.text_input(
                "Temporary images folder",
                value="./extracted_pages",
                help="Folder where extracted page images are temporarily stored before parsing."
            )
        ).expanduser().resolve()

    parsed_output_dir = Path(
            st.text_input(
                "Parsed documents folder",
                value="./parsed_documents",
                help="Folder where parsed document files are stored."
            )
        ).expanduser().resolve()



# --------------------------------------------------------------------------- #
# tab division
# --------------------------------------------------------------------------- #
tabs = st.tabs(["📄 Transform documents into images or upload images", "🗃️ Parse images folder"])


with tabs[0]:
    st.header(body="Here is where you define all images that need to be parsed")
    # ------------------------------- Uploaded files -------------------------------- #

    st.subheader(body="Upload document(s)")
    st.caption(body=
        f"Images of each page of all supported files will be saved in:\n\n"
        f"{output_imgs_path}.\n"
    )

    with st.expander(label="Upload documents", expanded=True, key="upload documents to be parsed", icon="📖"):
        uploaded = st.file_uploader(
            "Upload documents",
            accept_multiple_files=True,
            key="uploaded_files",
        #    type=None,
        )

        if st.button("▶ Extract pages as .png files in output image folder", type="primary", disabled=uploaded is None):
            if uploaded is None:
                st.warning("Please upload at least one document.")
            else:
                st.write(f"Extracting pages from **{len(uploaded)}** uploaded file(s) …")

                for uploaded_file in uploaded:
                    st.write(f"Processing `{uploaded_file.name}` …")
                    page_paths = extract_document_pages_to_images(
                        uploaded_file=uploaded_file,
                        output_folder_path=output_imgs_path,
                        dpi=300,
                    )

            
    # ---------------------------------- Folder ---------------------------------- #

    st.subheader(body="Parse an entire folder of documents")
    st.caption(body=
        f"Paste the path to a folder containing documents.\n\n"
        f"All supported files will be processed recursively, preserving subfolder structure.\n\n"
        f"All extracted images will be saved in:\n\n"
        f"{output_imgs_path}.\n"
    )

    with st.expander(label="Paste folder path", expanded=True, key="write folderpath to be parsed", icon="🗃️"):
        folder_input = st.text_input("Paste source folder path", placeholder="/path/to/documents")
        #batch_output_root = Path("./extracted_pages")

        if st.button(label="▶ Extract All Pages from Folder", type="primary", disabled=folder_input is None,) and folder_input.strip():
            try:
                batch_results = extract_folder_pages_to_images(
                    input_folder_path=folder_input.strip(),
                    output_folder_path=output_imgs_path,
                    dpi=300,
                    recursive=True,
                )

                total_pages = 0
                for item in batch_results:
                    # Surface any `_(2)` folder-rename warnings to the user
                    for warn in item.warnings:
                        st.warning(warn)

                    if item.error:
                        st.error(f"Failed '{item.source_path.name}': {item.error}")
                    else:
                        total_pages += len(item.page_paths)
                        st.write(f"Extracted {len(item.page_paths)} page(s) -> `{item.output_dir}`")

                st.success(f"Done. Extracted {total_pages} total page image(s) across {len(batch_results)} file(s).")

            except Exception as exc:
                st.error(str(exc))


    # ------------------------------ Camera snapshots ----------------------------- #

    st.subheader("Snapshot session → one document")
    st.caption(body=
        f"Capture multiple stills (or upload images).\n\n"
        f"They are treated as ordered pages and written to:\n\n"
        f"{output_imgs_path} in today's subfolder.\n\n"
        f"Video files are NOT accepted."
    )

    # ---- session state -------------------------------------------------- #
    if "snapshots" not in ss:
        ss.snapshots = []       # list[{"name": str, "bytes": bytes}]
    if "cam_key" not in ss:
        ss.cam_key = 0
    if "upload_key" not in ss:
        ss.upload_key = 0

    # ---- live camera ----------------------------------------------------- #

    with st.expander(label="Upload documents", expanded=False, key="upload images to be parsed", icon="🎞️"):
        st.markdown("**Capture snapshots**")
        try:
            cam = st.camera_input(
                "Take a snapshot", key=f"camera_{ss.cam_key}"
            )
        except Exception as exc:  # headless server, no camera device, etc.
            cam = None
            st.info(f"Camera unavailable here ({exc}). Use image uploads below.")

        if cam is not None:
            st.image(cam, caption="Current capture (not yet added)", width=280)
            if st.button("➕ Add this snapshot", key="add_camera"):
                ss.snapshots.append(
                    {"name": cam.name, "bytes": cam.getvalue()}
                )
                ss.cam_key += 1     # reset the camera widget
                st.rerun()

    # ---- upload fallback ------------------------------------------------- #
        uploads = st.file_uploader(
            "…or add image files as snapshots",
            type=["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"],
            accept_multiple_files=True,
            key=f"snap_upload_{ss.upload_key}",
        )
        if uploads and st.button("➕ Add uploaded images", key="add_uploads"):
            for item in uploads:
                ss.snapshots.append(
                    {"name": item.name, "bytes": item.getvalue()}
                )
            ss.upload_key += 1      # clear the uploader
            st.rerun()

    # ---- ordered page list ----------------------------------------------- #
        snapshots = ss.snapshots
        if snapshots:
            st.markdown(f"**Ordered pages ({len(snapshots)})**")
            for i, snap in enumerate(snapshots):
                col_thumb, col_name, col_up, col_down, col_remove = st.columns(
                    [1, 4, 0.6, 0.6, 0.6]
                )
                with col_thumb:
                    st.image(io.BytesIO(snap["bytes"]), width=84)
                with col_name:
                    st.write(f"`{i + 1}.` {snap['name']}")
                with col_up:
                    if st.button("↑", key=f"up_{i}", disabled=(i == 0)):
                        snapshots[i - 1], snapshots[i] = snapshots[i], snapshots[i - 1]
                        st.rerun()
                with col_down:
                    if st.button(
                        "↓", key=f"down_{i}", disabled=(i == len(snapshots) - 1)
                    ):
                        snapshots[i + 1], snapshots[i] = snapshots[i], snapshots[i + 1]
                        st.rerun()
                with col_remove:
                    if st.button("✕", key=f"rm_{i}"):
                        snapshots.pop(i)
                        st.rerun()
            st.caption("Order matters: page 1 is the first item.")
        else:
            st.info("No snapshots yet. Capture or upload at least one image.")

        st.text_input("session name (subfolder name)", value=f"snapshot_{datetime.now()}", key="snapshot_session_name")

        if st.button(
            "▶ Save snapshot session",
            type="primary",
            disabled=len(snapshots) == 0,
            key="run_camera",
        ):
            snapshot_imgs_path = Path(output_imgs_path) / ss.snapshot_session_name
            os.makedirs(snapshot_imgs_path, exist_ok=True)

            #output_root.mkdir(parents=True, exist_ok=True)
            st.write(f"Moving **{len(snapshots)}** snapshot(s) into:\n\n"
                    f"{snapshot_imgs_path}")

            saved_pages: List[Path] = []

            # Save each snapshot in its current ordered position as page_1.png, page_2.png, ... at 300 DPI
            for page_num, snap in enumerate(snapshots, start=1):
                out_file = snapshot_imgs_path / f"page_{page_num}.png"

                # Decode raw snapshot bytes into a PIL Image and write normalized PNG at 300 DPI
                with Image.open(io.BytesIO(snap["bytes"])) as img:
                    save_pil_image_300dpi(img.copy(), out_file)

                saved_pages.append(out_file)

            st.success(f"Saved {len(saved_pages)} ordered page(s) to `{snapshot_imgs_path}`.")

            # clear snapshots after saving so the next session starts fresh
            ss.snapshots = []
            st.rerun()



# ------------------ Streamlit UI ------------------ #
with tabs[1]:
    st.header(body="Here is where you parse all images with metadata")

    # ------------------------------- check images folder -------------------------------- #

    st.subheader(body="Operating table of document folders with page images")
    st.caption(body=
        f"Check input data and select which folders to parse,\n\n"
        f"Check what have already been parsed and what is new,\n\n"
        f"Manage metadata,\n\n"
        f"Parsed output will be saved in:\n\n"
        f"{output_imgs_path}.\n"
    )

    # Build fresh table and merge any prior user edits (parse_now, DOI, URL) by input_folder
    fresh_df = build_documents_table_df(output_imgs_path, parsed_output_dir)

    if "step1_edits" not in ss:
        ss.step1_edits = {}  # dict[input_folder, {"parse_now": bool, "DOI": str, "URL": str}]

    # ------------------------------- import saved table -------------------------------- #
    uploaded_table = st.file_uploader(
        "Import previously saved table (optional)",
        type=["csv", "json"],
        key="step1_saved_table_uploader",
        help="Must include columns: input_folder, parse_now, DOI, URL.",
    )

    if "step1_last_upload_id" not in ss:
        ss.step1_last_upload_id = None

    if uploaded_table is not None and uploaded_table.file_id != ss.step1_last_upload_id:
        try:
            imported_edits, import_warnings = load_saved_edits_from_upload(uploaded_table)

            # Merge imported rows into existing session edits (imported wins for matching folders)
            ss.step1_edits.update(imported_edits)
            ss.step1_last_upload_id = uploaded_table.file_id

            # Only count keys that actually exist in the current workspace for user clarity
            matched_count = sum(1 for k in imported_edits if k in set(fresh_df["input_folder"]))
            st.success(
                f"Imported {len(imported_edits)} row(s) "
                f"({matched_count} matched current folders)."
            )
            for msg in import_warnings:
                st.warning(msg)

            # Reset editor widget state if needed so visual checkboxes/text refresh cleanly
            ss.pop("docs_to_parse_editor", None)

        except Exception as exc:
            st.error(f"Could not import table: {exc}")

    # ------------------------------- create new table -------------------------------- #
    
    if not fresh_df.empty:
        for idx, row in fresh_df.iterrows():
            key = row["input_folder"]
            if key in ss.step1_edits:
                saved = ss.step1_edits[key]
                fresh_df.at[idx, "parse_now"] = saved.get("parse_now", row["parse_now"])
                fresh_df.at[idx, "DOI"] = saved.get("DOI", row["DOI"])
                fresh_df.at[idx, "URL"] = saved.get("URL", row["URL"])

        edited_df = st.data_editor(
            fresh_df,
            key="docs_to_parse_editor",
            width='stretch',
            hide_index=True,
            # Lock pre-filled/computed columns so only user inputs are edited
            disabled=["input_folder", "page_count", "output_folder", "already_parsed"],
            column_config={
                "input_folder": st.column_config.TextColumn("Input Folder"),
                "page_count": st.column_config.NumberColumn("Pages", format="%d"),
                "output_folder": st.column_config.TextColumn("Output Folder"),
                "already_parsed": st.column_config.CheckboxColumn("Already Parsed"),
                "parse_now": st.column_config.CheckboxColumn("Parse Now"),
                "DOI": st.column_config.TextColumn("DOI"),
                "URL": st.column_config.TextColumn("URL"),
            },
        )

        # Persist user edits in session state across reruns
        for _, row in edited_df.iterrows():
            ss.step1_edits[row["input_folder"]] = {
                "parse_now": bool(row["parse_now"]),
                "DOI": str(row["DOI"] or "").strip(),
                "URL": str(row["URL"] or "").strip(),
            }

        # Quick inspection of rows ticked for parsing
        selected_rows = edited_df[edited_df["parse_now"] == True]
        st.caption(
            f"Selected for parsing: {len(selected_rows)} of {len(edited_df)} document folder(s).\n\n"
            f"Total page images: {selected_rows['page_count'].sum()}")

    else:
        st.info(f"No folders with page images found under `{output_imgs_path}`.")



    # ------------------------------- start parsing process -------------------------------- #

    # Guard: only run if the table exists and at least one folder is ticked
    can_run = (
        "edited_df" in locals()
        and not edited_df.empty
        and (edited_df["parse_now"] == True).any()
    )


    col_load, col_unload = st.columns([2, 1])

    with col_load:
        reload_clicked = st.button(
            "Reload Docling 2b" if ss.OCR_model_loaded else "Load Docling 2b",
            type="primary",
            key="load_docling_2b_btn",
            help="Deletes any previously loaded model from memory and reloads it into session_state.",
        )

    with col_unload:
        if st.button("Unload", disabled=not ss.OCR_model_loaded, key="unload_docling_2b_btn"):
            _unload_docling_model()
            st.rerun()

    if reload_clicked:
        with st.spinner("Clearing previous model and loading Docling 2b..."):
            _load_docling_model("ibm-granite/granite-docling-v2-2b")
        st.rerun()

        '''

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        ss.model = AutoModelForImageTextToText.from_pretrained(
            ss.model_id,
            quantization_config=bnb_config,
            device_map="cuda",
        )
        
        '''
        ss.OCR_model_loaded = True


    run_clicked = st.button(
        "▶ Start parsing selected folders",
        type="primary",
        disabled=not can_run,
        key="run_ocr_batch",
    )

    if run_clicked:
        selected_df = edited_df[edited_df["parse_now"] == True]
        in_root = Path(output_imgs_path).expanduser()
        out_root = Path(parsed_output_dir).expanduser()
        out_root.mkdir(parents=True, exist_ok=True)

        # Pre-count total pages across selected folders for progress & ETA
        folder_jobs = []
        total_pages = 0
        for _, row in selected_df.iterrows():
            rel_in = str(row["input_folder"])
            in_dir = in_root if rel_in == in_root.name else (in_root / rel_in)
            out_dir = get_expected_output_dir(in_root, in_dir, out_root)
            page_files = list_page_images(in_dir)
            folder_jobs.append((row, in_dir, out_dir, page_files))
            total_pages += len(page_files)

        progress_bar = st.progress(0.0, text="Starting batch...")
        status_box = st.empty()
        log_box = st.empty()
        preview_box = st.empty()
        logs: list[str] = []

        def log(msg: str) -> None:
            logs.append(msg)
            log_box.code("\n".join(logs[-25:]))

        completed_pages = 0
        durations: list[float] = []
        t_start = time.perf_counter()

        for doc_idx, (row, in_dir, out_dir, page_files) in enumerate(folder_jobs, start=1):
            # 1. Recreate exact subfolder structure + images/ folder
            images_dir = out_dir / "images"
            out_dir.mkdir(parents=True, exist_ok=True)
            images_dir.mkdir(parents=True, exist_ok=True)

            overlay_dir = out_dir / "overlays"
            overlay_dir.mkdir(parents=True, exist_ok=True)

            doc_name = out_dir.name
            md_path = out_dir / f"{doc_name}.md"
            temp_md_path = out_dir / f"temp_{doc_name}.md"

            doi = str(row.get("DOI") or "").strip()
            url = str(row.get("URL") or "").strip()

            # 2. Build the top-level .md structure (header + optional metadata)
            md_lines = [
                f"# {doc_name}",
                "",
                "=== METADATA ===",
                "",
                f"- **Source folder:** `{in_dir}`",
            ]
            if doi:
                md_lines.append(f"- **DOI:** {doi}")
            if url:
                md_lines.append(f"- **URL:** {url}")
            md_lines.extend(["", "=== METADATA ===", ""])

            log(f"[{doc_idx}/{len(folder_jobs)}] Prepared `{out_dir}` ({len(page_files)} page(s))")

            # 3. Iterate page by page
            for page_num, page_path in enumerate(page_files, start=1):
                p_start = time.perf_counter()
                max_side = 1800 ## PARAM TO BE MOVED IN SIDEBAR!!

                try:

                    # --- Run Granite Docling VLM ---
                    with Image.open(page_path).convert("RGB") as image:                   
                        vlm_image = image.copy()
                        
                    if max(vlm_image.size) > max_side:
                        vlm_image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
                        
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "image": vlm_image},
                                {"type": "text", "text": "<doclang>"},
                            ],
                        }
                    ]
                    inputs = ss.processor.apply_chat_template(
                        messages,
                        add_generation_prompt=True,
                        tokenize=True,
                        return_dict=True,
                        return_tensors="pt",
                    )
                    inputs = {
                        k: (v.to(ss.model.device, dtype=torch.bfloat16) if v.is_floating_point() else v.to(ss.model.device))
                        for k, v in inputs.items()
                    }

                    with torch.inference_mode():
                        output = ss.model.generate(
                            **inputs,
                            max_new_tokens=8192,  # lower from 16384; raise only if pages truncate
                            do_sample=False,
                            use_cache=True,
                        )

                    input_len = inputs["input_ids"].shape[1]
                    doclang = ss.processor.decode(output[0, input_len:], skip_special_tokens=False)
                    doclang = doclang.removesuffix(ss.processor.tokenizer.eos_token)

                    del output, inputs

                    # --- Deserialize DocLang -> DoclingDocument ---
                    deserializer = DocLangDocDeserializer()
                    doc = deserializer.deserialize_str(doclang)

                    w, h = image.size
                    src_w, src_h = infer_grid_extent(doc, page_no=1, img_w=w, img_h=h)
                    #print(f"Image size: {w}x{h} | Detected bbox grid: {src_w}x{src_h} | Scale: ({w/src_w:.3f}, {h/src_h:.3f})")

                    # --- Draw layout overlay ---
                    canvas = image.copy()
                    draw = ImageDraw.Draw(canvas)

                    for item, _level in doc.iterate_items():
                        prov = getattr(item, "prov", None)
                        if not prov:
                            continue
                        label = str(getattr(item, "label", None) or type(item).__name__)
                        px0, py0, px1, py1 = bbox_to_pixels(prov[0].bbox, w, h, src_w, src_h)
                        draw.rectangle([px0, py0, px1, py1], outline="red", width=3)
                        draw.text((px0 + 4, max(0, py0 - 14)), label, fill="red")

                    overlay_path = overlay_dir / f"overlay_{page_num}.png"
                    canvas.save(overlay_path)
                    # print(f"Saved layout overlay to {overlay_path}")

                    # --- Crop detected pictures using the scaled pixel boxes ---
                    pic_paths: dict[int, Path] = {}
                    for i, pic in enumerate(doc.pictures):
                        prov = getattr(pic, "prov", None)
                        if not prov:
                            continue
                        px0, py0, px1, py1 = bbox_to_pixels(prov[0].bbox, w, h, src_w, src_h)
                        if px1 > px0 and py1 > py0:
                            cropped = image.crop((px0, py0, px1, py1))
                            img_path = images_dir / f"page_{page_num}__figure_{i+1}.png"
                            cropped.save(img_path)
                            pic_paths[id(pic)] = Path("images") / f"page_{page_num}__figure_{i+1}.png"

                    # Attach page image so save_as_markdown can resolve referenced artifacts
                    if doc.pages and 1 in doc.pages and doc.pages[1].image is None:
                        doc.pages[1].image = ImageRef.from_pil(image, dpi=144)

                    # --- Export Markdown (artifacts_dir is relative to md_path.parent) ---
                    doc.save_as_markdown(
                        filename=temp_md_path,
                        artifacts_dir=Path("images"),
                        image_mode=ImageRefMode.REFERENCED,
                    )

                    # Clean up any extra files docling-core wrote into ./output/images and point links to figure_N.png
                    md_text = temp_md_path.read_text(encoding="utf-8")
                    
                    generated_refs = []
                    for line in md_text.splitlines():
                        if line.startswith("![") and "(images/" in line:
                            start = line.index("(images/") + 1
                            end = line.index(")", start)
                            generated_refs.append(Path(line[start:end]).name)

                    for idx, ref_name in enumerate(generated_refs):
                        target_name = f"page_{page_num}__figure_{idx+1}.png"
                        extra_file = images_dir / ref_name
                        if ref_name != target_name and extra_file.exists():
                            extra_file.unlink()
                        md_text = md_text.replace(f"](images/{ref_name})", f"](images/{target_name})")

                    # md_path.write_text(md_text, encoding="utf-8")
                    # print(f"Saved Markdown to {md_path} and images to {images_dir}")

                    md_lines.extend([
                        "---",
                        f"## Page {page_num}",
                        "",
                        md_text,
                        "",
                    ])
                except torch.OutOfMemoryError as e:
                    for var_name in ("output", "inputs", "vlm_image", "canvas", "doc"):
                        if var_name in locals():
                            del locals()[var_name]
                    gc.collect()
                    torch.cuda.empty_cache()
                    st.error(f"CUDA OOM on page {page_num} (`{page_path.name}`): \n\n"
                             f"{e}")
                except Exception as e:
                    st.error(f"Docling error on page {page_num} (`{page_path.name}`): \n\n"
                             f"{e}")

                else:
                    # Save after every page so progress is never lost; keeps portable `images/...` paths
                    full_md_text = "\n".join(md_lines).strip() + "\n"
                    md_path.write_text(full_md_text, encoding="utf-8")

                    durations.append(time.perf_counter() - p_start)
                    completed_pages += 1

                    avg_sec = sum(durations) / len(durations)
                    eta_sec = avg_sec * max(0, total_pages - completed_pages)
                    frac = completed_pages / total_pages if total_pages else 1.0

                    status_box.markdown(
                        f"**Doc {doc_idx}/{len(folder_jobs)}:** `{row['input_folder']}`\n\n"
                        f"**Page {page_num}/{len(page_files)}**\n\n"
                        f"**Elapsed:** `{_fmt_eta(time.perf_counter() - t_start)}`\n\n"
                        f"**ETA:** `{_fmt_eta(eta_sec)}`"
                    )

                    progress_bar.progress(
                        frac,
                        text=f"{completed_pages}/{total_pages} pages ({frac*100:.1f}%)",
                    )
                    log(f"  Saved page {page_num} -> `{md_path}`")

                # clean-up
                finally:
                    for obj_name in ("cropped", "canvas", "doc", "deserializer", "output", "inputs", "vlm_image", "image"):
                        obj = locals().get(obj_name)
                        if obj is not None and hasattr(obj, "close"):
                            try:
                                obj.close()
                            except Exception:
                                pass
                        if obj_name in locals():
                            locals()[obj_name] = None
                    gc.collect()
                    if torch.cuda.is_available() and (page_num % 5 == 0):
                        torch.cuda.empty_cache()

            os.remove(temp_md_path)

        st.success(f"Done. Processed {completed_pages} page(s) across {len(folder_jobs)} folder(s).")