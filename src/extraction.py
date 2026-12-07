"""Document text extraction for PDF, DOCX, and TXT files (Milestone 2 Step 2)."""

from __future__ import annotations

import io
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .models import Document, Segment

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}
_TXT_SECTION = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+[A-Z].{2,80}|SECTION\s+\d+[:.\s-].{2,80})$")


class ExtractionError(Exception):
    """Raised when a document cannot be read or contains no extractable text."""


def _decode_text(raw: bytes, name: str) -> str:
    if b"\x00" in raw[:4096] and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        raise ExtractionError(f"'{name}' appears to be binary rather than plain text")
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _extract_txt(raw: bytes, name: str) -> list[Segment]:
    text = _decode_text(raw, name)
    segments: list[Segment] = []
    section: str | None = None
    buffer: list[str] = []

    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").replace("\r", "\n")):
        stripped = block.strip()
        if not stripped:
            continue
        first_line = stripped.splitlines()[0].strip()
        if _TXT_SECTION.match(first_line) and len(first_line.split()) <= 12:
            if buffer:
                joined = "\n\n".join(buffer)
                segments.append(Segment(text=joined, section=section, original_text=joined))
                buffer.clear()
            section = first_line
        buffer.append(stripped)

    if buffer:
        joined = "\n\n".join(buffer)
        segments.append(Segment(text=joined, section=section, original_text=joined))
    return segments or [Segment(text=text, original_text=text)]


_WINRT_OCR_SCRIPT = r"""
param([string]$Folder)
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await($op, $type) {
    $t = $asTask.MakeGenericMethod($type).Invoke($null, @($op))
    $t.Wait()
    $t.Result
}
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage((New-Object Windows.Globalization.Language('en-US')))
if (-not $engine) { $engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }
if (-not $engine) { throw "No Windows OCR language pack available." }
$out = @{}
foreach ($f in Get-ChildItem -Path $Folder -Filter '*.png' | Sort-Object Name) {
    $file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync($f.FullName)) ([Windows.Storage.StorageFile])
    $stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
    try {
        $dec = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bmp = Await ($dec.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $res = Await ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
        $lines = @($res.Lines | ForEach-Object { $_.Text })
        $out[$f.Name] = ($lines -join [Environment]::NewLine)
    } finally {
        $stream.Dispose()
    }
}
$out | ConvertTo-Json -Compress
"""


def _ocr_pdf_pages(pdf, page_numbers: list[int], dpi: int = 200) -> dict[int, str]:
    """Run OCR on image-only PDF pages using Windows Media OCR (or pytesseract if installed)."""
    if not page_numbers:
        return {}
    if sys.platform == "win32":
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for page_no in page_numbers:
                pix = pdf[page_no - 1].get_pixmap(dpi=dpi)
                pix.save(str(tmp_dir / f"page_{page_no:05d}.png"))
            ps_path = tmp_dir / "ocr.ps1"
            ps_path.write_text(_WINRT_OCR_SCRIPT, encoding="utf-8")
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(ps_path), "-Folder", str(tmp_dir)],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            if proc.returncode == 0 and proc.stdout.strip():
                parsed = json.loads(proc.stdout)
                return {
                    page_no: str(parsed.get(f"page_{page_no:05d}.png", "")).strip()
                    for page_no in page_numbers
                }
    try:
        import pytesseract
        from PIL import Image

        results: dict[int, str] = {}
        for page_no in page_numbers:
            pix = pdf[page_no - 1].get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            results[page_no] = pytesseract.image_to_string(img).strip()
        return results
    except Exception:
        return {}


def _extract_pdf(raw: bytes, name: str) -> list[Segment]:
    import pymupdf

    try:
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise ExtractionError(f"'{name}' is password protected")
            segments: list[Segment] = []
            empty_pages: list[int] = []
            for page_no, page in enumerate(pdf, start=1):
                blocks = page.get_text("blocks", sort=True)
                text = "\n\n".join(b[4].strip() for b in blocks if b[6] == 0 and b[4].strip())
                if not text:
                    empty_pages.append(page_no)
                segments.append(Segment(text=text, page=page_no, original_text=text))
            if empty_pages:
                ocr_texts = _ocr_pdf_pages(pdf, empty_pages)
                for seg in segments:
                    if seg.page in ocr_texts and ocr_texts[seg.page]:
                        seg.text = ocr_texts[seg.page]
                        seg.original_text = ocr_texts[seg.page]
            return segments
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError(f"Could not parse PDF '{name}': {exc}") from exc


def _extract_docx(raw: bytes, name: str) -> list[Segment]:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    try:
        doc = docx.Document(io.BytesIO(raw))
    except Exception as exc:
        raise ExtractionError(f"Could not parse DOCX '{name}': {exc}") from exc

    segments: list[Segment] = []
    section: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        if buffer:
            joined = "\n\n".join(buffer)
            segments.append(Segment(text=joined, section=section, original_text=joined))
            buffer.clear()

    for child in doc.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name or "") if para.style else ""
            if style_name.startswith("Heading"):
                flush()
                section = text
            buffer.append(text)
        elif tag == "tbl":
            table = Table(child, doc)
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            rows = [r for r in rows if r.replace("|", "").strip()]
            if rows:
                buffer.append("\n".join(rows))

    flush()
    return segments


_EXTRACTORS = {
    ".txt": _extract_txt,
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
}


def extract_document(source: str | Path | bytes, name: str | None = None) -> Document:
    """Extract text and page/section metadata from a file path or raw bytes."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ExtractionError(f"File not found: '{path}'")
        doc_name = name or path.name
        raw = path.read_bytes()
    elif isinstance(source, (bytes, bytearray)):
        if not name:
            raise ExtractionError("A filename is required when extracting from bytes")
        doc_name = name
        raw = bytes(source)
    else:
        raise ExtractionError("Unsupported source type")

    ext = Path(doc_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ExtractionError(f"Unsupported file type '{ext}' for '{doc_name}'")

    segments = _EXTRACTORS[ext](raw, doc_name)
    if not any(seg.text.strip() for seg in segments):
        hint = " Scanned PDFs require OCR and are not supported." if ext == ".pdf" else ""
        raise ExtractionError(f"No extractable text found in '{doc_name}'.{hint}")

    return Document(name=doc_name, file_type=ext[1:], segments=segments)
