"""On-demand OCR for uploaded evidence, limited to officer review."""

import os

from fastapi import HTTPException

MAX_PDF_PAGES = 5
MAX_EXTRACTED_CHARS = 20_000


def extract_attachment_text(path, media_type: str) -> str:
    try:
        import fitz
        import pytesseract
        from PIL import Image
    except ImportError as error:
        raise HTTPException(
            status_code=503,
            detail="OCR dependencies are not installed. Install the backend requirements and restart the API.",
        ) from error

    languages = os.getenv("OCR_LANGUAGES", "eng")
    if media_type.startswith("image/"):
        try:
            text = pytesseract.image_to_string(
                Image.open(path), lang=languages, timeout=30
            )
        except pytesseract.TesseractNotFoundError as error:
            raise HTTPException(
                status_code=503,
                detail="Tesseract OCR is not installed or is not on PATH.",
            ) from error
        except RuntimeError as error:
            raise HTTPException(status_code=422, detail="OCR could not read this image.") from error
        return text.strip()[:MAX_EXTRACTED_CHARS]

    if media_type != "application/pdf":
        raise HTTPException(status_code=415, detail="OCR supports PDF, JPEG, and PNG evidence.")

    try:
        document = fitz.open(path)
    except Exception as error:
        raise HTTPException(status_code=422, detail="The PDF could not be opened.") from error
    try:
        if document.page_count > MAX_PDF_PAGES:
            raise HTTPException(
                status_code=413,
                detail=f"OCR is limited to the first {MAX_PDF_PAGES} pages of a PDF.",
            )
        page_text = []
        for page in document:
            pixmap = page.get_pixmap(matrix=fitz.Matrix(1.5, 1.5), alpha=False)
            image = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
            try:
                page_text.append(pytesseract.image_to_string(
                    image, lang=languages, timeout=30
                ).strip())
            except pytesseract.TesseractNotFoundError as error:
                raise HTTPException(
                    status_code=503,
                    detail="Tesseract OCR is not installed or is not on PATH.",
                ) from error
            except RuntimeError as error:
                raise HTTPException(status_code=422, detail="OCR timed out on a PDF page.") from error
        return "\n\n".join(page_text).strip()[:MAX_EXTRACTED_CHARS]
    finally:
        document.close()
