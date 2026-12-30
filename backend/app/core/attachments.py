"""Private local storage for citizen complaint evidence."""

import os
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException, UploadFile

MAX_ATTACHMENT_BYTES = 8 * 1024 * 1024
ALLOWED_TYPES = {
    "application/pdf": b"%PDF-",
    "image/jpeg": b"\xff\xd8\xff",
    "image/png": b"\x89PNG\r\n\x1a\n",
}


def storage_root() -> Path:
    configured = os.getenv("ATTACHMENT_STORAGE_DIR")
    root = Path(configured) if configured else Path(__file__).resolve().parents[2] / "private_uploads"
    root.mkdir(parents=True, exist_ok=True)
    return root.resolve()


async def save_upload(upload: UploadFile) -> tuple[str, str, int]:
    chunks: list[bytes] = []
    size = 0
    while chunk := await upload.read(64 * 1024):
        size += len(chunk)
        if size > MAX_ATTACHMENT_BYTES:
            raise HTTPException(status_code=413, detail="Attachments must be 8 MB or smaller.")
        chunks.append(chunk)
    data = b"".join(chunks)
    media_type = (upload.content_type or "").split(";", 1)[0].lower()
    signature = ALLOWED_TYPES.get(media_type)
    if signature is None or not data.startswith(signature):
        raise HTTPException(status_code=415, detail="Upload a valid PDF, JPEG, or PNG file.")
    storage_key = uuid4().hex
    destination = storage_root() / storage_key
    destination.write_bytes(data)
    return storage_key, media_type, size


def attachment_path(storage_key: str) -> Path:
    if len(storage_key) != 32 or any(c not in "0123456789abcdef" for c in storage_key):
        raise HTTPException(status_code=404, detail="Attachment not found.")
    path = storage_root() / storage_key
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Attachment file is unavailable.")
    return path
