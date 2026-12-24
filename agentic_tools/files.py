from __future__ import annotations
from enum import StrEnum
import magic
from pathlib import Path
from dataclasses import dataclass
from PIL import Image
from io import BytesIO
import asyncio
from pypdf import PdfReader
from docx import Document


class MIME(StrEnum): ...


class ImageMIME(MIME):
    IMAGE_JPEG = "image/jpeg"
    IMAGE_PNG = "image/png"


class BinaryDocumentMIME(MIME):
    APPLICATION_PDF = "application/pdf"
    APPLICATION_OFFICE_DOC = (
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    )


class TextMIME(MIME):
    JAVASCRIPT = "application/javascript"
    APPLICATION_JSON = "application/json"
    APPLICATION_XML = "application/xml"
    APPLICATION_YAML = "application/yaml"


def _read_image(content: bytes, mime_type: str, file_size: int) -> ImageFile:

    if mime_type not in set(ImageMIME):
        raise TypeError("Read file called on non-image type file")

    with Image.open(BytesIO(content)) as image:
        width, height = image.size
        mode = image.mode

    return ImageFile(
        content=content,
        mime_type=mime_type,
        file_size=file_size,
        width=width,
        height=height,
        color_model=mode.lower(),
    )


def _read_binary_document(
    content: bytes, mime_type: str, file_size: int
) -> BinaryDocumentFile:
    if mime_type not in set(BinaryDocumentMIME):
        raise TypeError(
            "Incorrect type passed into _read_binary_document method. Method accepts .pdf and .docx files"
        )

    if BinaryDocumentMIME(mime_type) == BinaryDocumentMIME.APPLICATION_PDF:
        reader = PdfReader(BytesIO(content))

        pages: dict[int, str] = {
            i: page.extract_text() or "" for i, page in enumerate(reader.pages, start=1)
        }
        pages_with_images = [
            i for i, page in enumerate(reader.pages, start=1) if len(page.images) > 0
        ]
        pdf_text = "\n".join(pages.values())

        contains_images = any(len(page.images) > 0 for page in reader.pages)

        return BinaryDocumentFile(
            content=pdf_text,
            mime_type=mime_type,
            file_size=file_size,
            page_count=len(reader.pages),
            pages_content_dict=pages,
            pages_with_images=pages_with_images,
            contains_images=contains_images,
        )

    document = Document(BytesIO(content))
    docx_text = "\n".join(paragraph.text for paragraph in document.paragraphs)
    contains_images = bool(document.inline_shapes)

    return BinaryDocumentFile(
        content=docx_text,
        mime_type=mime_type,
        file_size=file_size,
        contains_images=contains_images,
    )


def _read_text(
    content: str, file_size: int, start: int, mime_type: str, end: int | None = None
) -> TextFile:

    if mime_type not in set(TextMIME) and not mime_type.startswith("text/"):
        raise TypeError("Read text function called on a non text file type")

    lines = content.splitlines(keepends=True)

    if end is None:
        end = len(lines)
    result = "".join(lines[start - 1 : end])

    text_format = mime_type.split("/")[-1].lower()
    return TextFile(
        content=result,
        mime_type=mime_type,
        file_size=file_size,
        start_line=start,
        end_line=end,
        text_format=text_format,
    )


async def read_file(
    filepath: Path, start_line: int = 1, end_line: int | None = None
) -> FileContent:
    """Read a file from the workspace.

    Supports text files and images.
    For text files, optionally specify a range of lines.
    Line numbers are 1-based and both bounds are inclusive.
    If end_line is omitted, reads until the end of the file.
    """

    file_content = await asyncio.to_thread(filepath.read_bytes)
    mime_type = magic.from_buffer(file_content, mime=True)
    file_size = len(file_content)

    if mime_type in set(ImageMIME):
        return _read_image(
            content=file_content, mime_type=mime_type, file_size=file_size
        )

    elif mime_type.startswith("text/") or mime_type in set(TextMIME):
        file_text_content = file_content.decode("utf-8")

        if start_line < 1 or (end_line is not None and end_line < start_line):
            raise ValueError(
                "Passed in args are incorrect. Start line must be bigger than 1 and less than end line"
            )

        return _read_text(
            content=file_text_content,
            mime_type=mime_type,
            start=start_line,
            end=end_line,
            file_size=file_size,
        )
    elif mime_type in set(BinaryDocumentMIME):
        return _read_binary_document(
            content=file_content, mime_type=mime_type, file_size=file_size
        )
    else:
        raise ValueError("Unsupported MIME type")


def _write_file(
    filepath: Path, content: str, overwrite: bool = False
) -> FileWriteReport:

    mode = "w" if overwrite else "x"
    try:
        filepath.parent.mkdir(parents=True, exist_ok=True)

        with filepath.open(mode, encoding="utf-8") as file:
            file.write(content)
    except FileExistsError:
        return FileWriteReport(
            filepath=filepath,
            saved_bytes_count=0,
            overwrite_allowed=overwrite,
            success=False,
            error_msg=f"Tried overwritting file with path: {filepath} with overwrite parameter set to False",
        )
    except PermissionError:
        return FileWriteReport(
            filepath=filepath,
            saved_bytes_count=0,
            overwrite_allowed=overwrite,
            success=False,
            error_msg=f"Permission Error when writing file with filepath: {filepath}. Where relevant permissions given?",
        )

    bytes_written = len(content.encode("utf-8"))
    return FileWriteReport(
        filepath=filepath,
        saved_bytes_count=bytes_written,
        overwrite_allowed=overwrite,
        success=True,
    )


async def write_file(
    filepath: Path,
    content: str,
    overwrite: bool = False,
) -> FileWriteReport:
    return await asyncio.to_thread(_write_file, filepath, content, overwrite)


def _edit_file(
    filepath: Path,
    mime_type: str,
    content: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> FileEditReport:
    """Pass in None to end_line to read to the end of the file"""
    if mime_type not in set(TextMIME) and not mime_type.startswith("text/"):
        raise TypeError("Unsupported edit file type")

    added_lines = None
    removed_lines = None
    try:
        file_content = filepath.read_text(encoding="utf-8")
        lines = file_content.splitlines(keepends=True)

        if end_line is None:
            end_line = len(lines)

        if not 1 <= start_line <= end_line <= len(lines):
            raise ValueError("Invalid line range")

        new_lines = content.splitlines(keepends=True)

        if new_lines and end_line < len(lines):
            if not new_lines[-1].endswith(("\n", "\r")):
                new_lines[-1] += "\n"

        added_lines = dict(enumerate(new_lines, start=start_line))

        removed_lines = dict(
            enumerate(lines[start_line - 1 : end_line], start=start_line)
        )
        lines[start_line - 1 : end_line] = new_lines

        filepath.write_text("".join(lines), encoding="utf-8")

        return FileEditReport(
            filepath=filepath,
            added_lines=added_lines,
            removed_lines=removed_lines,
            success=True,
        )

    except FileNotFoundError:
        return FileEditReport(
            filepath=filepath,
            removed_lines=removed_lines,
            added_lines=added_lines,
            success=False,
            error_msg=f"Filepath {filepath} does not exist.",
        )

    except PermissionError:
        return FileEditReport(
            filepath=filepath,
            removed_lines=removed_lines,
            added_lines=added_lines,
            success=False,
            error_msg=f"{filepath}: Permission Denied",
        )


async def edit_file(
    filepath: Path,
    mime_type: str,
    content: str,
    start_line: int = 1,
    end_line: int | None = None,
) -> FileEditReport:
    return await asyncio.to_thread(
        _edit_file, filepath, mime_type, content, start_line, end_line
    )


@dataclass
class FileContent:
    content: str | bytes

    mime_type: str | None
    file_size: int


@dataclass
class ImageFile(FileContent):
    width: int
    height: int
    color_model: str


@dataclass
class TextFile(FileContent):
    text_format: str

    start_line: int = 1
    end_line: int | None = None


@dataclass
class BinaryDocumentFile(FileContent):
    page_count: int | None = None
    pages_content_dict: dict[int, str] | None = None
    pages_with_images: list[int] | None = None
    contains_images: bool = False


@dataclass
class FileWriteReport:
    filepath: Path
    saved_bytes_count: int

    overwrite_allowed: bool
    success: bool
    error_msg: str | None = None


@dataclass
class FileEditReport:
    filepath: Path
    success: bool

    added_lines: dict[int, str] | None = None
    removed_lines: dict[int, str] | None = None
    error_msg: str | None = None
