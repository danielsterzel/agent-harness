from fastmcp.utilities.types import Image
from agentic_tools.files import ImageFile, read_file as _read_file
from pathlib import Path


async def read_file(filepath: Path, start_line: int = 1, end_line: int | None = None):
    res = await _read_file(filepath, start_line, end_line)
    if isinstance(res, ImageFile):
        fmt = res.mime_type.split("/")[-1]
        return [
            f"Image: {res.width}x{res.height}, {res.color_model}, {res.file_size} bytes",
            Image(data=res.content, format=fmt),
        ]
    return res
