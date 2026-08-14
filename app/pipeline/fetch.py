import tempfile
from pathlib import Path

import httpx


class FetchError(Exception):
    pass


async def fetch_file(file_url: str, file_name: str) -> Path:
    suffix = Path(file_name).suffix or ""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            response = await client.get(file_url)
            response.raise_for_status()
    except httpx.HTTPError as exc:
        raise FetchError(f"Could not download source file: {exc}") from exc

    fd = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        fd.write(response.content)
    finally:
        fd.close()
    return Path(fd.name)
