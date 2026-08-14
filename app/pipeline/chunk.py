from dataclasses import dataclass

CHUNK_SIZE_CHARS = 3200  # ~800 tokens
CHUNK_OVERLAP_CHARS = 400  # ~100 tokens


@dataclass
class Chunk:
    text: str
    index: int


def chunk_text(text: str) -> list[Chunk]:
    """Splits on paragraph boundaries where possible, packing paragraphs
    into ~CHUNK_SIZE_CHARS windows with overlap, rather than embedding the
    whole document as a single vector."""
    text = text.strip()
    if not text:
        return []

    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidate = f"{current}\n\n{paragraph}" if current else paragraph
        if len(candidate) > CHUNK_SIZE_CHARS and current:
            chunks.append(current)
            overlap = current[-CHUNK_OVERLAP_CHARS:] if len(current) > CHUNK_OVERLAP_CHARS else current
            current = f"{overlap}\n\n{paragraph}"
        else:
            current = candidate
    if current:
        chunks.append(current)

    # A single paragraph longer than CHUNK_SIZE_CHARS (no natural break)
    # still needs hard splitting so no chunk is unbounded.
    final: list[str] = []
    for c in chunks:
        if len(c) <= CHUNK_SIZE_CHARS * 1.5:
            final.append(c)
        else:
            for i in range(0, len(c), CHUNK_SIZE_CHARS):
                final.append(c[i : i + CHUNK_SIZE_CHARS])

    return [Chunk(text=t, index=i) for i, t in enumerate(final)]
