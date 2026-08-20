FROM python:3.12-slim

# System deps required by the ingestion pipeline:
#  - poppler-utils  -> pdf2image (convert_from_path) for OCR fallback on scanned PDFs
#  - tesseract-ocr  -> pytesseract OCR fallback for photographed documents
#  - libgl1/libglib (via opencv-style deps) are not needed since we don't use cv2,
#    but pdf2image needs poppler's pdftoppm binary, tesseract needs its binary.
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        poppler-utils \
        tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first (better layer caching).
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code.
COPY app/ ./app/

# pydantic-settings reads .env if present; we do NOT copy the local .env so
# secrets are only injected via environment at deploy time.
ENV PYTHONUNBUFFERED=1

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]