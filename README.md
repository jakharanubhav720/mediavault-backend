# MediaVault Backend

FastAPI and SQLite backend for MediaVault, with local AI-powered media search and organization.

## AI search

MediaVault uses the local SigLIP 2 Base model for image and text embeddings. The shared embedding space supports semantic text-to-image search and uploaded-reference image search.

Optional Gemini Vision captions can generate readable descriptions for uploaded images when `GEMINI_API_KEY` is configured. Captions are descriptive metadata; semantic embeddings are generated locally.

## Requirements

- Python 3.10 or newer
- Apple Silicon Mac or a compatible PyTorch machine
- 16 GB RAM recommended
- Several GB of free disk space for model weights and tokenizer files

## Setup (macOS)

Run from the backend repository folder:

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create or update `.env`:

```env
SIGLIP2_MODEL_ID=google/siglip2-base-patch16-256
SIGLIP2_TEXT_MIN_SCORE=0.08
GEMINI_API_KEY=
MEDIAVAULT_UPLOAD_DIR=uploads
MAX_FILE_MB=50
```

## Start the backend

```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

- API: http://127.0.0.1:8000
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

The first image upload or search downloads the SigLIP 2 model and processor. The model is loaded lazily and reused. On Apple Silicon, PyTorch MPS is used when available; otherwise processing runs on CPU.

## Existing media

After updating the backend, regenerate image embeddings and organization tags:

```bash
curl -X POST http://127.0.0.1:8000/media/reindex
```

Check that the response reports `siglip2-base-patch16-256` and no failed IDs.

## Search and organization

- Image semantic search compares text embeddings with stored image embeddings.
- Visual search compares an uploaded reference image with stored image embeddings.
- Similarity values are ranking signals, not calibrated probabilities.
- Video files are searchable by filename and description; video frames are not currently embedded.
- Automatic category tags use the local image/text embedding space.
- Duplicate detection uses SHA-256 and perceptual difference hashing. Files are never deleted automatically.
- Smart albums group tagged images into categories.

## API routes

- `GET /health`
- `POST /media` multipart field `file`
- `GET /media?q=term&media_type=All|Image|Video`
- `GET /media/{id}`
- `DELETE /media/{id}`
- `POST /media/reindex`
- `GET /search/ai?q=describe%20an%20image`
- `POST /search/visual` multipart field `file`
- `POST /duplicates/scan`
- `GET /duplicates`
- `GET /albums`
- `GET /albums/{slug}`

## Frontend connection

For the Next.js frontend, set:

```env
NEXT_PUBLIC_MEDIAVAULT_API_URL=http://127.0.0.1:8000
```

Restart the frontend development server after changing this variable.

## Deployment note

The local model requires substantially more memory than a small free-tier web instance. Use a machine with sufficient RAM for this backend configuration.

## Backblaze B2 object storage

MediaVault can store new image and video originals in a private Backblaze B2 bucket through its S3-compatible API. Existing local media rows remain readable; the additive SQLite migration marks those rows as local. SigLIP 2 embeddings, AI tags, and SHA-256/dHash fingerprints remain in SQLite.

1. Create a **private** B2 bucket and an application key restricted to that bucket with read, write, and delete access.
2. Copy the bucket's S3 endpoint and region from the Backblaze console.
3. Install dependencies with `pip install -r requirements.txt`.
4. Copy `.env.example` to `.env` and set:
   - `STORAGE_BACKEND=b2`
   - `B2_BUCKET_NAME`
   - `B2_ENDPOINT_URL=https://s3.<region>.backblazeb2.com`
   - `B2_REGION`
   - `B2_KEY_ID`
   - `B2_APPLICATION_KEY`
5. Restart FastAPI. Check `GET /health`; `cloud_storage` should report `connected`.

Keep `.env` private and never commit real B2 credentials. B2-backed files are served through short-lived pre-signed download URLs. Reindexing and duplicate scans temporarily download objects for local AI processing and remove those temporary copies afterward. The API currently enforces the existing `MAX_FILE_MB` upload limit.

Set `STORAGE_BACKEND=local` to retain the original local-storage behavior.
