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


## Backblaze B2 cloud storage

To store new uploads in Backblaze B2, set `STORAGE_BACKEND=b2` and configure `B2_ENDPOINT_URL`, `B2_KEY_ID`, `B2_APPLICATION_KEY`, `B2_REGION`, and `B2_BUCKET_NAME` in your private `.env` file. The endpoint must match the bucket region, and the application key must have list, read, write, and delete access to that bucket. Never commit `.env` or share its credentials.

The backend keeps a local working copy for SigLIP 2 indexing and also uploads the original to B2. Media URLs are returned as short-lived signed B2 URLs. Existing local records remain local; new uploads follow the selected backend. `GET /storage/usage` includes B2 object count and total bytes when B2 is enabled.
