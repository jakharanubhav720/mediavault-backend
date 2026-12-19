import json
import os
import uuid
import shutil
import tempfile
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse
from fastapi.staticfiles import StaticFiles

from database import DB_PATH, get_connection, init_db
from cloud_storage import (
    check_connection as check_b2_connection,
    delete_file as delete_b2_file,
    download_file as download_b2_file,
    generate_download_url,
    upload_file_path as upload_b2_file,
)

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = Path(os.getenv("MEDIAVAULT_UPLOAD_DIR", BASE_DIR / "uploads"))
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
MAX_FILE_BYTES = int(os.getenv("MAX_FILE_MB", "50")) * 1024 * 1024
ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".mp4", ".mov", ".webm", ".avi"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
print("main.py imported OK", flush=True)


def ai():
    """Import the AI helpers lazily so the web server always starts quickly."""
    import ai_search
    return ai_search


app = FastAPI(title="MediaVault API", version="1.2.0", description="FastAPI + SQLite backend with image similarity search")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/uploads", StaticFiles(directory=str(UPLOAD_DIR)), name="uploads")


@app.on_event("startup")
def startup():
    init_db()


def public_item(row):
    item = dict(row)
    item.pop("embedding", None)
    item.pop("object_key", None)
    try:
        item["tags"] = json.loads(item.get("tags") or "[]")
    except (TypeError, ValueError):
        item["tags"] = []
    if item.get("storage_backend") == "b2":
        item["url"] = f"/media/{item['id']}/file"
    else:
        item["url"] = f"/uploads/{item['stored_filename']}"
    return item


def materialize_media(row):
    """Return (path, should_delete) for local or B2-backed media."""
    if row["storage_backend"] == "b2":
        suffix = Path(row["filename"]).suffix.lower()
        path = UPLOAD_DIR / f"cache-{uuid.uuid4().hex}{suffix}"
        download_b2_file(row["object_key"], path)
        return path, True
    return UPLOAD_DIR / row["stored_filename"], False


def materialize_image_rows(rows):
    """Create a temporary local view for the existing dHash grouping helper."""
    temp_dir = tempfile.TemporaryDirectory(prefix="mediavault-duplicates-")
    local_rows = []
    root = Path(temp_dir.name)
    try:
        for row in rows:
            if row["media_type"] != "Image":
                continue
            source, cleanup = materialize_media(row)
            destination = root / f"{row['id']}{Path(row['filename']).suffix.lower()}"
            if source.exists():
                shutil.copy2(source, destination)
            if cleanup:
                source.unlink(missing_ok=True)
            if destination.exists():
                item = dict(row)
                item["stored_filename"] = destination.name
                local_rows.append(item)
        return temp_dir, local_rows
    except Exception:
        temp_dir.cleanup()
        raise


def read_media_rows():
    with get_connection() as conn:
        return conn.execute("SELECT * FROM media ORDER BY created_at DESC, id DESC").fetchall()


def save_upload(file_path: Path, original_name: str, content_type: str, data: bytes, media_type: str):
    description = original_name
    embedding = None
    tags = []
    sha256 = None
    phash = None
    object_key = None
    storage_backend = "local"

    try:
        ai_description, record = ai().build_record(file_path, media_type, original_name)
        if ai_description:
            description = ai_description
        embedding = json.dumps(record)
    except Exception as exc:
        print(f"Embedding generation failed: {exc!r}", flush=True)

    if media_type == "Image":
        try:
            from media_features import image_fingerprints, tag_image
            sha256, phash = image_fingerprints(file_path)
            tags = tag_image(file_path)
        except Exception as exc:
            print(f"Automatic tagging/fingerprinting skipped: {exc!r}", flush=True)

    if STORAGE_BACKEND == "b2":
        object_key = f"media/{uuid.uuid4().hex}{file_path.suffix.lower()}"
        upload_b2_file(file_path, object_key, content_type)
        storage_backend = "b2"

    try:
        with get_connection() as conn:
            cursor = conn.execute(
                """INSERT INTO media
                (filename, stored_filename, media_type, mime_type, size_bytes,
                 description, embedding, tags, sha256, phash, storage_backend, object_key)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (original_name, file_path.name, media_type, content_type, len(data),
                 description, embedding, json.dumps(tags), sha256, phash,
                 storage_backend, object_key),
            )
            row = conn.execute(
                "SELECT * FROM media WHERE id = ?",
                (cursor.lastrowid,),
            ).fetchone()
        return row
    except Exception:
        if object_key:
            try:
                delete_b2_file(object_key)
            except Exception as cleanup_error:
                print(f"Cloud rollback failed for {object_key}: {cleanup_error!r}", flush=True)
        raise


@app.get("/")
def root():
    return {"project": "MediaVault", "status": "running", "docs": "/docs"}


def directory_size_bytes(root: Path, excluded_names=None, excluded_files=None) -> int:
    """Return regular-file bytes while skipping virtual environments and generated data."""
    if not root.exists() or not root.is_dir():
        return 0
    excluded = set(excluded_names or ())
    excluded_file_names = set(excluded_files or ())
    total = 0
    for current, dirs, files in os.walk(root):
        dirs[:] = [name for name in dirs if name not in excluded and not name.startswith(".")]
        for name in files:
            if name in excluded_file_names:
                continue
            try:
                total += (Path(current) / name).stat().st_size
            except (FileNotFoundError, PermissionError, OSError):
                continue
    return total


@app.get("/storage/usage")
def storage_usage():
    """Report real on-disk usage for the backend areas MediaVault can inspect."""
    photo_bytes = 0
    video_bytes = 0
    photo_count = 0
    video_count = 0
    for path in UPLOAD_DIR.iterdir():
        if not path.is_file():
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if path.suffix.lower() in IMAGE_EXTENSIONS:
            photo_bytes += size
            photo_count += 1
        elif path.suffix.lower() in ALLOWED_EXTENSIONS - IMAGE_EXTENSIONS:
            video_bytes += size
            video_count += 1

    database_bytes = 0
    for candidate in (DB_PATH, Path(str(DB_PATH) + "-wal"), Path(str(DB_PATH) + "-shm")):
        try:
            if candidate.is_file():
                database_bytes += candidate.stat().st_size
        except OSError:
            continue

    backend_bytes = directory_size_bytes(
        BASE_DIR,
        excluded_names={"uploads", "venv", ".venv", "__pycache__", "node_modules", ".git", ".next"},
        excluded_files={DB_PATH.name, DB_PATH.name + "-wal", DB_PATH.name + "-shm"},
    )
    model_roots = {
        Path(os.getenv("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub",
        Path(os.getenv("TORCH_HOME", Path.home() / ".cache" / "torch")),
    }
    model_bytes = sum(directory_size_bytes(path) for path in model_roots)

    return {
        "photos": {"bytes": photo_bytes, "count": photo_count},
        "videos": {"bytes": video_bytes, "count": video_count},
        "database": {"bytes": database_bytes},
        "backend": {"bytes": backend_bytes},
        "ai_models": {"bytes": model_bytes},
        "backend_total_bytes": photo_bytes + video_bytes + database_bytes + backend_bytes + model_bytes,
        "scope_note": "Backend figures are measured on the API host. Frontend assets are measured separately in the browser.",
    }


@app.get("/health")
def health():
    helper = ai()
    cloud_status = "disabled"
    if STORAGE_BACKEND == "b2":
        try:
            check_b2_connection()
            cloud_status = "connected"
        except Exception as exc:
            cloud_status = f"error: {type(exc).__name__}"
    return {
        "status": "ok",
        "image_model": helper.current_image_model(),
        "text_search": helper.current_text_model(),
        "embedding_backend": "local_siglip2",
        "storage_backend": STORAGE_BACKEND,
        "cloud_storage": cloud_status,
    }


@app.post("/media", status_code=201)
async def upload_media(file: UploadFile = File(...)):
    original_name = Path(file.filename or "upload").name
    extension = Path(original_name).suffix.lower()
    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, "Unsupported file type.")
    content_type = file.content_type or "application/octet-stream"
    if extension in IMAGE_EXTENSIONS and not content_type.startswith("image/"):
        raise HTTPException(400, "File extension and content type do not match.")
    if extension not in IMAGE_EXTENSIONS and not content_type.startswith("video/"):
        raise HTTPException(400, "File extension and content type do not match.")
    data = await file.read(MAX_FILE_BYTES + 1)
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, f"File exceeds the {MAX_FILE_BYTES // (1024 * 1024)} MB limit.")
    stored_name = f"{uuid.uuid4().hex}{extension}"
    path = UPLOAD_DIR / stored_name
    path.write_bytes(data)
    media_type = "Image" if extension in IMAGE_EXTENSIONS else "Video"
    try:
        row = save_upload(path, original_name, content_type, data, media_type)
    except Exception as exc:
        path.unlink(missing_ok=True)
        raise HTTPException(500, f"Could not save media: {type(exc).__name__}")
    if row["storage_backend"] == "b2":
        path.unlink(missing_ok=True)
    return public_item(row)


@app.get("/media")
def list_media(
    q: Optional[str] = Query(default=None, max_length=200),
    media_type: str = Query(default="All", pattern="^(All|Image|Video)$"),
):
    # Remove stale database entries whose uploaded files no longer exist.
    # This prevents broken image/video cards from returning after a refresh.
    with get_connection() as conn:
        stale_rows = conn.execute("SELECT id, stored_filename, storage_backend FROM media").fetchall()
        stale_ids = [
            row["id"] for row in stale_rows
            if row["storage_backend"] != "b2"
            and not (UPLOAD_DIR / row["stored_filename"]).is_file()
        ]
        if stale_ids:
            conn.executemany("DELETE FROM media WHERE id = ?", [(media_id,) for media_id in stale_ids])

        if media_type == "All":
            rows = conn.execute("SELECT * FROM media ORDER BY created_at DESC, id DESC").fetchall()
        else:
            rows = conn.execute("SELECT * FROM media WHERE media_type = ? ORDER BY created_at DESC, id DESC", (media_type,)).fetchall()
    items = [public_item(row) for row in rows]
    if q:
        term = q.casefold()
        items = [item for item in items if term in item["filename"].casefold() or term in item["description"].casefold()]
    return {"count": len(items), "items": items}


@app.post("/media/reindex")
def reindex_media():
    """Rebuild embeddings for every stored file with the current model."""
    helper = ai()
    rows = read_media_rows()
    updated = 0
    failures = []

    for row in rows:
        path = None
        cleanup_path = False
        try:
            path, cleanup_path = materialize_media(row)
            if not path.exists():
                failures.append(row["id"])
                continue
            description, record = helper.build_record(path, row["media_type"], row["filename"])
            tags = []
            sha256 = phash = None
            if row["media_type"] == "Image":
                from media_features import image_fingerprints, tag_image
                sha256, phash = image_fingerprints(path)
                tags = tag_image(path)
            with get_connection() as conn:
                conn.execute(
                    "UPDATE media SET embedding = ?, description = ?, tags = ?, sha256 = ?, phash = ? WHERE id = ?",
                    (json.dumps(record), description or row["description"], json.dumps(tags), sha256, phash, row["id"]),
                )
            updated += 1
        except Exception as error:
            print(f"Reindex failed for media {row['id']}: {error!r}", flush=True)
            failures.append(row["id"])
        finally:
            if cleanup_path and path:
                path.unlink(missing_ok=True)

    return {"updated": updated, "failed_ids": failures, "model": helper.current_image_model()}


@app.post("/duplicates/scan")
def scan_duplicates():
    """Refresh image fingerprints, then return exact and visually similar groups."""
    from media_features import duplicate_groups, image_fingerprints
    rows = read_media_rows()
    indexed, failed = 0, []
    temp_dir = tempfile.TemporaryDirectory(prefix="mediavault-dhash-")
    temp_root = Path(temp_dir.name)
    try:
        materialized = []
        for row in rows:
            if row["media_type"] != "Image":
                continue
            try:
                source, cleanup = materialize_media(row)
                target = temp_root / f"{row['id']}{Path(row['filename']).suffix.lower()}"
                shutil.copy2(source, target)
                if cleanup:
                    source.unlink(missing_ok=True)
                item = dict(row)
                item["stored_filename"] = target.name
                materialized.append(item)
                sha256, phash = image_fingerprints(target)
                with get_connection() as conn:
                    conn.execute("UPDATE media SET sha256 = ?, phash = ? WHERE id = ?",
                                 (sha256, phash, row["id"]))
                indexed += 1
            except Exception as exc:
                failed.append(row["id"])
                print(f"Duplicate scan failed for {row['id']}: {exc!r}", flush=True)
        groups = duplicate_groups(materialized, temp_root)
        return {"scanned": indexed, "failed_ids": failed, "group_count": len(groups), "groups": groups}
    finally:
        temp_dir.cleanup()


@app.get("/duplicates")
def get_duplicates():
    from media_features import duplicate_groups
    temp_dir, materialized = materialize_image_rows(read_media_rows())
    try:
        groups = duplicate_groups(materialized, temp_dir.name)
        return {"group_count": len(groups), "groups": groups}
    finally:
        temp_dir.cleanup()


@app.get("/albums")
def get_smart_albums():
    """Build smart albums dynamically from saved AI tags."""
    albums = {}
    for row in read_media_rows():
        if row["media_type"] != "Image":
            continue
        try:
            tags = json.loads(row["tags"] or "[]")
        except (TypeError, ValueError, KeyError):
            tags = []
        for tag in tags:
            name = tag.get("album")
            if not name:
                continue
            album = albums.setdefault(name, {"name": name, "slug": name.lower().replace(" & ", "-").replace(" ", "-"), "count": 0, "items": []})
            album["count"] += 1
            item = public_item(row)
            item["tags"] = tags
            album["items"].append(item)
    return {"count": len(albums), "albums": sorted(albums.values(), key=lambda album: album["name"])}


@app.get("/albums/{slug}")
def get_smart_album(slug: str):
    data = get_smart_albums()
    for album in data["albums"]:
        if album["slug"] == slug:
            return album
    raise HTTPException(404, "Smart album not found. Re-index images to generate AI tags.")


@app.get("/media/{media_id}/file")
def serve_media_file(media_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Media not found.")
    if row["storage_backend"] == "b2":
        try:
            return RedirectResponse(generate_download_url(row["object_key"]), status_code=307)
        except Exception as exc:
            raise HTTPException(502, f"Cloud download unavailable: {type(exc).__name__}")
    local_path = UPLOAD_DIR / row["stored_filename"]
    if not local_path.is_file():
        raise HTTPException(404, "Local media file not found.")
    return RedirectResponse(f"/uploads/{row['stored_filename']}", status_code=307)


@app.get("/media/{media_id}")
def get_media(media_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
    if not row:
        raise HTTPException(404, "Media not found.")
    return public_item(row)


@app.delete("/media/{media_id}")
def delete_media(media_id: int):
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM media WHERE id = ?", (media_id,)).fetchone()
        if not row:
            raise HTTPException(404, "Media not found.")
        # Remove the cloud object before deleting its database reference.
        if row["storage_backend"] == "b2":
            try:
                delete_b2_file(row["object_key"])
            except Exception as exc:
                raise HTTPException(502, f"Cloud deletion failed: {type(exc).__name__}")
        conn.execute("DELETE FROM media WHERE id = ?", (media_id,))
    (UPLOAD_DIR / row["stored_filename"]).unlink(missing_ok=True)
    return {"message": "Media deleted", "id": media_id}


@app.get("/search/ai")
def ai_search(q: str = Query(min_length=1, max_length=500)):
    rows = read_media_rows()

    try:
        results = ai().search_media(q.strip(), rows)
    except Exception as exc:
        print(f"AI search error: {exc!r}", flush=True)
        raise HTTPException(502, f"AI search failed: {type(exc).__name__}")

    return {
        "query": q,
        "count": len(results),
        "items": [public_item(row) for row in results],
    }


@app.post("/search/visual")
async def visual_search(file: UploadFile = File(...)):
    original_name = Path(file.filename or "reference.png").name
    extension = Path(original_name).suffix.lower()

    if extension not in IMAGE_EXTENSIONS:
        raise HTTPException(400, "Upload a PNG, JPG, JPEG, WEBP, or GIF image.")

    content_type = file.content_type or "image/jpeg"

    if not content_type.startswith("image/"):
        raise HTTPException(400, "The reference file must be an image.")

    data = await file.read(MAX_FILE_BYTES + 1)

    if not data:
        raise HTTPException(400, "The reference image is empty.")

    if len(data) > MAX_FILE_BYTES:
        raise HTTPException(413, "Reference image exceeds the file-size limit.")

    temp_path = UPLOAD_DIR / f"query-{uuid.uuid4().hex}{extension}"

    try:
        temp_path.write_bytes(data)
        helper = ai()

        try:
            query = helper.image_vector(temp_path)
        except ValueError as exc:
            raise HTTPException(400, f"Could not process the reference image: {exc}")

        ranked = []
        not_indexed = 0

        for row in read_media_rows():
            if row["media_type"] != "Image":
                continue

            entry = helper.load_record(row["embedding"]).get("img")

            # Only compare vectors produced by the same model as the reference image.
            if not entry or entry.get("model") != query["model"] or not entry.get("vec"):
                not_indexed += 1
                continue

            score = helper.cosine_similarity(query["vec"], entry["vec"])
            item = dict(row)
            item["similarity"] = round(score, 4)  # Keep raw cosine for ranking.
            # Calibrate the displayed relevance score: unrelated pairs around 0.54
            # should not look like 54% matches. Exact matches remain 100%.
            relevance_floor = float(os.getenv("VISUAL_MATCH_FLOOR", "0.60"))
            calibrated = (score - relevance_floor) / max(1e-9, 1.0 - relevance_floor)
            item["match_percent"] = round(min(1.0, max(0.0, calibrated)) * 100, 1)
            ranked.append(item)

        ranked.sort(key=lambda item: item["similarity"], reverse=True)

        return {
            "count": len(ranked),
            "model": query["model"],
            "not_indexed": not_indexed,
            "items": [public_item(item) for item in ranked],
        }

    except HTTPException:
        raise
    except Exception as exc:
        print(f"Visual search error: {exc!r}", flush=True)
        raise HTTPException(502, f"Visual search failed: {type(exc).__name__}")
    finally:
        temp_path.unlink(missing_ok=True)
