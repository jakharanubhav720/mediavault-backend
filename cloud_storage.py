"""Backblaze B2 storage adapter using its S3-compatible API.

The client is created lazily so local development continues to work when B2
credentials are not configured. Set STORAGE_BACKEND=b2 to enable cloud storage.
"""
import os
from pathlib import Path

import boto3
from botocore.config import Config


def _client():
    required = ("B2_ENDPOINT_URL", "B2_KEY_ID", "B2_APPLICATION_KEY", "B2_REGION")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        raise RuntimeError("Missing Backblaze configuration: " + ", ".join(missing))

    return boto3.client(
        "s3",
        endpoint_url=os.environ["B2_ENDPOINT_URL"],
        aws_access_key_id=os.environ["B2_KEY_ID"],
        aws_secret_access_key=os.environ["B2_APPLICATION_KEY"],
        region_name=os.environ["B2_REGION"],
        config=Config(signature_version="s3v4", s3={"addressing_style": "path"}),
    )


def _bucket():
    value = os.getenv("B2_BUCKET_NAME")
    if not value:
        raise RuntimeError("B2_BUCKET_NAME is not configured")
    return value


def upload_file_path(file_path: Path, object_key: str, content_type: str):
    extra = {"ContentType": content_type}
    _client().upload_file(str(file_path), _bucket(), object_key, ExtraArgs=extra)
    return object_key


def download_file(object_key: str, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    _client().download_file(_bucket(), object_key, str(destination))
    return destination


def generate_download_url(object_key: str, expires_in: int = 3600):
    return _client().generate_presigned_url(
        "get_object",
        Params={"Bucket": _bucket(), "Key": object_key},
        ExpiresIn=expires_in,
    )


def delete_file(object_key: str):
    _client().delete_object(Bucket=_bucket(), Key=object_key)


def check_connection():
    _client().head_bucket(Bucket=_bucket())
    return True
