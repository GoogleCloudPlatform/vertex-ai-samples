import os
import pathlib
import subprocess
import tarfile
import tempfile
import uuid
from datetime import datetime
from typing import Optional, Union

from google.auth import credentials as auth_credentials
from google.cloud import storage
from google.cloud.aiplatform import utils


def _is_excluded_from_pr_archive(filepath: str) -> bool:
    """Exclude PR-controlled CI scripts and build artifacts from child build archives."""
    path = pathlib.PurePosixPath(filepath)
    parts = path.parts
    if not parts or path.is_absolute() or ".." in parts:
        return True
    return parts[0] == ".cloud-build" or (
        len(parts) >= 2 and parts[0] == "workspace" and parts[1] == "env"
    )


def _filter_trusted_cloud_build(
    tarinfo: tarfile.TarInfo,
) -> Optional[tarfile.TarInfo]:
    """Skip Python bytecode caches when packaging trusted .cloud-build/ files."""
    parts = pathlib.PurePosixPath(tarinfo.name).parts
    if "__pycache__" in parts or tarinfo.name.endswith(".pyc"):
        return None
    return tarinfo


def download_file(bucket_name: str, blob_name: str, destination_file: str) -> str:
    """Copies a remote GCS file to a local path"""
    remote_file_path = "".join(["gs://", "/".join([bucket_name, blob_name])])

    subprocess.check_output(
        ["gcloud", "storage", "cp", remote_file_path, destination_file], encoding="UTF-8"
    )

    return destination_file


def upload_file(
    local_file_path: str,
    remote_file_path: str,
) -> str:
    """Copies a local file to a GCS path"""
    subprocess.check_output(
        ["gcloud", "storage", "cp", local_file_path, remote_file_path], encoding="UTF-8"
    )

    return remote_file_path


def archive_code_and_upload(staging_bucket: str):
    # Archive source in current directory, replacing PR .cloud-build/ with the trusted copy
    unique_id = uuid.uuid4()
    source_archived_filename = f"source_archived_{unique_id}.tar.gz"
    source_archived_file = os.path.join(
        tempfile.gettempdir(), source_archived_filename
    )
    trusted_cloud_build_dir = pathlib.Path(__file__).resolve().parent.parent

    git_files = subprocess.check_output(
        ["git", "ls-tree", "-r", "HEAD", "--name-only"], encoding="UTF-8"
    ).split("\n")

    try:
        with tarfile.open(source_archived_file, "w:gz") as tar:
            for file in git_files:
                if (
                    len(file) > 0
                    and not _is_excluded_from_pr_archive(file)
                    and os.path.exists(file)
                ):
                    tar.add(file)
            tar.add(
                str(trusted_cloud_build_dir),
                arcname=".cloud-build",
                filter=_filter_trusted_cloud_build,
            )

        # Upload archive to GCS bucket
        source_archived_file_gcs = upload_file(
            local_file_path=source_archived_file,
            remote_file_path="/".join(
                [staging_bucket, "code_archives", source_archived_filename]
            ),
        )
    finally:
        if os.path.exists(source_archived_file):
            os.remove(source_archived_file)

    print(f"Uploaded source code archive to {source_archived_file_gcs}")

    return source_archived_file_gcs


def download_blob_into_memory(
    bucket_name: str, blob_name: str, download_as_text: Optional[bool] = False
) -> Union[bytes, str]:
    """
    Downloads a blob into memory as byte or as text if
    download_as_text is set to True.
    """

    storage_client = storage.Client()

    bucket = storage_client.bucket(bucket_name)

    # Construct a client side representation of a blob.
    blob = bucket.blob(blob_name)

    # Download the blob content
    if download_as_text:
        contents = blob.download_as_text()
    else:
        contents = blob.download_as_bytes()

    print(f"Downloaded storage object {blob_name} from bucket {bucket_name}.")

    return contents
