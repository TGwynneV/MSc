"""Download pinned dataset files with checksum verification and atomic writes."""

from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path

import httpx

from daimonion.config import get_paths
from daimonion.data.registry import DatasetSpec, SourceFile
from daimonion.logsetup import get_logger

log = get_logger(__name__)

_CHUNK = 1 << 20
_RETRIES = 3


class ChecksumError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def raw_dir(spec: DatasetSpec) -> Path:
    return get_paths().raw / spec.key / spec.source.revision[:12]


def _github_url(spec: DatasetSpec, file: SourceFile) -> str:
    return (
        f"https://raw.githubusercontent.com/{spec.source.repo}/{spec.source.revision}/{file.path}"
    )


def _download_http(url: str, target: Path) -> None:
    partial = target.with_name(target.name + ".partial")
    for attempt in range(1, _RETRIES + 1):
        try:
            with (
                httpx.stream("GET", url, follow_redirects=True, timeout=60.0) as response,
                partial.open("wb") as handle,
            ):
                response.raise_for_status()
                for chunk in response.iter_bytes(_CHUNK):
                    handle.write(chunk)
            os.replace(partial, target)
            return
        except httpx.HTTPError as exc:
            log.warning("Download attempt %d/%d failed for %s: %s", attempt, _RETRIES, url, exc)
            if attempt == _RETRIES:
                raise
            time.sleep(2**attempt)


def _download_hf(spec: DatasetSpec, file: SourceFile, target: Path) -> None:
    from huggingface_hub import hf_hub_download

    cached = Path(
        hf_hub_download(
            spec.source.repo, file.path, repo_type="dataset", revision=spec.source.revision
        )
    )
    partial = target.with_name(target.name + ".partial")
    partial.write_bytes(cached.read_bytes())
    os.replace(partial, target)


def fetch(spec: DatasetSpec) -> dict[str, Path]:
    """Ensure every file of ``spec`` is present locally and verified. Returns path per file."""
    base = raw_dir(spec)
    result: dict[str, Path] = {}
    for file in spec.source.files:
        target = base / file.path
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            log.info("Downloading %s:%s", spec.key, file.path)
            if spec.source.kind == "github":
                _download_http(_github_url(spec, file), target)
            else:
                _download_hf(spec, file, target)
        actual = sha256_file(target)
        if file.sha256 is None:
            log.warning(
                "%s:%s has no pinned checksum; pin sha256: %s in configs/datasets/%s.yaml",
                spec.key,
                file.path,
                actual,
                spec.key,
            )
        elif actual != file.sha256:
            raise ChecksumError(
                f"{spec.key}:{file.path} sha256 {actual} != pinned {file.sha256}. "
                f"Delete {target} to re-download, or investigate upstream changes."
            )
        result[file.path] = target
    return result
