"""Pulling the dataset and converting it to a local parquet layout.

Layout decision: the two hourly columns stay as list columns rather than being
exploded into a long table. Exploding 4.5M rows by 17 trading hours gives 76M rows,
which is slower to scan and larger on disk than the lists it replaces, and only the
demand recovery step needs hourly detail. Recovery explodes one slice at a time.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import httpx
import polars as pl

from fresh import logs
from fresh.config import REPO_ROOT, DataConfig, data_config

log = logs.get("data")

_HF_RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{revision}/{path}"
_CHUNK = 1 << 20


def _url(config: DataConfig, remote_path: str) -> str:
    return _HF_RESOLVE.format(
        repo=config.source.hf_repo,
        revision=config.source.revision,
        path=remote_path,
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def _download(url: str, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        written = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_bytes(_CHUNK):
                handle.write(chunk)
                written += len(chunk)
        if total and written != total:
            partial.unlink(missing_ok=True)
            raise OSError(f"{url} truncated: got {written} bytes, expected {total}")
    partial.replace(target)


def raw_path(split: str, config: DataConfig | None = None) -> Path:
    config = config or data_config()
    return config.paths.raw / f"{split}.parquet"


def parquet_dir(split: str, config: DataConfig | None = None) -> Path:
    config = config or data_config()
    return config.paths.parquet / split


def pull(
    splits: tuple[str, ...] = ("train", "eval"),
    force: bool = False,
    record_checksums: bool = False,
) -> dict[str, str]:
    """Download each split and verify it against the recorded checksum.

    A checksum that is recorded but does not match is a hard failure: it means the
    upstream file changed under us, and every number in the reports was produced on
    the old one.
    """
    config = data_config()
    recorded = config.checksums
    digests: dict[str, str] = {}

    for split in splits:
        remote = config.source.files[split]
        target = raw_path(split, config)
        if target.exists() and not force:
            log.info("raw already present", split=split, path=target.name)
        else:
            url = _url(config, remote)
            log.info("downloading", split=split, url=url)
            _download(url, target)
            log.info("downloaded", split=split, mb=target.stat().st_size / 1e6)

        digest = sha256(target)
        digests[split] = digest
        expected = recorded.get(split)
        if expected and expected != digest:
            raise ValueError(
                f"{split}.parquet checksum mismatch: recorded {expected}, got {digest}. "
                "The upstream file changed; re-run with --force and rebuild the reports."
            )
        log.info("checksum", split=split, sha256=digest[:16], verified=bool(expected))

    if record_checksums:
        _write_checksums(digests)
    return digests


def _write_checksums(digests: dict[str, str]) -> None:
    """Write checksums back into configs/data.yaml, leaving comments intact."""
    path = REPO_ROOT / "configs" / "data.yaml"
    lines = path.read_text().splitlines()
    block = ["checksums:"] + [f"  {split}: {digest}" for split, digest in sorted(digests.items())]

    start = next(i for i, line in enumerate(lines) if line.startswith("checksums:"))
    end = start + 1
    while end < len(lines) and (lines[end].startswith("  ") or not lines[end].strip()):
        if lines[end].strip() and not lines[end].startswith("  "):
            break
        if not lines[end].strip():
            break
        end += 1

    path.write_text("\n".join(lines[:start] + block + lines[end:]) + "\n")
    log.info("recorded checksums", path=str(path.relative_to(REPO_ROOT)), splits=len(digests))


def scan_raw(split: str, config: DataConfig | None = None) -> pl.LazyFrame:
    path = raw_path(split, config)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run `fresh data pull` first.")
    return pl.scan_parquet(path)
