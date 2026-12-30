"""Lockfile management, verified GitHub pre-release fetching, and diffing for LLM concepts."""
import gzip
import hashlib
import http.client
import io
import json
import logging
import os
import re
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zlib
from typing import Any, Dict, List, Optional, Tuple

from scripts.synonyms.common import (
    DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    DEFAULT_LLM_CONCEPTS_PATH,
)

logger = logging.getLogger("synonyms.llm_release")

LOCKFILE_SCHEMA_VERSION = 1
DEFAULT_GITHUB_REPO = "alcayaga/anki-irasutoya"
DEFAULT_ASSET_NAME = "llm_concepts.json.gz"
DEFAULT_TAG_PREFIX = "llm-concepts-"

MAX_COMPRESSED_BYTES = 25 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 100 * 1024 * 1024
_CHUNK_SIZE = 65536

ALLOWED_RELEASE_HOST = "github.com"
ALLOWED_REDIRECT_HOST_SUFFIX = ".githubusercontent.com"

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ASSET_RE = re.compile(r"^[A-Za-z0-9._-]+\.json\.gz$")

CONCEPT_SECTION_KEYS: Tuple[str, ...] = ("concepts", "tier2_concepts", "rejected", "unverified")


def _is_strict_int(value: Any) -> bool:
    """Return True if value is an int and not a bool.

    Args:
        value: Arbitrary object to test.

    Returns:
        True when value is an integer instance excluding booleans.
    """
    return isinstance(value, int) and not isinstance(value, bool)


def compute_bytes_sha256(data: bytes) -> str:
    """Return lowercase hex SHA-256 digest of data.

    Args:
        data: Raw byte buffer.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    return hashlib.sha256(data).hexdigest()


def compute_file_sha256(path: str) -> str:
    """Return lowercase hex SHA-256 digest of a file on disk.

    Args:
        path: Filesystem path to hash.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    hasher = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(_CHUNK_SIZE):
            hasher.update(chunk)
    return hasher.hexdigest()


def validate_release_tag(tag: str) -> str:
    """Validate an immutable data pre-release tag and forbid add-on 'v*' tags.

    Args:
        tag: Candidate GitHub release tag string.

    Returns:
        Validated tag string.

    Raises:
        ValueError: If tag is empty, malformed, or starts with 'v'/'V'.
    """
    if not isinstance(tag, str) or not tag or tag != tag.strip():
        raise ValueError(f"Invalid release tag: {tag!r}")
    if tag[0] in ("v", "V"):
        raise ValueError(
            f"Release tag {tag!r} must not start with 'v'/'V' (reserved for add-on releases in release.yml)"
        )
    if not _TAG_RE.match(tag):
        raise ValueError(f"Release tag {tag!r} contains disallowed characters")
    return tag


def build_release_asset_url(
    repo: str,
    tag: str,
    asset: str = DEFAULT_ASSET_NAME,
) -> str:
    """Build canonical GitHub release asset download URL.

    Args:
        repo: GitHub repository in 'owner/name' format.
        tag: Validated GitHub release tag.
        asset: Asset filename ending in '.json.gz'.

    Returns:
        Canonical HTTPS download URL on github.com.

    Raises:
        ValueError: If repo, tag, or asset fails validation.
    """
    if not isinstance(repo, str) or not _REPO_RE.match(repo):
        raise ValueError(f"Invalid GitHub repository slug: {repo!r}")
    validate_release_tag(tag)
    if not isinstance(asset, str) or not _ASSET_RE.match(asset):
        raise ValueError(f"Invalid release asset filename: {asset!r}")
    return f"https://{ALLOWED_RELEASE_HOST}/{repo}/releases/download/{tag}/{asset}"


def is_allowed_release_url(url: str, allow_redirect_hosts: bool = False) -> bool:
    """Return True if url is an HTTPS URL on an allowlisted GitHub release host.

    Args:
        url: Candidate URL string.
        allow_redirect_hosts: If True, also allow '*.githubusercontent.com' CDN redirect hosts.

    Returns:
        True when scheme, port, credentials, and host satisfy security policy.
    """
    if not isinstance(url, str) or not url:
        return False
    try:
        parsed = urllib.parse.urlparse(url)
        port = parsed.port
    except ValueError:
        return False
    if parsed.scheme != "https":
        return False
    if parsed.username is not None or parsed.password is not None:
        return False
    if port not in (None, 443):
        return False
    host = (parsed.hostname or "").lower()
    if not host:
        return False
    if host == ALLOWED_RELEASE_HOST:
        return True
    if allow_redirect_hosts and host.endswith(ALLOWED_REDIRECT_HOST_SUFFIX):
        prefix = host[: -len(ALLOWED_REDIRECT_HOST_SUFFIX)]
        return bool(prefix) and not prefix.endswith(".")
    return False


class DisallowedReleaseRedirectError(urllib.error.URLError):
    """Raised when a GitHub release request redirects to a disallowed scheme or host."""


class _GitHubReleaseRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler enforcing HTTPS and GitHub release CDN host allowlist."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> Optional[urllib.request.Request]:
        """Validate redirect destination before following it.

        Args:
            req: Original HTTP request.
            fp: Response file-like object.
            code: HTTP redirect status code.
            msg: HTTP status message.
            headers: Response headers.
            newurl: Target Location header value.

        Returns:
            New urllib Request for the redirect target.

        Raises:
            urllib.error.URLError: If the resolved redirect URL violates HTTPS or host allowlist.
        """
        resolved = urllib.parse.urljoin(req.full_url, newurl)
        if not is_allowed_release_url(resolved, allow_redirect_hosts=True):
            raise DisallowedReleaseRedirectError(
                f"Blocked redirect to disallowed release URL: {resolved}"
            )
        return super().redirect_request(req, fp, code, msg, headers, resolved)


def validate_llm_concepts_payload(
    data: Any,
    source_label: str = "llm_concepts.json",
) -> Dict[str, Any]:
    """Validate parsed LLM concepts JSON root structure.

    Args:
        data: Parsed JSON value.
        source_label: Display path or label used in error messages.

    Returns:
        Validated dictionary payload.

    Raises:
        ValueError: If the root object or section fields are malformed.
    """
    if not isinstance(data, dict):
        raise ValueError(f"Root JSON value in {source_label} is not an object")

    schema_version = data.get("schema_version")
    if schema_version is not None and (not _is_strict_int(schema_version) or schema_version < 1):
        raise ValueError(f"Invalid 'schema_version' in {source_label}: {schema_version!r}")

    has_known_section = any(k in data for k in (*CONCEPT_SECTION_KEYS, "mappings"))
    if not has_known_section:
        raise ValueError(f"No recognized concept or rejection sections found in {source_label}")

    for field in ("concepts", "mappings", "tier2_concepts"):
        if field in data and not isinstance(data[field], dict):
            raise ValueError(f"Invalid '{field}' structure in {source_label}: expected object")
    for field in ("rejected", "unverified", "aliases"):
        if field in data and data[field] is not None and not isinstance(data[field], dict):
            raise ValueError(f"Invalid '{field}' structure in {source_label}: expected object")

    return data


def _select_primary_concepts_map(data: Dict[str, Any]) -> Dict[str, Any]:
    """Select Tier 1 concepts mapping with empty-'concepts' fallback to 'mappings'.

    Matches populate_llm_concepts precedence: non-empty 'concepts' wins, otherwise
    falls back to 'mappings'.

    Args:
        data: Parsed LLM concepts dictionary.

    Returns:
        Selected dictionary mapping headwords to targets, or empty dict if absent.
    """
    concepts = data.get("concepts")
    if isinstance(concepts, dict) and concepts:
        return concepts
    mappings = data.get("mappings")
    if isinstance(mappings, dict):
        return mappings
    return concepts if isinstance(concepts, dict) else {}


def extract_concept_counts(data: Dict[str, Any]) -> Dict[str, int]:
    """Extract per-section entry counts from a validated LLM concepts payload.

    Args:
        data: Validated LLM concepts dictionary.

    Returns:
        Dictionary mapping each canonical section key to its integer entry count.
    """
    concepts = _select_primary_concepts_map(data)
    return {
        "concepts": len(concepts),
        "tier2_concepts": len(data.get("tier2_concepts") or {})
        if isinstance(data.get("tier2_concepts"), dict)
        else 0,
        "rejected": len(data.get("rejected") or {})
        if isinstance(data.get("rejected"), dict)
        else 0,
        "unverified": len(data.get("unverified") or {})
        if isinstance(data.get("unverified"), dict)
        else 0,
    }


def compress_llm_concepts_deterministic(
    json_bytes: bytes,
    asset_name: str = "llm_concepts.json",
) -> bytes:
    """Deterministically gzip-compress JSON bytes with mtime=0 for reproducible SHA-256.

    Args:
        json_bytes: Uncompressed UTF-8 JSON bytes.
        asset_name: Embedded gzip filename header.

    Returns:
        Deterministic gzip-compressed bytes.
    """
    buf = io.BytesIO()
    with gzip.GzipFile(
        filename=asset_name,
        mode="wb",
        fileobj=buf,
        compresslevel=9,
        mtime=0,
    ) as gz:
        gz.write(json_bytes)
    return buf.getvalue()


def decompress_gzip_bounded(
    gz_bytes: bytes,
    max_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> bytes:
    """Decompress gzip bytes while enforcing a strict upper size limit.

    Args:
        gz_bytes: Gzip-compressed input bytes.
        max_bytes: Maximum allowed uncompressed output size in bytes.

    Returns:
        Decompressed byte buffer.

    Raises:
        ValueError: If decompressed output exceeds max_bytes.
        gzip.BadGzipFile: If input is not valid gzip data.
        OSError: If gzip stream is truncated or corrupted.
    """
    out = bytearray()
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(gz_bytes), mode="rb") as gz:
            while True:
                remaining = max_bytes - len(out) + 1
                chunk = gz.read(min(_CHUNK_SIZE, remaining))
                if not chunk:
                    break
                out.extend(chunk)
                if len(out) > max_bytes:
                    raise ValueError(
                        f"Decompressed LLM concepts payload exceeds limit ({max_bytes} bytes)"
                    )
    except (EOFError, zlib.error) as exc:
        raise ValueError(f"Corrupt or truncated gzip stream: {exc}") from exc
    return bytes(out)


def validate_lockfile_data(
    lock_data: Any,
    lock_label: str = "llm_concepts.lock.json",
) -> Dict[str, Any]:
    """Validate lockfile dictionary schema, hashes, size bounds, and URL consistency.

    Args:
        lock_data: Parsed lockfile JSON object.
        lock_label: Display path or label used in error messages.

    Returns:
        Validated lockfile dictionary.

    Raises:
        ValueError: If any lockfile field is missing, malformed, or inconsistent.
    """
    if not isinstance(lock_data, dict):
        raise ValueError(f"Lockfile root in {lock_label} must be a JSON object")

    schema_version = lock_data.get("schema_version")
    if not _is_strict_int(schema_version) or schema_version != LOCKFILE_SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported lockfile schema_version in {lock_label}: {schema_version!r} "
            f"(expected {LOCKFILE_SCHEMA_VERSION})"
        )

    repo = lock_data.get("repo")
    tag = lock_data.get("tag")
    asset = lock_data.get("asset")
    url = lock_data.get("url")
    expected_url = build_release_asset_url(str(repo or ""), str(tag or ""), str(asset or ""))
    if url != expected_url or not is_allowed_release_url(url, allow_redirect_hosts=False):
        raise ValueError(
            f"Lockfile URL mismatch in {lock_label}: got {url!r}, expected {expected_url!r}"
        )

    for hash_key in ("sha256", "uncompressed_sha256"):
        digest = lock_data.get(hash_key)
        if not isinstance(digest, str) or not _SHA256_RE.match(digest):
            raise ValueError(f"Invalid '{hash_key}' in {lock_label}: {digest!r}")

    comp_bytes = lock_data.get("bytes")
    uncomp_bytes = lock_data.get("uncompressed_bytes")
    if not _is_strict_int(comp_bytes) or comp_bytes <= 0 or comp_bytes > MAX_COMPRESSED_BYTES:
        raise ValueError(f"Invalid compressed 'bytes' in {lock_label}: {comp_bytes!r}")
    if not _is_strict_int(uncomp_bytes) or uncomp_bytes <= 0 or uncomp_bytes > MAX_UNCOMPRESSED_BYTES:
        raise ValueError(f"Invalid 'uncompressed_bytes' in {lock_label}: {uncomp_bytes!r}")

    for meta_key in ("model", "generated_at"):
        val = lock_data.get(meta_key)
        if not isinstance(val, str):
            raise ValueError(f"Invalid '{meta_key}' in {lock_label}: expected string")

    counts = lock_data.get("counts")
    if not isinstance(counts, dict):
        raise ValueError(f"Invalid 'counts' in {lock_label}: expected object")
    for section in CONCEPT_SECTION_KEYS:
        val = counts.get(section)
        if not _is_strict_int(val) or val < 0:
            raise ValueError(f"Invalid counts['{section}'] in {lock_label}: {val!r}")

    return lock_data


def load_llm_concepts_lockfile(
    lock_path: str = DEFAULT_LLM_CONCEPTS_LOCK_PATH,
) -> Dict[str, Any]:
    """Load and validate an LLM concepts lockfile from disk.

    Args:
        lock_path: Path to llm_concepts.lock.json.

    Returns:
        Validated lockfile dictionary.

    Raises:
        FileNotFoundError: If lock_path does not exist.
        ValueError: If JSON or lockfile schema validation fails.
    """
    abs_path = os.path.abspath(lock_path)
    with open(abs_path, "r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON in lockfile {abs_path}: {exc}") from exc
    return validate_lockfile_data(data, lock_label=abs_path)


def write_llm_concepts_lockfile(
    lock_data: Dict[str, Any],
    lock_path: str = DEFAULT_LLM_CONCEPTS_LOCK_PATH,
) -> None:
    """Validate and atomically write an LLM concepts lockfile to disk.

    Args:
        lock_data: Lockfile dictionary to validate and persist.
        lock_path: Destination filesystem path.
    """
    validated = validate_lockfile_data(lock_data, lock_label=lock_path)
    ordered = {
        "schema_version": validated["schema_version"],
        "repo": validated["repo"],
        "tag": validated["tag"],
        "asset": validated["asset"],
        "url": validated["url"],
        "sha256": validated["sha256"],
        "uncompressed_sha256": validated["uncompressed_sha256"],
        "bytes": validated["bytes"],
        "uncompressed_bytes": validated["uncompressed_bytes"],
        "model": validated["model"],
        "generated_at": validated["generated_at"],
        "counts": {k: validated["counts"][k] for k in CONCEPT_SECTION_KEYS},
    }
    abs_path = os.path.abspath(lock_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(ordered, f, ensure_ascii=False, indent=2)
            f.write("\n")
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def download_release_bytes(
    url: str,
    max_bytes: int = MAX_COMPRESSED_BYTES,
    timeout: float = 60.0,
) -> bytes:
    """Download a GitHub release asset over HTTPS with redirect allowlisting and size cap.

    Args:
        url: Canonical HTTPS GitHub release download URL.
        max_bytes: Maximum allowed download size in bytes.
        timeout: Socket timeout in seconds.

    Returns:
        Raw downloaded bytes.

    Raises:
        ValueError: If url is disallowed or response exceeds max_bytes.
        urllib.error.URLError: On network or blocked redirect errors.
    """
    if not is_allowed_release_url(url, allow_redirect_hosts=False):
        raise ValueError(f"Disallowed GitHub release URL: {url!r}")

    opener = urllib.request.build_opener(_GitHubReleaseRedirectHandler())
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "anki-irasutoya/1.0",
            "Accept": "application/octet-stream",
        },
    )
    buf = bytearray()
    with opener.open(req, timeout=timeout) as resp:
        final_url = resp.geturl()
        if not is_allowed_release_url(final_url, allow_redirect_hosts=True):
            raise DisallowedReleaseRedirectError(
                f"Blocked final response from disallowed release URL: {final_url}"
            )
        while True:
            remaining = max_bytes - len(buf) + 1
            chunk = resp.read(min(_CHUNK_SIZE, remaining))
            if not chunk:
                break
            buf.extend(chunk)
            if len(buf) > max_bytes:
                raise ValueError(
                    f"Downloaded release asset from {url} exceeds limit ({max_bytes} bytes)"
                )
        headers = getattr(resp, "headers", None)
        expected_cl = headers.get("Content-Length") if headers is not None else None
        if expected_cl is not None:
            try:
                expected_len = int(str(expected_cl).strip())
            except ValueError:
                expected_len = -1
            if expected_len >= 0 and len(buf) < expected_len:
                raise http.client.IncompleteRead(bytes(buf), expected_len - len(buf))
    return bytes(buf)


def _atomic_write_bytes(target_path: str, payload: bytes) -> None:
    """Atomically write raw bytes to target_path via a same-directory temporary file.

    Args:
        target_path: Destination filesystem path.
        payload: Byte buffer to write.
    """
    abs_path = os.path.abspath(target_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)
    tmp_path = f"{abs_path}.tmp.{os.getpid()}"
    try:
        with open(tmp_path, "wb") as f:
            f.write(payload)
        os.replace(tmp_path, abs_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _atomic_write_bytes_exclusive(target_path: str, payload: bytes) -> bool:
    """Atomically create target_path with payload only if it does not already exist.

    Writes the complete payload to a same-directory temp file and publishes it via
    os.link() so target_path is never visible with partial contents and an existing
    destination is never overwritten.

    Args:
        target_path: Destination filesystem path.
        payload: Byte buffer to write.

    Returns:
        True if target_path was newly created, False if target_path already existed.
    """
    abs_path = os.path.abspath(target_path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(prefix=f".{os.path.basename(abs_path)}.", suffix=".tmp", dir=parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(payload)
        try:
            os.link(tmp_path, abs_path)
            return True
        except FileExistsError:
            return False
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass


def fetch_llm_concepts_from_lockfile(
    lock_path: str = DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    cache_dir: str = ".catalog_cache",
    timeout: float = 60.0,
) -> str:
    """Fetch, SHA-256 verify, decompress, and cache the pinned LLM concepts JSON snapshot.

    Args:
        lock_path: Path to llm_concepts.lock.json.
        cache_dir: Directory where verified decompressed JSON snapshots are cached.
        timeout: Network timeout in seconds.

    Returns:
        Absolute filesystem path to the verified decompressed JSON file in cache_dir.

    Raises:
        FileNotFoundError: If lock_path does not exist.
        ValueError: If lockfile validation, size checks, SHA-256 digests, or JSON parsing fail.
        urllib.error.URLError: On download failures.
    """
    lock = load_llm_concepts_lockfile(lock_path)
    expected_gz_sha = lock["sha256"]
    expected_json_sha = lock["uncompressed_sha256"]
    expected_gz_bytes = lock["bytes"]
    expected_json_bytes = lock["uncompressed_bytes"]

    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.abspath(
        os.path.join(cache_dir, f"llm_concepts_{expected_json_sha[:12]}.json")
    )

    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "rb") as f:
                cached_bytes = f.read()
            if (
                len(cached_bytes) == expected_json_bytes
                and compute_bytes_sha256(cached_bytes) == expected_json_sha
            ):
                logger.info(
                    "Using verified cached LLM concepts snapshot %s (%s)",
                    lock["tag"],
                    cache_path,
                )
                return cache_path
            logger.warning(
                "Cached LLM concepts snapshot at %s failed integrity check; re-downloading %s...",
                cache_path,
                lock["tag"],
            )
        except OSError as exc:
            logger.warning("Failed reading cached LLM concepts at %s: %s; re-downloading...", cache_path, exc)

    url = lock["url"]
    logger.info("Downloading LLM concepts snapshot %s from %s...", lock["tag"], url)
    gz_bytes = download_release_bytes(url, max_bytes=MAX_COMPRESSED_BYTES, timeout=timeout)

    if len(gz_bytes) != expected_gz_bytes:
        raise ValueError(
            f"Compressed size mismatch for {lock['tag']}: "
            f"got {len(gz_bytes)} bytes, expected {expected_gz_bytes}"
        )
    actual_gz_sha = compute_bytes_sha256(gz_bytes)
    if actual_gz_sha != expected_gz_sha:
        raise ValueError(
            f"Compressed SHA-256 mismatch for {lock['tag']}: "
            f"got {actual_gz_sha}, expected {expected_gz_sha}"
        )

    json_bytes = decompress_gzip_bounded(gz_bytes, max_bytes=MAX_UNCOMPRESSED_BYTES)
    if len(json_bytes) != expected_json_bytes:
        raise ValueError(
            f"Uncompressed size mismatch for {lock['tag']}: "
            f"got {len(json_bytes)} bytes, expected {expected_json_bytes}"
        )
    actual_json_sha = compute_bytes_sha256(json_bytes)
    if actual_json_sha != expected_json_sha:
        raise ValueError(
            f"Uncompressed SHA-256 mismatch for {lock['tag']}: "
            f"got {actual_json_sha}, expected {expected_json_sha}"
        )

    try:
        parsed = json.loads(json_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Decompressed LLM concepts payload for {lock['tag']} is invalid JSON: {exc}") from exc
    validate_llm_concepts_payload(parsed, source_label=f"{lock['tag']}/{lock['asset']}")

    _atomic_write_bytes(cache_path, json_bytes)
    logger.info(
        "Verified and cached LLM concepts snapshot %s (%d bytes) at %s",
        lock["tag"],
        len(json_bytes),
        cache_path,
    )
    return cache_path


def hydrate_local_llm_concepts(
    out_path: str = DEFAULT_LLM_CONCEPTS_PATH,
    lock_path: str = DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    cache_dir: str = ".catalog_cache",
    force: bool = False,
    timeout: float = 60.0,
) -> Optional[str]:
    """Ensure a local working copy of llm_concepts.json exists by hydrating from the lockfile.

    Preserves any existing local file unless force=True so local curation work-in-progress
    is never overwritten unexpectedly.

    Args:
        out_path: Destination local working JSON path.
        lock_path: Path to llm_concepts.lock.json.
        cache_dir: Cache directory for downloaded snapshots.
        force: If True, overwrite an existing local file with the pinned lockfile snapshot.
        timeout: Network timeout in seconds.

    Returns:
        Absolute path to out_path if hydrated or already present, or None if lock_path is missing.
    """
    abs_out = os.path.abspath(out_path)
    if not os.path.isfile(lock_path):
        if force:
            return None
        return abs_out if os.path.isfile(abs_out) else None

    lock = load_llm_concepts_lockfile(lock_path)
    if os.path.isfile(abs_out) and not force:
        local_sha = compute_file_sha256(abs_out)
        if local_sha == lock["uncompressed_sha256"]:
            logger.info(
                "Local %s already matches pinned snapshot %s.",
                abs_out,
                lock["tag"],
            )
        else:
            logger.info(
                "Preserving local modified %s (differs from pinned snapshot %s; pass --pull-llm to overwrite).",
                abs_out,
                lock["tag"],
            )
        return abs_out

    cached_path = fetch_llm_concepts_from_lockfile(
        lock_path=lock_path,
        cache_dir=cache_dir,
        timeout=timeout,
    )
    with open(cached_path, "rb") as f:
        payload = f.read()
    if force:
        _atomic_write_bytes(abs_out, payload)
        logger.info("Hydrated local %s from pinned snapshot %s.", abs_out, lock["tag"])
    elif _atomic_write_bytes_exclusive(abs_out, payload):
        logger.info("Hydrated local %s from pinned snapshot %s.", abs_out, lock["tag"])
    else:
        logger.info(
            "Preserving local %s created during hydration (pass --pull-llm to overwrite).",
            abs_out,
        )
    return abs_out


def summarize_concept_diff(
    prev_data: Optional[Dict[str, Any]],
    new_data: Dict[str, Any],
    max_samples: int = 25,
) -> Dict[str, Any]:
    """Compute per-section added, removed, and modified counts and sample keys between snapshots.

    Args:
        prev_data: Previous LLM concepts dictionary (or None for an initial release).
        new_data: New LLM concepts dictionary.
        max_samples: Maximum sample terms to retain per change category.

    Returns:
        Dictionary mapping each section key to change counts and sample term lists.
    """
    prev_obj = prev_data if isinstance(prev_data, dict) else {}
    summary: Dict[str, Any] = {}
    for section in CONCEPT_SECTION_KEYS:
        if section == "concepts":
            old_map = _select_primary_concepts_map(prev_obj)
            new_map = _select_primary_concepts_map(new_data)
        else:
            old_map = prev_obj.get(section)
            new_map = new_data.get(section)

        old_dict: Dict[str, Any] = old_map if isinstance(old_map, dict) else {}
        new_dict: Dict[str, Any] = new_map if isinstance(new_map, dict) else {}

        old_keys = set(old_dict.keys())
        new_keys = set(new_dict.keys())

        added = sorted(new_keys - old_keys)
        removed = sorted(old_keys - new_keys)
        modified = sorted(k for k in (old_keys & new_keys) if old_dict[k] != new_dict[k])

        summary[section] = {
            "prev_count": len(old_dict),
            "new_count": len(new_dict),
            "added_count": len(added),
            "removed_count": len(removed),
            "modified_count": len(modified),
            "added_samples": added[:max_samples],
            "removed_samples": removed[:max_samples],
            "modified_samples": modified[:max_samples],
        }
    return summary


def format_release_notes(
    tag: str,
    lock_data: Dict[str, Any],
    diff_summary: Optional[Dict[str, Any]],
    prev_tag: Optional[str] = None,
    prev_counts: Optional[Dict[str, int]] = None,
) -> str:
    """Format concise Markdown release notes for an immutable LLM concepts pre-release.

    Args:
        tag: Release tag being published.
        lock_data: Lockfile dictionary for the new release.
        diff_summary: Output from summarize_concept_diff(), or None when previous snapshot was unavailable.
        prev_tag: Previous lockfile tag if updating an existing release lineage.
        prev_counts: Previous section counts from prior lockfile when diff_summary is None.

    Returns:
        Markdown-formatted GitHub pre-release body.
    """
    counts = lock_data["counts"]
    lines: List[str] = [
        f"Immutable snapshot of LLM-curated visual concepts (`{tag}`).",
        "",
        "### Metadata",
        f"- **Model:** `{lock_data['model'] or 'unknown'}`",
        f"- **Generated at:** `{lock_data['generated_at'] or 'unknown'}`",
        f"- **Asset:** `{lock_data['asset']}` ({lock_data['bytes']:,} bytes compressed / {lock_data['uncompressed_bytes']:,} bytes uncompressed)",
        f"- **Compressed SHA-256:** `{lock_data['sha256']}`",
        f"- **Uncompressed SHA-256:** `{lock_data['uncompressed_sha256']}`",
    ]
    if prev_tag:
        lines.append(f"- **Previous snapshot:** `{prev_tag}`")

    lines.extend([
        "",
        "### Concept Counts & Diff Summary",
        "| Section | Previous | Current | Added | Removed | Modified |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    labels = {
        "concepts": "Tier 1 (`concepts`)",
        "tier2_concepts": "Tier 2 (`tier2_concepts`)",
        "rejected": "Rejected (`rejected`)",
        "unverified": "Unverified (`unverified`)",
    }
    if diff_summary is None:
        fallback_prev = prev_counts or {}
        for section in CONCEPT_SECTION_KEYS:
            prev_val = fallback_prev.get(section)
            prev_cell = f"{prev_val:,}" if isinstance(prev_val, int) else "n/a"
            lines.append(
                f"| {labels[section]} | {prev_cell} | {counts[section]:,} | n/a | n/a | n/a |"
            )
        lines.extend([
            "",
            "_Detailed per-term diff unavailable because the previous snapshot could not be fetched._",
        ])
    else:
        for section in CONCEPT_SECTION_KEYS:
            sec = diff_summary[section]
            lines.append(
                f"| {labels[section]} | {sec['prev_count']:,} | {counts[section]:,} | "
                f"+{sec['added_count']:,} | -{sec['removed_count']:,} | ~{sec['modified_count']:,} |"
            )

        if prev_tag:
            sample_blocks: List[str] = []
            for section in CONCEPT_SECTION_KEYS:
                sec = diff_summary[section]
                parts: List[str] = []
                if sec["added_samples"]:
                    extra = f" (+{sec['added_count'] - len(sec['added_samples'])} more)" if sec["added_count"] > len(sec["added_samples"]) else ""
                    parts.append(f"added: {', '.join(sec['added_samples'])}{extra}")
                if sec["removed_samples"]:
                    extra = f" (+{sec['removed_count'] - len(sec['removed_samples'])} more)" if sec["removed_count"] > len(sec["removed_samples"]) else ""
                    parts.append(f"removed: {', '.join(sec['removed_samples'])}{extra}")
                if sec["modified_samples"]:
                    extra = f" (+{sec['modified_count'] - len(sec['modified_samples'])} more)" if sec["modified_count"] > len(sec["modified_samples"]) else ""
                    parts.append(f"modified: {', '.join(sec['modified_samples'])}{extra}")
                if parts:
                    sample_blocks.append(f"- **{labels[section]}**: {'; '.join(parts)}")
            if sample_blocks:
                lines.extend(["", "### Sample Changes", *sample_blocks])

    lines.append("")
    return "\n".join(lines)
