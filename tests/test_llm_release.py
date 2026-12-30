"""Hermetic unit tests for LLM concepts lockfile management, verified pre-release fetching, and publishing."""
import gzip
import http.client
import io
import json
import os
import sqlite3
import subprocess
import tempfile
import unittest
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from addon.catalog import create_schema
from scripts.publish_llm_concepts import (
    main as publish_main,
)
from scripts.publish_llm_concepts import (
    publish_llm_concepts,
    resolve_release_tag,
)
from scripts.synonyms.llm_release import (
    DEFAULT_ASSET_NAME,
    DEFAULT_GITHUB_REPO,
    LOCKFILE_SCHEMA_VERSION,
    DisallowedReleaseRedirectError,
    _GitHubReleaseRedirectHandler,
    build_release_asset_url,
    compress_llm_concepts_deterministic,
    compute_bytes_sha256,
    decompress_gzip_bounded,
    download_release_bytes,
    extract_concept_counts,
    fetch_llm_concepts_from_lockfile,
    format_release_notes,
    hydrate_local_llm_concepts,
    is_allowed_release_url,
    load_llm_concepts_lockfile,
    summarize_concept_diff,
    validate_llm_concepts_payload,
    validate_release_tag,
    write_llm_concepts_lockfile,
)


def _sample_concepts_payload() -> Dict[str, Any]:
    """Return a minimal valid LLM concepts dictionary for tests.

    Returns:
        Sample LLM concepts payload dictionary.
    """
    return {
        "schema_version": 1,
        "source": "llm_concept",
        "model": "gemma4:26b",
        "generated_at": "2026-12-30",
        "concepts": {"猫": ["可愛い猫"]},
        "tier2_concepts": {"自由": ["鳥のイラスト"]},
        "rejected": {"完全": "abstract"},
        "unverified": {"未確認": "unverified in catalog: x"},
    }


def _make_lock_and_bytes(
    payload: Optional[Dict[str, Any]] = None,
    repo: str = DEFAULT_GITHUB_REPO,
    tag: str = "llm-concepts-20261230",
) -> tuple:
    """Create deterministic JSON bytes, gzipped bytes, and a matching lockfile dict.

    Args:
        payload: Optional concept dictionary (defaults to _sample_concepts_payload()).
        repo: GitHub repository slug.
        tag: Immutable pre-release tag.

    Returns:
        Tuple of (json_bytes, gz_bytes, lock_dict).
    """
    data = payload if payload is not None else _sample_concepts_payload()
    json_bytes = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    gz_bytes = compress_llm_concepts_deterministic(json_bytes)
    lock_data: Dict[str, Any] = {
        "schema_version": LOCKFILE_SCHEMA_VERSION,
        "repo": repo,
        "tag": tag,
        "asset": DEFAULT_ASSET_NAME,
        "url": build_release_asset_url(repo, tag, DEFAULT_ASSET_NAME),
        "sha256": compute_bytes_sha256(gz_bytes),
        "uncompressed_sha256": compute_bytes_sha256(json_bytes),
        "bytes": len(gz_bytes),
        "uncompressed_bytes": len(json_bytes),
        "model": str(data.get("model") or ""),
        "generated_at": str(data.get("generated_at") or ""),
        "counts": extract_concept_counts(data),
    }
    return json_bytes, gz_bytes, lock_data


class _FakeHTTPResponse:
    """Minimal context-manager HTTP response stub for testing urllib downloads."""

    def __init__(
        self,
        body: bytes,
        final_url: str,
        headers: Optional[Dict[str, str]] = None,
    ) -> None:
        """Initialize stub response.

        Args:
            body: Response payload bytes.
            final_url: Final resolved URL reported by geturl().
            headers: Optional HTTP response headers map.
        """
        self._stream = io.BytesIO(body)
        self._final_url = final_url
        self.headers: Dict[str, str] = headers if headers is not None else {}

    def read(self, amt: int = -1) -> bytes:
        """Read up to amt bytes from the stub stream.

        Args:
            amt: Maximum number of bytes to read.

        Returns:
            Read byte chunk.
        """
        return self._stream.read(amt)

    def geturl(self) -> str:
        """Return the final URL of the stub response.

        Returns:
            Final resolved URL string.
        """
        return self._final_url

    def __enter__(self) -> "_FakeHTTPResponse":
        """Enter response context manager.

        Returns:
            Self reference.
        """
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Exit response context manager.

        Args:
            exc_type: Exception class if raised.
            exc: Exception instance if raised.
            tb: Traceback if raised.
        """
        self._stream.close()


class TestLlmReleaseSecurityAndLockfile(unittest.TestCase):
    """Tests for tag/URL validation, redirect security, compression bounds, and lockfile I/O."""

    def setUp(self) -> None:
        """Create temporary directory for lockfile and cache fixtures."""
        self.temp_dir = tempfile.TemporaryDirectory()

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        self.temp_dir.cleanup()

    def test_validate_release_tag_rejects_v_prefix_and_invalid_chars(self) -> None:
        """Verify validate_release_tag blocks 'v*' tags and malformed tags."""
        self.assertEqual(validate_release_tag("llm-concepts-20261230"), "llm-concepts-20261230")
        self.assertEqual(validate_release_tag("llm-concepts-20261230-2"), "llm-concepts-20261230-2")
        for bad in ("v1.0.0", "V2.0.0", "", "  llm-concepts-1", "llm concepts", "a/b", "../evil"):
            with self.assertRaises(ValueError):
                validate_release_tag(bad)

    def test_is_allowed_release_url_enforces_https_and_hosts(self) -> None:
        """Verify HTTPS, port, credential, and host allowlist enforcement."""
        good = "https://github.com/alcayaga/anki-irasutoya/releases/download/llm-concepts-20261230/llm_concepts.json.gz"
        cdn = "https://objects.githubusercontent.com/github-production-release-asset-123/asset"
        self.assertTrue(is_allowed_release_url(good, allow_redirect_hosts=False))
        self.assertFalse(is_allowed_release_url(cdn, allow_redirect_hosts=False))
        self.assertTrue(is_allowed_release_url(cdn, allow_redirect_hosts=True))

        bad_urls = [
            "http://github.com/alcayaga/anki-irasutoya/releases/download/t/a.json.gz",
            "https://evil.example.com/a.json.gz",
            "https://github.com.evil.com/a.json.gz",
            "https://user:pass@github.com/alcayaga/anki-irasutoya/releases/download/t/a.json.gz",
            "https://github.com:8443/alcayaga/anki-irasutoya/releases/download/t/a.json.gz",
            "https://github.com:65536/alcayaga/anki-irasutoya/releases/download/t/a.json.gz",
            "https://[bad",
            "https://.githubusercontent.com/a",
            "https://bad..githubusercontent.com/a",
            "file:///etc/passwd",
        ]
        for bad in bad_urls:
            self.assertFalse(is_allowed_release_url(bad, allow_redirect_hosts=True), msg=bad)

    def test_redirect_handler_allows_github_cdn_and_blocks_disallowed_targets(self) -> None:
        """Verify _GitHubReleaseRedirectHandler enforces HTTPS and GitHub CDN allowlist on redirects."""
        handler = _GitHubReleaseRedirectHandler()
        orig_req = urllib.request.Request(
            "https://github.com/alcayaga/anki-irasutoya/releases/download/llm-concepts-20261230/llm_concepts.json.gz"
        )
        allowed = handler.redirect_request(
            orig_req,
            None,
            302,
            "Found",
            {},
            "https://release-assets.githubusercontent.com/asset/123",
        )
        self.assertIsNotNone(allowed)
        self.assertEqual(allowed.full_url, "https://release-assets.githubusercontent.com/asset/123")

        with self.assertRaises(DisallowedReleaseRedirectError):
            handler.redirect_request(
                orig_req,
                None,
                302,
                "Found",
                {},
                "http://objects.githubusercontent.com/asset/123",
            )

        with self.assertRaises(DisallowedReleaseRedirectError):
            handler.redirect_request(
                orig_req,
                None,
                302,
                "Found",
                {},
                "https://attacker.example.com/llm_concepts.json.gz",
            )

        with self.assertRaises(DisallowedReleaseRedirectError):
            handler.redirect_request(
                orig_req,
                None,
                302,
                "Found",
                {},
                "https://github.com:65536/llm_concepts.json.gz",
            )

    def test_deterministic_gzip_and_decompression_bomb_guard(self) -> None:
        """Verify deterministic compression produces identical hashes and bounded decompression rejects oversized data."""
        raw = b'{"concepts": {"a": ["b"]}}\n'
        gz1 = compress_llm_concepts_deterministic(raw)
        gz2 = compress_llm_concepts_deterministic(raw)
        self.assertEqual(gz1, gz2)
        self.assertEqual(decompress_gzip_bounded(gz1, max_bytes=1024), raw)

        big_raw = b"A" * 4096
        big_gz = compress_llm_concepts_deterministic(big_raw)
        with self.assertRaises(ValueError):
            decompress_gzip_bounded(big_gz, max_bytes=512)

        # Truncated gzip stream should raise ValueError rather than unhandled EOFError
        with self.assertRaises(ValueError):
            decompress_gzip_bounded(gz1[:-6], max_bytes=1024)

    def test_lockfile_write_load_and_validation_rejects_tampering(self) -> None:
        """Verify lockfile round-trip and rejection of schema, URL, hash, or bool-int violations."""
        _, _, lock_data = _make_lock_and_bytes()
        lock_path = os.path.join(self.temp_dir.name, "llm_concepts.lock.json")
        write_llm_concepts_lockfile(lock_data, lock_path)
        loaded = load_llm_concepts_lockfile(lock_path)
        self.assertEqual(loaded, lock_data)

        # Bad schema version (bool must not pass int check)
        bad_schema = dict(lock_data, schema_version=True)
        with open(lock_path, "w", encoding="utf-8") as f:
            json.dump(bad_schema, f)
        with self.assertRaises(ValueError):
            load_llm_concepts_lockfile(lock_path)

        # Mismatched URL vs tag
        bad_url = dict(
            lock_data,
            url="https://github.com/alcayaga/anki-irasutoya/releases/download/other-tag/llm_concepts.json.gz",
        )
        with open(lock_path, "w", encoding="utf-8") as f:
            json.dump(bad_url, f)
        with self.assertRaises(ValueError):
            load_llm_concepts_lockfile(lock_path)

        # Bad SHA-256 format
        bad_sha = dict(lock_data, sha256="not-a-sha256")
        with open(lock_path, "w", encoding="utf-8") as f:
            json.dump(bad_sha, f)
        with self.assertRaises(ValueError):
            load_llm_concepts_lockfile(lock_path)

    def test_download_release_bytes_enforces_size_and_final_url_checks(self) -> None:
        """Verify download_release_bytes blocks oversized streams and disallowed final URLs."""
        url = build_release_asset_url(DEFAULT_GITHUB_REPO, "llm-concepts-20261230", DEFAULT_ASSET_NAME)

        mock_opener = MagicMock()
        mock_opener.open.return_value = _FakeHTTPResponse(b"X" * 200, "https://objects.githubusercontent.com/ok")
        with patch("urllib.request.build_opener", return_value=mock_opener):
            with self.assertRaises(ValueError):
                download_release_bytes(url, max_bytes=100)

        mock_opener.open.return_value = _FakeHTTPResponse(b"ok", "https://evil.example.com/spoof")
        with patch("urllib.request.build_opener", return_value=mock_opener):
            with self.assertRaises(DisallowedReleaseRedirectError):
                download_release_bytes(url, max_bytes=100)

        # Truncated response shorter than Content-Length raises transient IncompleteRead
        mock_opener.open.return_value = _FakeHTTPResponse(
            b"short",
            "https://objects.githubusercontent.com/ok",
            headers={"Content-Length": "50"},
        )
        with patch("urllib.request.build_opener", return_value=mock_opener):
            with self.assertRaises(http.client.IncompleteRead):
                download_release_bytes(url, max_bytes=100)

    def test_validate_llm_concepts_payload_rejects_malformed_sections(self) -> None:
        """Verify payload validator rejects non-dict roots, missing sections, null positive sections, and non-dict maps."""
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload(["not", "a", "dict"])
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload({"schema_version": 1})
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload({"concepts": ["not-dict"]})
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload({"concepts": None, "rejected": {"完全": "abstract"}})
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload({"tier2_concepts": None, "rejected": {"完全": "abstract"}})
        with self.assertRaises(ValueError):
            validate_llm_concepts_payload({"mappings": None, "rejected": {"完全": "abstract"}})


class TestLlmReleaseFetchAndHydrate(unittest.TestCase):
    """Tests for lockfile fetching, cache verification, corruption recovery, and local hydration."""

    def setUp(self) -> None:
        """Create temporary directory for lockfiles, caches, and working files."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.cache_dir = os.path.join(self.temp_dir.name, "cache")
        self.lock_path = os.path.join(self.temp_dir.name, "llm_concepts.lock.json")

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        self.temp_dir.cleanup()

    def test_fetch_downloads_verifies_caches_and_recovers_from_corrupt_cache(self) -> None:
        """Verify fetch_llm_concepts_from_lockfile downloads, reuses verified cache, and refetches corrupt cache."""
        json_bytes, gz_bytes, lock_data = _make_lock_and_bytes()
        write_llm_concepts_lockfile(lock_data, self.lock_path)

        with patch("scripts.synonyms.llm_release.download_release_bytes", return_value=gz_bytes) as mock_dl:
            path1 = fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)
            self.assertEqual(mock_dl.call_count, 1)
            with open(path1, "rb") as f:
                self.assertEqual(f.read(), json_bytes)

            # Second call hits verified cache with zero downloads
            path2 = fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)
            self.assertEqual(path1, path2)
            self.assertEqual(mock_dl.call_count, 1)

            # Corrupt cache triggers automatic re-download and repair
            with open(path1, "wb") as f:
                f.write(b"corrupted")
            path3 = fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)
            self.assertEqual(path3, path1)
            self.assertEqual(mock_dl.call_count, 2)
            with open(path3, "rb") as f:
                self.assertEqual(f.read(), json_bytes)

    def test_fetch_rejects_sha256_mismatches_and_corrupt_gzip(self) -> None:
        """Verify compressed size/hash, uncompressed hash, and gzip corruption fail loudly."""
        _, gz_bytes, lock_data = _make_lock_and_bytes()
        write_llm_concepts_lockfile(lock_data, self.lock_path)

        # Tampered compressed bytes of same length -> compressed SHA mismatch
        tampered_gz = bytes([gz_bytes[0] ^ 0xFF]) + gz_bytes[1:]
        with patch("scripts.synonyms.llm_release.download_release_bytes", return_value=tampered_gz):
            with self.assertRaises(ValueError):
                fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)

        # Lockfile with valid gz sha but wrong uncompressed sha
        bad_uncomp_lock = dict(lock_data, uncompressed_sha256="0" * 64)
        write_llm_concepts_lockfile(bad_uncomp_lock, self.lock_path)
        with patch("scripts.synonyms.llm_release.download_release_bytes", return_value=gz_bytes):
            with self.assertRaises(ValueError):
                fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)

        # Non-gzip payload whose sha matches lockfile -> BadGzipFile
        not_gz = b"plain non-gzip data"
        bad_gz_lock = dict(
            lock_data,
            sha256=compute_bytes_sha256(not_gz),
            bytes=len(not_gz),
        )
        write_llm_concepts_lockfile(bad_gz_lock, self.lock_path)
        with patch("scripts.synonyms.llm_release.download_release_bytes", return_value=not_gz):
            with self.assertRaises(gzip.BadGzipFile):
                fetch_llm_concepts_from_lockfile(self.lock_path, cache_dir=self.cache_dir)

    def test_hydrate_local_preserves_wip_unless_forced(self) -> None:
        """Verify hydrate_local_llm_concepts populates missing file, preserves modified WIP, and overwrites on force."""
        json_bytes, gz_bytes, lock_data = _make_lock_and_bytes()
        write_llm_concepts_lockfile(lock_data, self.lock_path)
        local_out = os.path.join(self.temp_dir.name, "llm_concepts.json")

        with patch("scripts.synonyms.llm_release.download_release_bytes", return_value=gz_bytes):
            res = hydrate_local_llm_concepts(
                out_path=local_out,
                lock_path=self.lock_path,
                cache_dir=self.cache_dir,
                force=False,
            )
            self.assertEqual(res, os.path.abspath(local_out))
            with open(local_out, "rb") as f:
                self.assertEqual(f.read(), json_bytes)

            # Simulate local WIP modification
            wip_bytes = b'{"concepts": {"wip": ["target"]}}\n'
            with open(local_out, "wb") as f:
                f.write(wip_bytes)

            # force=False preserves local WIP
            hydrate_local_llm_concepts(
                out_path=local_out,
                lock_path=self.lock_path,
                cache_dir=self.cache_dir,
                force=False,
            )
            with open(local_out, "rb") as f:
                self.assertEqual(f.read(), wip_bytes)

            # force=True resets to pinned lockfile snapshot
            hydrate_local_llm_concepts(
                out_path=local_out,
                lock_path=self.lock_path,
                cache_dir=self.cache_dir,
                force=True,
            )
            with open(local_out, "rb") as f:
                self.assertEqual(f.read(), json_bytes)

    def test_hydrate_local_preserves_file_created_during_download_when_not_forced(self) -> None:
        """Verify hydrate_local_llm_concepts does not overwrite a local file created mid-download when force=False."""
        json_bytes, gz_bytes, lock_data = _make_lock_and_bytes()
        write_llm_concepts_lockfile(lock_data, self.lock_path)
        local_out = os.path.join(self.temp_dir.name, "concurrent_llm_concepts.json")
        concurrent_wip = b'{"concepts": {"concurrent": ["target"]}}\n'

        def _download_with_concurrent_write(_url: str, **_kwargs: Any) -> bytes:
            """Simulate another process writing local_out while the download is in flight."""
            with open(local_out, "wb") as f_wip:
                f_wip.write(concurrent_wip)
            return gz_bytes

        with patch("scripts.synonyms.llm_release.download_release_bytes", side_effect=_download_with_concurrent_write):
            res = hydrate_local_llm_concepts(
                out_path=local_out,
                lock_path=self.lock_path,
                cache_dir=self.cache_dir,
                force=False,
            )

        self.assertEqual(res, os.path.abspath(local_out))
        with open(local_out, "rb") as f:
            self.assertEqual(f.read(), concurrent_wip)

        # Confirm force=True still replaces the file when explicitly requested
        hydrate_local_llm_concepts(
            out_path=local_out,
            lock_path=self.lock_path,
            cache_dir=self.cache_dir,
            force=True,
        )
        with open(local_out, "rb") as f:
            self.assertEqual(f.read(), json_bytes)

        # Confirm force=True with missing lockfile returns None even when local_out exists
        missing_lock = os.path.join(self.temp_dir.name, "nonexistent.lock.json")
        res_missing = hydrate_local_llm_concepts(
            out_path=local_out,
            lock_path=missing_lock,
            cache_dir=self.cache_dir,
            force=True,
        )
        self.assertIsNone(res_missing)

    def test_extract_counts_and_diff_fallback_to_mappings_when_concepts_empty(self) -> None:
        """Verify empty 'concepts' falls back to 'mappings' while non-empty 'concepts' takes precedence."""
        empty_concepts_with_mappings = {
            "concepts": {},
            "mappings": {"猫": ["可愛い猫"], "犬": ["犬"]},
            "tier2_concepts": {},
            "rejected": {},
        }
        nonempty_concepts_with_mappings = {
            "concepts": {"猫": ["三毛猫"]},
            "mappings": {"犬": ["犬"]},
            "tier2_concepts": {},
            "rejected": {},
        }

        self.assertEqual(extract_concept_counts(empty_concepts_with_mappings)["concepts"], 2)
        self.assertEqual(extract_concept_counts(nonempty_concepts_with_mappings)["concepts"], 1)

        diff = summarize_concept_diff(empty_concepts_with_mappings, nonempty_concepts_with_mappings)
        self.assertEqual(diff["concepts"]["prev_count"], 2)
        self.assertEqual(diff["concepts"]["new_count"], 1)
        self.assertEqual(diff["concepts"]["removed_count"], 1)
        self.assertEqual(diff["concepts"]["modified_count"], 1)

    def test_summarize_concept_diff_and_format_release_notes(self) -> None:
        """Verify diff summary counts added/removed/modified entries and formats readable release notes."""
        prev = {
            "concepts": {"猫": ["可愛い猫"], "犬": ["犬"]},
            "tier2_concepts": {"自由": ["鳥"]},
            "rejected": {"完全": "abstract"},
            "unverified": {},
        }
        curr = {
            "concepts": {"猫": ["三毛猫"], "桜": ["桜"]},
            "tier2_concepts": {"自由": ["鳥"]},
            "rejected": {},
            "unverified": {"未確認": "unverified in catalog: foo"},
        }
        diff = summarize_concept_diff(prev, curr, max_samples=1)
        self.assertEqual(diff["concepts"]["added_count"], 1)
        self.assertEqual(diff["concepts"]["removed_count"], 1)
        self.assertEqual(diff["concepts"]["modified_count"], 1)
        self.assertEqual(diff["rejected"]["removed_count"], 1)
        self.assertEqual(diff["unverified"]["added_count"], 1)

        _, _, lock_data = _make_lock_and_bytes(curr, tag="llm-concepts-20261231")
        notes = format_release_notes(
            tag="llm-concepts-20261231",
            lock_data=lock_data,
            diff_summary=diff,
            prev_tag="llm-concepts-20261230",
        )
        self.assertIn("llm-concepts-20261231", notes)
        self.assertIn("Previous snapshot", notes)
        self.assertIn("桜", notes)
        self.assertIn("犬", notes)
        self.assertIn("猫", notes)


class TestPublishLlmConceptsCli(unittest.TestCase):
    """Hermetic tests for scripts/publish_llm_concepts.py validation, tag resolution, and mocked publishing."""

    def setUp(self) -> None:
        """Create temporary SQLite catalog and concepts fixtures."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "catalog.sqlite")
        self.cache_dir = os.path.join(self.temp_dir.name, "cache")
        self.in_path = os.path.join(self.temp_dir.name, "llm_concepts.json")
        self.lock_path = os.path.join(self.temp_dir.name, "llm_concepts.lock.json")

        conn = sqlite3.connect(self.db_path)
        create_schema(conn)
        conn.execute("INSERT INTO meta (key, value) VALUES ('schema_version', '1')")
        conn.execute(
            "INSERT INTO posts (id, blogger_id, title, description, published, updated, image_count) "
            "VALUES (1, 'p1', '可愛い猫のイラスト', '猫のイラストです', '2020-01-01', '2020-01-01', 1)"
        )
        conn.execute(
            "INSERT INTO images (id, post_id, key, ord, title, url) "
            "VALUES (1, 1, 'k1', 0, '可愛い猫のイラスト', 'https://1.bp.blogspot.com/s0/cat.png')"
        )
        conn.execute(
            "INSERT INTO posts (id, blogger_id, title, description, published, updated, image_count) "
            "VALUES (2, 'p2', '鳥のイラスト', '鳥のイラストです', '2020-01-01', '2020-01-01', 1)"
        )
        conn.execute(
            "INSERT INTO images (id, post_id, key, ord, title, url) "
            "VALUES (2, 2, 'k2', 0, '鳥のイラスト', 'https://1.bp.blogspot.com/s0/bird.png')"
        )
        conn.commit()
        conn.close()

        json_bytes, _, _ = _make_lock_and_bytes()
        with open(self.in_path, "wb") as f:
            f.write(json_bytes)

    def tearDown(self) -> None:
        """Clean up temporary directory."""
        self.temp_dir.cleanup()

    def test_resolve_release_tag_increments_same_day_collisions_and_blocks_v_tags(self) -> None:
        """Verify resolve_release_tag skips existing tags and rejects v-prefixed explicit tags."""
        with self.assertRaises(ValueError):
            resolve_release_tag(DEFAULT_GITHUB_REPO, explicit_tag="v1.0.0")

        existing = {"llm-concepts-20261230", "llm-concepts-20261230-2"}

        def _fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Mock gh release view responses for collision testing."""
            tag_arg = cmd[3]
            if tag_arg in existing:
                return subprocess.CompletedProcess(cmd, 0, stdout="tag exists", stderr="")
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")

        with patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_run):
            resolved = resolve_release_tag(DEFAULT_GITHUB_REPO, date_str="20261230")
        self.assertEqual(resolved, "llm-concepts-20261230-3")

    def test_publish_dry_run_validates_without_calling_gh_create_or_writing_lockfile(self) -> None:
        """Verify --dry-run validates against catalog and does not invoke gh release create or write lockfile."""
        calls: List[List[str]] = []

        def _fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Record gh CLI invocations and simulate missing release tag."""
            calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")

        with patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_run):
            code, planned = publish_llm_concepts(
                in_path=self.in_path,
                lock_path=self.lock_path,
                catalog_path=self.db_path,
                tag="llm-concepts-20261230",
                cache_dir=self.cache_dir,
                dry_run=True,
            )

        self.assertEqual(code, 0)
        self.assertIsNotNone(planned)
        self.assertEqual(planned["tag"], "llm-concepts-20261230")
        self.assertFalse(os.path.exists(self.lock_path))
        self.assertTrue(all(c[:3] == ["gh", "release", "view"] for c in calls))

    def test_publish_creates_prerelease_and_writes_lockfile_then_noops_when_unchanged(self) -> None:
        """Verify mocked publish creates prerelease, writes lockfile, and exits 0 on unchanged rerun."""
        create_cmds: List[List[str]] = []
        uploaded_assets: Dict[str, bytes] = {}

        def _fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Simulate gh release view (not found) and gh release create (success)."""
            if cmd[:3] == ["gh", "release", "view"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")
            if cmd[:3] == ["gh", "release", "create"]:
                create_cmds.append(cmd)
                # Verify uploaded gz and sha256 files exist during command invocation
                gz_file = cmd[4]
                sha_file = cmd[5]
                with open(gz_file, "rb") as f_gz:
                    uploaded_assets["gz"] = f_gz.read()
                with open(sha_file, "rb") as f_sha:
                    uploaded_assets["sha"] = f_sha.read()
                return subprocess.CompletedProcess(cmd, 0, stdout="https://github.com/...", stderr="")
            raise AssertionError(f"Unexpected command: {cmd}")

        with patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_run):
            code = publish_main([
                "--in", self.in_path,
                "--lock", self.lock_path,
                "--catalog", self.db_path,
                "--tag", "llm-concepts-20261230",
                "--cache-dir", self.cache_dir,
            ])

        self.assertEqual(code, 0)
        self.assertEqual(len(create_cmds), 1)
        self.assertIn("--prerelease", create_cmds[0])
        self.assertTrue(os.path.isfile(self.lock_path))

        lock = load_llm_concepts_lockfile(self.lock_path)
        self.assertEqual(lock["tag"], "llm-concepts-20261230")
        self.assertEqual(lock["sha256"], compute_bytes_sha256(uploaded_assets["gz"]))
        self.assertIn(lock["sha256"], uploaded_assets["sha"].decode("utf-8"))

        # Re-running with identical input must no-op without calling gh
        with patch("scripts.publish_llm_concepts.subprocess.run") as mock_noop:
            code2 = publish_main([
                "--in", self.in_path,
                "--lock", self.lock_path,
                "--catalog", self.db_path,
                "--cache-dir", self.cache_dir,
            ])
        self.assertEqual(code2, 0)
        mock_noop.assert_not_called()

    def test_publish_blocks_unexpected_shrinkage_unless_allow_shrink(self) -> None:
        """Verify monotonic shrinkage guard rejects reduced positive concept counts unless --allow-shrink."""
        _, _, prev_lock = _make_lock_and_bytes(tag="llm-concepts-20261229")
        write_llm_concepts_lockfile(prev_lock, self.lock_path)

        shrunk = {
            "schema_version": 1,
            "source": "llm_concept",
            "model": "gemma4:26b",
            "generated_at": "2026-12-30",
            "concepts": {"猫": ["可愛い猫"]},
            "tier2_concepts": {},
            "rejected": {},
        }
        with open(self.in_path, "w", encoding="utf-8") as f:
            json.dump(shrunk, f, ensure_ascii=False, indent=2)

        code_blocked, _ = publish_llm_concepts(
            in_path=self.in_path,
            lock_path=self.lock_path,
            catalog_path=self.db_path,
            tag="llm-concepts-20261230",
            cache_dir=self.cache_dir,
            dry_run=True,
        )
        self.assertEqual(code_blocked, 1)

        def _fake_view(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Simulate unused release tag during allow-shrink dry-run."""
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")

        with (
            patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_view),
            patch("scripts.publish_llm_concepts._load_previous_snapshot", return_value=_sample_concepts_payload()),
        ):
            code_allowed, planned = publish_llm_concepts(
                in_path=self.in_path,
                lock_path=self.lock_path,
                catalog_path=self.db_path,
                tag="llm-concepts-20261230",
                cache_dir=self.cache_dir,
                allow_shrink=True,
                dry_run=True,
            )
        self.assertEqual(code_allowed, 0)
        self.assertIsNotNone(planned)
        self.assertEqual(planned["counts"]["tier2_concepts"], 0)

    def test_publish_fails_when_catalog_validation_fails(self) -> None:
        """Verify publish aborts if concept targets fail catalog validation in strict mode."""
        bad_payload = {
            "schema_version": 1,
            "source": "llm_concept",
            "model": "gemma4:26b",
            "generated_at": "2026-12-30",
            "concepts": {"猫": ["存在しないイラスト"]},
            "tier2_concepts": {},
            "rejected": {},
        }
        with open(self.in_path, "w", encoding="utf-8") as f:
            json.dump(bad_payload, f, ensure_ascii=False, indent=2)

        code, _ = publish_llm_concepts(
            in_path=self.in_path,
            lock_path=self.lock_path,
            catalog_path=self.db_path,
            tag="llm-concepts-20261230",
            strict=True,
            dry_run=True,
        )
        self.assertEqual(code, 1)

    def test_publish_validates_generated_lockfile_before_dry_run_and_release_creation(self) -> None:
        """Verify publish_llm_concepts rejects invalid/oversized lockfile data before dry-run or gh release create."""
        def _fake_view(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Simulate unused release tag."""
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")

        with (
            patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_view) as mock_run,
            patch("scripts.synonyms.llm_release.MAX_UNCOMPRESSED_BYTES", 10),
        ):
            code_dry, planned = publish_llm_concepts(
                in_path=self.in_path,
                lock_path=self.lock_path,
                catalog_path=self.db_path,
                tag="llm-concepts-20261230",
                cache_dir=self.cache_dir,
                dry_run=True,
            )
            code_real, _ = publish_llm_concepts(
                in_path=self.in_path,
                lock_path=self.lock_path,
                catalog_path=self.db_path,
                tag="llm-concepts-20261230",
                cache_dir=self.cache_dir,
                dry_run=False,
            )

        self.assertEqual(code_dry, 1)
        self.assertIsNone(planned)
        self.assertEqual(code_real, 1)
        # Ensure gh release create was never invoked
        self.assertTrue(all(call.args[0][:3] == ["gh", "release", "view"] for call in mock_run.call_args_list))

    def test_publish_notes_use_prev_lock_counts_when_prev_snapshot_unavailable(self) -> None:
        """Verify release notes use prev_lock counts and mark diff unavailable when prior snapshot fetch fails."""
        _, _, prev_lock = _make_lock_and_bytes(tag="llm-concepts-20261229")
        write_llm_concepts_lockfile(prev_lock, self.lock_path)

        updated = _sample_concepts_payload()
        updated["concepts"]["犬"] = ["可愛い猫"]
        with open(self.in_path, "w", encoding="utf-8") as f:
            json.dump(updated, f, ensure_ascii=False, indent=2)

        captured_notes: List[str] = []

        def _fake_run(cmd: List[str], **_kwargs: Any) -> subprocess.CompletedProcess:
            """Capture release notes passed to gh release create."""
            if cmd[:3] == ["gh", "release", "view"]:
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="release not found")
            if cmd[:3] == ["gh", "release", "create"]:
                notes_idx = cmd.index("--notes-file") + 1
                with open(cmd[notes_idx], "r", encoding="utf-8") as f_notes:
                    captured_notes.append(f_notes.read())
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            raise AssertionError(f"Unexpected cmd: {cmd}")

        with (
            patch("scripts.publish_llm_concepts.subprocess.run", side_effect=_fake_run),
            patch("scripts.publish_llm_concepts._load_previous_snapshot", return_value=None),
        ):
            code, _ = publish_llm_concepts(
                in_path=self.in_path,
                lock_path=self.lock_path,
                catalog_path=self.db_path,
                tag="llm-concepts-20261230",
                cache_dir=self.cache_dir,
            )

        self.assertEqual(code, 0)
        self.assertEqual(len(captured_notes), 1)
        notes = captured_notes[0]
        self.assertIn("| Tier 1 (`concepts`) | 1 | 2 | n/a | n/a | n/a |", notes)
        self.assertIn("Detailed per-term diff unavailable", notes)


if __name__ == "__main__":
    unittest.main()
