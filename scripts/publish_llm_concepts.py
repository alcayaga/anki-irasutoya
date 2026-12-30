#!/usr/bin/env python3
"""Validate and publish llm_concepts.json as an immutable GitHub pre-release and update lockfile."""
import argparse
import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional, Sequence, Tuple

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.synonyms.common import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    DEFAULT_LLM_CONCEPTS_PATH,
)
from scripts.synonyms.concepts import _validate_concept_json_mapping  # noqa: E402
from scripts.synonyms.llm_release import (  # noqa: E402
    DEFAULT_ASSET_NAME,
    DEFAULT_GITHUB_REPO,
    DEFAULT_TAG_PREFIX,
    LOCKFILE_SCHEMA_VERSION,
    build_release_asset_url,
    compress_llm_concepts_deterministic,
    compute_bytes_sha256,
    extract_concept_counts,
    fetch_llm_concepts_from_lockfile,
    format_release_notes,
    load_llm_concepts_lockfile,
    summarize_concept_diff,
    validate_llm_concepts_payload,
    validate_lockfile_data,
    validate_release_tag,
    write_llm_concepts_lockfile,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("publish_llm_concepts")


def _release_exists(repo: str, tag: str) -> bool:
    """Return True if a GitHub release with tag already exists in repo.

    Args:
        repo: GitHub repository in 'owner/name' format.
        tag: Candidate release tag.

    Returns:
        True if the release exists, False if GitHub reports not found.

    Raises:
        RuntimeError: If the gh CLI fails due to auth, missing binary, or network errors.
    """
    try:
        proc = subprocess.run(
            ["gh", "release", "view", tag, "--repo", repo],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("GitHub CLI ('gh') is not installed or not on PATH") from exc

    if proc.returncode == 0:
        return True

    stderr_lower = (proc.stderr or "").lower()
    if "release not found" in stderr_lower or "not found" in stderr_lower or "404" in stderr_lower:
        return False

    raise RuntimeError(
        f"Failed to query GitHub release '{tag}' in {repo} (exit {proc.returncode}): "
        f"{(proc.stderr or proc.stdout).strip()}"
    )


def resolve_release_tag(
    repo: str,
    explicit_tag: Optional[str] = None,
    date_str: Optional[str] = None,
    dry_run: bool = False,
) -> str:
    """Resolve an unused immutable release tag, auto-incrementing same-day collisions.

    Args:
        repo: GitHub repository slug ('owner/name').
        explicit_tag: Optional caller-specified tag.
        date_str: Optional YYYYMMDD override (defaults to current UTC date).
        dry_run: If True, tolerate gh auth/network unavailability by returning the base tag with a warning.

    Returns:
        Validated, unused release tag string.

    Raises:
        ValueError: If explicit_tag is invalid or already exists, or if 99 same-day releases exist.
        RuntimeError: If gh fails when dry_run is False.
    """
    if explicit_tag is not None:
        tag = validate_release_tag(explicit_tag)
        try:
            exists = _release_exists(repo, tag)
        except RuntimeError as exc:
            if dry_run:
                logger.warning("Dry-run could not check existing release %s: %s", tag, exc)
                return tag
            raise
        if exists:
            raise ValueError(
                f"GitHub release tag '{tag}' already exists in {repo}; choose a new immutable tag"
            )
        return tag

    stamp = date_str or time.strftime("%Y%m%d", time.gmtime())
    base_tag = validate_release_tag(f"{DEFAULT_TAG_PREFIX}{stamp}")
    for seq in range(1, 100):
        candidate = base_tag if seq == 1 else f"{base_tag}-{seq}"
        try:
            exists = _release_exists(repo, candidate)
        except RuntimeError as exc:
            if dry_run:
                logger.warning("Dry-run could not check existing release %s: %s", candidate, exc)
                return candidate
            raise
        if not exists:
            return candidate

    raise ValueError(f"Exhausted 99 same-day release tags for prefix '{base_tag}' in {repo}")


def validate_concepts_against_catalog(
    catalog_path: str,
    llm_json_path: str,
    data: Dict[str, Any],
    strict: bool = False,
) -> bool:
    """Run read-only catalog validation on Tier 1 and Tier 2 LLM concept targets.

    Args:
        catalog_path: Path to local catalog.sqlite.
        llm_json_path: Path to local llm_concepts.json.
        data: Parsed LLM concepts dictionary.
        strict: If True, require 100% of targets to validate against catalog titles.

    Returns:
        True if all present tiers pass catalog validation, False otherwise.
    """
    concepts_data = data.get("concepts") or data.get("mappings") or {}
    tier2_data = data.get("tier2_concepts") or {}

    if concepts_data:
        res_t1 = _validate_concept_json_mapping(
            catalog_path=catalog_path,
            json_path=llm_json_path,
            source="llm_concept",
            min_matched=1,
            concept_key="concepts",
            validate_canonical_headwords=False,
            strict=strict,
            raw_concepts_override=concepts_data,
        )
        if res_t1 is None:
            return False

    if tier2_data:
        res_t2 = _validate_concept_json_mapping(
            catalog_path=catalog_path,
            json_path=llm_json_path,
            source="llm_concept_tier2",
            min_matched=1,
            concept_key="tier2_concepts",
            validate_canonical_headwords=False,
            strict=strict,
            raw_concepts_override=tier2_data,
        )
        if res_t2 is None:
            return False

    return True


def _load_previous_snapshot(
    prev_lock: Optional[Dict[str, Any]],
    lock_path: str,
    cache_dir: str,
) -> Optional[Dict[str, Any]]:
    """Best-effort load of the previous lockfile's JSON payload for diff reporting.

    Args:
        prev_lock: Existing parsed lockfile dictionary, or None.
        lock_path: Path to the existing lockfile.
        cache_dir: Cache directory used by fetch_llm_concepts_from_lockfile.

    Returns:
        Parsed previous LLM concepts JSON dictionary, or None if unavailable.
    """
    if not prev_lock:
        return None
    try:
        prev_path = fetch_llm_concepts_from_lockfile(lock_path=lock_path, cache_dir=cache_dir)
        with open(prev_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as exc:
        logger.warning(
            "Could not fetch previous snapshot %s for diff notes (%s); continuing with count summary only.",
            prev_lock.get("tag"),
            exc,
        )
        return None


def publish_llm_concepts(
    in_path: str = DEFAULT_LLM_CONCEPTS_PATH,
    lock_path: str = DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    catalog_path: str = DEFAULT_CATALOG_PATH,
    repo: Optional[str] = None,
    tag: Optional[str] = None,
    target: str = "main",
    cache_dir: str = ".catalog_cache",
    skip_catalog_check: bool = False,
    strict: bool = False,
    allow_shrink: bool = False,
    force: bool = False,
    dry_run: bool = False,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Validate, package, and publish llm_concepts.json as a GitHub pre-release.

    Args:
        in_path: Path to local llm_concepts.json.
        lock_path: Path to llm_concepts.lock.json.
        catalog_path: Path to catalog.sqlite for read-only validation.
        repo: GitHub repository slug ('owner/name'); defaults to existing lockfile repo or DEFAULT_GITHUB_REPO.
        tag: Optional explicit immutable tag (must not start with 'v'/'V').
        target: Target branch or commit for `gh release create --target`.
        cache_dir: Cache directory for loading previous snapshot diffs.
        skip_catalog_check: If True, skip target validation against catalog.sqlite.
        strict: If True, enforce 100% strict catalog target validation.
        allow_shrink: If True, allow publishing when positive concept count decreased vs previous lockfile.
        force: If True, publish even when uncompressed SHA-256 matches the existing lockfile.
        dry_run: If True, run all checks and print release details without publishing or updating lockfile.

    Returns:
        Tuple of (exit_code, new_lock_data_or_None).
    """
    abs_in = os.path.abspath(in_path)
    if not os.path.isfile(abs_in):
        logger.error("Input LLM concepts file not found: %s", abs_in)
        return 1, None

    with open(abs_in, "rb") as f:
        json_bytes = f.read()

    try:
        parsed = json.loads(json_bytes.decode("utf-8"))
        data = validate_llm_concepts_payload(parsed, source_label=abs_in)
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        logger.error("Invalid LLM concepts JSON at %s: %s", abs_in, exc)
        return 1, None

    uncompressed_sha = compute_bytes_sha256(json_bytes)
    new_counts = extract_concept_counts(data)

    prev_lock: Optional[Dict[str, Any]] = None
    if os.path.isfile(lock_path):
        try:
            prev_lock = load_llm_concepts_lockfile(lock_path)
        except (OSError, ValueError) as exc:
            logger.error("Existing lockfile at %s is invalid: %s", lock_path, exc)
            return 1, None

    if prev_lock and prev_lock["uncompressed_sha256"] == uncompressed_sha and not force:
        logger.info(
            "No changes detected: %s already matches pinned release %s (%s).",
            abs_in,
            prev_lock["tag"],
            uncompressed_sha[:12],
        )
        return 0, prev_lock

    if prev_lock and not allow_shrink:
        prev_pos = prev_lock["counts"]["concepts"] + prev_lock["counts"]["tier2_concepts"]
        new_pos = new_counts["concepts"] + new_counts["tier2_concepts"]
        if new_pos < prev_pos:
            logger.error(
                "Refusing to publish: positive concept count shrank from %d to %d "
                "(pass --allow-shrink to override).",
                prev_pos,
                new_pos,
            )
            return 1, None

    if not skip_catalog_check:
        if not os.path.isfile(catalog_path):
            logger.error(
                "Catalog database not found at %s (build it first or pass --skip-catalog-check).",
                catalog_path,
            )
            return 1, None
        if not validate_concepts_against_catalog(
            catalog_path=catalog_path,
            llm_json_path=abs_in,
            data=data,
            strict=strict,
        ):
            logger.error("Catalog validation failed; aborting pre-release publication.")
            return 1, None

    resolved_repo = repo or (prev_lock["repo"] if prev_lock else DEFAULT_GITHUB_REPO)
    try:
        resolved_tag = resolve_release_tag(repo=resolved_repo, explicit_tag=tag, dry_run=dry_run)
        asset_url = build_release_asset_url(resolved_repo, resolved_tag, DEFAULT_ASSET_NAME)
    except (ValueError, RuntimeError) as exc:
        logger.error("Failed to resolve release tag: %s", exc)
        return 1, None

    gz_bytes = compress_llm_concepts_deterministic(json_bytes, asset_name="llm_concepts.json")
    gz_sha = compute_bytes_sha256(gz_bytes)

    new_lock: Dict[str, Any] = {
        "schema_version": LOCKFILE_SCHEMA_VERSION,
        "repo": resolved_repo,
        "tag": resolved_tag,
        "asset": DEFAULT_ASSET_NAME,
        "url": asset_url,
        "sha256": gz_sha,
        "uncompressed_sha256": uncompressed_sha,
        "bytes": len(gz_bytes),
        "uncompressed_bytes": len(json_bytes),
        "model": str(data.get("model") or ""),
        "generated_at": str(data.get("generated_at") or ""),
        "counts": new_counts,
    }
    try:
        validate_lockfile_data(new_lock, lock_label=lock_path)
    except ValueError as exc:
        logger.error("Generated lockfile failed validation before release creation: %s", exc)
        return 1, None

    prev_data = _load_previous_snapshot(prev_lock, lock_path=lock_path, cache_dir=cache_dir)
    prev_tag = prev_lock["tag"] if prev_lock else None
    if prev_lock is not None and prev_data is None:
        diff_summary = None
        prev_counts: Optional[Dict[str, int]] = prev_lock["counts"]
    else:
        diff_summary = summarize_concept_diff(prev_data, data)
        prev_counts = None
    notes = format_release_notes(
        tag=resolved_tag,
        lock_data=new_lock,
        diff_summary=diff_summary,
        prev_tag=prev_tag,
        prev_counts=prev_counts,
    )

    if dry_run:
        logger.info("[DRY RUN] Would publish GitHub pre-release %s in %s", resolved_tag, resolved_repo)
        print("=== Planned Lockfile ===")
        print(json.dumps(new_lock, ensure_ascii=False, indent=2))
        print("\n=== Planned Release Notes ===")
        print(notes)
        return 0, new_lock

    with tempfile.TemporaryDirectory() as tmpdir:
        gz_path = os.path.join(tmpdir, DEFAULT_ASSET_NAME)
        sha_path = os.path.join(tmpdir, f"{DEFAULT_ASSET_NAME}.sha256")
        notes_path = os.path.join(tmpdir, "release_notes.md")

        with open(gz_path, "wb") as f:
            f.write(gz_bytes)
        with open(sha_path, "w", encoding="utf-8") as f:
            f.write(f"{gz_sha}  {DEFAULT_ASSET_NAME}\n")
        with open(notes_path, "w", encoding="utf-8") as f:
            f.write(notes)

        cmd = [
            "gh",
            "release",
            "create",
            resolved_tag,
            gz_path,
            sha_path,
            "--repo",
            resolved_repo,
            "--target",
            target,
            "--prerelease",
            "--title",
            f"LLM Visual Concepts ({resolved_tag})",
            "--notes-file",
            notes_path,
        ]
        logger.info("Creating immutable GitHub pre-release %s in %s...", resolved_tag, resolved_repo)
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except FileNotFoundError as exc:
            logger.error("GitHub CLI ('gh') is not installed or not on PATH: %s", exc)
            return 1, None

        if proc.returncode != 0:
            logger.error(
                "gh release create failed (exit %d): %s",
                proc.returncode,
                (proc.stderr or proc.stdout).strip(),
            )
            return 1, None

    write_llm_concepts_lockfile(new_lock, lock_path=lock_path)
    logger.info("Published pre-release %s and updated %s.", resolved_tag, lock_path)
    logger.info(
        "Next step: review 'git diff %s', rebuild catalog if needed, and commit the lockfile update.",
        lock_path,
    )
    return 0, new_lock


def main(argv: Sequence[str]) -> int:
    """CLI entrypoint for publishing immutable LLM concept pre-releases.

    Args:
        argv: Command-line arguments excluding program name.

    Returns:
        Process exit status code (0 on success, non-zero on failure).
    """
    parser = argparse.ArgumentParser(
        description="Validate and publish llm_concepts.json as an immutable GitHub pre-release."
    )
    parser.add_argument(
        "--in",
        dest="in_path",
        default=DEFAULT_LLM_CONCEPTS_PATH,
        help=f"Path to local llm_concepts.json (default: {DEFAULT_LLM_CONCEPTS_PATH})",
    )
    parser.add_argument(
        "--lock",
        default=DEFAULT_LLM_CONCEPTS_LOCK_PATH,
        help=f"Path to llm_concepts.lock.json (default: {DEFAULT_LLM_CONCEPTS_LOCK_PATH})",
    )
    parser.add_argument(
        "--catalog",
        default=DEFAULT_CATALOG_PATH,
        help=f"Path to catalog.sqlite for read-only validation (default: {DEFAULT_CATALOG_PATH})",
    )
    parser.add_argument(
        "--skip-catalog-check",
        action="store_true",
        help="Skip target validation against catalog.sqlite",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        dest="strict",
        help="Require 100%% of concept targets to validate against catalog titles",
    )
    parser.add_argument(
        "--non-strict",
        action="store_false",
        dest="strict",
        help="Allow soft validation ratio threshold (default, matching catalog.yml)",
    )
    parser.set_defaults(strict=False)
    parser.add_argument(
        "--repo",
        help=f"GitHub repository slug (default: existing lockfile repo or {DEFAULT_GITHUB_REPO})",
    )
    parser.add_argument(
        "--tag",
        help="Explicit immutable release tag (must not start with 'v'/'V')",
    )
    parser.add_argument(
        "--target",
        default="main",
        help="Target branch or commit for gh release create --target (default: main)",
    )
    parser.add_argument(
        "--cache-dir",
        default=".catalog_cache",
        help="Cache directory for previous snapshot diff lookup (default: .catalog_cache)",
    )
    parser.add_argument(
        "--allow-shrink",
        action="store_true",
        help="Allow publishing when total positive concept count decreased vs previous lockfile",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Publish even if uncompressed SHA-256 matches the existing lockfile",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate, compress, and preview lockfile/notes without creating a GitHub release",
    )

    args = parser.parse_args(argv)
    code, _ = publish_llm_concepts(
        in_path=args.in_path,
        lock_path=args.lock,
        catalog_path=args.catalog,
        repo=args.repo,
        tag=args.tag,
        target=args.target,
        cache_dir=args.cache_dir,
        skip_catalog_check=args.skip_catalog_check,
        strict=args.strict,
        allow_shrink=args.allow_shrink,
        force=args.force,
        dry_run=args.dry_run,
    )
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
