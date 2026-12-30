#!/usr/bin/env python3
"""Local LLM visual concept compilation CLI for Irasutoya catalog."""
import argparse
import gzip
import http.client
import logging
import os
import sys
import urllib.error
import urllib.parse
from typing import Sequence

# Ensure repository root is on sys.path
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.synonyms.common import (  # noqa: E402
    DEFAULT_CATALOG_PATH,
    DEFAULT_LLM_CONCEPTS_LOCK_PATH,
    DEFAULT_LLM_CONCEPTS_PATH,
)
from scripts.synonyms.llm_release import (  # noqa: E402
    hydrate_local_llm_concepts,
)
from scripts.synonyms.ollama_agent import (  # noqa: E402
    OLLAMA_SYSTEM_PROMPT,
    SEARCH_CATALOG_TOOL,
    VALID_JAPANESE_LATIN_ACRONYMS,
    _contains_english_word,
    _flush_llm_concepts,
    _parse_llm_json_response,
    check_ollama_availability,
    run_ollama_agent_batch,
    run_ollama_compile,
    search_catalog_for_agent,
)
from scripts.synonyms.yomitan_jpdb import (  # noqa: E402
    JPDB_FREQ_RAW_URL,
    _fetch_yomitan_term_entries,
    _parse_yomitan_metadata,
    _save_yomitan_cache,
    fetch_jpdb_freq_github,
    load_jpdb_candidates,
    query_yomitan_term_metadata,
)

__all__ = [
    "DEFAULT_CATALOG_PATH",
    "DEFAULT_LLM_CONCEPTS_LOCK_PATH",
    "DEFAULT_LLM_CONCEPTS_PATH",
    "JPDB_FREQ_RAW_URL",
    "OLLAMA_SYSTEM_PROMPT",
    "SEARCH_CATALOG_TOOL",
    "VALID_JAPANESE_LATIN_ACRONYMS",
    "_contains_english_word",
    "_fetch_yomitan_term_entries",
    "_flush_llm_concepts",
    "_parse_llm_json_response",
    "_parse_yomitan_metadata",
    "_save_yomitan_cache",
    "check_ollama_availability",
    "fetch_jpdb_freq_github",
    "hydrate_local_llm_concepts",
    "load_jpdb_candidates",
    "main",
    "query_yomitan_term_metadata",
    "run_ollama_agent_batch",
    "run_ollama_compile",
    "search_catalog_for_agent",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("agent_synonyms")


def load_deck_terms(deck: str, anki_url: str) -> Sequence[str]:
    """Read unique headwords from notes with an existing empty Frequency field."""
    from addon.text_utils import clean_search_query
    from scripts.eval_deck_search import anki_invoke, build_search_query, detect_source_field

    note_ids = sorted(anki_invoke("findNotes", anki_url=anki_url,
                                 query=build_search_query(deck)))
    terms = {}
    for offset in range(0, len(note_ids), 500):
        notes = anki_invoke("notesInfo", anki_url=anki_url, notes=note_ids[offset:offset + 500])
        for note in sorted(notes, key=lambda item: item["noteId"]):
            fields = note["fields"]
            if "Frequency" not in fields or fields["Frequency"]["value"].strip():
                continue
            source = detect_source_field(fields)
            term = clean_search_query(fields[source]["value"]) if source else ""
            if term:
                terms[term] = None
    return list(terms)


def main(argv: Sequence[str]) -> int:
    """Main CLI entrypoint for local Ollama visual concept compilation."""
    parser = argparse.ArgumentParser(
        description="Run local JPDB + Yomitan + Ollama (gemma4:26b) visual concept compiler for Irasutoya."
    )
    parser.add_argument(
        "--catalog",
        default=DEFAULT_CATALOG_PATH,
        help="Path to destination catalog.sqlite database",
    )
    parser.add_argument(
        "--out",
        "--llm-out",
        dest="out",
        default=DEFAULT_LLM_CONCEPTS_PATH,
        help=f"Output path for compiled concepts JSON (default: {DEFAULT_LLM_CONCEPTS_PATH})",
    )
    parser.add_argument(
        "--lock",
        default=DEFAULT_LLM_CONCEPTS_LOCK_PATH,
        help=f"Path to LLM concepts lockfile for hydration (default: {DEFAULT_LLM_CONCEPTS_LOCK_PATH})",
    )
    parser.add_argument(
        "--pull-llm",
        action="store_true",
        help="Force-refresh local --out JSON from the pinned lockfile pre-release before compiling",
    )
    parser.add_argument(
        "--jpdb",
        help="Path to local JPDB v2.2 frequency list CSV/TSV file",
    )
    parser.add_argument(
        "--jpdb-limit",
        type=int,
        default=2000,
        help="Number of top JPDB v2.2 words to evaluate (default: 2000)",
    )
    parser.add_argument(
        "--jpdb-mode",
        choices=["non-tier1", "unmatched", "all"],
        default="non-tier1",
        help="Candidate selection mode for JPDB evaluation (default: non-tier1)",
    )
    parser.add_argument(
        "--yomitan-url",
        default="http://127.0.0.1:19633",
        help="Base URL of local Yomitan HTTP API (default: http://127.0.0.1:19633)",
    )
    parser.add_argument(
        "--ollama-url",
        default="http://localhost:11434/api/chat",
        help="Ollama chat API endpoint URL (default: http://localhost:11434/api/chat)",
    )
    parser.add_argument(
        "--ollama-model",
        default="gemma4:26b",
        help="Ollama model name (default: gemma4:26b)",
    )
    parser.add_argument(
        "--embed-model",
        default="qwen3-embedding:4b",
        help="Ollama embedding model tag for hybrid pre-search (default: qwen3-embedding:4b)",
    )
    parser.add_argument(
        "--no-embed",
        action="store_true",
        help="Disable vector embedding pre-search (lexical substring only)",
    )
    parser.add_argument(
        "--build-vector-index",
        action="store_true",
        help="Compute vector embeddings across all catalog posts and save cache",
    )
    parser.add_argument(
        "--recheck-rejected",
        action="store_true",
        help="Recheck terms previously recorded in rejected set",
    )
    parser.add_argument(
        "--pull-models",
        action="store_true",
        help="Ensure required Ollama models from models.yml are pulled before compilation",
    )
    parser.add_argument(
        "--terms",
        help="Optional comma-separated explicit terms to compile with Ollama",
    )
    parser.add_argument(
        "--cache-dir",
        default=".catalog_cache",
        help="Directory to cache fetched and extracted files",
    )
    parser.add_argument(
        "--clear-yomitan-cache",
        action="store_true",
        help="Clear/discard local cached Yomitan term lookups and re-fetch from API",
    )

    parser.add_argument("--deck", help="Anki deck to read (requires --missing-frequency)")
    parser.add_argument("--missing-frequency", action="store_true",
                        help="Select only notes whose Frequency field exists and is empty. Ignore FreqSort.")
    parser.add_argument("--anki-url", default="http://localhost:8765",
                        help="AnkiConnect endpoint (default: http://localhost:8765)")
    args = parser.parse_args(argv)
    if (args.deck is not None) != args.missing_frequency:
        parser.error("--deck and --missing-frequency must be supplied together")
    if args.deck is not None and not args.deck.strip():
        parser.error("--deck requires a non-empty deck name")
    if args.deck and (args.terms is not None or args.jpdb is not None):
        parser.error("--deck conflicts with --terms and --jpdb")
    terms = args.terms
    if args.deck:
        try:
            terms = load_deck_terms(args.deck, args.anki_url)
        except (ConnectionError, RuntimeError, ValueError, KeyError, TypeError) as exc:
            logger.error("Failed to read deck from AnkiConnect: %s", exc)
            return 1
        if not terms:
            logger.info("No eligible terms found in deck %s", args.deck)
            return 0

    should_hydrate = args.pull_llm or (
        not os.path.isfile(args.out)
        and os.path.abspath(args.out) == os.path.abspath(DEFAULT_LLM_CONCEPTS_PATH)
        and os.path.isfile(args.lock)
    )
    if should_hydrate:
        try:
            hydrated = hydrate_local_llm_concepts(
                out_path=args.out,
                lock_path=args.lock,
                cache_dir=args.cache_dir,
                force=args.pull_llm,
            )
        except (
            OSError,
            ValueError,
            gzip.BadGzipFile,
            urllib.error.URLError,
            http.client.HTTPException,
        ) as exc:
            logger.error("Failed to hydrate local LLM concepts from lockfile %s: %s", args.lock, exc)
            return 1
        if args.pull_llm and hydrated is None:
            logger.error("Cannot pull LLM concepts: lockfile not found at %s", args.lock)
            return 1

    if args.pull_models:
        from scripts.pull_models import pull_declared_models

        logger.info("Verifying/pulling declarative Ollama models...")
        parsed_url = urllib.parse.urlparse(args.ollama_url)
        path = parsed_url.path.rstrip("/")
        if path.endswith("/api/chat"):
            path = path[:-len("/api/chat")]
        elif path.endswith("/api"):
            path = path[:-len("/api")]
        ollama_base = f"{parsed_url.scheme}://{parsed_url.netloc}{path}" if parsed_url.netloc else "http://localhost:11434"
        if not pull_declared_models(ollama_url=ollama_base):
            logger.error("Failed to pull declared models from models.yml")
            return 1

    ok = run_ollama_compile(
        catalog_path=args.catalog,
        jpdb_path=args.jpdb,
        limit=args.jpdb_limit,
        mode=args.jpdb_mode,
        yomitan_url=args.yomitan_url,
        ollama_url=args.ollama_url,
        ollama_model=args.ollama_model,
        embed_model=args.embed_model,
        llm_out_path=args.out,
        cache_dir=args.cache_dir,
        terms=terms,
        include_frequency=not bool(args.deck),
        clear_yomitan_cache=args.clear_yomitan_cache,
        recheck_rejected=args.recheck_rejected,
        no_embed=args.no_embed,
        build_vector_index=args.build_vector_index,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
