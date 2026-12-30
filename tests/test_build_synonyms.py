"""Unit tests for the synonym build and validation CLI (scripts/build_synonyms.py)."""
import gzip
import hashlib
import http.client
import io
import json
import os
import sqlite3
import tempfile
import unittest
import urllib.error
import zipfile
from typing import Any, Callable, Dict, List, Set
from unittest.mock import patch

from addon.catalog import CatalogStore, create_schema, write_posts, write_synonyms
from addon.feed import IrasutoyaImage, ParsedPost
from scripts.build_synonyms import (
    _populate_concept_json_mapping,
    clean_sudachi_headword,
    fetch_kaishi_github_slice,
    fetch_sudachi_github,
    load_curated_terms,
    main,
    populate_bilingual_glosses,
    populate_kaishi_concepts,
    populate_llm_concepts,
    populate_manual_concepts,
    populate_sudachi_synonyms,
    propagate_kana_uk_concepts,
    prune_stale_synonyms,
    validate_catalog_synonyms,
)


class TestBuildSynonyms(unittest.TestCase):
    """Test suite for manual concept population and catalog synonym validation."""

    def setUp(self) -> None:
        """Create an isolated temporary catalog and environment for hermetic testing."""
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_catalog.sqlite")

        # Create basic catalog database with one post
        conn = sqlite3.connect(self.db_path)
        img = IrasutoyaImage("可愛い猫", "https://1.bp.blogspot.com/s800/cat.png", "t.png", "猫", post_id="blogger_99999")
        post = ParsedPost("blogger_99999", "猫のイラスト", "desc", "pub", "upd", (), [img])
        write_posts(conn, [post])
        conn.close()

    def tearDown(self) -> None:
        """Clean up temporary test workspace."""
        self.temp_dir.cleanup()

    def test_populate_manual_concepts_unmatched_target_returns_false_without_modifying_synonyms(self) -> None:
        """Verify unmatched manual targets return False and leave existing synonym rows untouched."""
        # Pre-populate an existing synonym row
        conn = sqlite3.connect(self.db_path)
        write_synonyms(conn, source="existing_source", mapping={"既存": ["猫"]})
        conn.close()

        # Create manual concepts file with an unmatched target
        json_path = os.path.join(self.temp_dir.name, "invalid_concepts.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"テスト": ["存在しないターゲット12345"]}}, f)

        success = populate_manual_concepts(self.db_path, json_path)
        self.assertFalse(success)

        # Confirm synonym rows remain unchanged
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], ("既存", "猫", "existing_source"))

    def test_populate_manual_concepts_valid_input_writes_and_refreshes_sha256(self) -> None:
        """Verify valid input writes source='manual' rows and refreshes the sha256 checksum sidecar."""
        json_path = os.path.join(self.temp_dir.name, "valid_concepts.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"ネコ": ["猫"]}}, f)

        success = populate_manual_concepts(self.db_path, json_path)
        self.assertTrue(success)

        # Reopen database and verify row was written
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source, ord FROM synonyms WHERE source = 'manual'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0], ("ネコ", "猫", "manual", 0))

        # Verify sha256 sidecar file exists and matches file contents
        sha_path = f"{self.db_path}.sha256"
        self.assertTrue(os.path.isfile(sha_path))
        with open(self.db_path, "rb") as f:
            expected_digest = hashlib.sha256(f.read()).hexdigest()
        with open(sha_path, "r", encoding="utf-8") as f:
            sha_content = f.read()
        self.assertEqual(sha_content, f"{expected_digest}  {os.path.basename(self.db_path)}\n")

    def test_populate_bilingual_glosses_valid_input_writes_and_refreshes_sha256(self) -> None:
        """Verify valid bilingual concepts write source='bilingual_gloss' rows and refresh sha256."""
        json_path = os.path.join(self.temp_dir.name, "valid_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"cat": ["猫"], "feline": ["猫"]}}, f)

        success = populate_bilingual_glosses(self.db_path, json_path, min_matched=2)
        self.assertTrue(success)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source = 'bilingual_gloss' ORDER BY term")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("cat", "猫", "bilingual_gloss"), ("feline", "猫", "bilingual_gloss")])

        sha_path = f"{self.db_path}.sha256"
        self.assertTrue(os.path.isfile(sha_path))

    def test_populate_bilingual_glosses_unmatched_target_fails_and_rolls_back(self) -> None:
        """Verify unmatched bilingual targets abort and leave database unchanged."""
        json_path = os.path.join(self.temp_dir.name, "invalid_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"unknown": ["存在しないイラスト999"]}}, f)

        success = populate_bilingual_glosses(self.db_path, json_path, min_matched=1)
        self.assertFalse(success)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'bilingual_gloss'")
        count = cur.fetchone()[0]
        conn.close()
        self.assertEqual(count, 0)

    def test_populate_bilingual_glosses_min_matched_guard(self) -> None:
        """Verify populate_bilingual_glosses fails when concept count is below min_matched."""
        json_path = os.path.join(self.temp_dir.name, "few_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"cat": ["猫"]}}, f)

        success = populate_bilingual_glosses(self.db_path, json_path, min_matched=5)
        self.assertFalse(success)

    def test_populate_bilingual_glosses_min_matched_after_validation(self) -> None:
        """Verify populate_bilingual_glosses fails when valid concepts fall below min_matched."""
        json_path = os.path.join(self.temp_dir.name, "dropped_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"cat": ["猫"], "empty": []}}, f)

        # raw count is 2 (passes raw_concepts check), but valid count is 1 < 2
        success = populate_bilingual_glosses(self.db_path, json_path, min_matched=2)
        self.assertFalse(success)

    def test_populate_bilingual_glosses_non_canonical_headword_fails(self) -> None:
        """Verify populate_bilingual_glosses rejects unnormalized headwords at build time."""
        json_path = os.path.join(self.temp_dir.name, "unnormalized_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"To Run": ["猫"]}}, f)

        success = populate_bilingual_glosses(self.db_path, json_path, min_matched=1)
        self.assertFalse(success)

    def test_main_cli_bilingual(self) -> None:
        """Verify main() CLI executes --bilingual flag."""
        json_path = os.path.join(self.temp_dir.name, "cli_bilingual.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"cat": ["猫"]}}, f)

        with patch("scripts.build_synonyms.BILINGUAL_MIN_MATCHED", 1):
            ret = main(["--catalog", self.db_path, "--bilingual", json_path])
            self.assertEqual(ret, 0)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'bilingual_gloss'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("cat", "猫")])

    def test_validate_catalog_synonyms_unmatched_stored_target_fails(self) -> None:
        """Verify validate_catalog_synonyms returns False when a stored target has no title matches."""
        conn = sqlite3.connect(self.db_path)
        write_synonyms(conn, source="manual", mapping={"ネコ": ["存在しないターゲット999"]})
        conn.close()

        valid = validate_catalog_synonyms(self.db_path)
        self.assertFalse(valid)

    def test_validate_catalog_synonyms_missing_or_empty_table_passes(self) -> None:
        """Verify validate_catalog_synonyms returns True when the synonyms table is missing or empty."""
        # 1. Missing table
        fresh_db = os.path.join(self.temp_dir.name, "no_synonyms.sqlite")
        conn = sqlite3.connect(fresh_db)
        post = ParsedPost("1", "猫のイラスト", "desc", "pub", "upd", (), [IrasutoyaImage("猫", "https://cat.png", "t", "猫")])
        write_posts(conn, [post])
        conn.execute("DROP TABLE synonyms")
        conn.commit()
        conn.close()
        self.assertTrue(validate_catalog_synonyms(fresh_db))

        # 2. Empty table
        conn = sqlite3.connect(fresh_db)
        create_schema(conn)
        conn.close()
        self.assertTrue(validate_catalog_synonyms(fresh_db))

    def test_main_cli_kaishi_apkg_and_validate(self) -> None:
        """Verify main() CLI processes --kaishi-apkg and --validate end-to-end."""
        # 1. Create a dummy sqlite db with a note
        raw_db = os.path.join(self.temp_dir.name, "cli_kaishi.sqlite")
        conn = sqlite3.connect(raw_db)
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, flds TEXT NOT NULL)")
        conn.execute("INSERT INTO notes (flds) VALUES (?)", ("キャット\x1fきゃっと\x1f<img src='cat.png'>",))
        conn.commit()
        conn.close()

        # 2. Pack into zip .apkg
        apkg_path = os.path.join(self.temp_dir.name, "cli_test.apkg")
        with open(raw_db, "rb") as f_in:
            data = f_in.read()
        with zipfile.ZipFile(apkg_path, "w") as z:
            z.writestr("collection.anki21", data)

        # 3. Invoke main with --catalog, --kaishi-apkg, --cache-dir, --min-matched 1, --validate
        ret = main([
            "--catalog",
            self.db_path,
            "--kaishi-apkg",
            apkg_path,
            "--cache-dir",
            self.temp_dir.name,
            "--min-matched",
            "1",
            "--validate",
        ])
        self.assertEqual(ret, 0)

        # 4. Confirm data was inserted into catalog
        v_conn = sqlite3.connect(self.db_path)
        cur = v_conn.cursor()
        cur.execute("SELECT keyword, source FROM image_keywords WHERE source = 'donkuri/kaishi'")
        self.assertEqual(cur.fetchall(), [("キャット", "donkuri/kaishi")])
        v_conn.close()

    def test_main_cli_kaishi_github_mocked(self) -> None:
        """Verify main() CLI handles --kaishi-github via mocked collection fetch."""
        raw_db = os.path.join(self.temp_dir.name, "gh_mock.sqlite")
        conn = sqlite3.connect(raw_db)
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, flds TEXT NOT NULL)")
        conn.execute("INSERT INTO notes (flds) VALUES (?)", ("子猫\x1fこねこ\x1f<img src='cat.png'>",))
        conn.commit()
        conn.close()

        with patch("scripts.build_synonyms.fetch_kaishi_github_slice", return_value=raw_db):
            ret = main([
                "--catalog",
                self.db_path,
                "--kaishi-github",
                "--cache-dir",
                self.temp_dir.name,
                "--min-matched",
                "1",
                "--validate",
            ])
            self.assertEqual(ret, 0)

        v_conn = sqlite3.connect(self.db_path)
        cur = v_conn.cursor()
        cur.execute("SELECT keyword, source FROM image_keywords WHERE keyword = '子猫'")
        self.assertEqual(len(cur.fetchall()), 1)
        v_conn.close()

    def test_main_cli_kaishi_apkg_rejects_truncated_collection_by_default(self) -> None:
        """Verify main() CLI rejects an incomplete collection by default when matched count < 1000."""
        raw_db = os.path.join(self.temp_dir.name, "truncated_kaishi.sqlite")
        conn = sqlite3.connect(raw_db)
        conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, flds TEXT NOT NULL)")
        conn.execute("INSERT INTO notes (flds) VALUES (?)", ("キャット\x1fきゃっと\x1f<img src='cat.png'>",))
        conn.commit()
        conn.close()

        apkg_path = os.path.join(self.temp_dir.name, "truncated_test.apkg")
        with open(raw_db, "rb") as f_in:
            data = f_in.read()
        with zipfile.ZipFile(apkg_path, "w") as z:
            z.writestr("collection.anki21", data)

        # Default min_matched is 1000, so a 1-note deck must return exit code 1
        ret = main([
            "--catalog",
            self.db_path,
            "--kaishi-apkg",
            apkg_path,
            "--cache-dir",
            self.temp_dir.name,
        ])
        self.assertEqual(ret, 1)

    def test_fetch_kaishi_github_slice_validates_zip_header(self) -> None:
        """Verify fetch_kaishi_github_slice raises descriptive ValueError on malformed or truncated headers."""
        import struct

        def make_urlopen_mock(slice_payload: bytes) -> Callable[..., io.BytesIO]:
            """Create a mocked urlopen handler returning custom payload."""

            def _fake_open(req: Any, *args: Any, **kwargs: Any) -> io.BytesIO:
                """Return mocked API or slice payload based on URL."""
                url = req.full_url if hasattr(req, "full_url") else str(req)
                if url.startswith("https://api.github.com/"):
                    return io.BytesIO(b'{"tag_name": "test_tag", "assets": []}')
                return io.BytesIO(slice_payload)

            return _fake_open

        # Case 1: Entry not found
        with patch("urllib.request.urlopen", side_effect=make_urlopen_mock(b"random bytes")):
            with self.assertRaises(ValueError) as cm:
                fetch_kaishi_github_slice(cache_dir=self.temp_dir.name)
            self.assertIn("collection.anki21b not found", str(cm.exception))

        # Case 2: Invalid signature
        fake_slice = b"\x00" * 30 + b"collection.anki21b" + b"\x00" * 100
        with patch("urllib.request.urlopen", side_effect=make_urlopen_mock(fake_slice)):
            with self.assertRaises(ValueError) as cm:
                fetch_kaishi_github_slice(cache_dir=self.temp_dir.name)
            self.assertIn("Invalid ZIP local header signature", str(cm.exception))

        # Case 3: Truncated slice data
        hdr = struct.pack("<4sHHHHHIIIHH", b"PK\x03\x04", 20, 0, 0, 0, 0, 0, 1000, 1000, 18, 0)
        truncated_slice = hdr + b"collection.anki21b" + b"short_data"
        with patch("urllib.request.urlopen", side_effect=make_urlopen_mock(truncated_slice)):
            with self.assertRaises(ValueError) as cm:
                fetch_kaishi_github_slice(cache_dir=self.temp_dir.name)
            self.assertIn("is larger than the fetched 512KB slice", str(cm.exception))

    def test_kaishi_concept_dataset_counts_and_validation(self) -> None:
        """Verify synthesized catalog contains deterministic Kaishi dataset counts and passes synonym validation."""
        target_db = os.path.join(self.temp_dir.name, "synth_catalog.sqlite")
        conn = sqlite3.connect(target_db)
        p1 = ParsedPost(
            "1",
            "可愛い猫のイラスト",
            "desc",
            "pub",
            "upd",
            (),
            [IrasutoyaImage("可愛い猫のイラスト", "https://1.bp.blogspot.com/cat.png", "t", "可愛い猫", post_id="1")],
        )
        p2 = ParsedPost(
            "2",
            "走る人のイラスト",
            "desc",
            "pub",
            "upd",
            (),
            [IrasutoyaImage("走る人のイラスト", "https://1.bp.blogspot.com/run.png", "t", "走る人", post_id="2")],
        )
        p3 = ParsedPost(
            "3",
            "先生のイラスト",
            "desc",
            "pub",
            "upd",
            (),
            [IrasutoyaImage("先生のイラスト", "https://1.bp.blogspot.com/teacher.png", "t", "先生", post_id="3")],
        )
        write_posts(conn, [p1, p2, p3])
        conn.close()

        small_kaishi = os.path.join(self.temp_dir.name, "synth_kaishi.sqlite")
        k_conn = sqlite3.connect(small_kaishi)
        k_conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, flds TEXT NOT NULL)")
        notes = [
            ("キャット\x1fきゃっと\x1f<img src='cat.png'>",),
            ("教える\x1fおしえる\x1f<img src='teacher.png'>",),
            ("走る\x1fはしる\x1f<img src='run.png'>",),
            ("未登録\x1fみとうろく\x1f<img src='missing.png'>",),
        ]
        k_conn.executemany("INSERT INTO notes (flds) VALUES (?)", notes)
        k_conn.commit()
        k_conn.close()

        # 4 notes total: 3 matched (75% match ratio >= 70% threshold, min_matched=3), 1 unmatched
        self.assertTrue(populate_kaishi_concepts(target_db, small_kaishi, min_matched=3))

        conn = sqlite3.connect(target_db)
        cur = conn.cursor()
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'donkuri/kaishi'")
        synonyms_count = cur.fetchone()[0]
        cur.execute("SELECT count(DISTINCT term) FROM synonyms WHERE source = 'donkuri/kaishi'")
        unique_terms_count = cur.fetchone()[0]
        cur.execute("SELECT count(*) FROM image_keywords WHERE source = 'donkuri/kaishi'")
        keywords_count = cur.fetchone()[0]
        conn.close()

        # Verify exact deterministic counts:
        # - 3 matched notes produce 3 image_keywords pins ('キャット', '教える', '走る')
        # - '走る' directly matches '走る人のイラスト' so it is omitted from synonyms
        # - 'キャット' and '教える' generate 2 concept synonyms across 2 unique headwords
        self.assertEqual(synonyms_count, 2)
        self.assertEqual(unique_terms_count, 2)
        self.assertEqual(keywords_count, 3)
        self.assertTrue(validate_catalog_synonyms(target_db))

    def test_populate_sudachi_synonyms_compiles_valid_mapping(self) -> None:
        """Verify populate_sudachi_synonyms compiles valid Sudachi CSV records into catalog.sqlite."""
        # Add posts with illustrations for targets '寝る', '買う', 'キューピッド', and '天使'
        conn = sqlite3.connect(self.db_path)
        img1 = IrasutoyaImage("寝る人のイラスト", "https://1.bp.blogspot.com/s800/sleep.png", "t1.png", "寝る", post_id="2")
        post1 = ParsedPost("2", "睡眠のイラスト", "desc", "pub", "upd", (), [img1])
        img2 = IrasutoyaImage("買う人のイラスト", "https://1.bp.blogspot.com/s800/buy.png", "t2.png", "買う", post_id="3")
        post2 = ParsedPost("3", "買う人のイラスト", "desc", "pub", "upd", (), [img2])
        img3 = IrasutoyaImage("キューピッドのイラスト", "https://1.bp.blogspot.com/s800/cupid.png", "t3.png", "キューピッド", post_id="4")
        post3 = ParsedPost("4", "キューピッドのイラスト", "desc", "pub", "upd", (), [img3])
        img4 = IrasutoyaImage("天使のイラスト", "https://1.bp.blogspot.com/s800/angel.png", "t4.png", "天使", post_id="5")
        post4 = ParsedPost("5", "天使のイラスト", "desc", "pub", "upd", (), [img4])
        write_posts(conn, [post1, post2, post3, post4])
        conn.close()

        csv_content = (
            "000016,1,0,1,0,0,0,(),購入,,\n"
            "000016,2,0,3,0,0,0,(),買う,,\n"
            "023242,1,0,1,0,0,0,(),就寝,,\n"
            "023242,2,0,4,0,0,0,(),寝る,,\n"
            "006612,1,0,1,0,0,1,(人名),Cupid,,\n"
            "006612,2,0,3,0,0,0,(),キューピッド,,\n"
            "006613,1,0,1,0,0,1,(人名),CUPID,,\n"
            "006613,2,0,3,0,0,0,(),天使,,\n"
        )
        csv_path = os.path.join(self.temp_dir.name, "test_sudachi.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(csv_content)

        success = populate_sudachi_synonyms(self.db_path, csv_path)
        self.assertTrue(success)

        # Verify rows in SQLite
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source, ord FROM synonyms WHERE source = 'sudachi' ORDER BY term, ord")
        rows = cur.fetchall()
        cur.execute("SELECT value FROM meta WHERE key = 'synonym_sources'")
        meta_sources = cur.fetchone()[0]
        conn.close()

        self.assertEqual(len(rows), 4)
        self.assertEqual(rows[0], ("cupid", "キューピッド", "sudachi", 0))
        self.assertEqual(rows[1], ("cupid", "天使", "sudachi", 1))
        self.assertEqual(rows[2], ("就寝", "寝る", "sudachi", 0))
        self.assertEqual(rows[3], ("購入", "買う", "sudachi", 0))
        self.assertIn("sudachi", meta_sources)

        # Validate with catalog validator
        self.assertTrue(validate_catalog_synonyms(self.db_path))

    def test_populate_sudachi_synonyms_filtering_and_guards(self) -> None:
        """Verify compiler precision guards: archaic, misuse, misspelling, derogatory, and predicate partitioning."""
        conn = sqlite3.connect(self.db_path)
        img1 = IrasutoyaImage("走る人のイラスト", "https://1.bp.blogspot.com/s800/run1.png", "t1.png", "走る", post_id="2")
        post1 = ParsedPost("2", "走る人のイラスト", "desc", "pub", "upd", (), [img1])
        img2 = IrasutoyaImage("猫のイラスト2", "https://1.bp.blogspot.com/s800/cat2.png", "t2.png", "猫", post_id="3")
        img3 = IrasutoyaImage("猫のイラスト3", "https://1.bp.blogspot.com/s800/cat3.png", "t3.png", "猫", post_id="4")
        img_run2 = IrasutoyaImage("走る人のイラスト2", "https://1.bp.blogspot.com/s800/run2.png", "t2.png", "走る", post_id="5")
        img_run3 = IrasutoyaImage("走る人のイラスト3", "https://1.bp.blogspot.com/s800/run3.png", "t3.png", "走る", post_id="6")
        post5 = ParsedPost("5", "走る人のイラスト2", "desc", "pub", "upd", (), [img_run2])
        post6 = ParsedPost("6", "走る人のイラスト3", "desc", "pub", "upd", (), [img_run3])
        write_posts(
            conn,
            [
                post1,
                ParsedPost("3", "猫2", "desc", "pub", "upd", (), [img2]),
                ParsedPost("4", "猫3", "desc", "pub", "upd", (), [img3]),
                post5,
                post6,
            ],
        )
        # '猫' and '走る' have >= 3 canonical title matches in catalog -> skipped as sources by delta gate
        # Seed an existing manual concept for '既出' -> should be skipped by delta gate
        write_synonyms(conn, source="manual", mapping={"既出": ["猫"]})
        conn.close()

        csv_content = (
            # Group with archaic (reg=3), misuse (reg=4), misspelling (orth=3), derogatory (不快), disabled (exp=2)
            "000001,1,0,1,0,0,0,(),テスト源,,\n"
            "000001,1,0,2,3,0,0,(),古語標的,,\n"
            "000001,1,0,3,4,0,0,(),誤用標的,,\n"
            "000001,1,0,4,0,0,3,(),誤表記標的,,\n"
            "000001,1,0,5,0,0,0,(不快),不快語,,\n"
            "000001,1,2,6,0,0,0,(),展開不可,,\n"
            "000001,1,0,7,0,0,0,(),走る,,\n"
            # Predicate partitioning: predicate (is_noun=2) must not cross-map to noun (is_noun=1)
            "000002,2,0,1,0,0,0,(),動詞源,,\n"
            "000002,1,0,2,0,0,0,(),走る,,\n"
            # Delta gate: source '猫' has >= 3 canonical matches -> skipped
            "000003,1,0,1,0,0,0,(),猫,,\n"
            "000003,1,0,2,0,0,0,(),走る,,\n"
            # Delta gate: source '既出' already in manual synonyms -> skipped
            "000004,1,0,1,0,0,0,(),既出,,\n"
            "000004,1,0,2,0,0,0,(),走る,,\n"
        )
        csv_path = os.path.join(self.temp_dir.name, "guards_sudachi.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(csv_content)

        success = populate_sudachi_synonyms(self.db_path, csv_path)
        self.assertTrue(success)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'sudachi'")
        rows = cur.fetchall()
        conn.close()

        # Only 'テスト源' -> '走る' should be emitted!
        self.assertEqual(rows, [("テスト源", "走る")])

    def test_populate_sudachi_synonyms_missing_files_and_atomic_rollback(self) -> None:
        """Verify populate_sudachi_synonyms handles missing files and rolls back atomically on error."""
        missing_db = os.path.join(self.temp_dir.name, "missing.sqlite")
        missing_csv = os.path.join(self.temp_dir.name, "missing.txt")
        csv_path = os.path.join(self.temp_dir.name, "empty.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("")

        self.assertFalse(populate_sudachi_synonyms(missing_db, csv_path))
        self.assertFalse(populate_sudachi_synonyms(self.db_path, missing_csv))
        self.assertFalse(populate_sudachi_synonyms(self.db_path, csv_path))

        # Test rollback on write failure
        csv_path_valid = os.path.join(self.temp_dir.name, "rollback.txt")
        with open(csv_path_valid, "w", encoding="utf-8") as f:
            f.write("000001,1,0,1,0,0,0,(),犬,,\n000001,1,0,2,0,0,0,(),猫,,\n")

        conn = sqlite3.connect(self.db_path)
        write_synonyms(conn, source="sudachi", mapping={"旧語": ["猫"]})
        conn.close()

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """
            CREATE TRIGGER fail_sudachi BEFORE INSERT ON synonyms
            BEGIN
                SELECT RAISE(ABORT, 'Simulated failure during sudachi insert');
            END;
            """
        )
        conn.commit()
        conn.close()

        self.assertFalse(populate_sudachi_synonyms(self.db_path, csv_path_valid))

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'sudachi'")
        self.assertEqual(cur.fetchall(), [("旧語", "猫")])
        conn.close()

    def test_populate_sudachi_synonyms_incomplete_collection_refuses_replacement(self) -> None:
        """Verify populate_sudachi_synonyms refuses to replace existing data if new count is below 80%."""
        # Pre-seed 10 existing sudachi rows
        conn = sqlite3.connect(self.db_path)
        seed_mapping = {f"term_{i}": [f"tgt_{i}"] for i in range(10)}
        write_synonyms(conn, source="sudachi", mapping=seed_mapping)
        conn.close()

        # CSV that compiles to only 1 row (< 80% of 10)
        csv_path = os.path.join(self.temp_dir.name, "small_sudachi.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("000001,1,0,1,0,0,0,(),イヌ,,\n000001,1,0,2,0,0,0,(),猫,,\n")

        self.assertFalse(populate_sudachi_synonyms(self.db_path, csv_path))

        # Confirm original 10 rows are preserved
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'sudachi'")
        self.assertEqual(cur.fetchone()[0], 10)
        conn.close()

    def test_main_cli_sudachi_and_validate(self) -> None:
        """Verify main CLI executes --sudachi and --validate flags."""
        csv_path = os.path.join(self.temp_dir.name, "cli_sudachi.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("000001,1,0,1,0,0,0,(),イヌ,,\n000001,1,0,2,0,0,0,(),猫,,\n")

        ret = main(["--catalog", self.db_path, "--sudachi", csv_path, "--validate"])
        self.assertEqual(ret, 0)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'sudachi'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("イヌ", "猫")])

    def test_main_cli_sudachi_github_mocked(self) -> None:
        """Verify main() handles --sudachi-github success and fetch failure."""
        csv_path = os.path.join(self.temp_dir.name, "gh_sudachi.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("000001,1,0,1,0,0,0,(),イヌ,,\n000001,1,0,2,0,0,0,(),猫,,\n")

        with patch("scripts.build_synonyms.fetch_sudachi_github", return_value=csv_path):
            self.assertEqual(main(["--catalog", self.db_path, "--sudachi-github"]), 0)

        with patch(
            "scripts.build_synonyms.fetch_sudachi_github",
            side_effect=urllib.error.URLError("Simulated network failure"),
        ):
            self.assertEqual(main(["--catalog", self.db_path, "--sudachi-github"]), 1)

    def test_fetch_sudachi_github_mocked(self) -> None:
        """Verify fetch_sudachi_github downloads, validates minimum size, and caches synonyms.txt."""
        mock_csv = b"000001,1,0,1,0,0,0,(),sample,,\n" * 35000
        mock_resp = io.BytesIO(mock_csv)

        class MockUrlOpen:
            """Mock urlopen context manager returning test CSV response."""

            def __enter__(self) -> io.BytesIO:
                """Enter context manager."""
                return mock_resp

            def __exit__(self, *args: object) -> None:
                """Exit context manager."""
                pass

        def fake_urlopen(*args: object, **kwargs: object) -> MockUrlOpen:
            """Return MockUrlOpen context manager."""
            return MockUrlOpen()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            cache_dir = os.path.join(self.temp_dir.name, "cache")
            path = fetch_sudachi_github(cache_dir=cache_dir, url="https://example.com/mock_synonyms.txt")
            self.assertTrue(os.path.isfile(path))
            with open(path, "rb") as f:
                self.assertEqual(f.read(), mock_csv)

            # Test cache reuse
            path2 = fetch_sudachi_github(cache_dir=cache_dir, url="https://example.com/mock_synonyms.txt")
            self.assertEqual(path2, path)

        # Test small payload raises ValueError
        small_resp = io.BytesIO(b"too small")

        class SmallUrlOpen:
            """Mock urlopen context manager returning truncated response."""

            def __enter__(self) -> io.BytesIO:
                """Enter context manager."""
                return small_resp

            def __exit__(self, *args: object) -> None:
                """Exit context manager."""
                pass

        def fake_small_urlopen(*args: object, **kwargs: object) -> SmallUrlOpen:
            """Return SmallUrlOpen context manager."""
            return SmallUrlOpen()

        with patch("urllib.request.urlopen", side_effect=fake_small_urlopen):
            new_cache = os.path.join(self.temp_dir.name, "small_cache")
            with self.assertRaises(ValueError):
                fetch_sudachi_github(cache_dir=new_cache, url="https://example.com/small_synonyms.txt")

    def test_populate_sudachi_synonyms_merges_multiple_groups_for_same_term(self) -> None:
        """Verify populate_sudachi_synonyms merges targets across multiple groups up to 3 targets."""
        conn = sqlite3.connect(self.db_path)
        img1 = IrasutoyaImage("寝る人のイラスト", "https://1.bp.blogspot.com/s800/sleep.png", "t.png", "寝る", post_id="2")
        img2 = IrasutoyaImage("休む人のイラスト", "https://1.bp.blogspot.com/s800/rest.png", "t2.png", "休む", post_id="3")
        write_posts(
            conn,
            [
                ParsedPost("2", "寝る人のイラスト", "desc", "pub", "upd", (), [img1]),
                ParsedPost("3", "休む人のイラスト", "desc", "pub", "upd", (), [img2]),
            ],
        )
        conn.close()

        csv_content = (
            # Group 1: 就寝 -> 寝る
            "000001,1,0,1,0,0,0,(),就寝,,\n"
            "000001,1,0,2,0,0,0,(),寝る,,\n"
            # Group 2: 就寝 -> 休む
            "000002,1,0,1,0,0,0,(),就寝,,\n"
            "000002,1,0,2,0,0,0,(),休む,,\n"
        )
        csv_path = os.path.join(self.temp_dir.name, "multi_group.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(csv_content)

        self.assertTrue(populate_sudachi_synonyms(self.db_path, csv_path))

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT target FROM synonyms WHERE source = 'sudachi' AND term = '就寝' ORDER BY ord")
        targets = [r[0] for r in cur.fetchall()]
        conn.close()
        self.assertEqual(targets, ["寝る", "休む"])

    def test_populate_sudachi_synonyms_creates_schema_if_missing(self) -> None:
        """Verify populate_sudachi_synonyms succeeds when synonyms table is missing initially."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("DROP TABLE IF EXISTS synonyms")
        conn.commit()
        conn.close()

        csv_path = os.path.join(self.temp_dir.name, "recreate_schema.txt")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("000001,1,0,1,0,0,0,(),イヌ,,\n000001,1,0,2,0,0,0,(),猫,,\n")

        self.assertTrue(populate_sudachi_synonyms(self.db_path, csv_path))

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'sudachi'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("イヌ", "猫")])

    def test_clean_sudachi_headword_truncation_guards(self) -> None:
        """Verify clean_sudachi_headword rejects truncated terms and accepts intact ones."""
        # Truncated or structural changes rejected
        self.assertEqual(clean_sudachi_headword("ジョン・F・ケネディ"), "")
        self.assertEqual(clean_sudachi_headword("リンゴ / 蜜柑"), "")
        self.assertEqual(clean_sudachi_headword("赤、青"), "")
        self.assertEqual(clean_sudachi_headword(""), "")

        # Intact terms accepted with NFKC normalization
        self.assertEqual(clean_sudachi_headword("メッセージ・カード"), "メッセージ・カード")
        self.assertEqual(clean_sudachi_headword(" ＴＶ "), "TV")
        self.assertEqual(clean_sudachi_headword("就寝"), "就寝")
        self.assertEqual(clean_sudachi_headword("猫"), "猫")

    def test_fetch_sudachi_github_cache_path_includes_url_hash(self) -> None:
        """Verify fetch_sudachi_github incorporates URL hash in cache filename."""
        mock_csv = b"000001,1,0,1,0,0,0,(),sample,,\n" * 35000
        mock_resp = io.BytesIO(mock_csv)

        class MockUrlOpen:
            """Mock urlopen context manager returning test CSV response."""

            def __enter__(self) -> io.BytesIO:
                """Enter context manager."""
                return mock_resp

            def __exit__(self, *args: object) -> None:
                """Exit context manager."""
                pass

        url1 = "https://example.com/v1/synonyms.txt"
        url2 = "https://example.com/v2/synonyms.txt"
        url1_hash = hashlib.sha256(url1.encode("utf-8")).hexdigest()[:10]
        url2_hash = hashlib.sha256(url2.encode("utf-8")).hexdigest()[:10]

        def fake_urlopen(*args: object, **kwargs: object) -> MockUrlOpen:
            """Return MockUrlOpen context manager with rewound stream."""
            mock_resp.seek(0)
            return MockUrlOpen()

        with patch("urllib.request.urlopen", side_effect=fake_urlopen):
            cache_dir = os.path.join(self.temp_dir.name, "hash_cache")
            path1 = fetch_sudachi_github(cache_dir=cache_dir, url=url1)
            path2 = fetch_sudachi_github(cache_dir=cache_dir, url=url2)

            self.assertIn(f"sudachi_synonyms_{url1_hash}.txt", path1)
            self.assertIn(f"sudachi_synonyms_{url2_hash}.txt", path2)
            self.assertNotEqual(path1, path2)

    def test_populate_llm_concepts_success_and_sha256(self) -> None:
        """Verify populate_llm_concepts validates targets and writes rows with source 'llm_concept'."""
        json_path = os.path.join(self.temp_dir.name, "llm_concepts.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"テスト語": ["猫"]}}, f)

        ok = populate_llm_concepts(self.db_path, json_path, min_matched=1, strict=True)
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source = 'llm_concept'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("テスト語", "猫", "llm_concept")])

        sha_path = f"{self.db_path}.sha256"
        self.assertTrue(os.path.isfile(sha_path))

    def test_populate_llm_concepts_with_tier2_concepts(self) -> None:
        """Verify populate_llm_concepts writes both Tier 1 'llm_concept' and Tier 2 'llm_concept_tier2' rows."""
        json_path = os.path.join(self.temp_dir.name, "llm_concepts_t1_t2.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"テスト語": ["猫"]},
                "tier2_concepts": {"心の中": ["猫"]},
            }, f)

        ok = populate_llm_concepts(self.db_path, json_path, min_matched=1, strict=True)
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source IN ('llm_concept', 'llm_concept_tier2') ORDER BY source, term")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [
            ("テスト語", "猫", "llm_concept"),
            ("心の中", "猫", "llm_concept_tier2"),
        ])

    def test_populate_llm_concepts_tier2_only_succeeds(self) -> None:
        """Verify populate_llm_concepts succeeds when concepts is empty and clears stale tier 1 rows."""
        # First populate with Tier 1 concept
        init_json_path = os.path.join(self.temp_dir.name, "llm_concepts_t1_init.json")
        with open(init_json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"子猫": ["猫"]}}, f)
        ok_init = populate_llm_concepts(self.db_path, init_json_path, min_matched=1, strict=True)
        self.assertTrue(ok_init)

        json_path = os.path.join(self.temp_dir.name, "llm_concepts_t2_only.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {},
                "tier2_concepts": {"心の中": ["猫"]},
            }, f)

        ok = populate_llm_concepts(self.db_path, json_path, min_matched=1, strict=True)
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source = 'llm_concept'")
        rows_t1 = cur.fetchall()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source = 'llm_concept_tier2'")
        rows_t2 = cur.fetchall()
        conn.close()
        self.assertEqual(rows_t1, [], "Stale llm_concept rows should be cleared when concepts is empty")
        self.assertEqual(rows_t2, [("心の中", "猫", "llm_concept_tier2")])

    def test_populate_llm_concepts_tier2_validation_failure_preserves_tier1(self) -> None:
        """Verify that when Tier 2 validation fails, Tier 1 concepts are not modified."""
        # Pre-seed Tier 1 concept
        init_json_path = os.path.join(self.temp_dir.name, "llm_preserve_init.json")
        with open(init_json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"元々の語": ["猫"]}}, f)
        ok_init = populate_llm_concepts(self.db_path, init_json_path, min_matched=1, strict=True)
        self.assertTrue(ok_init)

        # Attempt update with new Tier 1 and an invalid Tier 2 target
        fail_json_path = os.path.join(self.temp_dir.name, "llm_fail.json")
        with open(fail_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"新しい語": ["猫"]},
                "tier2_concepts": {"心の中": ["存在しないターゲット_9999"]},
            }, f)

        ok_fail = populate_llm_concepts(self.db_path, fail_json_path, min_matched=1, strict=True)
        self.assertFalse(ok_fail)

        # Verify original Tier 1 is intact and new Tier 1 was NOT written
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'llm_concept'")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("元々の語", "猫")])

    def test_populate_llm_concepts_rejects_malformed_tier_structure(self) -> None:
        """Verify populate_llm_concepts rejects non-dict concepts/tier2_concepts before clearing rows."""
        # Pre-seed Tier 1 and Tier 2 concepts
        init_json_path = os.path.join(self.temp_dir.name, "llm_init_struct.json")
        with open(init_json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"猫語": ["猫"]},
                "tier2_concepts": {"心の中": ["猫"]},
            }, f)
        ok_init = populate_llm_concepts(self.db_path, init_json_path, min_matched=1, strict=True)
        self.assertTrue(ok_init)

        # Non-dict tier2_concepts (e.g. list, string, int) must be rejected
        for bad_val in ([], "", 0, ["invalid"]):
            bad_json_path = os.path.join(self.temp_dir.name, "llm_bad_t2.json")
            with open(bad_json_path, "w", encoding="utf-8") as f:
                json.dump({
                    "concepts": {"猫語": ["猫"]},
                    "tier2_concepts": bad_val,
                }, f)
            ok_bad = populate_llm_concepts(self.db_path, bad_json_path, min_matched=1, strict=True)
            self.assertFalse(ok_bad)

        # Verify catalog rows were NOT cleared
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'llm_concept_tier2'")
        self.assertEqual(cur.fetchone()[0], 1)
        conn.close()

    def test_clear_synonym_source_edge_cases(self) -> None:
        """Verify _clear_synonym_source handles missing catalog and successfully clears existing source."""
        from scripts.synonyms.concepts import _clear_synonym_source

        # 1. Missing catalog returns False and does not create an empty file
        missing_cat = os.path.join(self.temp_dir.name, "nonexistent.sqlite")
        self.assertFalse(_clear_synonym_source(missing_cat, "llm_concept"))
        self.assertFalse(os.path.exists(missing_cat))

        # 2. Existing catalog with rows is cleared, sha256 refreshed, and meta.synonym_sources updated
        conn = sqlite3.connect(self.db_path)
        write_synonyms(conn, source="keep_source", mapping={"犬": ["猫"]})
        write_synonyms(conn, source="to_clear", mapping={"テスト": ["猫"]})
        conn.close()

        ok_clear = _clear_synonym_source(self.db_path, "to_clear")
        self.assertTrue(ok_clear)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'to_clear'")
        self.assertEqual(cur.fetchone()[0], 0)
        cur.execute("SELECT count(*) FROM synonyms WHERE source = 'keep_source'")
        self.assertEqual(cur.fetchone()[0], 1)
        cur.execute("SELECT value FROM meta WHERE key = 'synonym_sources'")
        meta_sources = cur.fetchone()[0]
        self.assertEqual(meta_sources, "keep_source")
        conn.close()

        # 3. Catalog without synonyms table succeeds without raising OperationalError
        no_syn_db = os.path.join(self.temp_dir.name, "no_synonyms.sqlite")
        conn = sqlite3.connect(no_syn_db)
        conn.execute("CREATE TABLE posts (id INTEGER PRIMARY KEY, title TEXT)")
        conn.commit()
        conn.close()
        self.assertTrue(_clear_synonym_source(no_syn_db, "llm_concept"))

    def test_populate_concept_json_mapping_strict_vs_non_strict(self) -> None:
        """Verify _populate_concept_json_mapping handles strict vs CI-resilient 95% threshold."""
        # 19 valid targets ('猫') and 1 invalid target ('存在しないターゲット') = 95.0% valid
        concepts_95: Dict[str, List[str]] = {f"word_{i}": ["猫"] for i in range(19)}
        concepts_95["word_19"] = ["存在しないターゲット123"]

        json_path_95 = os.path.join(self.temp_dir.name, "concepts_95.json")
        with open(json_path_95, "w", encoding="utf-8") as f:
            json.dump({"concepts": concepts_95}, f)

        # strict=True fails on the 1 invalid target
        ok_strict = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path_95,
            source="test_source",
            min_matched=1,
            strict=True,
        )
        self.assertFalse(ok_strict)

        # strict=False succeeds with warning because valid ratio >= 95%
        ok_non_strict = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path_95,
            source="test_source",
            min_matched=1,
            strict=False,
        )
        self.assertTrue(ok_non_strict)
        conn = sqlite3.connect(self.db_path)
        try:
            rows = conn.execute("SELECT term, target FROM synonyms WHERE source = 'test_source'").fetchall()
        finally:
            conn.close()
        self.assertNotIn(("word_19", "存在しないターゲット123"), rows)
        store = CatalogStore(self.db_path)
        index = store.get_index()
        self.assertIsNotNone(index)
        if index is not None:
            self.assertEqual(index.get_synonyms("word_19", source="test_source"), [])
            self.assertEqual(index.get_synonyms("word_0", source="test_source"), ["猫"])

        # 18 valid targets ('猫') and 2 invalid targets = 18/20 = 90.0% (< 95%)
        concepts_90: Dict[str, List[str]] = {f"word_{i}": ["猫"] for i in range(18)}
        concepts_90["word_18"] = ["存在しないターゲット1"]
        concepts_90["word_19"] = ["存在しないターゲット2"]

        json_path_90 = os.path.join(self.temp_dir.name, "concepts_90.json")
        with open(json_path_90, "w", encoding="utf-8") as f:
            json.dump({"concepts": concepts_90}, f)

        # strict=False also fails when valid ratio < 95%
        ok_below_95 = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path_90,
            source="test_source_2",
            min_matched=1,
            strict=False,
        )
        self.assertFalse(ok_below_95)

    def test_main_cli_llm(self) -> None:
        """Verify main CLI dispatches --llm correctly."""
        llm_json = os.path.join(self.temp_dir.name, "main_llm.json")
        with open(llm_json, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"テストCLI": ["猫"]}}, f)

        code = main(["--catalog", self.db_path, "--llm", llm_json])
        self.assertEqual(code, 0)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE source = 'llm_concept'")
        self.assertEqual(cur.fetchall(), [("テストcli", "猫")])
        conn.close()

    def test_main_cli_help_formatting(self) -> None:
        """Verify main CLI --help output formats the 100% strict option text cleanly."""
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            with self.assertRaises(SystemExit) as cm:
                main(["--help"])
            self.assertEqual(cm.exception.code, 0)
        output = buf.getvalue()
        self.assertIn("Enforce 100% strict target validation", output)
        self.assertNotIn("{'option_strings'", output)

    def test_populate_concept_json_mapping_rejects_non_list_value(self) -> None:
        """Verify _populate_concept_json_mapping rejects non-list concept values."""
        invalid_path = os.path.join(self.temp_dir.name, "invalid_non_list.json")
        with open(invalid_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"invalid_key": "not_a_list"}}, f)

        self.assertFalse(
            _populate_concept_json_mapping(
                catalog_path=self.db_path,
                json_path=invalid_path,
                source="test_source",
                min_matched=1,
                strict=True,
            )
        )

        # Also verify non-dict root is rejected
        non_dict_path = os.path.join(self.temp_dir.name, "non_dict.json")
        with open(non_dict_path, "w", encoding="utf-8") as f:
            json.dump(["not", "a", "dict"], f)

        self.assertFalse(
            _populate_concept_json_mapping(
                catalog_path=self.db_path,
                json_path=non_dict_path,
                source="test_source",
                min_matched=1,
                strict=True,
            )
        )

        # Also verify invalid 'concepts' structure (not a dict) is rejected
        invalid_structure_path = os.path.join(self.temp_dir.name, "invalid_structure.json")
        with open(invalid_structure_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": ["not", "a", "dict"]}, f)

        self.assertFalse(
            _populate_concept_json_mapping(
                catalog_path=self.db_path,
                json_path=invalid_structure_path,
                source="test_source",
                min_matched=1,
                strict=True,
            )
        )

        # Also verify non-list value in non-strict mode returns False
        concepts_list_path = os.path.join(self.temp_dir.name, "concepts_list.json")
        with open(concepts_list_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"word1": 123}}, f)

        self.assertFalse(
            _populate_concept_json_mapping(
                catalog_path=self.db_path,
                json_path=concepts_list_path,
                source="test_source",
                min_matched=1,
                strict=False,
            )
        )

    def test_prune_stale_synonyms_and_cli(self) -> None:
        """Verify prune_stale_synonyms removes invalid target rows while preserving valid ones."""
        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO synonyms (term, target, source, ord) VALUES (?, ?, ?, ?)",
            ("有効語", "猫", "llm_concept", 0),
        )
        cur.execute(
            "INSERT INTO synonyms (term, target, source, ord) VALUES (?, ?, ?, ?)",
            ("無効語", "存在しない架空ターゲット", "llm_concept", 0),
        )
        conn.commit()
        conn.close()

        pruned = prune_stale_synonyms(catalog_path=self.db_path, source="llm_concept")
        self.assertEqual(pruned, 1)

        store = CatalogStore(self.db_path)
        index = store.get_index()
        self.assertIsNotNone(index)
        if index is not None:
            self.assertEqual(index.get_synonyms("有効語", source="llm_concept"), ["猫"])
            self.assertEqual(index.get_synonyms("無効語", source="llm_concept"), [])

        # Verify CLI --prune-stale option
        code = main(["--catalog", self.db_path, "--prune-stale", "llm_concept"])
        self.assertEqual(code, 0)

        # Verify failure when index is unavailable
        with patch.object(CatalogStore, "get_index", return_value=None):
            fail_code = main(["--catalog", self.db_path, "--prune-stale", "llm_concept"])
            self.assertEqual(fail_code, 1)

        # Verify 0 returned when synonyms table does not exist
        no_syn_db = os.path.join(self.temp_dir.name, "no_syn.sqlite")
        conn_ns = sqlite3.connect(no_syn_db)
        img = IrasutoyaImage("可愛い猫", "https://1.bp.blogspot.com/s800/cat.png", "t.png", "猫", post_id="b1")
        post = ParsedPost("b1", "猫のイラスト", "desc", "pub", "upd", (), [img])
        write_posts(conn_ns, [post])
        conn_ns.execute("DROP TABLE synonyms")
        conn_ns.commit()
        conn_ns.close()
        res_no_syn = prune_stale_synonyms(catalog_path=no_syn_db, source="llm_concept")
        self.assertEqual(res_no_syn, 0)

    def test_strict_populate_rejects_empty_targets(self) -> None:
        """Verify strict mode rejects mappings with empty target strings."""
        json_path = os.path.join(self.temp_dir.name, "empty_tgt.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"猫": ["   "]}}, f)

        ok_strict = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path,
            source="manual",
            min_matched=1,
            strict=True,
        )
        self.assertFalse(ok_strict)

    def test_populate_concept_json_mapping_merges_whitespace_key_collisions(self) -> None:
        """Verify concepts with whitespace padding merge targets into the same stripped key."""
        conn = sqlite3.connect(self.db_path)
        img2 = IrasutoyaImage(
            "子猫のイラスト",
            "https://1.bp.blogspot.com/s800/kitten.png",
            "k.png",
            "子猫",
            post_id="blogger_99998",
        )
        post2 = ParsedPost("blogger_99998", "子猫のイラスト", "desc", "pub", "upd", (), [img2])
        write_posts(conn, [post2])
        conn.close()

        json_path = os.path.join(self.temp_dir.name, "whitespace_collision.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"cat": ["猫"], "  cat  ": ["子猫"]}}, f)

        ok = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path,
            source="manual",
            min_matched=1,
            strict=True,
        )
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, ord FROM synonyms WHERE source = 'manual' ORDER BY ord")
        rows = cur.fetchall()
        conn.close()
        self.assertEqual(rows, [("cat", "子猫", 0), ("cat", "猫", 1)])

    def test_populate_concept_json_mapping_rejects_blank_headwords(self) -> None:
        """Verify mappings containing whitespace-only or empty headwords are rejected in both modes."""
        json_path = os.path.join(self.temp_dir.name, "blank_hw.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"   ": ["猫"], "cat": ["猫"]}}, f)

        # In strict mode, headword failure causes rejection
        ok_strict = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path,
            source="manual",
            min_matched=1,
            strict=True,
        )
        self.assertFalse(ok_strict)

        # In non-strict mode, headword failure still causes rejection
        ok_non_strict = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path,
            source="manual",
            min_matched=1,
            strict=False,
        )
        self.assertFalse(ok_non_strict)

    def test_populate_concept_json_mapping_duplicate_targets_valid_ratio_non_strict(self) -> None:
        """Verify non-strict valid ratio counts all valid targets before clean_mapping deduplication."""
        # 18 single valid targets + 2 duplicate valid targets = 22 total targets, 20 unique mappings
        concepts: Dict[str, List[str]] = {f"word_{i}": ["猫"] for i in range(18)}
        concepts["dup_1"] = ["猫", "猫"]
        concepts["dup_2"] = ["猫", "猫"]

        json_path = os.path.join(self.temp_dir.name, "dup_targets.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({"concepts": concepts}, f)

        ok = _populate_concept_json_mapping(
            catalog_path=self.db_path,
            json_path=json_path,
            source="test_dup_source",
            min_matched=1,
            strict=False,
        )
        self.assertTrue(ok)

    def test_populate_kaishi_concepts_distinct_keyword_threshold(self) -> None:
        """Verify Kaishi import checks distinct (img_id, kw) pairs against keyword count threshold."""
        target_db = os.path.join(self.temp_dir.name, "kaishi_threshold.sqlite")
        conn = sqlite3.connect(target_db)
        create_schema(conn)
        p1 = ParsedPost(
            "1",
            "猫のイラスト",
            "desc",
            "pub",
            "upd",
            (),
            [IrasutoyaImage("猫のイラスト", "https://1.bp.blogspot.com/cat.png", "t", "猫", post_id="1")],
        )
        write_posts(conn, [p1])

        # Pre-seed 10 distinct image_keywords
        cur = conn.cursor()
        cur.execute("SELECT id FROM images LIMIT 1")
        img_id = cur.fetchone()[0]
        keywords = [(img_id, f"kw_{i}", "donkuri/kaishi", 1.0) for i in range(10)]
        cur.executemany(
            "INSERT INTO image_keywords (image_id, keyword, source, weight) VALUES (?, ?, ?, ?)",
            keywords,
        )
        conn.commit()
        conn.close()

        # Create a synth Kaishi db with 10 notes, but all 10 have identical headword '猫' pointing to 'cat.png'.
        # This produces 10 raw image_keywords entries in the loop, but only 1 distinct (img_id, kw) pair ('猫').
        # Since existing_kws = 10, distinct_kws_count (1) < 10 * 0.8 (8), it must refuse replacement.
        small_kaishi = os.path.join(self.temp_dir.name, "synth_kaishi_dup.sqlite")
        k_conn = sqlite3.connect(small_kaishi)
        k_conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, flds TEXT NOT NULL)")
        notes = [("猫\x1fねこ\x1f<img src='cat.png'>",) for _ in range(10)]
        k_conn.executemany("INSERT INTO notes (flds) VALUES (?)", notes)
        k_conn.commit()
        k_conn.close()

        # Should refuse replacement because distinct keyword count (1) < 80% of existing (10)
        self.assertFalse(populate_kaishi_concepts(target_db, small_kaishi, min_matched=1))

    def test_propagate_kana_uk_concepts_issue_72_cases(self) -> None:
        """Verify Issue #72 uk cases inherit llm_rejected, llm_concept_tier2, and llm_concept."""
        tsv_path = os.path.join(self.temp_dir.name, "mock_jpdb_issue72.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write(
                "term\treading\tfrequency\tkana_frequency\n"
                "ようにする\tようにする\t375\t\n"
                "様にする\tようにする\t16413\t375\n"
                "よくある\tよくある\t2952\t\n"
                "良くある\tよくある\t30975\t2952\n"
                "めちゃくちゃ\tめちゃくちゃ\t3398\t\n"
                "滅茶苦茶\tめちゃくちゃ\t10178\t3398\n"
                "コーヒー\tコーヒー\t3296\t\n"
                "珈琲\tコーヒー\t20325\t3296\n"
                # 瓦斯: 2-mora loanword allowed via SAFE_2MORA_LOANWORDS exception
                "ガス\tガス\t6789\t\n"
                "瓦斯\tガス\t48225\t6789\n"
            )

        concepts: Dict[str, List[str]] = {
            "コーヒー": ["猫"],
            "ガス": ["猫"],
        }
        tier2_concepts: Dict[str, List[str]] = {"めちゃくちゃ": ["猫"]}
        rejected: Dict[str, str] = {
            "ようにする": "助動詞のため非視覚的",
            "よくある": "頻度表現のため非視覚的",
        }

        res = propagate_kana_uk_concepts(
            concepts=concepts,
            tier2_concepts=tier2_concepts,
            rejected=rejected,
            jpdb_path=tsv_path,
        )
        self.assertIsNotNone(res)
        assert res is not None
        p1, p2, prej = res

        self.assertEqual(p1, 2)
        self.assertEqual(p2, 1)
        self.assertEqual(prej, 2)

        # Confirm exact propagated mappings
        self.assertEqual(concepts.get("珈琲"), ["猫"])
        self.assertEqual(concepts.get("瓦斯"), ["猫"])
        self.assertEqual(tier2_concepts.get("滅茶苦茶"), ["猫"])
        self.assertEqual(rejected.get("様にする"), "助動詞のため非視覚的")
        self.assertEqual(rejected.get("良くある"), "頻度表現のため非視覚的")

    def test_propagate_kana_uk_concepts_precision_guards(self) -> None:
        """Verify non-uk homophones, homographs, and non-uk cache entries are blocked by guards."""
        tsv_path = os.path.join(self.temp_dir.name, "mock_jpdb_guards.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write(
                "term\treading\tfrequency\tkana_frequency\n"
                # Guard 1: Secondary kana homophone rank pointing to non-primary kana row (reading len >= 3)
                "ことば\tことば\t573\t\n"
                "言葉\tことば\t136\t108601\n"
                "ことば\tことば\t108601\t\n"
                # Guard 2: Kanji-dominant lexemes where Kanji is more frequent than kana (reading len >= 3)
                "頭\tあたま\t238\t9993\n"
                "あたま\tあたま\t9993\t\n"
                "止める\tとめる\t298\t5587\n"
                "とめる\tとめる\t5587\t\n"
                "停める\tとめる\t10411\t5587\n"
                # Guard 3: Kanji homograph where row is a rarer secondary reading (reading len >= 3)
                "風\tかぜ\t747\t\n"
                "ならい\tならい\t6088\t\n"
                "風\tならい\t15401\t6088\n"
                # Guard 4: 2-mora homophone length guard (len < 3 and not in SAFE_2MORA_LOANWORDS)
                "がん\tがん\t7188\t\n"
                "癌\tがん\t28156\t7188\n"
                "くら\tくら\t7581\t\n"
                "倉\tくら\t10085\t7581\n"
                "なぞ\tなぞ\t1000\t\n"
                "謎\tなぞ\t2000\t1000\n"
                # Guard 5: Competing top-10k lexemes sharing reading (reading len >= 3)
                "あたり\tあたり\t1484\t\n"
                "辺り\tあたり\t1647\t1484\n"
                "当たり\tあたり\t5483\t7403\n"
                "あたり\tあたり\t7403\t\n"
                # Curated term protection (reading len >= 3)
                "すます\tすます\t651\t\n"
                "済ます\tすます\t706\t651\n"
            )

        concepts: Dict[str, List[str]] = {
            "あたま": ["猫"],
            "とめる": ["猫"],
            "ならい": ["猫"],
            "なぞ": ["猫"],
            "あたり": ["猫"],
            "すます": ["猫"],
        }
        tier2_concepts: Dict[str, List[str]] = {}
        rejected: Dict[str, str] = {
            "ことば": "感嘆詞",
            "がん": "擬音語",
            "くら": "名詞",
        }
        curated_terms: Set[str] = {"済ます"}

        res = propagate_kana_uk_concepts(
            concepts=concepts,
            tier2_concepts=tier2_concepts,
            rejected=rejected,
            jpdb_path=tsv_path,
            curated_terms=curated_terms,
        )

        self.assertIsNotNone(res)
        assert res is not None
        p1, p2, prej = res

        # None of the guarded words should be propagated
        self.assertEqual(p1, 0)
        self.assertEqual(p2, 0)
        self.assertEqual(prej, 0)

        self.assertNotIn("言葉", rejected)
        self.assertNotIn("頭", concepts)
        self.assertNotIn("停める", concepts)
        self.assertNotIn("風", concepts)
        self.assertNotIn("癌", rejected)
        self.assertNotIn("倉", rejected)
        self.assertNotIn("謎", concepts)
        self.assertNotIn("辺り", concepts)
        self.assertNotIn("当たり", concepts)
        self.assertNotIn("済ます", concepts)

    def test_populate_llm_concepts_with_jpdb_propagates_uk_aliases_into_catalog(self) -> None:
        """Verify populate_llm_concepts compiles propagated uk aliases directly into SQLite."""
        tsv_path = os.path.join(self.temp_dir.name, "mock_jpdb_populate.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write(
                "term\treading\tfrequency\tkana_frequency\n"
                "ようにする\tようにする\t375\t\n"
                "様にする\tようにする\t16413\t375\n"
                "めちゃくちゃ\tめちゃくちゃ\t3398\t\n"
                "滅茶苦茶\tめちゃくちゃ\t10178\t3398\n"
                "コーヒー\tコーヒー\t3296\t\n"
                "珈琲\tコーヒー\t20325\t3296\n"
            )

        json_path = os.path.join(self.temp_dir.name, "llm_populate.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"コーヒー": ["猫"]},
                "tier2_concepts": {"めちゃくちゃ": ["猫"]},
                "rejected": {"ようにする": "助動詞表現"},
            }, f)

        ok = populate_llm_concepts(
            catalog_path=self.db_path,
            llm_json_path=json_path,
            jpdb_path=tsv_path,
            min_matched=1,
            strict=True,
        )
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms ORDER BY source, term")
        rows = cur.fetchall()
        conn.close()

        # Both the original kana headwords and their propagated uk Kanji aliases must be present
        t1_terms = [r[0] for r in rows if r[2] == "llm_concept"]
        t2_terms = [r[0] for r in rows if r[2] == "llm_concept_tier2"]
        rej_terms = [r[0] for r in rows if r[2] == "llm_rejected"]

        self.assertIn("コーヒー", t1_terms)
        self.assertIn("珈琲", t1_terms)
        self.assertIn("めちゃくちゃ", t2_terms)
        self.assertIn("滅茶苦茶", t2_terms)
        self.assertIn("ようにする", rej_terms)
        self.assertIn("様にする", rej_terms)

    def test_load_curated_terms_extracts_manual_and_kaishi_sources(self) -> None:
        """Verify load_curated_terms retrieves terms with source manual or donkuri/kaishi."""
        # Non-existent DB returns empty set
        self.assertEqual(load_curated_terms("/nonexistent/catalog.sqlite"), set())

        # Empty schema returns empty set
        empty_db = os.path.join(self.temp_dir.name, "empty_curated.sqlite")
        conn = sqlite3.connect(empty_db)
        conn.close()
        self.assertEqual(load_curated_terms(empty_db), set())

        # DB with synonyms table
        conn = sqlite3.connect(self.db_path)
        create_schema(conn)
        cur = conn.cursor()
        cur.executemany(
            "INSERT INTO synonyms (term, target, source) VALUES (?, ?, ?)",
            [
                ("猫", "猫のイラスト", "manual"),
                ("犬", "犬のイラスト", "donkuri/kaishi"),
                ("車", "車のイラスト", "sudachi"),
                ("本", "本のイラスト", "llm_concept"),
            ],
        )
        conn.commit()
        conn.close()
        curated = load_curated_terms(self.db_path)
        self.assertEqual(curated, {"猫", "犬"})

    def test_main_cli_jpdb_validation(self) -> None:
        """Verify main() enforces --llm when --jpdb or --jpdb-github is passed and checks file existence."""
        # Case 1: --jpdb passed without --llm raises parser error
        with self.assertRaises(SystemExit):
            main(["--catalog", self.db_path, "--jpdb", "/some/path.tsv"])

        # Case 2: --jpdb pointing to non-existent file returns 1
        ret = main(["--catalog", self.db_path, "--llm", "--jpdb", "/nonexistent/fake_jpdb.tsv"])
        self.assertEqual(ret, 1)

        # Case 3: --jpdb-github passed without --llm raises parser error
        with self.assertRaises(SystemExit):
            main(["--catalog", self.db_path, "--jpdb-github"])

        # Case 4: --jpdb-github fetch failure returns 1
        with patch("scripts.build_synonyms.fetch_jpdb_freq_github", side_effect=ValueError("Download failed")):
            ret = main(["--catalog", self.db_path, "--llm", "--jpdb-github"])
            self.assertEqual(ret, 1)

    def test_propagate_kana_uk_concepts_atomic_rollback_on_error(self) -> None:
        """Verify propagate_kana_uk_concepts rolls back mutations atomically if an exception occurs mid-run."""
        tsv_path = os.path.join(self.temp_dir.name, "mock_jpdb_atomic.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write(
                "term\treading\tfrequency\tkana_frequency\n"
                "ようにする\tようにする\t375\t\n"
                "様にする\tようにする\t16413\t375\n"
            )

        concepts: Dict[str, List[str]] = {"ようにする": ["猫"]}
        tier2_concepts: Dict[str, List[str]] = {}
        rejected: Dict[str, str] = {}
        aliases_out: Dict[str, str] = {}

        with patch("scripts.synonyms.yomitan_jpdb._filter_alias_targets", side_effect=RuntimeError("Processing failure")):
            res = propagate_kana_uk_concepts(
                concepts=concepts,
                tier2_concepts=tier2_concepts,
                rejected=rejected,
                jpdb_path=tsv_path,
                aliases_out=aliases_out,
            )

        self.assertIsNone(res)
        self.assertNotIn("様にする", concepts)
        self.assertNotIn("様にする", aliases_out)

    def test_populate_llm_concepts_failure_on_invalid_jpdb_surfaces_to_caller(self) -> None:
        """Verify populate_llm_concepts returns False when jpdb_path fails, enabling workflow fallbacks."""
        json_path = os.path.join(self.temp_dir.name, "llm_fail.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"猫": ["猫のイラスト"]},
                "tier2_concepts": {},
                "rejected": {},
            }, f)

        # Case 1: Non-existent file early return
        ok_nonexistent = populate_llm_concepts(
            catalog_path=self.db_path,
            llm_json_path=json_path,
            jpdb_path="/nonexistent/invalid_jpdb.tsv",
        )
        self.assertFalse(ok_nonexistent)

        # Case 2: Existing file that raises an error during propagation
        corrupt_jpdb = os.path.join(self.temp_dir.name, "corrupt_jpdb.tsv")
        with open(corrupt_jpdb, "wb") as f:
            f.write(b"\xff\xfe\xfa\xfb invalid utf-8 \x80\x81")
        ok_corrupt = populate_llm_concepts(
            catalog_path=self.db_path,
            llm_json_path=json_path,
            jpdb_path=corrupt_jpdb,
        )
        self.assertFalse(ok_corrupt)

    def test_populate_llm_concepts_explicit_aliases_resolved_with_jpdb(self) -> None:
        """Verify explicit aliases in JSON are resolved even when jpdb_path is passed."""
        tsv_path = os.path.join(self.temp_dir.name, "mock_jpdb_explicit.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write(
                "term\treading\tfrequency\tkana_frequency\n"
                "ようにする\tようにする\t375\t\n"
                "様にする\tようにする\t16413\t375\n"
            )

        json_path = os.path.join(self.temp_dir.name, "llm_explicit_aliases.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump({
                "concepts": {"猫": ["猫"]},
                "tier2_concepts": {},
                "rejected": {"ようにする": "助動詞"},
                "aliases": {
                    "ネコ": "猫",
                    "bad_list": ["not_a_string"],
                    123: "number_key",
                },
            }, f)

        ok = populate_llm_concepts(
            catalog_path=self.db_path,
            llm_json_path=json_path,
            jpdb_path=tsv_path,
            min_matched=1,
            strict=True,
        )
        self.assertTrue(ok)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target FROM synonyms WHERE term IN ('ネコ', '様にする')")
        rows = dict(cur.fetchall())
        conn.close()

        self.assertIn("ネコ", rows)
        self.assertEqual(rows["ネコ"], "猫")
        self.assertIn("様にする", rows)

    def test_main_cli_llm_lock_fetches_and_populates(self) -> None:
        """Verify build_synonyms --llm-lock fetches verified snapshot and populates catalog."""
        cached_json = os.path.join(self.temp_dir.name, "cached_llm.json")
        with open(cached_json, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"猫": ["猫"]}, "tier2_concepts": {}, "rejected": {}}, f)

        lock_path = os.path.join(self.temp_dir.name, "llm_concepts.lock.json")
        with patch("scripts.build_synonyms.fetch_llm_concepts_from_lockfile", return_value=cached_json) as mock_fetch:
            rc = main([
                "--catalog", self.db_path,
                "--llm-lock", lock_path,
                "--cache-dir", self.temp_dir.name,
            ])

        self.assertEqual(rc, 0)
        mock_fetch.assert_called_once_with(lock_path=lock_path, cache_dir=self.temp_dir.name)

        conn = sqlite3.connect(self.db_path)
        cur = conn.cursor()
        cur.execute("SELECT term, target, source FROM synonyms WHERE source = 'llm_concept'")
        rows = cur.fetchall()
        conn.close()
        self.assertIn(("猫", "猫", "llm_concept"), rows)

    def test_main_cli_llm_and_llm_lock_mutually_exclusive(self) -> None:
        """Verify passing both --llm and --llm-lock exits with a CLI usage error."""
        with self.assertRaises(SystemExit) as ctx:
            main([
                "--catalog", self.db_path,
                "--llm", "a.json",
                "--llm-lock", "b.lock.json",
            ])
        self.assertEqual(ctx.exception.code, 2)

    def test_main_cli_llm_lock_fetch_error_returns_nonzero(self) -> None:
        """Verify build_synonyms --llm-lock distinguishes integrity errors (3) from transient network errors (1)."""
        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=ValueError("SHA-256 mismatch"),
        ):
            rc_integrity = main([
                "--catalog", self.db_path,
                "--llm-lock", "missing.lock.json",
            ])
        self.assertEqual(rc_integrity, 3)

        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=FileNotFoundError("no lockfile"),
        ):
            rc_missing = main([
                "--catalog", self.db_path,
                "--llm-lock", "missing.lock.json",
            ])
        self.assertEqual(rc_missing, 3)

        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=gzip.BadGzipFile("Not a gzipped file"),
        ):
            rc_bad_gz = main([
                "--catalog", self.db_path,
                "--llm-lock", "badgz.lock.json",
            ])
        self.assertEqual(rc_bad_gz, 3)

        with (
            patch(
                "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
                side_effect=ValueError("malformed lockfile"),
            ),
            patch(
                "scripts.build_synonyms.fetch_jpdb_freq_github",
                side_effect=urllib.error.URLError("jpdb offline"),
            ) as mock_jpdb,
        ):
            rc_before_jpdb = main([
                "--catalog", self.db_path,
                "--llm-lock", "bad.lock.json",
                "--jpdb-github",
            ])
        self.assertEqual(rc_before_jpdb, 3)
        mock_jpdb.assert_not_called()

        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=urllib.error.URLError("temporary network outage"),
        ):
            rc_transient = main([
                "--catalog", self.db_path,
                "--llm-lock", "transient.lock.json",
            ])
        self.assertEqual(rc_transient, 1)

        from scripts.synonyms.llm_release import DisallowedReleaseRedirectError

        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=DisallowedReleaseRedirectError("blocked host"),
        ):
            rc_redirect = main([
                "--catalog", self.db_path,
                "--llm-lock", "redirect.lock.json",
            ])
        self.assertEqual(rc_redirect, 3)

        for status_code, expected_rc in ((404, 3), (410, 3), (503, 1)):
            http_err = urllib.error.HTTPError(
                url="https://github.com/alcayaga/anki-irasutoya/releases/download/t/a.json.gz",
                code=status_code,
                msg="err",
                hdrs={},
                fp=None,
            )
            with patch(
                "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
                side_effect=http_err,
            ):
                rc_http = main([
                    "--catalog", self.db_path,
                    "--llm-lock", f"http_{status_code}.lock.json",
                ])
            self.assertEqual(rc_http, expected_rc)

        with patch(
            "scripts.build_synonyms.fetch_llm_concepts_from_lockfile",
            side_effect=http.client.IncompleteRead(b"partial", 10),
        ):
            rc_incomplete = main([
                "--catalog", self.db_path,
                "--llm-lock", "incomplete.lock.json",
            ])
        self.assertEqual(rc_incomplete, 1)

    def test_main_cli_jpdb_works_with_llm_lock(self) -> None:
        """Verify --jpdb works together with --llm-lock without triggering --llm error."""
        tsv_path = os.path.join(self.temp_dir.name, "jpdb_lock.tsv")
        with open(tsv_path, "w", encoding="utf-8") as f:
            f.write("term\treading\tfrequency\tkana_frequency\n猫\tねこ\t500\t\n")
        cached_json = os.path.join(self.temp_dir.name, "cached_llm_jpdb.json")
        with open(cached_json, "w", encoding="utf-8") as f:
            json.dump({"concepts": {"猫": ["猫"]}, "tier2_concepts": {}, "rejected": {}}, f)

        with patch("scripts.build_synonyms.fetch_llm_concepts_from_lockfile", return_value=cached_json):
            rc = main([
                "--catalog", self.db_path,
                "--llm-lock", "fake.lock.json",
                "--jpdb", tsv_path,
            ])
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
