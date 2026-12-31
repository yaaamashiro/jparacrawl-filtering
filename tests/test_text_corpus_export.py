import json
import os
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import export_text_corpus as corpus
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import yaml
from conftest import ROOT, demo

from jparacrawl_filtering.pipeline import Pipeline


@pytest.fixture(autouse=True)
def local_scratch(tmp_path, monkeypatch):
    # The Windows sandbox's redirected system temp does not support SQLite.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(name, str(tmp_path))


def snapshot(root):
    return {
        str(p.relative_to(root)): (p.read_bytes(), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file() and not p.is_relative_to(root / "outputs/text-corpus")
    }


def make_source(tmp_path, rows=None, training_text="normalized"):
    root = tmp_path / "work"
    source = root / "outputs/selected/selected.parquet"
    source.parent.mkdir(parents=True)
    if rows is None:
        bins = [0] * 2 + [1] * 3 + [2] * 6 + [3] * 7 + [4] * 2
        rows = []
        for index, b in enumerate(bins):
            rows.append(
                {
                    "pair_id": f"original-pair-{index * 19 + 103}",
                    "ja_raw": f" 自作のテスト文　{index}。 ",
                    "en_raw": f" Synthetic  text {index}. ",
                    "ja_norm": f"自作のテスト文 {index}。",
                    "en_norm": f"Synthetic text {index}.",
                    "bicleaner_score": 0.8 + index / 100,
                    "length_bin": b,
                    "source_line": index * 19 + 103,
                    "accepted": True,
                }
            )
    suffix = "raw" if training_text == "raw" else "norm"
    rows = [{**r, "ja": r["ja_" + suffix], "en": r["en_" + suffix]} for r in rows]
    pq.write_table(pa.Table.from_pylist(rows), source)
    config = {"paths": {"work_dir": str(root)}, "training_text": training_text}
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    (root / "outputs/audit").mkdir()
    (root / "outputs/audit/accepted_sample.csv").write_text("synthetic audit", encoding="utf-8")
    return root, config_path, source, rows


def read_records(root):
    return [
        json.loads(line)
        for line in (root / "outputs/text-corpus/manifest.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]


def test_exact_production_allocation():
    counts = {0: 6040, 1: 45300, 2: 120800, 3: 99660, 4: 30200}
    dev = corpus.allocate_dev(counts, 2000)
    assert dev == {0: 40, 1: 300, 2: 800, 3: 660, 4: 200}
    assert sum(dev.values()) == 2000
    test = corpus.allocate_dev({b: n - dev[b] for b, n in counts.items()}, 2000)
    assert test == dev
    assert sum(counts[b] - dev[b] - test[b] for b in counts) == 298000


def test_quota_rounding_is_stratified_and_ties_are_stable():
    counts = {4: 2, 3: 7, 2: 6, 1: 3, 0: 2}
    quotas = corpus.allocate_dev(counts, 4)
    assert quotas == {0: 1, 1: 1, 2: 1, 3: 1, 4: 0}
    assert sum(quotas.values()) == 4
    for b in counts:
        assert abs(quotas[b] - counts[b] * 4 / 20) < 1
    assert corpus.allocate_dev({0: 1, 1: 1}, 0) == {0: 0, 1: 0}
    assert corpus.allocate_dev({0: 1, 1: 1}, 2) == {0: 1, 1: 1}


def test_deterministic_export_hash_ids_schema_and_no_leakage(tmp_path):
    root, config, source, rows = make_source(tmp_path)
    before = snapshot(root)
    first = corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    manifest = root / "outputs/text-corpus/manifest.jsonl"
    first_bytes = manifest.read_bytes()
    records = read_records(root)
    assert [r["pair_id"] for r in records] == [r["pair_id"] for r in rows]
    assert len({r["pair_id"] for r in records}) == 20
    assert Counter(r["split"] for r in records) == {"train": 13, "dev": 4, "test": 3}
    for r, original in zip(records, rows):
        assert set(r) == {
            "pair_id",
            "split",
            "ja_text",
            "en_text",
            "corpus",
            "bicleaner_score",
            "length_bin",
            "source_line",
        }
        assert r["ja_text"] == original["ja_norm"]
        assert r["en_text"] == original["en_norm"]
        assert r["corpus"] == "jparacrawl_v3_filtered"
        assert r["bicleaner_score"] == original["bicleaner_score"]
        assert r["source_line"] == original["source_line"]
    train_ids = {r["pair_id"] for r in records if r["split"] == "train"}
    dev_ids = {r["pair_id"] for r in records if r["split"] == "dev"}
    assert not train_ids & dev_ids
    train_text = {(r["ja_text"], r["en_text"]) for r in records if r["split"] == "train"}
    dev_text = {(r["ja_text"], r["en_text"]) for r in records if r["split"] == "dev"}
    assert not train_text & dev_text
    assert first["text_fields"] == {"ja": "ja_norm", "en": "en_norm"}
    assert first["source_sha256"] == corpus.file_hash(source)
    assert first["output_sha256"] == corpus.file_hash(manifest)
    assert first["length_bin_counts"]["dev"] == {"0": 1, "1": 1, "2": 1, "3": 1, "4": 0}
    assert first["test_pairs"] == 3
    assert len(list((root / "outputs/text-corpus").iterdir())) == 2
    again_root, again_config, *_ = make_source(tmp_path / "again")
    again = corpus.export(again_config, expected_total=20, dev_size=4, test_size=3)
    assert again["output_sha256"] == first["output_sha256"]
    assert read_records(again_root) == records
    mtime = manifest.stat().st_mtime_ns
    second = corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    assert manifest.stat().st_mtime_ns == mtime
    assert first_bytes == manifest.read_bytes()
    assert first == second
    assert before == snapshot(root)


def test_raw_config_is_respected_without_normalizing(tmp_path):
    root, config, _, rows = make_source(tmp_path, training_text="raw")
    summary = corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    assert summary["text_fields"] == {"ja": "ja_raw", "en": "en_raw"}
    for original, result in zip(rows, read_records(root)):
        assert result["ja_text"] == original["ja_raw"]
        assert result["en_text"] == original["en_raw"]


def test_different_seed_changes_dev_membership(tmp_path):
    root, config, _, _ = make_source(tmp_path)
    corpus.export(config, expected_total=20, dev_size=4, test_size=3, seed=42)
    first_dev = {r["pair_id"] for r in read_records(root) if r["split"] == "dev"}
    with pytest.raises(FileExistsError):
        corpus.export(config, expected_total=20, dev_size=4, test_size=3, seed=43)
    root, config, *_ = make_source(tmp_path / "new")
    corpus.export(config, expected_total=20, dev_size=4, test_size=3, seed=43)
    second_dev = {r["pair_id"] for r in read_records(root) if r["split"] == "dev"}
    assert first_dev != second_dev


@pytest.mark.parametrize(
    "problem", ["duplicate_id", "empty_ja", "empty_en", "aliases", "leakage", "bad_bin"]
)
def test_invalid_corpus_is_rejected_without_touching_source(tmp_path, problem):
    root, config, source, rows = make_source(tmp_path)
    if problem == "duplicate_id":
        rows[1]["pair_id"] = rows[0]["pair_id"]
    elif problem == "empty_ja":
        rows[0]["ja_norm"] = " \t\n"
    elif problem == "empty_en":
        rows[0]["en_norm"] = ""
    elif problem == "aliases":
        rows[0]["ja"] = "Disagrees with selected training text."
    elif problem == "leakage":
        # Put all rows into one bin with identical text: any nonempty dev will leak.
        for r in rows:
            r.update(
                length_bin=0,
                ja_norm="同じ自作文です。",
                en_norm="Same synthetic sentence.",
                ja="同じ自作文です。",
                en="Same synthetic sentence.",
            )
    else:
        rows[0]["length_bin"] = None
    pq.write_table(pa.Table.from_pylist(rows), source)
    before = snapshot(root)
    with pytest.raises(ValueError):
        corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    assert before == snapshot(root)
    assert not (root / "outputs/text-corpus/summary.json").exists()
    assert not (root / "outputs/text-corpus/manifest.jsonl").exists()


def test_wrong_total_uses_production_guard_and_preserves_previous_export(tmp_path):
    root, config, _, _ = make_source(tmp_path)
    corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    out = root / "outputs/text-corpus"
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(ValueError, match="302,000"):
        corpus.export(config)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_selected_manifest_checksum_is_verified(tmp_path):
    root, config, source, _ = make_source(tmp_path)
    (source.parent / "manifest.json").write_text(
        json.dumps({"rows": 20, "sha256": "wrong"}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="SHA256"):
        corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    assert not (root / "outputs/text-corpus/manifest.jsonl").exists()


def test_checkpoint_config_mismatch_and_real_schema(prepared):
    root = Path(prepared["paths"]["work_dir"])
    stores = Pipeline(
        prepared, lid=demo.SyntheticLanguageID(), scorer=demo.SyntheticScorer()
    ).execute(until="select")
    config_path = root / "config.yaml"
    config_path.write_text(yaml.safe_dump(prepared), encoding="utf-8")
    before = snapshot(root)
    summary = corpus.export(config_path, expected_total=4, dev_size=1, test_size=1)
    assert summary["provenance"]["select_identity"] == stores["select"].identity
    assert summary["provenance"]["training_aliases_checked"]
    assert {f["name"] for f in summary["source_schema"]} >= {
        "pair_id",
        "ja_raw",
        "en_raw",
        "ja_norm",
        "en_norm",
        "bicleaner_score",
        "length_bin",
        "source_line",
    }
    assert before == snapshot(root)
    prepared["training_text"] = "raw"
    config_path.write_text(yaml.safe_dump(prepared), encoding="utf-8")
    with pytest.raises(ValueError, match="training_text differs"):
        corpus.export(config_path, expected_total=4, dev_size=1, test_size=1)


def test_cli_uses_no_pipeline_import_and_optional_metadata_is_optional(tmp_path):
    root, config, source, rows = make_source(tmp_path)
    rows = [
        {k: v for k, v in row.items() if k not in ("bicleaner_score", "source_line")}
        for row in rows
    ]
    pq.write_table(pa.Table.from_pylist(rows), source)
    script = ROOT / "scripts/export_text_corpus.py"
    program = """
import runpy, sys
sys.argv = [sys.argv[1], '--config', sys.argv[2], '--expected-total', '20', '--dev-size', '4', '--test-size', '3']
runpy.run_path(sys.argv[0], run_name='__main__')
assert not any(n == 'jparacrawl_filtering' or n.startswith('jparacrawl_filtering.') for n in sys.modules)
"""
    result = subprocess.run(
        [sys.executable, "-c", program, str(script), str(config)],
        capture_output=True,
        text=True,
        env=os.environ.copy(),
    )
    assert result.returncode == 0, result.stderr
    assert all("source_line" not in r and "bicleaner_score" not in r for r in read_records(root))


@pytest.mark.parametrize("field", ["ja_norm", "en_norm"])
def test_one_side_leakage_even_when_exporting_raw(tmp_path, field):
    root, config, source, rows = make_source(tmp_path, training_text="raw")
    for r in rows:
        r[field] = "same normalized side"
    pq.write_table(pa.Table.from_pylist(rows), source)
    with pytest.raises(ValueError, match=field):
        corpus.export(config, expected_total=20, dev_size=4, test_size=3)
    assert not (root / "outputs/text-corpus/manifest.jsonl").exists()


@pytest.mark.parametrize("dev,test", [(4, 3), (4, 0), (0, 3), (0, 0)])
def test_configured_splits_match_explicit_export(tmp_path, dev, test):
    root, config, *_ = make_source(tmp_path)
    settings = yaml.safe_load(config.read_bytes())
    settings.update(target_size=20, text_export=dict(dev_size=dev, test_size=test, seed=9))
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    result = corpus.export(config)
    assert result["total_pairs"] == 20
    assert result["train_pairs"] == 20 - dev - test
    assert result["seed"] == 9
    assert (result["dev_pairs"], result["test_pairs"]) == (dev, test)
    assert Counter(r["split"] for r in read_records(root)) == Counter(
        train=20 - dev - test, dev=dev, test=test
    )
    _, other, *_ = make_source(tmp_path / "other")
    explicit = corpus.export(other, expected_total=20, dev_size=dev, test_size=test, seed=9)
    assert explicit["output_sha256"] == result["output_sha256"]


def test_cli_overrides_config_and_existing_export_is_preserved(tmp_path):
    root, config, *_ = make_source(tmp_path)
    settings = yaml.safe_load(config.read_bytes())
    settings.update(target_size=21, text_export=dict(dev_size=4, test_size=1, seed=7))
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError, match="Expected 21"):
        corpus.export(config)
    subprocess.run(
        [
            sys.executable,
            ROOT / "scripts/export_text_corpus.py",
            "--config",
            config,
            "--expected-total",
            "20",
            "--dev-size",
            "3",
            "--test-size",
            "0",
            "--seed",
            "0",
        ],
        check=True,
    )
    folder = root / "outputs/text-corpus"
    summary = corpus.read_json(folder / "summary.json")
    assert (summary["dev_pairs"], summary["test_pairs"], summary["seed"]) == (3, 0, 0)
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(FileExistsError):
        corpus.export(config, expected_total=20)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before


def test_three_hundred_thousand_is_an_ordinary_target(tmp_path):
    _, config, *_ = make_source(tmp_path)
    with pytest.raises(ValueError, match="Expected 300,000 selected pairs, found 20"):
        corpus.export(config, expected_total=300000)


@pytest.mark.parametrize("problem", ["missing_summary", "other_method", "bad_train_count"])
def test_unknown_or_incomplete_exports_are_never_replaced(tmp_path, problem):
    root, config, *_ = make_source(tmp_path)
    options = dict(expected_total=20, dev_size=4, test_size=0)
    summary = corpus.export(config, **options)
    out = root / "outputs/text-corpus"
    marker = out / "summary.json"
    if problem == "missing_summary":
        marker.unlink()
    else:
        if problem == "other_method":
            summary.pop("split_method")
        else:
            summary["train_pairs"] += 1
        marker.write_text(json.dumps(summary), encoding="utf-8")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    with pytest.raises(FileExistsError):
        corpus.export(config, **options)
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before


def test_export_settings_do_not_invalidate_filter_checkpoints(prepared):
    def select():
        stores = Pipeline(
            prepared, resume=True, lid=demo.SyntheticLanguageID(), scorer=demo.SyntheticScorer()
        ).execute(until="select")
        return {stage: store.identity for stage, store in stores.items()}

    prepared.pop("text_export")
    original = select()
    prepared["text_export"] = {"dev_size": 1, "test_size": 1, "seed": 123}
    assert select() == original


@pytest.mark.parametrize(
    "bad",
    [
        None,
        [],
        {"dev": 4},
        {"dev_size": -1},
        {"test_size": True},
        {"seed": "42"},
        {"dev_size": 10, "test_size": 10},
    ],
)
def test_invalid_split_config_fails_before_writing(tmp_path, bad):
    root, config, *_ = make_source(tmp_path)
    settings = yaml.safe_load(config.read_bytes())
    settings.update(target_size=20, text_export=bad)
    config.write_text(yaml.safe_dump(settings), encoding="utf-8")
    with pytest.raises(ValueError):
        corpus.export(config)
    assert not (root / "outputs/text-corpus").exists()
