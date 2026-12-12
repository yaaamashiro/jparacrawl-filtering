"""CPU-only migration from real checkpoint formats with synthetic sentences."""

import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

import migrate_add_test as migration
import nbformat
import pyarrow.parquet as pq
import pytest
import yaml
from conftest import ROOT, demo
from export_text_corpus import file_hash, read_json

from jparacrawl_filtering.pipeline import Pipeline


@pytest.fixture
def frozen(prepared, monkeypatch):
    root = Path(prepared["paths"]["work_dir"])
    prepared["target_size"] = 5
    prepared["bicleaner"]["candidate_size"] = 8
    (root / "config.yaml").write_text(yaml.safe_dump(prepared), encoding="utf-8")
    # Two short Dev rows, three longer rows (one Dev), then unused long and short rows.
    ja = ["市内の公園で花が咲きました" + x + "。" for x in "春夏秋冬朝昼夜雨雪風吹海空山川"]
    en = [f"Flowers bloom in our local park in season {x}." for x in "ABCDEFGHIJKLMNO"]
    for i in range(2, 8):
        ja[i] = "町の人たちが春を楽しみにしている頃に" + ja[i]
    ja[8] = ja[0]  # Collides with frozen Japanese.
    en[9] = en[1]  # Collides with frozen English.
    ja[11] = ja[10]  # Collides within Test.
    en[12] = en[10]
    Path(prepared["paths"]["input"]).write_text(
        "".join(f"a\tb\t1\t{e}\t{j}\n" for j, e in zip(ja, en)), encoding="utf-8"
    )
    stores = Pipeline(
        prepared, lid=demo.SyntheticLanguageID(), scorer=demo.SyntheticScorer()
    ).execute(until="select")
    monkeypatch.setattr(
        migration, "IDENTITIES", {s: stores[s].identity for s in ("dedup", "scoring")}
    )
    monkeypatch.setattr(migration, "TRAIN", 2)
    monkeypatch.setattr(migration, "TARGET", [0, 2, 1, 0, 0])
    legacy = root / "outputs/text-corpus"
    legacy.mkdir()
    original = legacy / "manifest.jsonl"
    selected = root / "outputs/selected/selected.parquet"
    items = []
    teacher = hashlib.sha256()
    for i, row in enumerate(pq.read_table(selected).to_pylist()):
        r = migration.record(row, "dev" if i < 3 else "train", row["length_bin"])
        r["other"] = {"order": i}
        items.append(r)
        teacher.update(
            (
                json.dumps(
                    {k: r[k] for k in ("pair_id", "split", "ja_text", "en_text")},
                    ensure_ascii=False,
                )
                + "\n"
            ).encode()
        )
    original.write_bytes(b"".join((json.dumps(r) + "\n").encode() for r in items))
    monkeypatch.setattr(migration, "LEGACY_SHA", file_hash(original))
    monkeypatch.setattr(migration, "TEACHER_SHA", teacher.hexdigest())
    summary = {
        "complete": True,
        "corpus": migration.CORPUS,
        "total_pairs": 5,
        "train_pairs": 2,
        "dev_pairs": 3,
        "test_pairs": 0,
        "training_text": "normalized",
        "text_fields": {"ja": "ja_norm", "en": "en_norm"},
        "output_sha256": file_hash(original),
        "source_sha256": file_hash(selected),
        "provenance": {"select_identity": stores["select"].identity},
        "length_bin_counts": {
            s: Counter(str(r["length_bin"]) for r in items if s == "all" or r["split"] == s)
            for s in ("all", "train", "dev")
        },
    }
    (legacy / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root


def snapshot(root):
    return {
        p.relative_to(root): (file_hash(p), p.stat().st_mtime_ns)
        for p in root.rglob("*")
        if p.is_file() and "text-corpus-v2" not in p.parts
    }


def test_append_only_migration(frozen):
    other = shutil.copytree(frozen, frozen.parent / "copy")
    before = snapshot(frozen)
    out = frozen / "outputs/text-corpus-v2"
    original = (frozen / "outputs/text-corpus/manifest.jsonl").read_bytes()
    summary = migration.migrate(frozen)
    assert snapshot(frozen) == before
    assert read_json(out / "summary.json")["complete"]
    test = (out / "test.jsonl").read_bytes()
    full = (out / "manifest.jsonl").read_bytes()
    assert full == original + test
    assert summary["legacy_prefix_bytes"] == len(original)
    assert summary["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert summary["test_sha256"] == hashlib.sha256(test).hexdigest()
    assert summary["output_sha256"] == hashlib.sha256(full).hexdigest()
    rows = [json.loads(line) for line in full.splitlines()]
    assert Counter(r["split"] for r in rows) == {"train": 2, "dev": 3, "test": 3}
    for k in ("pair_id", "ja_text", "en_text"):
        assert len({r[k] for r in rows}) == 8
    assert [r["source_line"] for r in rows[-3:]] == [11, 14, 6]
    assert summary["distributions"]["test"]["by_bin"]["10–29"]["count"] == 2
    assert summary["selection"]["sources"]["scoring"]["taken"] == {1: 2}
    assert summary["test_sha256"] == migration.migrate(other)["test_sha256"]
    with pytest.raises(FileExistsError):
        migration.migrate(frozen)
    assert (out / "manifest.jsonl").read_bytes() == full


@pytest.mark.parametrize(
    "failure",
    ["teacher", "legacy", "summary", "dedup", "scoring", "generation", "incomplete", "selected"],
)
def test_migration_stops_before_publication(frozen, monkeypatch, failure):
    if failure == "teacher":
        monkeypatch.setattr(migration, "TEACHER_SHA", "wrong")
    elif failure == "legacy":
        (frozen / "outputs/text-corpus/manifest.jsonl").write_bytes(b"changed\n")
    elif failure == "selected":
        (frozen / "outputs/selected/selected.parquet").write_bytes(b"changed")
    elif failure == "summary":
        (frozen / "outputs/text-corpus/summary.json").write_text('{"complete":false}')
    elif failure == "generation":
        monkeypatch.setattr(migration, "IDENTITIES", {"scoring": "wrong"})
    elif failure == "incomplete":
        path = next((frozen / "data/score").glob("*/manifest.json"))
        path.write_text(json.dumps({**read_json(path), "complete": False}))
    else:
        next((frozen / "data" / failure).glob("*/*.parquet")).write_bytes(b"corrupt")
    before = snapshot(frozen)
    with pytest.raises(ValueError):
        migration.migrate(frozen)
    assert snapshot(frozen) == before
    assert not (frozen / "outputs/text-corpus-v2").exists()


def test_shortfall_does_not_borrow_from_another_bin(frozen, monkeypatch):
    candidates = migration.candidates

    def remove_shorts(meta, stage, *args):
        if stage == "scoring":
            return {}, Counter()
        return candidates(meta, stage, *args)

    monkeypatch.setattr(migration, "candidates", remove_shorts)
    with pytest.raises(ValueError, match=r"shortfall by bin: \[0, 2, 0, 0, 0\].*Achieved"):
        migration.migrate(frozen)
    assert not (frozen / "outputs/text-corpus-v2").exists()


def test_migration_notebook_is_standalone():
    nb = nbformat.read(ROOT / "notebooks/migrate_add_test.ipynb", as_version=4)
    code = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert "scripts/migrate_add_test.py" in code and "drive.mount" in code
    assert "run_stage" not in code and "export_text_corpus" not in code
    assert "plt.show()" in code and "text-corpus-v2" in code
    normal = nbformat.read(ROOT / "notebooks/jparacrawl_filtering_colab.ipynb", as_version=4)
    code = "\n".join(c.source for c in normal.cells if c.cell_type == "code")
    assert "migrate_add_test" not in code and "'--test-size', '2000'" in code
