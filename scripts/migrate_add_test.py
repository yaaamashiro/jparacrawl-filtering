"""Append a held-out test set to the frozen normalized Train/Dev export on CPU."""

import argparse
import hashlib
import json
from bisect import bisect_left
from collections import Counter, defaultdict
from itertools import zip_longest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import yaml
from export_text_corpus import CORPUS, encode, file_hash, read_json, safe_child
from generate_lightweight_stats import bin_label, sources

# This one-time migration is tied to the original export and saved T2TT snapshot.
LEGACY_SHA = "bfa731463bafb3af67ad168e2a5fc5dbe5d3e62150354dfc9bf13be53b469d25"
TEACHER_SHA = "378d9501771e46ee0dfc6a52dc452002428e628fa00f8c387311519575e5c62c"
IDENTITIES = {
    "dedup": "44c4cf489c17c9e1e8dcae1ac3eca3555baea189b322018f920d354c8f0c0ab7",
    "scoring": "200ee3597b8c5bd625b5aba17ca6ddbfa6980f14dcdba59cc203364a3ef45b1a",
}
TRAIN = 298000
TARGET = [0, 232, 800, 704, 264]
METRICS = ("ja_char_count", "en_word_count", "bicleaner_score", "length_ratio")
KEYS = ("pair_id", "ja_norm", "en_norm")
COLUMNS = [*KEYS, *METRICS, "source_line", "accepted", "stage"]
METHOD = "append_dev_matched_v1"


def log(message):
    print(message, flush=True)


def record(row, split, b):
    return dict(
        pair_id=row["pair_id"],
        split=split,
        ja_text=row["ja_norm"],
        en_text=row["en_norm"],
        corpus=CORPUS,
        length_bin=b,
        bicleaner_score=row["bicleaner_score"],
        source_line=row["source_line"],
    )


def checked_parquet(path, info):
    # Hash and parse the same bytes, with just one read from Drive per shard.
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != info["sha256"]:
        raise ValueError(f"SHA256 mismatch: {path}")
    parquet = pq.ParquetFile(pa.BufferReader(data))
    if parquet.metadata.num_rows != info["rows"]:
        raise ValueError(f"Wrong row count: {path}")
    return parquet


def rows(parquet, stage, short_only=False):
    columns = COLUMNS + (["length_bin"] if stage == "select" else [])
    for batch in parquet.iter_batches(batch_size=16384, columns=columns):
        if short_only:
            length = batch.column("ja_char_count")
            batch = batch.filter(pc.and_(pc.greater_equal(length, 10), pc.less(length, 30)))
        for row in batch.to_pylist():
            if row["stage"] != stage:
                raise ValueError(f"Unexpected row stage in {stage}")
            if row["accepted"] is not True:
                if stage != "dedup":
                    raise ValueError(f"Unexpected rejected row in {stage}")
                continue
            if (
                any(not row[k] or not row[k].strip() for k in KEYS)
                or row["ja_char_count"] != len(row["ja_norm"])
                or not 0 <= row["bicleaner_score"] <= 1
                or not row["length_ratio"] > 0
                or row["en_word_count"] <= 0
            ):
                raise ValueError(f"Invalid source row in {stage}")
            yield row


class Seen:
    """Exact, separate ID and normalized language indexes."""

    def __init__(self):
        self.values = [set() for _ in KEYS]

    def overlaps(self, row):
        return any(row[k] in values for k, values in zip(KEYS, self.values))

    def add(self, row):
        if self.overlaps(row):
            raise ValueError("Duplicate ID or normalized text on one side")
        for k, values in zip(KEYS, self.values):
            values.add(row[k])


def read_legacy(path, old, selected, exported, seen, bounds):
    expected = {
        "total_pairs": TRAIN + sum(TARGET),
        "train_pairs": TRAIN,
        "dev_pairs": sum(TARGET),
        "test_pairs": 0,
        "corpus": CORPUS,
        "training_text": "normalized",
        "text_fields": {"ja": "ja_norm", "en": "en_norm"},
        "source_sha256": exported["sha256"],
        "output_sha256": LEGACY_SHA,
    }
    if (
        old.get("complete") is not True
        or any(old.get(k) != v for k, v in expected.items())
        or old["provenance"]["select_identity"] != exported["upstream"]
        or file_hash(path) != LEGACY_SHA
    ):
        raise ValueError("Frozen corpus summary, selection or SHA256 mismatch")
    teacher = hashlib.sha256()
    counts = {split: Counter() for split in ("train", "dev", "all")}
    dev = {b: [] for b in range(len(TARGET))}
    with checked_parquet(selected, exported) as parquet, path.open("rb") as stream:
        for line, row in zip_longest(stream, rows(parquet, "select")):
            if row is None or not line or not line.endswith(b"\n"):
                raise ValueError("Legacy record count or line ending mismatch")
            item = json.loads(line)
            split = item["split"]
            b = bisect_left(bounds, row["ja_char_count"])
            if (
                split not in ("train", "dev")
                or row["length_bin"] != b
                or any(item.get(k) != v for k, v in record(row, split, b).items())
            ):
                raise ValueError("Legacy row differs from ordered selected Parquet")
            seen.add(row)
            # Match alignment_transfer_s2ut.text_manifest.prepare and io.write_jsonl.
            canonical = {k: item[k] for k in ("pair_id", "split", "ja_text", "en_text")}
            teacher.update((json.dumps(canonical, ensure_ascii=False) + "\n").encode())
            counts[split][str(b)] += 1
            counts["all"][str(b)] += 1
            if split == "dev":
                dev[b].append(row)
    if teacher.hexdigest() != TEACHER_SHA:
        raise ValueError("Canonical Train/Dev differs from T2TT teacher input SHA256")
    if (
        counts["train"].total() != TRAIN
        or [len(dev[b]) for b in range(len(TARGET))] != TARGET
        or any(cnt != Counter(old["length_bin_counts"][s]) for s, cnt in counts.items())
    ):
        raise ValueError("Frozen split or length distribution mismatch")
    return dev


def candidates(meta, stage, seen, bounds, seed):
    parts = meta["manifest"]["parts"]
    pools = defaultdict(lambda: defaultdict(list))
    counts = Counter()
    for i, part in enumerate(parts, 1):
        path = safe_child(meta["path"], part["file"])
        with checked_parquet(path, part) as parquet:
            accepted = 0
            for row in rows(parquet, stage, short_only=stage == "scoring"):
                accepted += 1
                b = bisect_left(bounds, row["ja_char_count"])
                if not TARGET[b] or seen.overlaps(row):
                    continue
                rank = hashlib.sha256(encode([seed, b, row["pair_id"]]).encode()).digest()
                key = (row["ja_char_count"], row["en_word_count"], row["length_ratio"], rank)
                pools[b][row["bicleaner_score"]].append((key, row))
                counts[b] += 1
            if stage == "dedup" and accepted != part["accepted"]:
                raise ValueError(f"Accepted count mismatch: {path}")
        if i == 1 or i % 10 == 0 or i == len(parts):
            log(f"{stage}: verified {i}/{len(parts)} shards, eligible by bin {dict(counts)}")
    return pools, counts


def match(pool, references, seen):
    """One match per Dev row. Compare lengths within a local window of similar rows."""
    for bucket in pool.values():
        bucket.sort(key=lambda item: item[0])
    chosen = []
    for ref in references:
        while pool:
            score = min(pool, key=lambda s: (abs(s - ref["bicleaner_score"]), -s))
            bucket = pool[score]
            pos = bisect_left(
                bucket,
                (ref["ja_char_count"], ref["en_word_count"], ref["length_ratio"]),
                key=lambda item: item[0],
            )

            # Keep the search bounded even for large groups of tied Bicleaner scores.
            def distance(i):
                (ja, en, ratio, rank), _ = bucket[i]
                return (
                    abs(ja - ref["ja_char_count"]),
                    abs(en - ref["en_word_count"]),
                    abs(ratio - ref["length_ratio"]),
                    rank,
                )

            index = min(range(max(0, pos - 32), min(len(bucket), pos + 32)), key=distance)
            _, row = bucket.pop(index)
            if not bucket:
                del pool[score]
            if not seen.overlaps(row):
                seen.add(row)
                chosen.append(row)
                break
    return chosen


def select_test(metadata, dev, seen, bounds, seed):
    result = {b: [] for b in dev}
    audit = {}
    for stage in ("dedup", "scoring"):
        if stage == "scoring" and len(result[1]) == TARGET[1]:
            break
        pools, counts = candidates(metadata[stage], stage, seen, bounds, seed)
        audit[stage] = {"eligible_before_test_dedup": dict(counts), "taken": {}}
        for b in sorted(dev, reverse=True):
            if b not in pools:
                continue
            refs = sorted(dev[b], key=lambda r: (-r["bicleaner_score"], r["pair_id"]))
            chosen = match(pools[b], refs[len(result[b]) :], seen)
            result[b].extend(chosen)
            audit[stage]["taken"][b] = len(chosen)
        del pools
    actual = [len(result[b]) for b in range(len(TARGET))]
    if actual != TARGET:
        missing = [n - m for n, m in zip(TARGET, actual)]
        raise ValueError(
            f"Test shortfall by bin: {missing}. Achieved: {actual}. "
            f"Target: {TARGET}. Candidate counts: {audit}. No output published."
        )
    return result, audit


def distribution(group, bins):
    def summarize(values):
        metrics = {}
        for key in METRICS:
            a = np.array([r[key] for r in values])
            metrics[key] = dict(
                zip(
                    ("min", "p10", "median", "p90", "max"),
                    np.quantile(a, [0, 0.1, 0.5, 0.9, 1]).tolist(),
                )
            )
            metrics[key]["mean"] = float(a.mean())
        return {"count": len(values), **metrics}

    return {
        "overall": summarize([r for part in group.values() for r in part]),
        "by_bin": {
            bin_label(bins[b]): summarize(values) if values else {"count": 0}
            for b, values in sorted(group.items())
        },
    }


def migrate(root, seed=42):
    root = Path(root).resolve()
    out = safe_child(root / "outputs", "text-corpus-v2")
    if out.exists():
        raise FileExistsError(f"Keeping existing {out}. No changes made.")
    if seed < 0:
        raise ValueError("Seed must be nonnegative")
    legacy = root / "outputs/text-corpus"
    path = legacy / "manifest.jsonl"
    config_path = root / "config.yaml"
    old = read_json(legacy / "summary.json")
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    log("Checking completed generations, frozen Train/Dev and T2TT hashes...")
    metadata, selected, _, snapshot = sources(root, config)
    bins = config["length_bins"]
    bounds = [b["max"] for b in bins[:-1]]
    if (
        bounds != [9, 29, 59, 99]
        or config["training_text"] != "normalized"
        or metadata["select"]["manifest"]["settings"]["training_text"] != "normalized"
        or config["target_size"] != TRAIN + sum(TARGET)
        or metadata["scoring"]["counts"]["rejected"] != 0
        or not metadata["dedup"]["manifest"]["settings"]["one_side_dedup"]
    ):
        raise ValueError("Unexpected legacy run settings")
    for stage, expected in IDENTITIES.items():
        if metadata[stage]["identity"] != expected:
            raise ValueError(f"Unexpected {stage} checkpoint identity")
    seen = Seen()
    dev = read_legacy(path, old, selected, snapshot["selected_export"], seen, bounds)
    log("Verified original Train/Dev, including the teacher's canonical manifest.")
    test, audit = select_test(metadata, dev, seen, bounds, seed)
    test_bytes = b"".join(
        (encode(record(row, "test", b)) + "\n").encode() for b in sorted(test) for row in test[b]
    )
    if (
        sources(root, config)[3] != snapshot
        or read_json(legacy / "summary.json") != old
        or yaml.safe_load(config_path.read_text(encoding="utf-8")) != config
    ):
        raise RuntimeError("Source metadata changed during migration")
    counts = old["length_bin_counts"]
    counts["test"] = {str(i): n for i, n in enumerate(TARGET)}
    counts["all"] = {str(i): counts["all"].get(str(i), 0) + n for i, n in enumerate(TARGET)}
    summary = {
        "complete": True,
        "corpus": CORPUS,
        "seed": seed,
        "split_method": METHOD,
        "source": str(path),
        "source_sha256": LEGACY_SHA,
        "test_sha256": hashlib.sha256(test_bytes).hexdigest(),
        "total_pairs": TRAIN + 2 * sum(TARGET),
        "train_pairs": TRAIN,
        "dev_pairs": sum(TARGET),
        "test_pairs": sum(TARGET),
        "length_bin_counts": counts,
        "text_fields": old["text_fields"],
        "training_text": old["training_text"],
        "config": str(config_path),
        "provenance": {
            "selected_sha256": old["source_sha256"],
            "legacy_summary_sha256": file_hash(legacy / "summary.json"),
            "teacher_canonical_sha256": TEACHER_SHA,
            "source_generations": {s: m["current"]["generation"] for s, m in metadata.items()},
            "checkpoint_identities": {s: m["identity"] for s, m in metadata.items()},
        },
        "selection": {
            "target_counts": TARGET,
            "minimum_score": None,
            "sources": audit,
            "priority": ["score distance", "JA chars", "EN words", "length ratio", "seeded rank"],
        },
        "distributions": {"dev": distribution(dev, bins), "test": distribution(test, bins)},
        "validation": {
            "unique_pair_ids": True,
            "nonempty_text": True,
            "cross_split_pair_id_overlap": 0,
            "cross_split_ja_norm_overlap": 0,
            "cross_split_en_norm_overlap": 0,
            "teacher_input_verified": True,
        },
    }
    # Reserve a fresh destination only after validation. Publish the completion marker last.
    out.mkdir()
    manifest = out / "manifest.jsonl"
    checksum = hashlib.sha256()
    with path.open("rb") as original, manifest.open("xb") as dest:
        for block in iter(lambda: original.read(1024 * 1024), b""):
            dest.write(block)
            checksum.update(block)
        if checksum.hexdigest() != LEGACY_SHA:
            raise RuntimeError("Original manifest changed during migration")
        summary["legacy_prefix_bytes"] = dest.tell()
        dest.write(test_bytes)
        checksum.update(test_bytes)
    summary["output_sha256"] = checksum.hexdigest()
    with (out / "test.jsonl").open("xb") as dest:
        dest.write(test_bytes)
    if (
        file_hash(manifest) != checksum.hexdigest()
        or file_hash(out / "test.jsonl") != summary["test_sha256"]
    ):
        raise RuntimeError("Published file SHA256 mismatch")
    partial = out / "summary.json.partial"
    with partial.open("x", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")
    partial.rename(out / "summary.json")
    log(f"Verified {summary['total_pairs']:,} pairs. Output: {out}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    migrate(args.work_dir, args.seed)
