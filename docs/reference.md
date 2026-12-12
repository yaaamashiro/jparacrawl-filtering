# Operational reference

## Input and configuration

The JParaCrawl v3 Japanese–English TSV has five columns and no header. The columns are the English domain, Japanese domain, original Bicleaner score, English text, and Japanese text, in that order. The default zero-based mapping is `{ja: 4, en: 3}`. The pipeline scores pairs with Bicleaner-AI independently of the supplied scores.

Use the extracted TSV or a gzip-compressed copy of that TSV. Keep `quoting: false` for the distributed data and use `quoting: true` for TSV files with CSV-style quoting. For input with a header, set `header: true` and specify column names.

| Setting | production | smoke |
| --- | --- | --- |
| Input | `/content/drive/MyDrive/jparacrawl/v3/en-ja/en-ja.bicleaner05.txt` | `/content/drive/MyDrive/jparacrawl/smoke/en-ja-smoke.txt` |
| Configuration file | `/content/drive/MyDrive/jparacrawl-filtering-302k/config.yaml` | `/content/jparacrawl-filtering/configs/smoke.yaml` |
| Work directory | `/content/drive/MyDrive/jparacrawl-filtering-302k` | `/content/drive/MyDrive/jparacrawl-filtering-smoke` |
| Scratch directory | `/content/jparacrawl-filtering-302k-scratch` | `/content/jparacrawl-filtering-smoke-scratch` |
| Default target size / candidate limit / inference shard size | 302,000 / 1,000,000 / 100,000 | 5,000 / 10,000 / 5,000 |

The notebook verifies that the paths match the run mode and reuses the existing YAML configuration. A new production configuration uses `device: cuda`. In smoke mode, `head` takes the first rows, while `random` scans the entire input and samples with a fixed seed. Set `REBUILD_SMOKE_INPUT = True` to rebuild an existing smoke sample.

The local CLI resolves relative paths from the working directory. It identifies input files by path, size, and modification time. Set `input.sha256` to verify the hash of the entire input at startup. [Default configuration](../configs/default.yaml)

## Filtering and length quotas

1. Apply NFKC normalization, standardize whitespace and line breaks, and remove invisible characters. Keep a copy of the original text.
2. Check the language with fastText and apply rules for sentence length, character-count ratios, digit multisets, URLs, HTML, navigation text, and boilerplate.
3. Use sentence-ending punctuation, closing brackets and quotation marks, bullet markers, and symbol ratios to select sentences suitable for speech.
4. For pairs with identical normalized text on both sides, keep the first in input order. Score the remaining pairs with Bicleaner-AI and rank candidates by score.
5. Select candidates in score order and exclude a pair if its Japanese or English side has already been selected.
6. Select the highest-scoring pairs in each Japanese character-count bin. The default quotas are 2% for 0–9 characters, 15% for 10–29, 40% for 30–59, 33% for 60–99, and 10% for 100 or more. Fill slots left by rounding or insufficient candidates with the highest-scoring pairs across eligible bins. Record any remaining shortfall.

## Bicleaner-AI

The default model is `bitextor/bicleaner-ai-full-en-ja`. The Bicleaner CLI receives the English and Japanese text in that order and scores pairs with `--score_only --disable_hardrules`. [Model](https://huggingface.co/bitextor/bicleaner-ai-full-en-ja) · [CLI](https://github.com/bitextor/bicleaner-ai)

| `device` | Behavior |
| --- | --- |
| `cuda` | Require a GPU and stop if inference fails |
| `auto` | Try the GPU and fall back to the CPU with a warning if the GPU is unavailable or fails |
| `cpu` | Score on the CPU |

When GPU memory runs out, the pipeline halves the batch size and retries. It loads the model for each inference shard and reports progress and estimated time remaining. In Colab, step 3 selects `lid,cuda` or `lid,scoring` based on GPU availability and creates a Python 3.11 worker environment separate from the notebook kernel. Step 6 checks the worker and the Bicleaner CLI.

For reproducible experiments, download a model snapshot at a specific revision, set `bicleaner.model` to the downloaded path, and enable `offline: true`.

```bash
uv run python scripts/prepare_bicleaner_model.py \
  --revision '<commit-sha>' \
  --destination /content/drive/MyDrive/jparacrawl-filtering-302k/models/bicleaner
```

## CLI and checkpoints

```bash
uv run python -m jparacrawl_filtering --help
uv run python -m jparacrawl_filtering score --config config.yaml --resume
uv run python -m jparacrawl_filtering select --config config.yaml --resume
uv run python -m jparacrawl_filtering audit --config config.yaml --resume
```

A stage command checks upstream results and runs any required stages. `run --until exact-dedup` stops before scoring. After completing a production run, use `scripts/generate_lightweight_stats.py` for statistics. The pipeline CLI's `stats` command and a full `run` rescan large amounts of data to compute the full distributions.

Checkpoints live in `data/<stage>/<generation>/`. `CURRENT.json` points to the completed generation and `ACTIVE.json` points to the active generation, which may be incomplete. `--resume` validates and reuses completed shards. A change to the input, relevant settings, implementation, model information, or upstream generations creates a new generation from the affected stage onward. Changing the candidate limit or final target size can reuse inference results. `--force speech-filter --resume` recomputes the specified stage and its downstream stages.

After an interruption, the pipeline rebuilds local SQLite indexes and the set of pairs seen during exact deduplication. With gzip input, it reads from the beginning to reach the unfinished portion. Allow several times the input size in Drive storage for intermediate Parquet files and retained generations. Use one runtime per work directory and wait for Drive to finish syncing before ending the session.

## Review and export after selection

- **Audit** — Sample 500 accepted and 200 rejected pairs with a fixed seed. Review translation alignment, web fragments, and suitability for speech in the CSV files under `outputs/audit/`.
- **Lightweight statistics** — Read stage counts and rejection reasons from manifests and project only the required columns from the candidate, deduplicated candidate, and selected data. Distributions cover those three groups. For `score` and `dedup`, the script reads only parts that contain accepted rows and stops before reading if those parts exceed 1.1 million rows in either stage. See `stats.json` under `io` for actual row counts, `length_bins.csv` for length comparisons, and `report.md` for the summary. A pair can have several rejection reasons, so reason counts can differ from the number of rejected pairs. `--resume` reuses a completed report when the inputs and output checksums match.
- **Text corpus** — Use `ja_norm` / `en_norm` when `training_text` is `normalized` and `ja_raw` / `en_raw` when it is `raw`. The exporter checks ID uniqueness, nonempty fields, and cross-split overlap of each normalized language, including for raw exports. It allocates Dev with the largest remainder method on observed bin counts, then Test on the remaining counts. Ties favor lower bin IDs. Within bins, the lowest SHA-256 ranks of compact JSON arrays containing the seed, bin and original pair ID go to Dev, followed by Test. Train gets the remainder. Rows retain their source order. The defaults are 302,000 total, 2,000 Dev, 2,000 Test and seed 42. For a small example use `--expected-total 20 --dev-size 4 --test-size 3`. An identical completed export can be reused. Use another work directory for changed settings.

## One-time Test migration

The [migration notebook](../notebooks/migrate_add_test.ipynb) runs independently of the pipeline. On a CPU runtime, choose **Run all** and mount Drive. The equivalent command in a configured worker is

```bash
python scripts/migrate_add_test.py --work-dir /content/drive/MyDrive/jparacrawl-filtering --seed 42
```

1. Check all completed checkpoint generations and their upstream chain. Verify the frozen JSONL hash, selected export identity, selected Parquet hash and ordered rows. Check the canonical T2TT input against the saved 200,000-update training snapshot using ordered `pair_id`, `split`, `ja_text` and `en_text` with the teacher's JSON serialization. This covers the declared Train and Dev inputs. Any additional training or model-selection data would require a separate check.
2. Read the original one-side deduplication output and exclude the frozen IDs and either normalized side. Use stored Japanese character counts to reconstruct bins. Match Dev counts of **0 / 232 / 800 / 704 / 264** in ascending bin order. The short bin is exhausted, so the worker scans all 167 stored scoring shards once (about 4.16 GB), keeping only 10–29 character candidates. It checks each input shard against its recorded SHA-256. It runs no inference.
3. Within each bin, visit Dev in descending score order, breaking ties by ID. Choose the closest available score, favoring higher scores on ties. Compare up to 32 neighbors on either side of the insertion point in the group sorted by Japanese length, English word count, character ratio and seeded hash. Prefer smaller differences in that order. Reject any reused ID or normalized side, including within Test. There is no fixed score floor. Previously selected high scores may be unattainable. Unfilled quotas stop the export with achieved counts and deficits. Model evaluation results play no role.
4. Inspect the comparison table and plot. The new summary records overall and per-bin distributions, original prefix length and SHA-256, complete output and Test hashes, generation identities and sampling conditions. The new manifest is the original file followed by the exact bytes of `test.jsonl`. Only accept a completed `summary.json`. Preserve and move aside any interrupted v2 directory before retrying.

### Handoff to ja-en-direct-s2st-corpus

Use a separate downstream configuration and output directory. Point both `run.input_jsonl` and `prepare.manifest` at the full `outputs/text-corpus-v2/manifest.jsonl`, and `prepare.summary` at the adjacent `summary.json`. For new runs use `outputs/text-corpus/` under the 302k workspace. Keep `prepare.mode: external_manifest` and `expected_corpus: jparacrawl_v3_filtered`. Set `expected_total_pairs`, `expected_train_pairs`, `expected_dev_pairs` and `expected_test_pairs` to 302000, 298000, 2000 and 2000 respectively. The original downstream profile expects zero Test rows. The Test-only file is a convenience subset and does not match the combined summary hash.
