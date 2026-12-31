# JParaCrawl Filtering

Build a Japanese–English parallel corpus for translation and speech research from JParaCrawl v3. The pipeline filters for translation quality and natural, sentence-like text, then selects **302,000 sentence pairs** by default, primarily with Japanese sentences of 30–99 characters.

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Yaaamashiro/jparacrawl-filtering/blob/main/notebooks/jparacrawl_filtering_colab.ipynb)

- **Selection** — Normalization and rule filtering → exact pair deduplication → Bicleaner-AI → one-side deduplication → length-bin selection
- **Resume** — Continue from checkpoints stored on Google Drive
- **Outputs** — Selected Parquet, audit CSVs, statistical reports, and training JSONL

**Before downloading data** — [NTT's JParaCrawl terms](https://www.kecl.ntt.co.jp/icl/lirg/jparacrawl/) restrict use, including copying and distribution, to noncommercial research and development involving information analysis. The same conditions apply to derived data. Keep your workspace private. See [attribution and sharing guidance](ATTRIBUTION.md).

## Using Google Colab

1. Download the **English–Japanese training set** from JParaCrawl v3.0. [Official NTT download page](https://www.kecl.ntt.co.jp/icl/lirg/jparacrawl/)
2. Extract the archive and place `en-ja.bicleaner05.txt` in `MyDrive/jparacrawl/v3/en-ja/` on Google Drive.
3. Open the notebook using the badge above and follow the steps for your task. Step numbers match the notebook headings.

| Task | Notebook steps |
| --- | --- |
| First production run | 0–4b for setup → 5 for CPU filtering → 6–7 for GPU checks and scoring → 8 for selection |
| Small smoke test | Set `RUN_MODE = 'smoke'` in step 0, then run steps 1–8 |
| Reconnect or switch to a GPU runtime | Run steps 0–4 with the same configuration, then continue. Use steps 6–7 to resume scoring |
| Inspect selection results | 9 for audit samples, 10 for lightweight statistics |
| **Export selected Parquet to JSONL** | **0–4 → 11**. Works on a CPU runtime |

Production scoring targets an NVIDIA L4. The notebook sets up a separate Python 3.11 worker environment. The default run mode is `production`. Smoke mode uses separate input and work directories and selects up to 5,000 pairs from the first 50,000 input lines by default.

Step 0 sets `PRODUCTION_NAME`. The default `302k` keeps the existing `MyDrive/jparacrawl-filtering-302k/` path. Choose a new name for a new build and reuse that name on reconnect. Step 4 creates or reads the workspace's `config.yaml`. After changing the name or mode, rerun step 4. [Operational reference](docs/reference.md)

## Outputs

| Path relative to the work directory | Contents |
| --- | --- |
| `outputs/selected/selected.parquet` | Selected pairs with raw and normalized text, IDs, and scores |
| `outputs/audit/*.csv` | Accepted and rejected samples for manual review |
| `outputs/stats/report.md` | Stage retention, rejection reasons, and length and score distributions. CSV, JSON, and PNG files are saved alongside the report |
| `outputs/text-corpus/manifest.jsonl` | Pairs with `train` / `dev` / `test` assignments |
| `outputs/text-corpus/summary.json` | Counts, text field names, source and output SHA256 hashes, and split counts by length bin |

### Training JSONL

With the default settings, step 11 splits the selected 302,000 pairs into **298,000 train, 2,000 dev and 2,000 test pairs**, using seed `42`. Dev and Test are stratified by Japanese length bin. Each pair retains its original `pair_id`. The exporter checks both normalized languages independently for cross-split overlap. The `training_text` setting determines whether raw or normalized text is exported. Identical input, settings, and seed produce identical JSONL.

```json
{"pair_id":"p000012345678","split":"train","ja_text":"これは例文です。","en_text":"This is an example.","corpus":"jparacrawl_v3_filtered","length_bin":2,"bicleaner_score":0.998,"source_line":12345678}
```

### Custom corpus sizes

For example, to select 50,000 pairs and reserve 500 each for Dev and Test, set the following in a new workspace's YAML before filtering. In Colab, edit the file after step 4 and rerun that step.

```yaml
target_size: 50000
text_export:
  dev_size: 500
  test_size: 500
  seed: 42
```

Train receives the remaining 49,000 pairs. Set either holdout size to `0` to omit that split. The exporter checks the selected count and refuses to replace a different export. [Split rules and downstream inputs](docs/reference.md#export-settings)

## Local usage

Use Python 3.11 or 3.12 with `uv`. CPU stages and the synthetic demo support Windows and Linux. To use Bicleaner-AI, add `--extra scoring` on Linux or Colab.

```bash
git clone https://github.com/Yaaamashiro/jparacrawl-filtering.git
cd jparacrawl-filtering
uv sync --locked --extra lid --extra dev
uv run python scripts/synthetic_demo.py
```

For a fresh real-data run, use a separate work directory. Keep completed builds and their configurations intact. Copy the default configuration and adjust the input, work directory, and model paths for your environment. The following commands assume that your copy is named `config.yaml`. [Default configuration](configs/default.yaml)

```bash
uv run python -m jparacrawl_filtering validate-config --config config.yaml
uv run python -m jparacrawl_filtering download-lid --config config.yaml
uv run python -m jparacrawl_filtering run --config config.yaml --resume --until exact-dedup
```

To generate statistics or JSONL from completed selection results, use the existing configuration file.

```bash
uv run python scripts/generate_lightweight_stats.py --config config.yaml --resume
uv run python scripts/export_text_corpus.py --config config.yaml
```

See the operational reference for configuration, CLI commands, and checkpoint behavior. [Operational reference](docs/reference.md)

## Development

```bash
uv run pytest -q
uv run ruff check src scripts tests
uv run python scripts/build_notebook.py
uv run python scripts/validate_notebook.py
```

Edit the notebook generator and regenerate the Colab notebook with the commands above. Local validation scope and results are documented separately. [Notebook generator](scripts/build_notebook.py) · [Verification notes](docs/verification.md)

## Reference

The filtering approach in this repository was developed with reference to the following paper on JParaCrawl v3 corpus filtering.

- 酒井大樹, 宇津呂武仁, and 永田昌明. 2024. 多言語モデルを用いた日英対訳文集合のフィルタリング手法の分析. *Proceedings of the 30th Annual Meeting of the Association for Natural Language Processing (NLP 2024).* [Paper (Japanese, PDF)](https://www.anlp.jp/proceedings/annual_meeting/2024/pdf_dir/B1-5.pdf)

## License and data

The [MIT License](LICENSE) covers the project code. Obtain JParaCrawl and third-party models from their providers under their own terms. The export step creates local research files. It does not grant permission to publish them.

For reproducibility, share the code, settings, synthetic examples and reviewed aggregate results. Keep raw and selected text, row identifiers, checkpoint data and audit samples out of public artifacts. [Dataset citation, model licenses and release checks](ATTRIBUTION.md)
