# Data and model attribution

The [MIT License](LICENSE) covers the project code. This repository provides a recipe for building a research corpus. Each user should obtain the source data and models directly from their providers.

## JParaCrawl v3.0

NTT supplies the English–Japanese training data under the [JParaCrawl terms](https://www.kecl.ntt.co.jp/icl/lirg/jparacrawl/). Review the terms before downloading. Article 1 limits use, including copying and distribution, to research and development involving information analysis. It applies the same conditions to derived data and prohibits commercial use under the standard terms. Contact NTT through the official page for questions or other uses.

The pipeline normalizes and filters the text, removes duplicates, scores translation quality, selects by length, and assigns splits. Exports retain identifiers that can link a sentence to the source. The original web content may carry additional rights. The quality filters do not establish anonymity, consent, or permission to republish the text.

Please cite Makoto Morishita, Katsuki Chousa, Jun Suzuki, and Masaaki Nagata (2022). [JParaCrawl v3.0: A Large-scale English-Japanese Parallel Corpus](https://aclanthology.org/2022.lrec-1.721/). LREC, pp. 6704–6710.

## Resources obtained at runtime

| Resource | Purpose | Provider terms |
| --- | --- | --- |
| [fastText lid.176.ftz](https://fasttext.cc/docs/en/language-identification.html) | Language identification | [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/) |
| [Bitextor bicleaner-ai-full-en-ja](https://huggingface.co/bitextor/bicleaner-ai-full-en-ja) | Translation quality scoring | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

These entries describe the model files. Check the [Bicleaner-AI program license](https://github.com/bitextor/bicleaner-ai/blob/master/LICENSE) and the licenses of other dependencies separately when packaging software. Record the versions used. Prefer provider downloads over bundling weights, caches or third-party software.

## Sharing a run

1. Publish the recipe, synthetic fixtures and reviewed aggregate statistics. Remove personal paths, notebook outputs, logs and rare examples from the material you share.
2. Keep TSVs, Parquet, audit samples, row-level JSONL, source positions and checkpoints in access-controlled storage. A list of pair IDs can still link back to the source.
3. Before sharing derived data, review the intended recipients and uses against the NTT terms, underlying rights and privacy risks. Document the source, changes, restrictions and a contact for removal requests. Restrict access if needed. Do not label corpus files as MIT.
4. For downstream speech or model releases, review voice assets, incorporated weights and disclosure risks separately. A successful build or completed manifest records processing status only.
