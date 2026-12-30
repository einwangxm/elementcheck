# ElementCheck

Official implementation of **ElementCheck: Complexity-Aware Long-Form Text Factuality Evaluation via Sentence Elements** ([Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.868/)).

ElementCheck preserves each check-worthy sentence as the semantic verification unit. It extracts unlabeled, relation-schema-free entity pairs as *sentence elements*, organizes them into an Element Graph, and uses graph topology as a non-learned routing signal:

- connected graphs with diameter `<= delta` use direct sentence verification;
- disconnected or larger-diameter graphs use element-level verification and targeted re-verification.

The full coreference-resolved sentence remains visible to both paths. The graph decides verification granularity; it does not replace sentence semantics. Once the graph has been extracted, its deterministic routing decision requires no additional model tokens; graph extraction itself is included in system cost.

Repository: <https://github.com/einwangxm/elementcheck>

<p align="center">
  <img src="assets/figures/elementcheck-overview.png" alt="ElementCheck preserves sentence context and uses entity-pair elements for verification" width="900">
</p>

*ElementCheck retains the full sentence as the verification unit while using sentence-level entity pairs as structural anchors.*

## Pipeline

```text
question + long-form response
  -> 1. sentence acquisition             step1_sentences.jsonl
  -> 2. coreference resolution           step2_coref.jsonl
  -> 3. sentence-element extraction      step3_relations.jsonl
  -> 4. open-web evidence retrieval      step4_evidences.jsonl
  -> 5. complexity-aware verification    step5_verification.jsonl
```

A successful Step 5 call returns one sentence-level verdict from `supported`, `refuted`, or `not_enough_evidence`. Conflicting evidence is retained internally for evidence handling and maps to `not_enough_evidence` in the reported three-class evaluation protocol.

In Algorithm 1 the element path exits on a refutation. The paper leaves `GroupSubgraphs` unspecified. This implementation groups unresolved pairs into connected components using shared entities and uses the full graph for neighboring context. Each component gets a separate refined claim and search. An empty search leaves that component unresolved. The new `reverify_info.groups` array records the individual outcomes. The older [d0f80fb](https://github.com/einwangxm/elementcheck/tree/d0f80fb) implementation combined all unresolved elements into one claim. The archived outputs retain their original format.

## Key Results

<p align="center">
  <img src="assets/figures/coverage-accuracy.png" alt="Coverage and balanced-accuracy comparison across factuality evaluators" width="820">
</p>

*ElementCheck's coverage--accuracy behavior across evaluated verifier backbones and comparison systems.*

<p align="center">
  <img src="assets/figures/reverify-ablation.png" alt="Evidence and Re-Verify ablation by sentence complexity" width="760">
</p>

*Evidence and Re-Verify ablations show that additional verification is most useful for structurally complex sentences.*

## Installation

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

ElementCheck uses:

- an OpenAI-compatible chat-completions endpoint for extraction and verification;
- Serper for open-web search;
- a local OpenAI-compatible BGE-M3 endpoint for claim matching or optional semantic alignment.

## Input Format

The workflow reads JSONL. Each line must contain a question and a long-form response:

```json
{"id": "example-1", "question": "Who developed the theory?", "response": "The long-form answer to verify."}
```

`answer` or `text` may be used instead of `response`. Records missing either `question` or response text are skipped with a warning.

## Quick Start

### 1. Configure services

```bash
export OPENAI_API_KEY="your-api-key"
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
export SERPER_API_KEY="your-serper-key"
export MODEL="gpt-4o-mini"
```

The launcher reads these variables. `API_KEY` and `BASE_URL` take precedence when set. `INPUT_FILE` and `OUTPUT_DIR` override the input and output paths. New runs go under `runs/` to preserve the released predictions in `results/`.

### 2. Run ElementCheck

```bash
bash run_elementcheck.sh
```

Or invoke the workflow directly:

```bash
python src/workflow.py \
  --file benchmarks/fastfact-sent/fastfact-bench_for_eval.jsonl \
  --output_dir runs/fastfact-sent/element_graph_guided_gpt-4o-mini \
  --model gpt-4o-mini \
  --base_url "$OPENAI_BASE_URL" \
  --api_key "$OPENAI_API_KEY" \
  --serper_api_key "$SERPER_API_KEY" \
  --retrieve_mode claim \
  --num_results 10 \
  --use_graph_guided true \
  --diameter_threshold 3
```

The default `delta=3` is the operating point used in the paper. It may require recalibration under substantial domain shift.

### 3. Evaluate predictions

Run these commands from the repository root. The first two use the packaged files offline. The last evaluates the new run above.

```bash
python evaluate.py --counts-only
python evaluate.py
python evaluate.py --dataset FastFact-Sent --predictions "runs/fastfact-sent/element_graph_guided_${MODEL}/step5_verification.jsonl"
```

The scored unit in Section 4 and Appendix A.4 is a labeled source sentence. The evaluator pairs rows by the workflow's normalized question and trimmed response. It consumes repeated rows in file order. Unpaired ground-truth rows stay in the coverage denominator. Errors, timeouts and missing verdicts contribute no coverage. A model verdict of conflicting evidence maps to NEI.

- **Direct alignment** is the default for sentence outputs. It matches `source_sentence` when supplied, otherwise `sentence`, by whitespace-normalized text and occurrence within the response. Coreference resolution can change sentence text. The archives lack a complete source-sentence index, so this conservative check can miss rewritten sentences.
- **Semantic alignment** uses BGE-M3 to map a claim to its most similar source sentence at cosine similarity ≥ 0.85. Multiple verdicts on a sentence are aggregated in the order Refute, NEI, Support. The claim extractors use this rule. For a separate check of rewritten sentence outputs, add `--semantic`.
- **Historical comparison** with `--legacy` uses the previous response-only dictionary intersection and semantic alignment. This collapses duplicates and omits missing responses. Compare denominators offline with `python evaluate.py --legacy --counts-only`.

BAcc-2 merges Refute and NEI. BAcc-3 keeps the classes separate. Both use covered sentences. Overall is coverage × BAcc-2 for the selected file. The script reports fractions. These file-level scores do not reconstruct the paper's full multi-backbone evaluation.

For either semantic mode, start the embedding service on a CUDA machine with vLLM, then run the evaluator in another terminal.

```bash
bash vllm_backend/launch_bge.sh
python evaluate.py --semantic --embedding_url http://localhost:8016/v1/embeddings --threshold 0.85
```

## Configuration

| Option | Default | Description |
|---|---:|---|
| `--model` | `gpt-4o-mini` | Chat model exposed by the configured endpoint |
| `--base_url` | `http://localhost:7777/v1` | OpenAI-compatible endpoint |
| `--retrieve_mode` | `claim` | Retrieval mode: `claim`, `dual`, or `jina` |
| `--num_results` | `10` | Serper results per query |
| `--use_graph_guided` | `true` | Enable complexity-aware routing |
| `--diameter_threshold` | `3` | Element Graph diameter threshold (`delta`) |
| `--max_workers` | `20` | Maximum concurrent workers |
| `--resume_from` | `step1_sentences` | Resume from a saved workflow stage |

Run `python src/workflow.py --help` for the complete interface.

## Packaged Benchmarks and Results

The following counts come from `python evaluate.py --counts-only`. A labeled row contains at least one source sentence with a ground-truth label.

| Benchmark | Rows | Labeled rows | Labeled sentences | Step 5 verdicts | Packaged verifier |
|---|---:|---:|---:|---:|---|
| FastFact-Sent | 400 | 371 | 4,654 | 6,913 | GPT-4o-mini |
| AdjuvantBench | 69 | 66 | 203 | 191 | Gemini-2.5-Flash |
| CatalystBench | 160 | 160 | 789 | 596 | Gemini-2.5-Flash |

**FastFact-Sent release differences.** Table 9 reports 380 valid samples and 5,020 sentences (4,098 Support, 309 Refute, 613 NEI). The packaged `sentence_labels_3class.jsonl` has 3,715 Support, 372 Refute and 567 NEI labels. It contains 7,501 entries in `claims_lst` and 6,173 nested claim entries. Table 9 lists 6,953 raw and 5,908 valid claims. The exact filtering and alignment snapshot for Table 9 is unavailable here.

The 400 ground-truth rows contain 392 distinct question/response keys. Eight repeated occurrences lack a second prediction and eight prediction rows have no matching ground truth. The historical intersection scores 4,510 labeled sentences. The current denominator is 4,654, including the 144 sentences in the unmatched rows. The archived FastFact-Sent Step 5 output has 4,346 direct and 2,567 element-based verdicts. Its connected diameter ≥ 6 bin contains 22 graphs, compared with 23 in Table 22. The release preserves the original labels and outputs. The offline tests reconstruct all 7,700 packaged graphs and check each diameter, connectivity flag and routing decision.

FastFact-Sent is derived from FastFact-Bench by mapping its human-annotated claims back to source sentences. AdjuvantBench and CatalystBench originate from their respective ICLR 2026 benchmark releases:

- [FaStFact: Faster, Stronger Long-Form Factuality Evaluations in LLMs](https://aclanthology.org/2025.findings-emnlp.1295/)
- [An Open-Ended Benchmark and Formal Framework for Adjuvant Research with MLLM](https://openreview.net/forum?id=moeOrHkDg2)
- [CatalystBench: A Comprehensive Multi-Task Benchmark for Advancing Language Models in Catalysis Science](https://openreview.net/forum?id=tCFYwPdmT4)

## Reproducing the Public Checks

```bash
python -m compileall -q src evaluate.py
python -m pip install pytest pyyaml
python -m pytest -q
```

Full end-to-end reproduction additionally incurs model and web-search costs. The paper reports model calls and token usage; local runs may vary with endpoint version, retrieval results, and provider behavior.

## Limitations

- Element extraction and sentence acquisition depend on the configured model.
- Graph topology is a coarse structural proxy; it does not explicitly encode negation, quantities, modality, or attribution. These cues remain in the full sentence passed to the verifier.
- The fixed diameter threshold is validated for the evaluated setting and may need recalibration on substantially shifted domains.
- Open-web evidence is time-varying and can introduce irrelevant or conflicting context.

## License and Data Terms

Original source code in this repository is released under the [MIT License](LICENSE).

The MIT License does **not** relicense benchmark data, model outputs derived from third-party benchmarks, or third-party dependencies. Those artifacts retain their upstream terms. Consult the original FastFact-Bench, AdjuvantBench, and CatalystBench releases before redistribution or commercial use.

The figures under [`assets/figures/`](assets/figures/) are unchanged author-provided manuscript assets included for documentation and research communication; see their [provenance note](assets/figures/README.md).

## Citation

See [the published paper](https://aclanthology.org/2026.findings-emnlp.868/) and [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{wang-etal-2026-elementcheck,
  title     = {{ElementCheck}: Complexity-Aware Long-Form Text Factuality Evaluation via Sentence Elements},
  author    = {Wang, Xinming and Du, Haoran and Chen, Yi and Chen, Xueqing and Xu, Jian and Yang, Hong-Ming and Hu, Han and Chen, Yulong and Liu, Cheng-Lin and Zhang, Xu-Yao},
  booktitle = {Findings of the Association for Computational Linguistics: EMNLP 2026},
  year      = {2026},
  pages     = {18336--18363},
  doi       = {10.18653/2026.findings-emnlp.868},
  url       = {https://aclanthology.org/2026.findings-emnlp.868/}
}
```
