# ElementCheck

Official implementation of **ElementCheck: Complexity-Aware Long-Form Text Factuality Evaluation via Sentence Elements** (EMNLP 2026).

ElementCheck preserves each check-worthy sentence as the semantic verification unit. It extracts unlabeled, relation-schema-free entity pairs as *sentence elements*, organizes them into an Element Graph, and uses graph topology as a non-learned routing signal:

- connected graphs with diameter `<= delta` use direct sentence verification;
- disconnected or larger-diameter graphs use element-level verification and targeted re-verification.

The full coreference-resolved sentence remains visible to both paths. The graph decides verification granularity; it does not replace sentence semantics. Once the graph has been extracted, its deterministic routing decision requires no additional model tokens; graph extraction itself is included in system cost.

Repository: <https://github.com/gudehhh666/elementcheck>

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

Step 5 returns one sentence-level verdict: `supported`, `refuted`, or `not_enough_evidence`. Conflicting evidence is retained internally for evidence handling and maps to `not_enough_evidence` in the reported three-class evaluation protocol.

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
- a local OpenAI-compatible BGE-M3 embedding endpoint for evaluation.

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

The shell launcher also accepts `API_KEY` and `BASE_URL` for compatibility with the supplied script.

### 2. Run ElementCheck

```bash
bash run_elementcheck.sh
```

Or invoke the workflow directly:

```bash
python src/workflow.py \
  --file benchmarks/fastfact-sent/fastfact-bench_for_eval.jsonl \
  --output_dir results/fastfact-sent/element_graph_guided_gpt-4o-mini \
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

Start the BGE-M3 embedding service on port 8016 (a CUDA-capable machine and vLLM are required):

```bash
bash vllm_backend/launch_bge.sh
```

Then run:

```bash
python evaluate.py --embedding_url http://localhost:8016/v1/embeddings --threshold 0.85
```

The evaluator reports sentence-level coverage, binary balanced accuracy (BAcc-2), and Support/Refute/NEI balanced accuracy (BAcc-3). Prediction units from claim-based baselines are mapped to the common source-sentence unit with BGE-M3 at the configured threshold.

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

| Directory | Paper benchmark | Packaged responses | Notes |
|---|---|---:|---|
| `benchmarks/fastfact-sent/` | FastFact-Sent | 400 | 380 effective responses; 20 contain no extractable claims |
| `benchmarks/adj/` | AdjuvantBench | 69 | Adjuvant-research subset used by this release |
| `benchmarks/materials/` | CatalystBench | 160 | Expert-verified catalysis/materials subset |

The repository also includes the corresponding ElementCheck intermediate outputs under `results/`, so the public artifact can be inspected without repeating paid LLM and web-search calls.

FastFact-Sent is derived from FastFact-Bench by mapping its human-annotated claims back to source sentences. AdjuvantBench and CatalystBench originate from their respective ICLR 2026 benchmark releases:

- [FaStFact: Faster, Stronger Long-Form Factuality Evaluations in LLMs](https://aclanthology.org/2025.findings-emnlp.1295/)
- [An Open-Ended Benchmark and Formal Framework for Adjuvant Research with MLLM](https://openreview.net/forum?id=moeOrHkDg2)
- [CatalystBench: A Comprehensive Multi-Task Benchmark for Advancing Language Models in Catalysis Science](https://openreview.net/forum?id=tCFYwPdmT4)

## Reproducing the Public Checks

```bash
python -m compileall -q src evaluate.py
pytest -q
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

GitHub can read the complete metadata from [`CITATION.cff`](CITATION.cff). Until an ACL Anthology record is available, cite the camera-ready paper as:

```bibtex
@inproceedings{wang-etal-2026-elementcheck,
  title     = {ElementCheck: Complexity-Aware Long-Form Text Factuality Evaluation via Sentence Elements},
  author    = {Wang, Xinming and Du, Haoran and Chen, Yi and Chen, Xueqing and Xu, Jian and Yang, Hong-Ming and Hu, Han and Chen, Yulong and Zhang, Xu-Yao and Liu, Cheng-Lin},
  booktitle = {Proceedings of the 2026 Conference on Empirical Methods in Natural Language Processing},
  year      = {2026},
  url       = {https://github.com/gudehhh666/elementcheck}
}
```
