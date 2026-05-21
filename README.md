# ElementCheck

Complexity-aware element-level fact-checking pipeline. It decomposes LLM responses into fine-grained factual elements, builds an Element Graph, and routes verification through either direct or element-based strategies based on graph topology.

## Pipeline

```
Input (question + response)
  │
  ├── Step 1: Sentence Splitting          → step1_sentences.jsonl
  ├── Step 2: Coreference Resolution      → step2_coref.jsonl
  ├── Step 3: Relation / Element Extraction → step3_relations.jsonl
  ├── Step 4: Evidence Retrieval (Serper / Jina) → step4_evidences.jsonl
  └── Step 5: Complexity-Aware Verification → step5_verification.jsonl
```

Step 5 constructs an Element Graph per sentence and applies complexity-aware verification. If the graph diameter ≤ δ and is connected, the sentence is verified directly; otherwise, element-based verification is applied.

## Project Structure

```
├── src/                  # Core modules
│   ├── workflow.py       # Main pipeline entry point
│   ├── graph_guided_verification.py  # complexity-aware verification
│   ├── graph_analysis.py
│   ├── verification.py / direct_verification.py
│   ├── coreference.py / relation_extraction.py / sentence_sep.py
│   ├── get_evidence_v2.py / serpersearch.py / submodular.py
│   └── API.py / utils.py / get_all_prompt.py
├── prompts/              # LLM prompt templates
├── benchmarks/           # Evaluation datasets
│   ├── fastfact-sent/    # FaStfact-Sent (380 samples)
│   ├── adj/              # Adjective hallucination benchmark
│   └── materials/        # Catalyst / materials science benchmark
├── results/              # Pre-computed ElementCheck outputs
├── vllm_backend/         # BGE-M3 embedding service launcher
├── evaluate.py           # Unified evaluation script
├── run_elementcheck.sh   # Main run script
└── requirements.txt
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the embedding service

```bash
# Requires a GPU with vLLM installed
bash vllm_backend/launch_bge.sh
```

### 3. Run ElementCheck

```bash
# Configure via environment variables or edit run_elementcheck.sh
export API_KEY="your-api-key"
export SERPER_API_KEY="your-serper-key"
export BASE_URL="http://localhost:7777/v1"  # LLM endpoint
export MODEL="gpt-4o-mini"

bash run_elementcheck.sh
```

Or call the workflow directly:

```bash
python src/workflow.py \
    --file benchmarks/fastfact-sent/fastfact-bench_for_eval.jsonl \
    --output_dir results/fastfact-sent/my_run \
    --model gpt-4o-mini \
    --base_url http://localhost:7777/v1 \
    --api_key $API_KEY \
    --serper_api_key $SERPER_API_KEY \
    --use_graph_guided true \
    --diameter_threshold 3
```

### 4. Evaluate

```bash
# Requires the BGE-M3 embedding service running on localhost:8016
python evaluate.py
```

## Benchmarks

| Benchmark | Domain | Samples |
|-----------|--------|---------|
| FaStfact-Sent | General knowledge | 380 (400 total, 20 excluded due to no extractable claims) |
| Adj | Adjective hallucination | 69 |
| Materials | Catalysis / materials science | 160 |

## Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `--model` | `gpt-4o-mini` | LLM model name |
| `--base_url` | `http://localhost:7777/v1` | OpenAI-compatible API endpoint |
| `--use_graph_guided` | `true` | Enable complexity-aware verification |
| `--diameter_threshold` | `3` | Element Graph diameter threshold |
| `--retrieve_mode` | `claim` | Evidence retrieval mode: `claim`, `dual`, `jina` |
| `--resume_from` | — | Resume from a checkpoint step |
