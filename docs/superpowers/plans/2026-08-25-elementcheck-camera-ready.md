# ElementCheck Camera-Ready Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver a lightly revised, experiment-strengthened EMNLP camera-ready paper and a public, citable, reproducible ElementCheck repository.

**Architecture:** Treat the paper source and code repository as two coordinated deliverables sharing one canonical metadata record and one evidence-bounded thesis. Preserve the method and concentrate manuscript changes in experimental controls, statistical evidence, evaluation clarity, related-work positioning, and limitations; make only the minimal code corrections needed for paper/repository consistency.

**Tech Stack:** Python 3, pytest, YAML/CFF, Bash, ACL LaTeX, XeLaTeX/latexmk, Git, GitHub/Overleaf.

---

## File Map

Repository files:

- Create `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/tests/test_public_contract.py`: deterministic checks for routing defaults and label conventions.
- Modify `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/src/graph_guided_verification.py`: canonical diameter default.
- Modify `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/src/workflow.py`: use the canonical diameter default.
- Modify `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/evaluate.py`: map conflicting evidence to NEI and normalize benchmark naming.
- Replace `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/README.md`: public artifact documentation and citation.
- Create `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/LICENSE`: MIT license.
- Create `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/CITATION.cff`: ten-author citation metadata.

Paper files:

- Modify `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/acl_latex.tex`: final mode, ten-author metadata, acknowledgments, and public URL.
- Modify `main/intro.tex`, `main/related.tex`, `main/method.tex`, `main/experiment.tex`, and `main/conclusion.tex`: bounded camera-ready clarifications.
- Modify `appendix/experiment_details.tex` and `appendix/prompt.tex`: rebuttal experiments, statistical details, and router prompt.
- Create `tables/matched_coverage.tex` and `tables/router_comparison.tex`: compact main-text evidence tables.
- Modify `example_paper.bib`: missing reviewer-requested references only.

Workflow files:

- Create `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/*`: required research-refine history, final proposal, and manifest entries.
- Update `/Users/ein/Documents/MyProject/ElementCheck_emnlp/MANIFEST.md`: generated-artifact record.

### Task 1: Freeze the Camera-Ready Research Anchor

**Files:**
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/round-0-initial-proposal.md`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/REFINE_STATE.json`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/MANIFEST.md`

- [ ] **Step 1: Record the immutable anchor**

Use the accepted pipeline as the fixed method: sentence acquisition, element extraction, open-web retrieval, topology routing, direct verification for simple graphs, and element verification plus targeted re-verification for complex graphs.

- [ ] **Step 2: State the revision thesis**

Write that the dominant claim is a sentence-preserving, parameter-free structural routing prior; the supporting contribution is FastFact-Sent. Explicitly make new trainable components, algorithm changes, and new datasets non-goals.

- [ ] **Step 3: Save timestamped state and manifest rows**

Write a timestamped `REFINE_STATE_YYYYMMDD_HHMMSS.json`, copy it to `REFINE_STATE.json`, and append both paths plus the round-0 proposal to `MANIFEST.md`.

### Task 2: Add Failing Public-Contract Tests

**Files:**
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/tests/test_public_contract.py`

- [ ] **Step 1: Write tests for the paper-aligned defaults**

```python
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from graph_guided_verification import DEFAULT_DIAMETER_THRESHOLD, GraphGuidedVerifier
from evaluate import normalize_label_3class


def test_default_diameter_matches_paper():
    assert DEFAULT_DIAMETER_THRESHOLD == 3
    assert GraphGuidedVerifier.__init__.__defaults__[0] == 3


def test_conflicting_evidence_maps_to_nei():
    assert normalize_label_3class("Conflicting Evidence") == "not enough evidence"


def test_readme_uses_canonical_benchmark_name():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "FastFact-Sent" in readme
    assert "FaStfact-Sent" not in readme
```

- [ ] **Step 2: Run tests and confirm the intended failures**

Run: `pytest -q tests/test_public_contract.py`

Expected: collection fails because `DEFAULT_DIAMETER_THRESHOLD` is absent, and the conflict-label assertion would fail against the current evaluator.

### Task 3: Make the Minimal Consistency Fixes

**Files:**
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/src/graph_guided_verification.py`
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/src/workflow.py`
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/evaluate.py`

- [ ] **Step 1: Define and use the canonical routing default**

Add `DEFAULT_DIAMETER_THRESHOLD = 3` beside the verdict constants and use it as the `GraphGuidedVerifier` default. Import it in `workflow.py` and use it as the argparse default.

- [ ] **Step 2: Align conflict handling with the paper**

Remove `"conflicting evidence"` from the Refute aliases in `normalize_label_3class`; allow it to fall through to `"not enough evidence"`.

- [ ] **Step 3: Normalize public benchmark naming**

Replace `FaStfact-Sent` with `FastFact-Sent` in evaluator documentation and display keys without changing file paths.

- [ ] **Step 4: Run the focused tests**

Run: `pytest -q tests/test_public_contract.py`

Expected: `3 passed`.

- [ ] **Step 5: Commit the consistency fix**

```bash
git add tests/test_public_contract.py src/graph_guided_verification.py src/workflow.py evaluate.py
git commit -m "Align public defaults with the paper"
```

### Task 4: Package the Public Repository

**Files:**
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/LICENSE`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/CITATION.cff`
- Replace: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck/README.md`

- [ ] **Step 1: Add the MIT license**

Use the standard MIT text with `Copyright (c) 2026 ElementCheck authors`.

- [ ] **Step 2: Add citation metadata**

Use CFF 1.2.0, the exact paper title, release date `2026-08-25`, repository URL `https://github.com/gudehhh666/elementcheck`, and the canonical OpenReview author order: Xinming Wang, Haoran Du, Yi Chen, Xueqing Chen, Jian Xu, Hong-Ming Yang, Han Hu, Yulong Chen, Xu-Yao Zhang, Cheng-Lin Liu.

- [ ] **Step 3: Rewrite README around reproducibility**

Document the paper thesis, pipeline, installation, environment variables, input JSONL schema, commands, outputs, evaluation service, benchmark provenance, repository sample counts (FastFact-Sent: 400 packaged/380 effective; AdjuvantBench: 69 packaged; CatalystBench: 160), limitations, license split, and manuscript BibTeX.

- [ ] **Step 4: Validate the package**

Run:

```bash
python -m compileall -q src evaluate.py
python src/workflow.py --help
python evaluate.py --help
pytest -q
```

Expected: both help commands exit 0, syntax compilation exits 0, and all tests pass.

- [ ] **Step 5: Scan public text for leaks and stale anonymity**

Run: `git grep -n -I -E '(sk-[A-Za-z0-9_-]{16,}|Bearer [A-Za-z0-9._-]{16,}|anonymous\.4open)'`

Expected: no credential or anonymous-release match.

- [ ] **Step 6: Commit public packaging**

```bash
git add README.md LICENSE CITATION.cff
git commit -m "Prepare the public ElementCheck artifact"
```

### Task 5: Implement the Light Main-Paper Revision

**Files:**
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/acl_latex.tex`
- Modify: `Elementcheck_ACL/main/intro.tex`
- Modify: `Elementcheck_ACL/main/related.tex`
- Modify: `Elementcheck_ACL/main/method.tex`
- Modify: `Elementcheck_ACL/main/experiment.tex`
- Modify: `Elementcheck_ACL/main/conclusion.tex`
- Create: `Elementcheck_ACL/tables/matched_coverage.tex`
- Create: `Elementcheck_ACL/tables/router_comparison.tex`
- Modify: `Elementcheck_ACL/example_paper.bib`

- [ ] **Step 1: Set camera-ready metadata**

Switch ACL mode from `preprint` to `final`; add Xueqing Chen in fourth author position with affiliation 2; preserve the OpenReview author order; normalize `Hong-Ming Yang`; replace the anonymous code URL with the public GitHub URL.

- [ ] **Step 2: Tighten framing without changing the method**

Add the sentence-preserving/router thesis to the introduction and replace backbone-invariance or universal-superiority language with `consistently effective across the evaluated backbones` and matched-setting claims.

- [ ] **Step 3: Strengthen related work**

Add Factcheck-Bench, FactLens, and the claim-decomposition/context-preservation literature. Contrast GraphCheck by input, evidence setting, graph representation, and graph function, without asserting that comparison is impossible.

- [ ] **Step 4: Add two bounded method clarifications**

Give one entity-edge versus dependency-edge example and state that full sentence semantics remain visible to both paths. Add one sentence explaining that internal conflicting evidence is reported as NEI under the VeriScore-compatible evaluation labels.

- [ ] **Step 5: Add compact decisive experiments**

Create a matched-coverage table with 2,468 shared sentences and BAcc-2/BAcc-3, plus a matched-budget router table with graph, entity count, length, random, GPT-4o-mini, and GPT-5 rows. Place concise interpretation in the main text and detailed protocol/significance in the appendix.

- [ ] **Step 6: Add explicit limitations**

State that topology is a coarse structural proxy and that `delta=3` may require recalibration under substantial domain shift.

### Task 6: Add Rebuttal Evidence to the Appendix

**Files:**
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/appendix/experiment_details.tex`
- Modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/appendix/prompt.tex`

- [ ] **Step 1: Add mapping reproducibility**

Report GPT-5.1 versus Qwen3.5-397B-A17B claim agreement `5702/5987 (95.24%)` and sentence agreement `4996/5110 (97.77%)`, explicitly limiting the claim to mapping-stage reproducibility.

- [ ] **Step 2: Add extraction audit and run variability**

Report the 400-pair, two-judge precision audit with both confidence intervals and 91.7% raw agreement. Report the three verification runs as BAcc-2 `0.7150 ± 0.0018` and BAcc-3 `0.5330 ± 0.0037`.

- [ ] **Step 3: Add matched-coverage significance**

Report all four ElementCheck-minus-baseline deltas, Holm p-values, and 95% confidence intervals exactly as in the rebuttal.

- [ ] **Step 4: Add router and retrieval controls**

Document the 37.13% matched element-path budget, the GPT-4o-mini and GPT-5 gates, router tokens, exact gate prompt, and the FastFact Jina-to-Serper control.

- [ ] **Step 5: Add open-verifier compatibility**

Report Qwen3.6-27B and Qwen3.5-35B-A3B with extraction/retrieval fixed to GPT-4o-mini, clearly framing this as verifier compatibility rather than a full end-to-end backbone result.

### Task 7: Run the Research-Refine Review Loop

**Files:**
- Create/modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/round-*-review.md`
- Create/modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/round-*-refinement.md`
- Create/modify: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/score-history.md`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/FINAL_PROPOSAL.md`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/REVIEW_SUMMARY.md`
- Create: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/refine-logs/REFINEMENT_REPORT.md`

- [ ] **Step 1: Send the full anchored revision proposal to GPT-5.6-Sol xhigh**

Require the seven research-refine scores, weighted composite, `CALIBRATION`, `GAP`, drift warning, simplification/modernization opportunities, and verdict.

- [ ] **Step 2: Save the raw response and parse scores**

Preserve the complete reviewer response in a details block and update `REFINE_STATE.json` plus `score-history.md`.

- [ ] **Step 3: Revise only if it sharpens evidence or removes overclaiming**

Reject suggestions that alter the accepted method or add modules. Carry forward the exact Problem Anchor and document the anchor/simplicity checks.

- [ ] **Step 4: Re-evaluate in the same reviewer agent**

Repeat until score at least 9 with READY/no drift or five rounds, then write the final three reports and timestamped fixed-name copies required by the output protocol.

### Task 8: Compile and Visually Verify the Paper

**Files:**
- Modify as required: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/*.tex`
- Output: `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590/Elementcheck_ACL/acl_latex.pdf`

- [ ] **Step 1: Mark the PDF edit operation once**

Run the PDF skill's `mark_artifact_operation_started.mjs --operation-kind edit --expected-output-count 1 --output-format pdf` command before the first PDF-authoring compile.

- [ ] **Step 2: Compile from LaTeX**

Run: `latexmk -xelatex -interaction=nonstopmode -halt-on-error acl_latex.tex`

Expected: exit 0 and a fresh `acl_latex.pdf`.

- [ ] **Step 3: Enforce reference integrity**

Run: `rg -n 'undefined references|Citation .* undefined|There were undefined' acl_latex.log`

Expected: no matches.

- [ ] **Step 4: Render and inspect all pages**

Render every page with `pdftoppm`; inspect contact sheets and full-resolution pages containing the two new tables, author block, appendix transitions, and final page. Fix any clipping, overlap, illegibility, or avoidable blank page and recompile.

- [ ] **Step 5: Commit the paper**

```bash
git add Elementcheck_ACL
git commit -m "Prepare the ElementCheck camera-ready paper"
```

### Task 9: Final Verification and Remote Delivery

**Files:**
- Verify both Git repositories and the final PDF.

- [ ] **Step 1: Run the complete repository verification**

Run syntax compilation, CLI smoke tests, pytest, CFF parse, tracked-secret scan, and `git diff --check`.

- [ ] **Step 2: Run the complete paper verification**

Confirm the final PDF metadata/page count, ten authors, Xueqing Chen affiliation 2, public GitHub URL, no anonymous submission marker, no unresolved citation, and visually clean pages.

- [ ] **Step 3: Push the code repository**

Run: `git push origin master` in `/Users/ein/Documents/MyProject/ElementCheck_emnlp/elementcheck`.

Expected: `master` advances to the local camera-ready artifact commit.

- [ ] **Step 4: Make GitHub public and verify externally**

Use authenticated GitHub CLI if repaired; otherwise use the existing logged-in browser session. Verify an unauthenticated request to `https://github.com/gudehhh666/elementcheck` succeeds.

- [ ] **Step 5: Push the Overleaf repository**

Run: `git push origin main` in `/Users/ein/Documents/MyProject/ElementCheck_emnlp/6a09a1280cb322f42760b590`.

Expected: Overleaf `main` advances to the camera-ready commit.

- [ ] **Step 6: Report exact delivery state**

Provide both commit hashes, both remote push outcomes, GitHub visibility, final PDF link, research-refine score/verdict, and any residual non-blocking warning.
