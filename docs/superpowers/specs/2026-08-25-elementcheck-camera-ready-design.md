# ElementCheck Camera-Ready Delivery Design

## Objective

Deliver the EMNLP camera-ready paper and a public, citable, reproducible ElementCheck repository while preserving the accepted method. The revision should strengthen empirical support and reviewer-facing clarity without changing the algorithmic contribution.

## Fixed Decisions

- Use the OpenReview title and ten-author order as the canonical metadata.
- Add Xueqing Chen with affiliation 2 (Zhongguancun Academy).
- License original repository code under MIT.
- Do not blanket-relicense third-party or derived datasets; document their upstream sources and licenses separately.
- Keep the existing paper structure and method pipeline.
- Make only light method edits: definitions, scope, examples, evaluation conventions, and limitations.
- Concentrate new content in the experimental results and appendix.
- Complete both repositories before the author's next review.

## Paper Revision

### Core Thesis

Element Graph is a sentence-preserving, parameter-free, low-cost routing signal. It does not replace sentence semantics: the full coreference-resolved sentence remains visible to both verification paths, while entity-pair topology decides when element-level refinement is warranted.

### Main-Text Changes

1. Introduction and related work
   - Clarify the sentence-preserving motivation.
   - Position check-worthiness as an operational stage rather than a new task.
   - Add and accurately contrast Factcheck-Bench, FactLens, A Closer Look at Claim Decomposition, and GraphCheck.
   - Describe FastFact-Sent as a sentence-level remapping of FastFact-Bench at first mention.

2. Method (light edits only)
   - Keep all modules, formulas, thresholds, and inference order unchanged.
   - Add a concrete distinction between an element edge and a syntactic dependency.
   - State explicitly that topology is only a structural proxy/router and the full sentence preserves negation, quantities, modality, attribution, and scope.
   - Clarify how conflicting evidence is handled internally and mapped to NEI for the reported three-class protocol.

3. Experiments and results
   - Add the coverage-controlled comparison on the 2,468 jointly covered sentences, including paired-bootstrap results.
   - Add the matched element-path-budget router comparison against entity count, sentence length, random routing, GPT-4o-mini gating, and GPT-5 gating.
   - Clarify that SAFE and VeriFastScore are fixed-configuration references, while the cross-backbone claim is supported by VeriScore and FastFact comparisons.
   - Clarify the common sentence-level scoring unit, aggregation rule, matching threshold, and non-identical baseline retrieval procedures.
   - Replace overclaims about backbone invariance or universal superiority with evidence-bounded language.

4. Limitations
   - State that a fixed diameter threshold may need recalibration under substantial domain shift.
   - State that graph topology is not a complete semantic complexity representation.

### Appendix Additions

- Cross-model FastFact-Sent mapping reproducibility.
- Element-extraction precision audit and judge agreement.
- Three-run verification variability.
- Full matched-coverage and Holm-corrected paired-bootstrap details.
- Full matched-budget router setup, gate models, token costs, and gate prompt.
- Retrieval-backend control.
- Mid-size open verifier compatibility.
- Timely main-text pointers to these details.

## Repository Revision

- Align public terminology, dataset names, sample counts, and defaults with the paper.
- Change the workflow default diameter threshold from 2 to 3.
- Expand the README with overview, installation, input/output schemas, reproducibility commands, benchmark provenance, expected costs, limitations, and paper citation.
- Add MIT `LICENSE` and `CITATION.cff` with the canonical ten-author metadata.
- Add a BibTeX citation for the camera-ready manuscript without inventing a DOI or Anthology identifier.
- Document that datasets retain upstream licenses and provenance.
- Remove anonymous-release links and replace them with the public GitHub URL.
- Check for committed secrets and misleading commands.

## Validation

### Paper

- Compile the ACL final-mode PDF from a clean build.
- Require no undefined citations/references or LaTeX errors.
- Check author order, affiliations, title, public repository URL, and non-anonymous formatting.
- Inspect all rendered pages for clipping, overlap, illegible tables, and excessive blank space.
- Check numerical claims against the rebuttal text and all newly added tables.

### Repository

- Run Python syntax compilation and CLI help smoke tests.
- Run targeted tests for the routing default and evaluation label aggregation.
- Validate `CITATION.cff` syntax and README paths/commands.
- Scan tracked text files for credentials and anonymous-release remnants.
- Confirm a clean Git state after commits.

## Delivery

- Commit the code/repository changes to `elementcheck` and push `master` to GitHub.
- Change `gudehhh666/elementcheck` visibility to public and verify it from an unauthenticated endpoint.
- Commit the paper changes to the Overleaf repository and push `main`.
- Report commit hashes, remote state, public URL, compiled PDF, and any residual warnings.

## Scope Guardrails

- Do not redesign the method, add trainable modules, or change the accepted inference pipeline.
- Do not fabricate results, licenses, DOI/Anthology metadata, or author information.
- Do not claim retrieval-matched causal superiority from end-to-end comparisons.
- Do not treat same-family automated review as independent scientific validation.
