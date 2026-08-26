# README Paper Figures Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add three unchanged camera-ready paper figures to the ElementCheck public repository and present them clearly in the README.

**Architecture:** Store publication assets under a dedicated `assets/figures/` directory, with a provenance file that separates figure terms from the repository's source-code license. Reference the assets through repository-relative Markdown links in two focused README locations: the method overview near the top and the experimental figures in a `Key Results` section.

**Tech Stack:** Markdown, PNG assets, Git, pytest, Python image decoding through Pillow.

---

### Task 1: Import the selected publication assets

**Files:**
- Create: `assets/figures/elementcheck-overview.png`
- Create: `assets/figures/coverage-accuracy.png`
- Create: `assets/figures/reverify-ablation.png`
- Create: `assets/figures/README.md`
- Modify: `.gitignore`

- [ ] **Step 1: Exclude the visual-companion workspace**

Add this line to `.gitignore`:

```gitignore
.superpowers/
```

- [ ] **Step 2: Copy the exact paper images**

Run from the code repository root:

```bash
mkdir -p assets/figures
cp ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/elementcheck_figure.png assets/figures/elementcheck-overview.png
cp ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/main_coverage.png assets/figures/coverage-accuracy.png
cp ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/evidence.png assets/figures/reverify-ablation.png
```

- [ ] **Step 3: Record exact provenance**

Create `assets/figures/README.md` with:

```markdown
# Paper Figure Assets

These images are copied unchanged from the camera-ready manuscript *ElementCheck: Complexity-Aware Long-Form Text Factuality Evaluation via Sentence Elements*.

| Repository asset | Manuscript source | Role |
|---|---|---|
| `elementcheck-overview.png` | `figures/elementcheck_figure.png` | Method motivation and contrast with claim decomposition |
| `coverage-accuracy.png` | `figures/main_coverage.png` | Coverage and balanced-accuracy comparison |
| `reverify-ablation.png` | `figures/evidence.png` | Evidence and Re-Verify ablation by sentence complexity |

The repository's MIT License applies to original source code. These author-provided manuscript figures are included for documentation and research communication; their inclusion does not relicense benchmark data or third-party materials.
```

- [ ] **Step 4: Verify byte identity and image decoding**

Run:

```bash
cmp assets/figures/elementcheck-overview.png ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/elementcheck_figure.png
cmp assets/figures/coverage-accuracy.png ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/main_coverage.png
cmp assets/figures/reverify-ablation.png ../6a09a1280cb322f42760b590/Elementcheck_ACL/figures/evidence.png
./.venv/bin/python -c 'from PIL import Image; from pathlib import Path; files=list(Path("assets/figures").glob("*.png")); assert len(files)==3; [Image.open(p).verify() for p in files]; print("3/3 PNG assets decode successfully")'
```

Expected: all `cmp` commands exit 0 and Python prints `3/3 PNG assets decode successfully`.

### Task 2: Integrate the figures into the README

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add the method overview after the repository URL**

Insert:

```markdown
<p align="center">
  <img src="assets/figures/elementcheck-overview.png" alt="ElementCheck preserves sentence context and uses entity-pair elements for verification" width="900">
</p>

*ElementCheck retains the full sentence as the verification unit while using sentence-level entity pairs as structural anchors.*
```

- [ ] **Step 2: Add the experimental figures after Pipeline**

Insert before `## Installation`:

```markdown
## Key Results

<p align="center">
  <img src="assets/figures/coverage-accuracy.png" alt="Coverage and balanced-accuracy comparison across factuality evaluators" width="820">
</p>

*ElementCheck's coverage--accuracy behavior across evaluated verifier backbones and comparison systems.*

<p align="center">
  <img src="assets/figures/reverify-ablation.png" alt="Evidence and Re-Verify ablation by sentence complexity" width="760">
</p>

*Evidence and Re-Verify ablations show that additional verification is most useful for structurally complex sentences.*
```

- [ ] **Step 3: Add the figure provenance note under License and Data Terms**

Append this sentence after the existing data-terms paragraph:

```markdown
The figures under [`assets/figures/`](assets/figures/) are unchanged author-provided manuscript assets included for documentation and research communication; see their [provenance note](assets/figures/README.md).
```

- [ ] **Step 4: Verify all README image targets exist**

Run:

```bash
./.venv/bin/python -c 'import re; from pathlib import Path; text=Path("README.md").read_text(); targets=re.findall(r"<img src=\"([^\"]+)\"", text); missing=[p for p in targets if not Path(p).is_file()]; assert len(targets)==3 and not missing, (targets, missing); print("README image links: 3/3 resolved")'
```

Expected: `README image links: 3/3 resolved`.

### Task 3: Validate, commit, push, and publish

**Files:**
- Verify: `README.md`
- Verify: `assets/figures/*`
- Verify: repository history and remote state

- [ ] **Step 1: Run repository checks**

Run:

```bash
git diff --check
./.venv/bin/python -m pytest -q
PYTHONPYCACHEPREFIX=/private/tmp/elementcheck-pycache ./.venv/bin/python -m compileall -q src tests
```

Expected: clean diff, `6 passed`, and compileall exit 0.

- [ ] **Step 2: Scan current content and Git history for credentials**

Use the precise credential expressions already used for the public release: OpenAI/Anthropic keys, Google API keys, GitHub tokens, AWS access keys, and long Bearer credentials. Report filenames only if matches exist; expected result is zero matched files in the current tree and history.

- [ ] **Step 3: Commit the README presentation update**

Run:

```bash
git add .gitignore README.md assets/figures
git commit -m "Add paper figures to the public README"
```

Expected: one commit containing the three PNGs, provenance note, README placement, and `.superpowers/` ignore rule.

- [ ] **Step 4: Push the implementation commits**

Run:

```bash
git push origin master
```

Expected: `origin/master` advances to the new implementation commit.

- [ ] **Step 5: Make the repository public and verify it independently**

Use the authenticated GitHub settings page to change `gudehhh666/elementcheck` from Private to Public. Complete GitHub sudo-mode authentication when prompted, then verify both the settings status and an unauthenticated request to `https://github.com/gudehhh666/elementcheck`.

Expected: settings state says Public and the unauthenticated repository page is reachable.
