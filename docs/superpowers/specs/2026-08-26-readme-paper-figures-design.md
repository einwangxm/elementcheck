# ElementCheck README Paper Figures Design

## Goal

Add a compact, publication-aligned visual summary to the public ElementCheck repository by reusing three unchanged figures from the camera-ready paper. The README should explain the method first, then show the principal accuracy--coverage result and the Re-Verify ablation without becoming a full paper mirror.

## Selected Figure Set

The user selected design A:

1. Method overview: `elementcheck_figure.png`.
2. Accuracy--coverage result: `main_coverage.png`.
3. Evidence and Re-Verify ablation: `evidence.png`.

The assets will be copied byte-for-byte from `Elementcheck_ACL/figures/`; no values, labels, colors, or cropping will be changed.

## Repository Layout

The public repository will use descriptive filenames:

```text
assets/figures/
  elementcheck-overview.png
  coverage-accuracy.png
  reverify-ablation.png
  README.md
```

`assets/figures/README.md` will record the source filename, paper role, and the fact that the images are copied from the camera-ready manuscript. The generated `.superpowers/` brainstorming directory will be excluded from Git.

## README Placement

- Place the method overview immediately after the opening description and repository URL so visitors understand the core contrast before installation details.
- Add a short `Key Results` section after `Pipeline` containing the accuracy--coverage and Re-Verify figures.
- Use repository-relative Markdown image links so the images render on GitHub and in local Markdown viewers.
- Give each image a concise caption that states what is shown without adding numerical claims beyond those already visible in the paper figures.
- Keep the existing installation, usage, benchmark, license, and citation sections unchanged except for the new figure provenance note.

## Licensing and Provenance

The existing MIT license continues to cover the repository's original source code. The README and `assets/figures/README.md` will state that the three paper figures are author-provided manuscript assets included for documentation and research communication; their inclusion does not relicense benchmark data or third-party materials.

## Validation

Before committing and pushing:

1. Verify all three PNG files exist, are non-empty, and can be decoded.
2. Verify every README image target resolves to a tracked file.
3. Run `git diff --check` and the existing six-test public contract suite.
4. Re-run current-tree and full-history credential scans for API keys, access tokens, bearer tokens, and credential-like filenames.
5. Push the new commit to `origin/master`, then retry the GitHub Private-to-Public transition and verify the public repository page without relying solely on the settings form.

## Non-Goals

- Do not regenerate, restyle, crop, or annotate the paper figures.
- Do not add every appendix analysis figure.
- Do not change method code, evaluation outputs, or paper source as part of this repository presentation update.
