---
name: babeldoc-contribute
description: Use when filing a BabelDOC bug report or issue, optionally creating a shareable minimal PDF subset, or preparing a PoC patch or pull request for upstream funstory-ai/BabelDOC.
---

# Contributing to BabelDOC (Issues, Subsets, and PoC PRs)

Contributions follow a **smooth, continuous gradient** — enter at whatever depth matches what you have and stop whenever you want. Both hand-written and AI-assisted contributions are welcome, with no AI disclosure required.

## 1. Minimum Useful Report (and Optional Add-ons)

- **Minimum input to open an issue**:
  1. The original PDF (or public URL / arXiv link / DOI) — if the PDF cannot be shared publicly, describe the page structure or attach screenshots and note the sharing limit,
  2. Page number(s) (1-based),
  3. What looks wrong on that page (one sentence or a screenshot is enough).
- **Everything else is optional**:
  - Rendered output PDF or before/after screenshot, BabelDOC version / flags / `ocr_mode` / frontend used.
  - Local reproduction, stage-artifact findings, or root-cause analysis (if you want to dig in, load `.agents/skills/babeldoc-troubleshoot/SKILL.md`).
  - A focused PoC patch or PR.
- **Do not self-gate on unnecessary prerequisites**:
  - You do not need to install Rust, build from source, subset the PDF, or reproduce via the BabelDOC CLI before filing an issue.
  - Core PDF translation defects spotted through downstream apps (`PDFMathTranslate-next`, Zotero plugins, etc.) belong directly in `funstory-ai/BabelDOC`; only pure UI, deployment, account, or plugin-wrapper issues belong in that frontend's tracker.

## 2. Optional: Crafting a Shareable PDF Subset (Only When Needed)

Use this **only** when the original PDF cannot be shared as-is (too large, or pages outside the failing page contain private material). For local debugging alone, prefer `--pages N` so the original PDF stays untouched.

- **Why subsetting breaks reproduction**: Extracting pages with PyMuPDF (`insert_pdf`) or `qpdf` rewrites xrefs, object streams, shared font resources, cross-page `available_fonts` state, split-part boundaries, and document-level scan ratios (`DetectScannedFile` `>=80%` threshold). A subset can quietly erase the original bug or manufacture a different one.
- **Hard rules if you create a subset**:
  1. **Re-run the same BabelDOC version and flags on the subset and verify the exact same symptom still reproduces.**
  2. **If the symptom disappears, stop** — never submit a non-reproducing subset. Explain the reproduction constraint (e.g., only reproduces on the full multi-page document or under split mode) and share screenshots or safe structural notes instead.
  3. **Never treat page selection as redaction or anonymization**: Shared PDF object pools, metadata, embedded fonts, Form XObjects, and incremental updates can retain content from removed pages or document authors. Verify confidentiality separately before publishing any derived PDF.

## 3. Preparing a PoC Patch or Pull Request

- **What lands most smoothly**: Narrow, well-scoped fixes paired with a reproducible PDF and before/after visual comparison (e.g., tightening a formula heuristic, fixing a parser/writer bug or handle leak). Open an issue first before investing in large changes to parsing, layout, or translation behavior.
- **Out-of-scope surfaces**:
  - Maintainer-only surfaces — the bundled `babeldoc` CLI, built-in `openai`-compatible connectors, and `rpc_doclayout*` layout backends — carry no external compatibility guarantee and do not accept community issues or PRs.
  - Prompt-only changes, end-user GUI features, and new layout accelerator backends outside `onnxruntime` (custom layout models can be passed at runtime via `TranslationConfig.doc_layout_model`) are also out of scope (see `docs/CONTRIBUTING.md`).
- **Verification realities (no `tests/` directory in the public repo)**:
  - Public CI (`Checks`, plus the PR Ruff lint and CodeQL workflows) only runs `uv run ruff check .`, `uv build`, `uv run python -m compileall babeldoc`, `babeldoc --help`, a parser-only smoke test (`--only-parse-generate-pdf`), and static CodeQL analysis — none of these run an end-to-end translation regression suite.
  - State honestly what you actually verified (e.g., visual before/after comparison on the target PDF pages, `ruff check .`, `uv build`) and what remains uncovered — never check off or claim a full regression suite that does not exist here.
- **Two-repo absorption, credit, and contributor rewards**:
  - Active development happens in a private repository and syncs to `funstory-ai/BabelDOC` on release. Accepted fixes and PoCs are commonly ported, adapted, or re-implemented against the latest internal architecture rather than merged directly on GitHub.
  - Adopted contributions are credited in release commit `Co-authored-by:` trailers and release notes. Valuable PoCs recognized by maintainers — including unmerged PRs — qualify for the contributor reward program (see `docs/CONTRIBUTOR_REWARD.md`).

## 4. Hard Boundaries

- **Never post private, customer, or non-public copyrighted PDFs to public GitHub Issues or PRs** (nor screenshots exposing sensitive customer content).
- **Never upload full `--capture-stages` or `--debug` archives** to GitHub; they can be gigabytes and expose entire document payloads. Attach only concise findings or tiny relevant excerpts.

For local reproduction and stage-by-stage diagnosis, load `.agents/skills/babeldoc-troubleshoot/SKILL.md`. For source build setup, see `docs/DEVELOPMENT.md`.
