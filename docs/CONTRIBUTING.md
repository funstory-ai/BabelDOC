# Contributing to BabelDOC

> **Language**: **English** | [简体中文](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CONTRIBUTING.zh.md)

BabelDOC is an open-source PDF translation engine developed in a maintainer-led model. You can contribute at whatever depth fits your time — from sharing a single PDF page that broke, to narrowing down a root cause, to opening a small fix or proof-of-concept (PoC) pull request.

Both human-written and AI-assisted contributions are welcome, and you do not need to disclose whether AI was used.

## Report a PDF engine bug with just the PDF, page number, and symptom

If a translated PDF has missing text, broken formulas, garbled copied characters, overlapping layout, or a crash, you can open a bug report directly in [Issues](https://github.com/funstory-ai/BabelDOC/issues/new?template=bug_report.yaml) (or open a blank issue if the form does not fit). Core PDF engine issues are welcome here regardless of which frontend or service produced the PDF — including Immersive Translate, [PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next), Zotero plugins, or direct Python usage.

- **Minimum useful report**: Attach the original PDF (or share a public link such as arXiv), specify which page number(s) show the issue, and briefly describe what looks wrong. You do not need to install Rust, reproduce the problem through the `babeldoc` CLI, or guess which internal stage failed.
- **Helpful optional additions**: Screenshots, translated output PDFs, non-default options, logs, or a narrower diagnosis are all welcome if you already have them. If the original PDF cannot be shared publicly, describe the page structure or share screenshots and note the restriction rather than leaving the issue empty.
- **Keep stage-capture dumps local**: If you run `--capture-stages` during local debugging, do not upload multi-gigabyte capture archives to GitHub issues.
- **Frontend and service-shell issues**: Problems with self-hosted WebUI/CLI workflows or extra translators belong in [PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/issues); Zotero plugin issues belong in [zotero-pdf2zh](https://github.com/guaguastandup/zotero-pdf2zh/issues) or [zotero-immersivetranslate](https://github.com/immersive-translate/zotero-immersivetranslate/issues); online account, quota, or billing questions belong with Immersive Translate customer support.

## How maintainers develop BabelDOC and adopt community contributions

Primary development takes place in a private repository, and the engine source tree is synced to `funstory-ai/BabelDOC` at release time (so a public checkout contains the engine source code without a `tests/` directory).

Because the private codebase moves quickly between public syncs, maintainers often port, adapt, or reimplement community patches and PoCs in the private repository rather than merging GitHub PRs directly.

- **Attribution and release notes**: Adopted code, patches, and proofs of concept are credited in release commit trailers (`Co-authored-by:` where applicable) and in the handwritten release notes under [docs/release-notes/](https://github.com/funstory-ai/BabelDOC/tree/main/docs/release-notes). Impactful bug reports, reproductions, and root-cause analyses are credited in the release notes as well.
- **Contributor rewards**: Immersive Translate sponsors monthly Pro membership redemption codes for active contributors, including authors of unmerged PoC pull requests or issue patches recognized by maintainers. See [CONTRIBUTOR_REWARD.md](CONTRIBUTOR_REWARD.md) for details.
- **What lands most smoothly**: Focused bug fixes, targeted geometry/matching/encoding patches, concrete root-cause analyses with reproducible PDFs, and documentation improvements are the easiest for maintainers to verify and adopt.
- **When to open an issue first**: Broad refactors or changes to core parsing, layout analysis, formula handling, translation orchestration, or PDF generation may conflict with ongoing internal work. Opening an issue (or using the [Feature Request](https://github.com/funstory-ai/BabelDOC/issues/new?template=feature_request.yaml) template) to align on the problem first saves time for both sides.
- **Areas outside PR scope**: Maintainers do not accept PRs or feature requests for maintainer-only debugging surfaces (the bundled `babeldoc` CLI, the built-in `openai`-compatible connector, and `rpc_doclayout*` backends), prompt-only changes, end-user GUI features, or new layout accelerator backends outside `onnxruntime` (custom layout models can be passed at runtime via `TranslationConfig.doc_layout_model` in `babeldoc/format/pdf/translation_config.py`). For end-user workflows and additional translation services, see [PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next).

## Build locally, inspect stages, and submit a pull request

If you want to inspect the pipeline, build a custom fork, or prepare a patch or PoC PR:

- **Build, architecture map, and local verification**: See [DEVELOPMENT.md](DEVELOPMENT.md) for Python + Rust (`1.100.1` / `maturin==1.15.0`) build instructions (including the Windows MSVC `freetype-sys` workaround), the Python/Rust stage architecture, `--debug` / `--capture-stages` inspection, and real-PDF verification steps.
- **Working with coding agents**: See [AGENTS.md](https://github.com/funstory-ai/BabelDOC/blob/main/AGENTS.md) at the repository root for agent-oriented repository navigation and troubleshooting notes.
- **Language**: Issues can be written in Chinese or English. Pull request descriptions, commit messages, and code comments should be in English.
- **Commits and linting**: Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) (for example, `fix(parser): handle Type0 descendant fallback`). Run `uv run ruff check .` before opening a PR when touching Python files, and use structured logging (`logger.debug(...)`) rather than `print()`.
- **Verification in PR descriptions**: Because the public repository has no `tests/` directory, verify your change on a real PDF that exhibits the problem and include the triggering input (or public link), page number(s), command/config used, and before/after visual output in the PR description.

## Contact and Code of Conduct

- **Questions or discussion**: Open an issue in [Issues](https://github.com/funstory-ai/BabelDOC/issues) or email the maintainer at `aw@funstory.ai`.
- **Code of Conduct**: Participation across issues, pull requests, and community channels is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
