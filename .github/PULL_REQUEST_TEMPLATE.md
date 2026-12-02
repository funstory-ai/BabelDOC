> **How pull requests are reviewed and adopted**
>
> Primary development happens in a private repository that syncs to `funstory-ai/BabelDOC` on release. Maintainers often port, adapt, or reimplement community patches and proofs of concept (PoCs) in the private repository rather than merging GitHub PRs directly. Adopted work is credited via `Co-authored-by:` commit trailers (where applicable) and handwritten release notes, and qualifies for the contributor reward program (`docs/CONTRIBUTOR_REWARD.md`).
>
> Both human-written and AI-assisted contributions are welcome, and you do not need to disclose whether AI was used. Because this public repository does not include a `tests/` directory, please verify your change against a real PDF instead of checking off a local test suite.

## Related Issue

<!-- Link related issue(s) if any, e.g. Fixes #123 or Relates to #456 -->

## What Problem This Solves

<!-- Describe the PDF symptom or bug this change addresses. -->

## Summary of Changes

<!-- Concisely explain what changed and why. -->

## Real PDF Verification

<!-- Describe how you verified this change on an actual PDF:
- Input PDF (attached or public link) and affected page number(s):
- Command or configuration used (note: `--only-parse-generate-pdf` skips layout, formula, translation, and typesetting stages):
- Before vs after result (rendered screenshots or concrete visual/text observations):
-->

## Quick Check

- [ ] PR description, commit messages (Conventional Commits), and code comments are in English
- [ ] Ran `uv run ruff check .` (when modifying Python files)
- [ ] Verified the affected page(s) visually on a real PDF and included before/after observations above (for engine / behavior changes)
- [ ] Understand that maintainers may port, adapt, or reimplement this patch in the private repository and credit adopted work in the release
