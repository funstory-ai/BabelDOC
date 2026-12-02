---
name: babeldoc-troubleshoot
description: Use when reproducing, isolating, or diagnosing a BabelDOC PDF translation defect (missing text, garbled copy-paste, mangled formulas, wrong OCR or scan classification, layout overflow, or crashes), whether for local debugging, a fork, or upstream investigation.
---

# Troubleshooting BabelDOC PDF Issues

Standalone diagnostic reference for isolating and attributing BabelDOC PDF translation defects. It does not assume you plan to file an issue or open a PR.

Keep the product oracle in view: a fix or diagnosis is about whether the **rendered translated page is readable** (no silently dropped text, intact structure/reading order, non-overlapping layout, clean glyphs) — not merely whether parsing succeeded without exceptions.

## 1. Minimal Controlled Reproduction

Prefer narrowing pages via `--pages` over rewriting the input PDF: `--pages` limits parsing to the selected 1-based pages (e.g., `5`, `2-4`, `-3`, `5-`) while keeping the original PDF object graph intact. Add `--only-include-translated-page` only when you want output PDFs trimmed to those pages.

- **Always isolate `--working-dir <unique-dir>`**:
  - BabelDOC writes temporary and debug files to `<working_dir>/<input_stem>/` (default `~/.cache/babeldoc/working/<stem>` when `--debug` is set).
  - Reusing a shared working directory across runs with the same input filename stem overwrites intermediate artifacts silently.
- **Choose the lightest mode that actually exercises the failing behavior**:
  - `--only-parse-generate-pdf --skip-scanned-detection` (CLI still requires `--openai --openai-api-key dummy` and still initializes ONNX via `DocLayoutModel.load_onnx()`):
    - *Proves*: `Parser -> Writer` replay health and basic PDF object/font survival.
    - *Does not prove*: Layout detection, OCR classification, formula protection, translation, or typesetting. Do not use it to test formula or layout bugs.
  - `--skip-translation` (CLI still requires `--openai --openai-api-key dummy`; `TranslationConfig` automatically sets `auto_extract_glossary = False`):
    - *Proves*: Scan detection, layout, occluded-text filtering, paragraph merging, OCR classification, styles/formulas, passthrough typesetting, and write-back without LLM API calls.
    - *Does not prove*: Translated-text reflow/scaling under different string lengths, placeholder survival through translation, or target-language glyph rendering.
  - **Python API deterministic stub (full E2E without external LLM keys)**:
    - Call `babeldoc.format.pdf.high_level.translate(TranslationConfig(...))` with a subclass of `babeldoc.translator.translator.BaseTranslator`. Because both `do_translate` and `do_llm_translate` are `@abstractmethod`s on `BaseTranslator`, implement **both** methods so the subclass can be instantiated:
      - To route through `translation::ordinary`: implement `do_translate(self, text, rate_limit_params=None)` and have `do_llm_translate(self, text, rate_limit_params=None)` raise `NotImplementedError`.
      - To route through `translation::llm_only`: implement `do_llm_translate(self, text, rate_limit_params=None)` returning `None` when `text is None` (to pass the capability probe), and also define `do_translate(self, text, rate_limit_params=None)` (e.g., delegating or raising `NotImplementedError`).
    - Pass a custom `doc_layout_model` if you need deterministic layout boxes or want to avoid ONNX initialization.
- **Split-run caveat (`--max-pages-per-part`)**:
  - Split runs share cross-part OCR snapshots, disable scan detection after part 1, defer font subsetting (`skip_clean=True`) to `ResultMerger`, and delete `part_{i}` working dirs in `finally` even when `--debug` is set.
  - If a bug occurs under split mode and disappears on a single `--pages N` run, reproduce with the original split configuration instead of dismissing it.

## 2. Inspecting Stage Artifacts (`--debug` vs. `--capture-stages`)

- **`--debug --working-dir <dir>`**:
  - Retains the working directory, sets `DEBUG` logging, and writes:
    - `input.decompressed.pdf`, `ocr-box-image/{page}.jpg`, `debug_original.pdf`, `{mono,dual}.decompressed.pdf`.
    - Pretty-printed JSON dumps: `create_il.debug.json`, `detect_scanned_file.json` (only if `DetectScannedFile` ran), `layout_generator.json`, `paragraph_finder.json` (written *after* both `paragraph_finder` and `ocr_classification`), `styles_and_formulas.json`, `il_translated.json`, `add_debug_information.json`, and `typsetting.json` (exact filename, missing `e`).
  - *Behavioral caveat*: `--debug` disables exact font-width caching in `rust/py_bridge/src/writer.rs`, runs `add_debug_information`, and loads debug-label fonts (`known_wrong! H11` also lets debug labels influence font-scale mode calculation).
- **`--capture-stages --capture-dir <dir>`** (requires default Rust feature `stage-capture`):
  - Writes zstd-compressed IR snapshots to `<dir>/<stem>/part-0000/{parser,scan,layout,paragraph,styles,translation,typesetting}.json.zst` without adding debug overlays or disabling writer font-width caching.
  - Decode locally with `zstd -dc <file>.json.zst` (or an external Python zstd package; `pyzstd` is not a default dependency since `0.8.0`).
- **Common artifact misreadings**:
  - Under `--skip-translation` with `--capture-stages` or `--debug`, `pipeline_runner.rs` calls `skip_translation_to_translation` and still writes `translation.json.zst` / `il_translated.json`. Never assume an LLM ran just because that file exists.
  - `occluded_text_filter` has no standalone dump; diffing `layout` against `paragraph` covers the entire `occluded_text_filter` + `paragraph_finder` + `ocr_classification` span, so inspect those stage implementations directly when narrowing down a drop.
  - `table_parser.json` is never emitted (RapidOCR table detection is retired).

## 3. Symptom-to-Stage Routing

Walk the earliest stage where the representation diverges from expectation, then verify visually by rendering the output page (e.g., via PyMuPDF):

- **Missing text or garbled copy/paste**:
  - Missing or `(cid:...)` in `parser` -> `rust/parser_core/` (`fonts/`, `font_cmap_data.rs`, `type3.rs`, `projection.rs`; note >80% CID aborts with `ExtractTextError`, and `known_wrong! H13` drops `Tr=7` / non-0/90° rotated text).
  - Present in `parser`, dropped/skipped by `paragraph` or `styles` -> `rust/py_bridge/src/occluded_text_filter.rs` and `rust/pipeline_stages/src/stages/occluded_text_filter.rs`, `rust/pipeline_stages/src/stages/ocr_classification.rs` (`InvisibleMetadataSkip`), or `rust/pipeline_stages/src/translation/paragraph_helpers.rs` (`classify_ineligible_reason`).
  - Present in `translation`, missing/garbled in output PDF -> check font assignment in `typsetting.json` / `typesetting.json.zst` (`rust/pipeline_stages/src/font_mapper.rs`, `stages/typesetting.rs`, `known_wrong! H12`), then `rust/writer_core/src/{fonts.rs,content.rs,retry.rs}` (`known_wrong! H49`) and `babeldoc/format/pdf/document_il/backend/pdf_assembler.py` (font subsetting & `fix_cmap`).
- **Formulas translated/mangled, or prose misclassified as formula**:
  - Check `layout` (`layout_generator.json` / `ocr-box-image/{page}.jpg`) -> `babeldoc/docvision/` + `rust_layout_service.py` (was it boxed as `isolate_formula` or prose?).
  - Check `styles` (`styles_and_formulas.json`) -> `rust/pipeline_stages/src/stages/styles_and_formulas.rs`, `styles_and_formulas_config.rs`, `shared/formula_helper.rs`, `shared/formula_patterns.rs`.
  - Correctly tagged as formula in `styles` but corrupted after translation -> `rust/pipeline_stages/src/translation/{llm_only.rs,ordinary.rs}`.
- **False `ScannedPDFError` or wrong OCR masking**:
  - Trace `resolved_ocr_mode` (`babeldoc/format/pdf/translation_config.py`) -> front gate `rust/pipeline_stages/src/stages/scan_detection.rs` (`detect_scanned_file.json`, `>=80%` threshold) -> middle gate `ocr_classification.rs` (`VisibleVector` / `BackgroundOcr` / `InvisibleMetadataSkip`) -> writer mask & `garbage=4` (`rust/py_bridge/src/writer.rs`, `result_merger.py`).
- **Layout overflow, overlapping lines, wrong reading order, or unexpected passthrough**:
  - Check paragraph grouping/order in `paragraph` (`rust/pipeline_stages/src/stages/paragraph_finder.rs`) and line-breaking/scaling in `typesetting` (`rust/pipeline_stages/src/stages/typesetting.rs` — watch `unicode is None` passthrough, `NoFit` fallback, and `known_wrong! F4-wrap`).

## 4. Hard Boundaries

- **`stage-capture` and `--debug` dumps are local-only**: IR snapshots can reach hundreds of MB to multiple GB and contain full document text and graphics. Never upload or paste full capture archives into issues, PRs, or chat — share only the minimal relevant excerpt, page/paragraph ID, or conclusion.
- **Do not treat a passing smoke test or clean JSON diff as proof of visual quality**: Always inspect the rendered translated page when judging whether a defect is reproduced or resolved.

If you decide to submit an upstream bug report or PoC patch after diagnosing, load `.agents/skills/babeldoc-contribute/SKILL.md`.
