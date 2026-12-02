# BabelDOC Agent Guide

BabelDOC is a **PDF translation engine** (upstream engine for `PDFMathTranslate-next` and server-side sidecars). It is not a general PDF editor, general PDF renderer, stable external SDK, or end-user CLI product.

- **Acceptance oracle**: Readable translated PDF output for human readers — no silent content drops, intact paragraph structure and reading order, consistent visual hierarchy, non-overlapping placement, and clean glyphs. Local parser replay fidelity or smoke-test success does not prove translation readability.
- **Code vs. design**: Existing code is implementation evidence, not design authority. Cross-stage paragraph and OCR state is explicitly modeled in the typed IR (`rust/ir/schema.dsl.rs`, with per-stage field visibility and `known_wrong!` markers for legacy quirks), but still trace producers and consumers end-to-end across Rust and Python callbacks before concluding how a PDF feature behaves.

## 1. Real Architecture (Rust Core + Python Callback Shell)

BabelDOC runs as a Python shell driving a Rust extension module (`babeldoc._rust_il`, built from the 8-crate workspace in `rust/Cargo.toml`: `ir`, `ir_codegen`, `parser_core`, `pipeline_stages`, `font_core`, `rtree_compat`, `writer_core`, `py_bridge`, with vendored `rust/vendor/lopdf`).

- **Python shell (`babeldoc/`) owns**:
  - CLI & config (`main.py`, `format/pdf/translation_config.py`), asset download & font lookup (`assets/assets.py`, `rust_run_context.py`).
  - PyMuPDF input repair/preprocessing (`format/pdf/high_level.py`: `fix_null_page_content`, `fix_filter`, `fix_null_xref`, `fix_media_box`, self-output rejection).
  - Split/merge (`split_manager.py`, `result_merger.py`) and final post-processing (`fix_cmap`, `add_metadata`, `migrate_toc`).
  - Callback services invoked *by* Rust: layout inference (`rust_layout_service.py`, `docvision/`), page rasterization/diff for scan & OCR checks (`rust_scan_service.py`), translator HTTP calls + SQLite cache (`rust_translation_service.py`, `translator/`), and PyMuPDF font subsetting / bilingual assembly / timed save (`rust_writer_service.py`, `format/pdf/document_il/backend/pdf_assembler.py`).
- **Rust core (`rust/`) owns**:
  - Typed cross-stage IR generated from `rust/ir/schema.dsl.rs`, held inside `PipelineSession` (`rust/py_bridge/src/pipeline_runner.rs`).
  - PDF parsing (`parser_core`), scan detection, layout post-processing, occluded-text filtering, paragraph finding, three-state OCR classification, styles & formulas, term extraction, translation orchestration (`llm_only` / `ordinary`), typesetting, font mapping (`font_mapper.rs`), and PDF content/font stream writing (`writer_core`).
- **Main pipeline order (`high_level.py:_do_translate_single` -> `pipeline_runner.rs:run_part`)**:
  `PyMuPDF preprocess -> Parser -> [ScanDetection] -> LayoutParser -> OccludedTextFilter -> ParagraphFinder (+ invisible_text_filter) + ocr_classification -> StylesAndFormulas -> [LLM probe + TermExtraction] -> Translation -> [AddDebugInformation] -> Typesetting -> Writer -> fix_cmap / metadata / TOC`.
  - `--only-parse-generate-pdf` takes the `Parser -> Writer` shortcut and skips every middle stage.
- **Legacy Python modules still in the tree (not in the main translation pipeline — do not follow them)**:
  - `babeldoc/format/pdf/document_il/utils/fontmap.py`: Mainline uses Rust `font_mapper_handle_with_source_styles` (`rust_run_context.py`); Python `FontMapper` is only instantiated by `rpc_doclayout6`/`8` and `babeldoc/tools/italic_*`.
  - `babeldoc/format/pdf/document_il/utils/formular_helper.py`: Only used by `babeldoc/tools/italic_*`; mainline formula logic lives in `rust/pipeline_stages/src/stages/styles_and_formulas.rs`.
  - `babeldoc/rust_debug_service.py`, `xml_converter.py`, `il_creater_active_support.py`: Only serve `rust_parser_service.py` utility scripts, not `do_translate`.
  - `docs/release-notes/` (`v0.7.0.md`, `v0.8.0.md`, `v0.8.1.md`) records the Rust migration and public API entry points.

## 2. Source Build & Minimal Verification Truths

Follow `docs/DEVELOPMENT.md` for full source-build instructions (shared guide for humans and agents). Key traps to know up front:

- **Toolchain**: Python `>=3.11,<3.15` (Intel macOS `3.11–3.13`), Rust `1.100.1`, PEP 517 backend `maturin==1.15.0` building `babeldoc._rust_il` (`abi3-py311`, default Cargo feature `stage-capture`). Windows MSVC builds require injecting `libz-sys` `zlib.h` into `CFLAGS_x86_64_pc_windows_msvc` for `freetype-sys 0.23` (see `docs/DEVELOPMENT.md` / `.github/workflows/build-wheel-matrix.yml`).
- **Asset cache**: Defaults to `~/.cache/babeldoc` (lowercase; `babeldoc/const.py` also sets `TIKTOKEN_CACHE_DIR`).
- **`--only-parse-generate-pdf` smoke caveats**:
  - Still requires `--openai --openai-api-key <dummy>` on the CLI (otherwise `babeldoc/main.py` exits early via `parser.error(...)` before reaching `do_translate`).
  - Default CLI still calls `DocLayoutModel.load_onnx()` before `do_translate`, so a cold cache will fetch assets — do not assume a clean environment runs fully offline.
  - Only exercises `Parser -> Writer` replay; it **does not** validate layout, OCR, formulas, translation, or typesetting quality.
- **`--skip-translation` behavior**: `TranslationConfig` automatically sets `auto_extract_glossary = False` when `skip_translation` or `only_parse_generate_pdf` is enabled, so no LLM request is made for term extraction. Under `--skip-translation`, layout, paragraphs, styles/formulas, typesetting, and writer still execute; under `--only-parse-generate-pdf`, the pipeline returns right after `Parser -> Writer` without running those middle stages.

## 3. High-Cost Design Principles & Pipeline Quirks

- **Original replay and translated reflow coexist on the same line**:
  - Un-translated tokens (formulas, variables, numbers, citations, OCR spans) need original visual replay; translated prose needs semantic reflow, font scaling, and obstacle avoidance.
  - Do not treat original `TJ`/glyph-spacing geometry as the layout model for translated text, and do not fix dual-use PDF semantics (invisible/OCR text, clipping, rotation) by naively dropping objects in `parser_core`.
- **Typed cross-stage IR & unit-level passthrough**:
  - Whole-paragraph origin, OCR state, translation/passthrough decision, and typesetting outcome are explicit in `rust/ir/schema.dsl.rs` (`ParagraphOrigin`, `ParagraphOcrState`, `ParagraphTranslationOutcome::Passthrough { reason }`, `ParagraphTypesettingOutcome`), and `typesetting.rs` matches `ParagraphTranslationOutcome::Passthrough` directly.
  - Inside a translated paragraph, `TypesettingUnit::render()` (`rust/pipeline_stages/src/stages/typesetting.rs`) uses `unicode.is_none()` only to replay individual untranslated units (such as inline formulas or preserved source spans), not to decide whole-paragraph passthrough; Python assembly and split/merge operate on rendered PDF pages and do not read IR unit `unicode`.
- **Pre-translation ineligibility & OCR gating**:
  - `classify_ineligible_reason` (`rust/pipeline_stages/src/translation/paragraph_helpers.rs`) skips translation for 8 reasons: `NoDocumentOrigin`, `EmptyComposition`, `SingleFormulaOrUnicode`, `VerticalText`, `CidText` (`>80%` unresolved CIDs; note parser also rejects whole documents `>80%` CID with `ExtractTextError`), `PureNumeric`, `FormulaOrWhitespaceOnly`, and `BelowMinLength`.
  - `ocr_mode` resolves to `"auto" | "on" | "off"` (taking precedence over legacy `ocr_workaround` / `auto_enable_ocr_workaround` / `skip_scanned_detection`) and controls two gates:
    - Front gate `DetectScannedFile` (`auto` only, skipped after part 1 in split runs): `>=80%` pure-scan pages raises `ScannedPDFError`.
    - Middle gate `ocr_classification` (after `ParagraphFinder`, before `StylesAndFormulas`): tags each paragraph `VisibleVector`, `BackgroundOcr`, or `InvisibleMetadataSkip` (the last skips `StylesAndFormulas` and `Translation`).
  - Side effects: `ocr_mode="on"` forces `skip_scanned_detection=True`, `disable_rich_text_translate=True`, and `remove_non_formula_lines=False`. Active `ocr_workaround` or any `BackgroundOcr` paragraph raises PyMuPDF save `garbage` from `1` to `4` in writer and `ResultMerger`.
- **Diagnostic output traps**:
  - When `--capture-stages` (or `--debug`) is enabled alongside `--skip-translation`, `pipeline_runner.rs` runs `skip_translation_to_translation` and still writes `translation.json.zst` (or `il_translated.json`). Never assume translation ran solely from that filename.
  - `pyzstd` was removed from default dependencies in `0.8.0`; inspect `.json.zst` captures with system `zstd` or an external Python zstd package.
  - The `--debug` typesetting dump filename is spelled `typsetting.json` (missing the `e`; `babeldoc/format/pdf/high_level.py`).
- **Explicit compatibility quirks (`known_wrong!`)**:
  - Production compatibility workarounds in `rust/` are statically tagged with `babeldoc_ir::known_wrong!` (for example cross-page `available_fonts`, `Tr=7`/mode-3/rotated-text drop `H13`, target-font missing-glyph drop `H12`, `F4-wrap`/`F4-regex`, `H11` debug-label scale bleed, `H49` writer retry, among 19+ sites). Grep `known_wrong!` across `rust/` before assuming strange behavior is unintentional.

## 4. Repository & Collaboration Realities

- **No `tests/` directory in the public repository**: Validate engine changes with real PDF runs, IR inspection, rendered page checks, `uv run ruff check .`, `uv build`, and `uv run python -m compileall babeldoc`.
- **Maintainer-only surfaces (out of scope for community issues/PRs)**: The CLI, `openai(-compatible)` connectors, and `rpc_doclayout*` layout backends are internal debug/self-hosted surfaces with no external compatibility guarantee.
- **Contributions**: Both hand-written and AI-assisted issues, root-cause analyses, and PoC PRs are welcome, with no AI disclosure required. Active development occurs in a private repository and syncs here on release, so accepted patches are often ported or adapted rather than merged directly. See `docs/CONTRIBUTING.md`.

## 5. Composable Skills (Load by Moment)

- `.agents/skills/babeldoc-troubleshoot/SKILL.md` — Standalone reproduction, stage-artifact inspection, and symptom-to-module diagnosis for PDF translation issues (works independently of contributing).
- `.agents/skills/babeldoc-contribute/SKILL.md` — Filing an upstream issue, optionally crafting a minimal PDF subset, or preparing a PoC PR for `funstory-ai/BabelDOC`.
