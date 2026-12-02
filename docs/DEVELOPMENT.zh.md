# BabelDOC 开发与调试指南

> **语言**：[English](https://github.com/funstory-ai/BabelDOC/blob/main/docs/DEVELOPMENT.md) | **简体中文**

BabelDOC 是一个以 Rust 核心扩展（`babeldoc._rust_il`）实现、由 Python 负责编排与回调服务的 PDF 翻译引擎。日常主线开发在私有仓库中进行，发版时再同步到公开仓库 `funstory-ai/BabelDOC`。因此，公开仓库检出后包含完整的引擎源码与一份轻量冒烟样本（`examples/ci/test.pdf`），不包含 `tests/` 目录。

如果你打算反馈问题或向上游提交补丁，请阅读 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)。如果你在仓库中配合编程代理工作，请参阅根目录的 [AGENTS.md](https://github.com/funstory-ai/BabelDOC/blob/main/AGENTS.md)。

## 在 Linux、macOS 和 Windows 上从源码构建 BabelDOC

从源码构建时，会通过 `maturin==1.15.0`（构建入口为 `rust/py_bridge/Cargo.toml`）将 `rust/` 下包含 8 个 crate 的 Rust 工作区编译为 Python `abi3` 扩展模块 `babeldoc._rust_il`。

### 前置依赖

- **Python**：Linux、Windows 和 Apple Silicon macOS 支持 `>=3.11,<3.15`；Intel macOS 支持 Python 3.11–3.13（上游 `onnxruntime` 未提供 Intel macOS 的 Python 3.14 wheel）。
- **uv**：安装 [uv](https://github.com/astral-sh/uv#installation) 管理虚拟环境与构建打包。
- **Rust 工具链**：固定使用 Rust `1.100.1`（与 CI 使用的精确版本一致）。

### Linux 与 macOS

```bash
rustup toolchain install 1.100.1 --profile minimal
rustup default 1.100.1

uv sync
uv run ruff check .
uv build
uv run babeldoc --help
```

### Windows (MSVC)

在 Windows 上，`freetype-sys 0.23` 编译内置 `libpng` 时会引用磁盘上并不存在的 `zlib.h` 头文件搜索路径。运行 `uv sync` 或 `uv build` 之前，需要先拉取 Cargo 依赖，并将 `CFLAGS_x86_64_pc_windows_msvc` 指向 `libz-sys` 的头文件目录（与公开 wheel 构建工作流保持一致）。

在 Git Bash 中执行：

```bash
rustup toolchain install 1.100.1 --profile minimal
rustup default 1.100.1

cargo fetch --locked --manifest-path rust/py_bridge/Cargo.toml
cargo_home="$(cygpath -u "${CARGO_HOME:-$USERPROFILE/.cargo}")"
zlib_dir="$(ls -d "$cargo_home"/registry/src/*/libz-sys-*/src/zlib | head -n 1)"
export CFLAGS_x86_64_pc_windows_msvc="-I$(cygpath -w "$zlib_dir")"

uv sync
uv build
uv run babeldoc --help
```

> **Windows 运行时说明**：如果运行时导入 `onnxruntime` 报 `DLL load failed`，请安装 Microsoft Visual C++ Redistributable（`vc_redist.x64.exe`）。

### 运行时资源缓存与增量 Rust 构建

- **资源缓存路径**：BabelDOC 会将版面分析 ONNX 模型、内嵌字体、CMap、tiktoken 文件以及默认调试工作目录缓存在 `~/.cache/babeldoc`（注意 `babeldoc` 为全小写）。
- **预热或离线恢复资源**：执行一次 `uv run babeldoc --warmup` 即可下载并校验全部运行时资源。在离线/隔离环境中，可在联网机器上运行 `babeldoc --generate-offline-assets <dir>` 生成带完整性校验的资源归档，再在目标机器上通过 `babeldoc --restore-offline-assets <zip-or-dir>` 恢复。
- **加速本地 Rust 迭代**：`rust/Cargo.toml` 定义了 `[profile.fastopt]`（带行号表的增量 release 级优化），可用于加快本地 Cargo 重编速度。

## 在没有上游测试套件的情况下本地验证改动

一次解析器冒烟运行只能证明二进制能够编译通过并完成基础解析与回写，无法证明版面检测、公式保护、翻译或目标语言排版均工作正常。请根据你改动的阶段选择对应层级的验证方式。

### 1. 解析与写入冒烟测试（无需 LLM API Key）

该命令与公开 CI 的冒烟检查一致，覆盖 `rust/parser_core` 到 `rust/writer_core` 的主路径：

```bash
uv run babeldoc \
  --openai \
  --openai-api-key dummy \
  --files examples/ci/test.pdf \
  --output ./smoke_out \
  --only-parse-generate-pdf \
  --skip-scanned-detection
```

> **这条冒烟命令的两点注意事项**：
> - CLI 在进入 `do_translate()` 之前始终会校验 `--openai` 与 `--openai-api-key`，并初始化默认的 ONNX 版面模型（`DocLayoutModel.load_onnx()`）。占位 API Key 可以避免触发 LLM 请求，但在尚未缓存 `~/.cache/babeldoc` 资源的新机器上，仍需联网（或先恢复离线资源包）才能加载模型和字体。
> - `--only-parse-generate-pdf` 会直接从 Rust 解析跳到 PDF 写入，跳过扫描检测、版面分析、段落识别、公式分类、翻译和排版等所有中间阶段。因此冒烟通过并不代表后续阶段的改动正确。

### 2. 不调用 LLM 的单页流水线运行（`--pages` 与 `--skip-translation`）

如需在不发起 LLM 请求的前提下，在单页上完整跑通扫描检测、版面检测、遮挡文本过滤、段落识别、OCR 分类、样式与公式处理、排版以及 PDF 写入：

```bash
uv run babeldoc \
  --openai \
  --openai-api-key dummy \
  --files input.pdf \
  --pages 5 \
  --skip-translation \
  --debug \
  --working-dir ./debug_work \
  --output ./out
```

传入 `--skip-translation` 后，`TranslationConfig` 会自动设置 `auto_extract_glossary = False`，因此无论是术语提取还是段落翻译都不会发出 LLM 请求。

### 3. 在真实 PDF 上运行完整翻译验证

如果改动涉及翻译编排、占位符处理或译文排版，请连接真实的 OpenAI 兼容接口，或通过 Python API（`babeldoc.format.pdf.high_level.translate`）注入自定义的 `BaseTranslator` 子类，然后人工目视检查目标页的渲染输出 PDF。

> **Linux Python 3.14 脚本注意事项**：Linux 上的 Python 3.14 默认使用 `forkserver` 启动多进程。编写独立 Python 脚本调用 `translate()` 时，请将入口调用放在 `if __name__ == "__main__":` 保护块内，避免子进程导入脚本时异常。

## BabelDOC 在 Python 与 Rust 之间的职责划分

Python 侧负责配置管理、资源解析、PyMuPDF 前后处理、大文档分片与合并，以及外部回调服务（ONNX 版面分析、页面栅格化、LLM HTTP 请求、字体子集化）。Rust 侧拥有强类型中间表示（IR），并在 `babeldoc._rust_il` 内执行全部核心 PDF 解析、版面与段落分析、翻译编排、排版以及内容流写入阶段。

```mermaid
flowchart TD
    IN["输入 PDF"] --> PRE["Python: high_level.py\nPyMuPDF 修复与预处理"]
    PRE --> PARSE["Rust: parser_core\n解析 PDF -> ParserIrDocument"]
    PARSE -->|--only-parse-generate-pdf| WRITER
    PARSE -->|常规流水线| SCAN["Rust: ScanDetection 扫描检测\n(ocr_mode=auto & !skip_scanned_detection)"]
    SCAN <-->|栅格化渲染| CB_SCAN["Python: ScanFileService"]
    SCAN --> LAYOUT["Rust: LayoutParser 版面解析"]
    LAYOUT <-->|ONNX / RPC| CB_LAY["Python: LayoutService"]
    LAYOUT --> OCC["Rust: OccludedTextFilter 遮挡文本过滤"]
    OCC --> PARA["Rust: ParagraphFinder + OcrClassification\n段落识别与 OCR 分类"]
    PARA <-->|可见性检查| CB_SCAN
    PARA --> SF["Rust: StylesAndFormulas 样式与公式处理"]
    SF -->|--skip-translation| TS
    SF -->|启用翻译| TR["Rust: TermExtraction + Translation\n术语提取与翻译 (llm_only 或 ordinary)"]
    TR <-->|LLM HTTP + 缓存| CB_TR["Python: RustTranslatorService"]
    TR --> TS["Rust: Typesetting 排版"]
    TS --> WRITER["Rust: writer_core\n生成内容流并嵌入字体"]
    WRITER <-->|字体子集化与双语合并| CB_WR["Python: WriterFileService / PdfAssembler"]
    WRITER --> POST["Python: fix_cmap, add_metadata,\nmigrate_toc, ResultMerger"]
```

### 核心代码位置

- **`rust/ir/schema.dsl.rs`**：单文件 Schema DSL，由 `rust/ir_codegen` 编译生成各阶段强类型 IR（`IrDocument`、`IrPage`、`Paragraph`、`CharacterPayload`）。
- **`rust/parser_core/`**：基于内置 vendored `rust/vendor/lopdf` 实现的 PDF 解析与投影层（字体、CMap、Type 0 / Type 3 字形、图形状态、裁剪路径、曲线、Form XObject 等）。
- **`rust/pipeline_stages/`**：核心流水线阶段——`src/stages/`（`scan_detection.rs`、`occluded_text_filter.rs`、`invisible_text_filter.rs`、`ocr_classification.rs`、`paragraph_finder.rs`、`styles_and_formulas.rs`、`typesetting.rs`）、`src/translation/`（`ordinary.rs`、`llm_only.rs`、`paragraph_helpers.rs`）和 `src/font_mapper.rs`。
- **`rust/writer_core/` 与 `rust/font_core/`**：PDF 内容流重建、字体嵌入、精确字形宽度计算与写入期重试处理。
- **`rust/py_bridge/`**：PyO3 扩展（`babeldoc._rust_il`）、阶段执行器（`pipeline_runner.rs`）、Rust 到 Python 的日志桥接（`logging.rs`）以及回调调度。
- **`babeldoc/format/pdf/high_level.py` 与 `translation_config.py`**：顶层入口（`translate`、`async_translate`、`do_translate`）、PyMuPDF 输入修复、多段分片（`split_manager.py`）与结果合并（`result_merger.py`）。
- **`babeldoc/rust_*_service.py`、`babeldoc/docvision/`、`babeldoc/translator/` 与 `babeldoc/format/pdf/document_il/backend/pdf_assembler.py`**：供 Rust 回调的 Python 服务，负责版面检测、扫描/OCR 渲染、LLM 请求、字体子集化和双语 PDF 组装。

> **注意区分辅助性 Python 模块**：`babeldoc/format/pdf/document_il/utils/fontmap.py`、`formular_helper.py` 和 `babeldoc/rust_debug_service.py` 仅保留用于辅助工具（`rpc_doclayout*`、`italic_*` 或 `rust_parser_service.py` 辅助脚本）。主线上的字体映射、公式分类、排版与 `--debug` 阶段 JSON 序列化均在 Rust 中执行。

## 检查中间阶段产物与排查常见 PDF 现象

### 在本地导出中间 IR

- **`--debug --working-dir <dir>`**：运行结束后保留 `<dir>/<input_stem>/` 目录（如果不指定 `--working-dir`，`--debug` 会写入 `~/.cache/babeldoc/working/<input_stem>/` 且不会自动清理）。输出内容包含 `input.decompressed.pdf`、版面检测框预览图（`ocr-box-image/<page>.jpg`）、`*.decompressed.pdf`，以及由 Rust 写出的各阶段格式化 JSON：`create_il.debug.json`、`layout_generator.json`、`paragraph_finder.json`、`styles_and_formulas.json`、`il_translated.json`、`add_debug_information.json` 与 `typsetting.json`（注意文件名原文中缺少第一个字母 `e`），另含按条件生成的产物如 `detect_scanned_file.json`（实际执行扫描检测时）和 `debug_original.pdf`（生成双语 `dual` PDF 时）。`--only-parse-generate-pdf` 不会写出中间阶段 JSON。
- **`--capture-stages --capture-dir <dir>`**：标准 wheel 默认编入该能力。会将 zstd 压缩的阶段 JSON 快照（`parser`、`scan`、`layout`、`paragraph`、`styles`、`translation`、`typesetting`）写入 `<dir>/<doc_stem>/part-0000/<stage>.json.zst`。可在本地用系统命令 `zstd -d` 解压（或使用单独安装的 Python `zstandard` 包；`pyzstd` 不是默认依赖）。阶段转储文件请留在本地，不要将数 GB 的归档上传到 GitHub Issue。

> **在 `--skip-translation` 下阅读转储文件的注意点**：同时启用 `--debug` 或 `--capture-stages` 与 `--skip-translation` 时，BabelDOC 仍会执行一次透传转换（`skip_translation_to_translation`）并写出 `il_translated.json` 或 `translation.json.zst`，以保持下游阶段接口一致。因此该文件存在本身并不代表页面经过了 LLM 翻译。

### 按可见现象定位到对应阶段

- **缺字或复制粘贴文本乱码**：先检查 `create_il.debug.json`（或 `parser.json.zst`）。如果字符在这里已经缺失或被解码成 `(cid:...)`，请排查 `rust/parser_core/`（字体后端、CMap、Type 0 descendant fallback、Type 3 字形）。如果源码解析文本完好，再检查 `paragraph_finder.json` 与 `styles_and_formulas.json`；对比 `layout` 与 `paragraph` 两个阶段可以覆盖 `occluded_text_filter`（`rust/pipeline_stages/src/stages/occluded_text_filter.rs` 与 `rust/py_bridge/src/occluded_text_filter.rs`）、`paragraph_finder.rs` 和 `ocr_classification.rs`（`InvisibleMetadataSkip`）。如果 `il_translated.json` 中已有译文但最终 PDF 中消失或复制异常，请排查 `typsetting.json`（`font_mapper.rs` 与 `typesetting.rs`）、`rust/writer_core/` 以及 `pdf_assembler.py`（字体子集化与 `fix_cmap`）。
- **公式或行内数学表达式被误翻或破坏**：先看 `layout_generator.json` 与 `ocr-box-image/`，确认版面模型将该区域标成了 `isolate_formula` 还是正文。接着查看 `styles_and_formulas.json`（对应 `styles_and_formulas.rs`、`shared/formula_helper.rs`、`shared/formula_patterns.rs`）。如果公式在 `styles_and_formulas.json` 中已正确保护为占位符，却在翻译后损坏，请排查 `rust/pipeline_stages/src/translation/`。
- **整段保留原文未翻译**：BabelDOC 会在强类型 IR 的 `ParagraphTranslationOutcome::Passthrough { reason }` 中显式记录整段原文透传原因（非文档文本来源即非 `DocumentText`、单公式或纯数字块、竖排文本、未解码 CID 字符占比超过 80%、长度短于 `min_text_length`（默认 `5`）、`ParagraphOcrState::InvisibleMetadataSkip`，或 LLM 返回空值/归一化后与原文一致），排版阶段在译文无法排入版面框时也会因 `ExhaustedNoFit` 整段回退原文。另外，在已译段落内部，单个未译单元（如内联公式或 `unicode = None` 的原文保留片段）会单独回放原始字形，但不会导致整段退回原文。
- **扫描版 PDF 与 `ocr_mode`**：BabelDOC 采用统一的三态 `ocr_mode`（`"auto"`、`"on"`、`"off"`），默认为 `"auto"`。省略 `ocr_mode` 时，旧布尔参数按优先级依次解析：`ocr_workaround` -> `"on"`、`auto_enable_ocr_workaround` -> `"auto"`、`skip_scanned_detection` -> `"off"`。在 `"auto"` 模式下，当纯扫描页达到所选页面（`page_indices.len()`）的 80% 及以上时，前置扫描检测会抛出 `ScannedPDFError`（一旦结论已可确定即提前中止逐页检查）；随后段落级的 `ocr_classification` 会将各段落标记为 `VisibleVector`、`BackgroundOcr`（在译文下方遮盖扫描背景，支持可选的 `adaptive_ocr_mask`）或 `InvisibleMetadataSkip`。`"on"` 会强制启用 OCR 遮盖、跳过扫描拒识并禁用富文本翻译；`"off"` 会跳过扫描拒识并禁用 OCR 遮盖。

## 修改代码前应了解的设计约束与接口边界

- **原样回放与译文排版共存于同一行**：未翻译元素（公式、符号、透传片段）需要忠实回放原始 PDF 的绘制事实，而译文文本则必须按目标语言重新折行、缩放并避让周边图形。提升原样视觉回放保真度并不自动等同于让译文页面可读；反之，在解析阶段简单丢弃有问题的文本，往往会静默破坏下游的翻译或 OCR 文本层。
- **引擎定位与 SDK 兼容性边界**：BabelDOC 是面向 `PDFMathTranslate-next` 和上层服务封装的内部 PDF 翻译引擎。为了降低 `pdf2zh_next` 的维护工作量，`high_level.translate`、`high_level.async_translate`、`TranslationConfig`、`TranslateResult`、`WatermarkOutputMode` 与 `Glossary` 这些顶层入口在实践中通常会保持相对稳定，但这并非对外兼容性承诺；BabelDOC 更不对内部 IR 或辅助模块承诺通用稳定的外部 SDK 兼容性。
- **维护者自用调试面**：内置 `babeldoc` CLI、内置 `openai`（兼容）连接器以及 `rpc_doclayout*` 版面后端均为维护者自用的调试与测试工具，不提供兼容性承诺，也不受理社区功能请求或 PR。
- **发版历史**：近期架构演进、兼容性说明与社区贡献记录见 [docs/release-notes/](https://github.com/funstory-ai/BabelDOC/tree/main/docs/release-notes)。
