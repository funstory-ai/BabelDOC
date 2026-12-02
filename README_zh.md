<div align="center">

<br/>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://s.immersivetranslate.com/assets/uploads/babeldoc-big-logo-darkmode-with-transparent-background-IKuNO1.svg" width="320px" alt="BabelDOC"/>
  <img src="https://s.immersivetranslate.com/assets/uploads/babeldoc-big-logo-with-transparent-background-2xweBr.svg" width="320px" alt="BabelDOC"/>
</picture>

<!-- <h2 id="title">BabelDOC</h2> -->

<p>
  <!-- PyPI -->
  <a href="https://pypi.org/project/BabelDOC/">
    <img src="https://img.shields.io/pypi/v/BabelDOC"></a>
  <a href="https://pepy.tech/projects/BabelDOC">
    <img src="https://static.pepy.tech/badge/BabelDOC"></a>
  <!-- <a href="https://github.com/funstory-ai/BabelDOC/pulls">
    <img src="https://img.shields.io/badge/contributions-welcome-green"></a> -->
  <!-- License -->
  <a href="https://github.com/funstory-ai/BabelDOC/blob/main/LICENSE">
    <img src="https://img.shields.io/github/license/funstory-ai/BabelDOC"></a>
  <a href="https://t.me/+Z9_SgnxmsmA5NzBl">
    <img src="https://img.shields.io/badge/Telegram-2CA5E0?style=flat-squeare&logo=telegram&logoColor=white"></a>
  <a href="https://deepwiki.com/funstory-ai/BabelDOC"><img src="https://deepwiki.com/badge.svg" alt="Ask DeepWiki"></a>
</p>

<a href="https://trendshift.io/repositories/13358" target="_blank"><img src="https://trendshift.io/api/badge/repositories/13358" alt="funstory-ai%2FBabelDOC | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>

</div>

[English](https://github.com/funstory-ai/BabelDOC/blob/main/README.md) | **简体中文**

面向 PDF 学术论文翻译与双语对照的开源文档翻译引擎库。

- **在线服务**：公测版已上线 [沉浸式翻译 - BabelDOC](https://app.immersivetranslate.com/babel-doc/)，提供免费使用额度，详情请参阅页面上的 FAQ 说明。
- **自部署方案**：[PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next) 已支持 BabelDOC，提供自部署能力、WebUI 以及更多翻译服务接入。
- 提供简洁的[命令行接口](#快速开始)。
- 提供 [Python API](#python-api)。
- 主要设计用于嵌入到其他程序中作为底层引擎，也可直接用于简单的翻译任务。
- **参与贡献与问题反馈**：查看[如何贡献](#如何贡献)与 [docs/CONTRIBUTING.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CONTRIBUTING.zh.md)，反馈 PDF 翻译问题或准备概念验证（PoC）补丁。

> [!TIP]
>
> 如何在 Zotero 中使用 BabelDOC
>
> 1. 沉浸式翻译 Pro 会员可使用 [immersive-translate/zotero-immersivetranslate](https://github.com/immersive-translate/zotero-immersivetranslate) 插件
>
> 2. PDFMathTranslate 自部署用户可使用 [guaguastandup/zotero-pdf2zh](https://github.com/guaguastandup/zotero-pdf2zh) 插件

[支持的语言](https://funstory-ai.github.io/BabelDOC/zh/supported_languages/)

## 预览

<div align="center">
<img src="https://s.immersivetranslate.com/assets/r2-uploads/images/babeldoc-preview.png" width="80%"/>
</div>

## 我们在招聘

查看岗位详情：[EN](https://github.com/funstory-ai/jobs) | [ZH](https://github.com/funstory-ai/jobs/blob/main/README_ZH.md)

## 快速开始

### 从 PyPI 安装

推荐使用 [uv](https://github.com/astral-sh/uv) 的 Tool 功能安装 BabelDOC。

1. 首先参考 [uv 安装指南](https://github.com/astral-sh/uv#installation) 安装 uv，并按提示配置 `PATH` 环境变量。

2. 使用以下命令安装 BabelDOC：

```bash
uv tool install --python 3.12 BabelDOC

babeldoc --help
```

3. 运行 `babeldoc` 命令，例如：

```bash
babeldoc --openai --openai-model "gpt-4o-mini" --openai-base-url "https://api.openai.com/v1" --openai-api-key "your-api-key-here"  --files example.pdf

# 翻译多个文件
babeldoc --openai --openai-model "gpt-4o-mini" --openai-base-url "https://api.openai.com/v1" --openai-api-key "your-api-key-here"  --files example1.pdf --files example2.pdf
```

### 从源码安装

从源码构建 BabelDOC 会编译 Rust 核心扩展（通过 `maturin==1.15.0` 构建 `babeldoc._rust_il`），需要 Python `>=3.11,<3.15`（Intel macOS 为 3.11–3.13）、[uv](https://github.com/astral-sh/uv#installation) 和 Rust 工具链 `1.100.1`。完整的跨平台构建指南（含 Windows MSVC 的 `freetype-sys` / `zlib.h` 构建步骤）、架构概览与本地验证命令见 [docs/DEVELOPMENT.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/DEVELOPMENT.zh.md)。

1. 安装 [uv](https://github.com/astral-sh/uv#installation) 与 Rust `1.100.1`（`rustup toolchain install 1.100.1 --profile minimal && rustup default 1.100.1`）。

2. 克隆仓库并构建本地环境：

```bash
git clone https://github.com/funstory-ai/BabelDOC
cd BabelDOC

uv sync
uv run babeldoc --help
```

3. 使用 `uv run babeldoc` 命令，例如：

```bash
uv run babeldoc --files example.pdf --openai --openai-model "gpt-4o-mini" --openai-base-url "https://api.openai.com/v1" --openai-api-key "your-api-key-here"

# 翻译多个文件
uv run babeldoc --files example.pdf --files example2.pdf --openai --openai-model "gpt-4o-mini" --openai-base-url "https://api.openai.com/v1" --openai-api-key "your-api-key-here"
```

> [!TIP]
> 推荐使用绝对路径。

## 高级选项

> [!NOTE]
> 本 CLI 主要用于调试用途。尽管终端用户可以用它来翻译文件，但我们不为直接通过 CLI 使用提供任何技术支持。
>
> 终端用户建议直接使用 **在线服务**：公测版已上线 [沉浸式翻译 - BabelDOC](https://app.immersivetranslate.com/babel-doc/)，每月提供 1000 页免费额度。
>
> 需要自部署的终端用户请使用 [PDFMathTranslate 2.0](https://github.com/PDFMathTranslate/PDFMathTranslate-next)。
>
> 如果你在 CLI 帮助中看到下方未列出的选项，说明该选项是维护者专用的调试参数，请勿使用。

### 语言选项

- `--lang-in`, `-li`：源语言代码（默认：`en`）
- `--lang-out`, `-lo`：目标语言代码（默认：`zh`）

> [!TIP]
> 当前项目主要聚焦于英译中场景，其他语言组合尚未充分测试。
>
> （2025.3.1 更新）：已增加对英文目标语言的基础支持，主要用于尽量减少英文单词（`[0-9A-Za-z]+`）内部断行。
>
> [征集帮助：收集更多语言的分词正则表达式](https://github.com/funstory-ai/BabelDOC/issues/129)

### PDF 处理选项

- `--files`：一个或多个输入 PDF 文件路径。
- `--pages`, `-p`：指定要翻译的页码（例如 `"1,2,1-,-3,3-5"`）。不设置则翻译全部页面。
- `--split-short-lines`：强制将短行拆分为不同段落（可能导致排版变差及异常）。
- `--short-line-split-factor`：短行拆分阈值系数（默认：`0.8`）。实际阈值为当前页所有行长度的中位数 × 该系数。
- `--skip-clean`：跳过 PDF 清理步骤。
- `--dual-translate-first`：在双语 PDF 模式下将译文页放在前面（默认原文页在前）。
- `--disable-rich-text-translate`：禁用富文本翻译（可能有助于改善部分 PDF 的兼容性）。
- `--enhance-compatibility`：启用全部兼容性增强选项（等价于 `--skip-clean --dual-translate-first --disable-rich-text-translate`）。
- `--use-alternating-pages-dual`：双语 PDF 采用交替页模式。启用时原文页与译文页交替排列；禁用时（默认）原文页与译文页并排显示在同一页上。
- `--watermark-output-mode`：[已废弃] 不再添加水印；该选项仍会影响输出文件名与输出文件数量。
- `--max-pages-per-part`：分片翻译时每片的最大页数。不设置则不进行分片。
- `--no-watermark`：[已废弃] 不再添加水印；该选项仍会影响输出文件名与输出文件数量。
- `--translate-table-text`：翻译表格内文本（实验性功能，默认：`False`）。
- `--formular-font-pattern`：用于识别公式文本的字体匹配模式（默认：`None`）。
- `--formular-char-pattern`：用于识别公式文本的字符匹配模式（默认：`None`）。
- `--show-char-box`：显示字符边界框（仅用于调试，默认：`False`）。
- `--skip-scanned-detection`：跳过扫描版文档检测（默认：`False`）。使用分片翻译时，如未跳过，仅对第一片执行检测。
- `--ocr-workaround`：启用 OCR 遮盖方案（默认：`False`）。仅适用于白底黑字文档。启用后会在译文下方添加白色矩形块以覆盖原文内容，并将所有译文强制设为黑色。
- `--auto-enable-ocr-workaround`：在未设置 `--ocr-mode` 且 `--ocr-workaround` 为 `False` 时，作为 `--ocr-mode=auto` 的旧版别名（默认：`False`；`auto` 已是默认模式）。对于达到或超过扫描检测阈值的重度扫描文档，除非同时指定 `--skip-scanned-detection` 或 `--ocr-mode=on`/`off`，否则仍会抛出 `ScannedPDFError`。其与 `--ocr-mode`、`--ocr-workaround` 及 `--skip-scanned-detection` 的交互规则见下文[OCR 模式与旧参数优先级](#ocr-模式与旧参数优先级)。
- `--primary-font-family`：覆盖译文使用的主字体族。可选值：`'serif'`（衬线体）、`'sans-serif'`（无衬线体）、`'script'`（手写/斜体）。未指定时将根据原文属性自动选择字体。
- `--only-include-translated-page`：输出 PDF 中仅保留已翻译的页面。该选项仅在配合 `--pages` 使用时生效（默认：`False`）。
- `--merge-alternating-line-numbers`：启用交替行号版面的后处理合并（将行号段落保留为独立段落 b，当 `layout_id` 和 `xobj_id` 一致且行号仅含 ASCII 数字与空格时，跨过它合并相邻的文本段落 a 和 c）。默认关闭。
- `--skip-form-render`：跳过 Form XObject 渲染（默认：`False`）。启用后输出中不再渲染 PDF 表单对象。
- `--skip-curve-render`：跳过曲线渲染（默认：`False`）。启用后输出中不再渲染 PDF 曲线。
- `--only-parse-generate-pdf`：仅解析 PDF 并直接重新生成输出 PDF，不执行翻译（默认：`False`）。会跳过版面分析、段落识别、样式处理和翻译等所有翻译相关阶段，适合用于测试 PDF 解析与重建能力。
- `--remove-non-formula-lines`：移除段落区域内的非公式线条（默认：`False`）。会移除不属于公式的装饰性线条，同时保护图表区域内的线条，适用于清理干扰文本排版的装饰线。
- `--non-formula-line-iou-threshold`：移除非公式线条时判定线条与段落重叠的 IoU 阈值（默认：`0.9`）。值越大越保守，移除的线条越少。
- `--figure-table-protection-threshold`：移除非公式线条时保护图表区域内线条的 IoU 阈值（默认：`0.9`）。值越大对图表结构线条的保护越强。

- `--rpc-doclayout`：文档版面分析的 RPC 服务主机地址（默认：`None`）。
- `--working-dir`：翻译工作目录。未设置时使用临时目录。
- `--no-auto-extract-glossary`：禁用自动术语提取。指定该参数时会跳过术语提取步骤，默认启用。
- `--save-auto-extracted-glossary`：将自动提取的术语表保存到指定文件。未设置时不保存。

> [!TIP]
> - `--skip-clean` 和 `--dual-translate-first` 都有助于改善部分 PDF 阅读器的兼容性。
> - `--disable-rich-text-translate` 通过简化翻译输入也有助于提升兼容性。
> - 不过启用 `--skip-clean` 会导致输出文件体积变大。
> - 遇到兼容性问题时，建议先尝试 `--enhance-compatibility`。
> - 翻译大文档时，可使用 `--max-pages-per-part` 自动分片翻译并在完成后合并。
> - 如果你确定文档不是扫描版 PDF，可使用 `--skip-scanned-detection` 加快处理速度。
> - 处理扫描版 PDF 时可使用 `--ocr-workaround` 填充背景（当前假设为纯白背景、纯黑文字；该选项也会自动启用 `--skip-scanned-detection`）。

#### OCR 模式与旧参数优先级

> [!NOTE]
> **OCR 模式（`--ocr-mode`）与旧参数优先级（v0.8.0+）：**
>
> BabelDOC 使用统一的三态 `ocr_mode`（`"auto"`、`"on"`、`"off"`），默认值为 `"auto"`：
>
> 1. `ocr_mode="auto"`（默认）：按段落自动区分矢量文本与扫描/OCR 文本层；如果在扫描检测中至少有 80% 的所选页面为无可用文本的扫描页，则抛出 `ScannedPDFError`（除非同时设置 `skip_scanned_detection=True`）。
> 2. `ocr_mode="on"`：强制启用 OCR 处理、跳过扫描版 PDF 拒识，并禁用富文本翻译。
> 3. `ocr_mode="off"`：跳过扫描版 PDF 拒识，并禁用 OCR 遮盖。
>
> 当省略 `ocr_mode` 时，旧布尔参数按如下优先级依次解析：`ocr_workaround=True` 选择 `"on"`（即使同时设置了 `auto_enable_ocr_workaround=True` 仍优先生效），其次是 `auto_enable_ocr_workaround=True`（`"auto"`），再其次是 `skip_scanned_detection=True`（`"off"`）；若三者均未启用，则默认为 `"auto"`。

### 翻译服务选项

- `--qps`：翻译服务的 QPS（每秒请求数）限制（默认：`4`）。
- `--ignore-cache`：忽略翻译缓存并强制重新翻译。
- `--no-dual`：不输出双语对照 PDF 文件。
- `--no-mono`：不输出单语译文 PDF 文件。
- `--min-text-length`：触发翻译的最小文本长度（默认：`5`）。
- `--openai`：使用 OpenAI 进行翻译（默认：`False`）。
- `--custom-system-prompt`：自定义翻译系统提示词。
- `--add-formula-placehold-hint`：在翻译提示中添加公式占位符说明（当前不推荐启用，可能影响翻译质量，默认：`False`）。
- `--disable-same-text-fallback`：当 LLM 输出与输入文本相同时禁用回退重译（默认：`False`）。
- `--pool-max-workers`：内部任务处理线程池的最大工作线程数。未指定时默认取 QPS 值。该参数直接设定线程数，替代以往基于 QPS 的动态计算。
- `--no-auto-extract-glossary`：禁用自动术语提取。指定该参数时会跳过术语提取步骤，默认启用。

> [!TIP]
>
> 1. 当前仅内置支持 OpenAI 兼容接口的 LLM。如需更多翻译引擎支持，请使用 [PDFMathTranslate 2.0](https://github.com/PDFMathTranslate/PDFMathTranslate-next)。
> 2. 建议使用 OpenAI 兼容性较好的模型，例如 `glm-4-flash`、`deepseek-chat` 等。
> 3. 当前尚未针对 Bing/Google 等传统机器翻译引擎做优化，建议使用大语言模型。
> 4. 可通过 [litellm](https://github.com/BerriAI/litellm) 统一接入多种模型。
> 5. `--custom-system-prompt` 主要用于在提示词中加入 Qwen 3 的 `/no_think` 指令，例如：`--custom-system-prompt "/no_think You are a professional, authentic machine translation engine."`。

### OpenAI 专用选项

- `--openai-model`：使用的 OpenAI 模型名称（默认：`gpt-4o-mini`）。
- `--openai-base-url`：OpenAI API 的 Base URL。
- `--openai-api-key`：OpenAI 服务的 API Key。
- `--enable-json-mode-if-requested`：为 OpenAI 请求启用 JSON 模式（默认：`False`）。
- `--term-pool-max-workers`：专用于自动术语提取的最大工作线程数。未指定时默认沿用 `--pool-max-workers` 的值（若其也未设置，则默认取 QPS 值）。

> [!TIP]
>
> 1. 支持任意 OpenAI 兼容 API 接口，只需正确填写 Base URL 和 API Key（例如 `https://xxx.custom.xxx/v1`）。
> 2. 对于 Ollama 等本地模型，API Key 可填任意非空字符串（例如 `--openai-api-key a`）。

### 术语表选项

- `--glossary-files`：以逗号分隔的术语表 CSV 文件路径。
  - 每个 CSV 文件应包含 `source`、`target` 两列，以及可选列 `tgt_lng`。
  - `source` 列填写源语言术语。
  - `target` 列填写目标语言译文。
  - `tgt_lng` 列（可选）指定该词条适用的目标语言（例如 `"zh-CN"`、`"en-US"`）。
    - 如果某词条填写了 `tgt_lng`，仅当其归一化后的值与 `--lang-out` 归一化后的目标语言匹配时才会加载使用（归一化规则为转为小写并将连字符 `-` 替换为下划线 `_`）。
    - 如果某词条省略了 `tgt_lng`，则对任意 `--lang-out` 均生效。
  - 每个术语表的名称（会出现在 LLM 提示词中）取自其文件名（不含 `.csv` 后缀）。
  - 翻译期间，系统会用已加载的术语表匹配当前待翻译片段；若命中词条，则会将对应术语表及命中词条连同遵循要求一并加入给大模型的提示词中。

### 输出控制

- `--output`, `-o`：译文文件输出目录。未设置时输出到当前工作目录。
- `--debug`：开启调试日志级别，并在 `~/.cache/babeldoc/working` 导出详细的中间结果。
- `--report-interval`：进度回报间隔，单位为秒（默认：`0.1`）。

### 通用选项

- `--warmup`：仅下载并校验所需运行时资源后退出（默认：`False`）。

### 离线资源管理

- `--generate-offline-assets`：在指定目录生成离线资源包（包含所有必需模型与字体的 zip 文件）。
- `--restore-offline-assets`：从指定离线资源包恢复模型与字体。

> [!TIP]
>
> 1. 离线资源包适用于无公网环境，或用于在多台机器上加速部署。
> 2. 运行 `babeldoc --generate-offline-assets /path/to/output/dir` 生成一次资源包后即可分发。
> 3. 在目标机器上运行 `babeldoc --restore-offline-assets /path/to/offline_assets_*.zip` 恢复资源。
> 4. 离线资源包的文件名不可修改，因为文件名中编码了文件列表的校验哈希。
> 5. 如果向 `--restore-offline-assets` 传入目录路径，工具会自动在该目录下查找对应的离线资源包文件。
> 6. 资源包包含文档处理所需的全部字体与模型，可确保不同环境下的处理结果一致。
> 7. 打包与恢复阶段均会使用 SHA3-256 哈希校验所有资源的完整性。
> 8. 如需在离线隔离环境部署，请先在联网机器上生成离线资源包。

### 配置文件

- `--config`, `-c`：配置文件路径，使用 TOML 格式。

配置示例：

```toml
[babeldoc]
# 基础设置
debug = true
lang-in = "en-US"
lang-out = "zh-CN"
qps = 10
output = "/path/to/output/dir"

# PDF 处理选项
split-short-lines = false
short-line-split-factor = 0.8
skip-clean = false
dual-translate-first = false
disable-rich-text-translate = false
use-alternating-pages-dual = false
watermark-output-mode = "watermarked"  # 已废弃：不再添加水印，但仍控制输出文件名与数量
max-pages-per-part = 50  # 自动分片翻译并合并回完整文档
only_include_translated_page = false # 输出 PDF 中仅保留已翻译页，仅在指定 `pages` 时生效
# no-watermark = false  # 已废弃：不再添加水印，但仍影响输出文件名与数量
skip-scanned-detection = false  # 跳过扫描版文档检测以加快处理
auto_extract_glossary = true # 设为 false 可禁用自动术语提取
formular_font_pattern = "" # 公式文本的字体匹配模式
formular_char_pattern = "" # 公式文本的字符匹配模式
show_char_box = false # 显示字符边界框（调试用）
ocr_workaround = false # 对扫描版 PDF 使用 OCR 遮盖方案
rpc_doclayout = "" # 文档版面分析 RPC 服务主机地址
working_dir = "" # 翻译工作目录
auto_enable_ocr_workaround = false # 启用扫描版 PDF 自动 OCR 方案；与 ocr_workaround、skip_scanned_detection 的交互见文档
skip_form_render = false # 跳过表单渲染（默认：False）
skip_curve_render = false # 跳过曲线渲染（默认：False）
only_parse_generate_pdf = false # 仅解析并重新生成 PDF，不执行翻译（默认：False）
remove_non_formula_lines = false # 移除段落区域内的非公式线条（默认：False）
non_formula_line_iou_threshold = 0.9 # 段落重叠检测的 IoU 阈值（默认：0.9）
figure_table_protection_threshold = 0.9 # 图表区域保护的 IoU 阈值（默认：0.9）

# 翻译服务
openai = true
openai-model = "gpt-4o-mini"
openai-base-url = "https://api.openai.com/v1"
openai-api-key = "your-api-key-here"
enable-json-mode-if-requested = false  # 按需启用 JSON 模式（默认：false）
disable_same_text_fallback = false # 当 LLM 输出与原文相同时禁用回退重译（默认：false）
pool-max-workers = 8  # 任务处理线程池最大工作线程数（未设置时默认取 QPS 值）

# 术语表选项（可选）
# glossary-files = "/path/to/glossary1.csv,/path/to/glossary2.csv"

# 输出控制
no-dual = false
no-mono = false
min-text-length = 5
report-interval = 0.5

# 离线资源管理
# 按需取消注释以下任一选项：
# generate-offline-assets = "/path/to/output/dir"
# restore-offline-assets = "/path/to/offline_assets_package.zip"
```

## Python API

当前在 Python 中调用 BabelDOC 的推荐方式是调用 [pdf2zh next](https://pdf2zh-next.com/) 提供的 `high_level.do_translate_async_stream` 函数。

> [!WARNING]
> **BabelDOC 的所有 API 均应视为内部 API，不提供对直接调用 BabelDOC API 的兼容性支持。**

## 项目背景

目前有许多项目与团队都在致力于让文档编辑与翻译变得更容易，例如：

- [mathpix](https://mathpix.com/)
- [Doc2X](https://doc2x.noedgeai.com/)
- [minerU](https://github.com/opendatalab/MinerU)
- [PDFMathTranslate](https://github.com/PDFMathTranslate/PDFMathTranslate)

也有一些方案专注于解决其中的某个特定环节，例如：

- [layoutreader](https://github.com/microsoft/unilm/tree/master/layoutreader)：识别 PDF 中文本块的阅读顺序
- [Surya](https://github.com/surya-is/surya)：识别 PDF 的文档结构

本项目希望推动一套标准化的流水线与中间接口来解决这类问题。

实际上，一个 PDF 解析器或翻译器主要包含两个核心阶段：

- **解析（Parsing）**：提取 PDF 的文档结构，如文本块、图像、表格等。
- **渲染（Rendering）**：将结构化表示重新渲染为新的 PDF 或其他格式。

像 mathpix 这样的服务通常会把 PDF 解析成类似 XML 的结构化格式，再像 [layoutreader](https://github.com/microsoft/unilm/tree/master/layoutreader) 那样按单栏阅读顺序重新渲染，但代价是会丢失原始版面结构。

也有人使用 Adobe PDF Parser，因为它可以导出保留原始版面结构的 Word 文档，但成本较高；同时，PDF 或 Word 文档在移动端设备上本身也并非理想的阅读格式。

我们提供一套由解析器产出的中间表示（Intermediate Representation），既可以重新渲染为新的 PDF，也可以输出为其他格式；整条流水线采用插件化架构，任何人都可以接入新的模型、OCR 或渲染器。

## 路线图

- [ ] 支持线条元素
- [ ] 支持表格翻译与排版
- [ ] 支持跨页/跨栏段落
- [ ] 更丰富的进阶排版能力
- [ ] 支持目录大纲（Outline）
- [ ] ……

我们 1.0 版本的首个里程碑目标，是将 [PDF Reference, Version 1.7](https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/pdfreference1.7old.pdf) 翻译为以下语言版本：

- 简体中文
- 繁体中文
- 日语
- 西班牙语

并达到以下质量指标：

- 版面错误率低于 1%
- 内容丢失率低于 1%

## 版本号说明

本项目结合使用 [Semantic Versioning](https://semver.org/) 与 [Pride Versioning](https://pridever.org/)，版本号格式为 `"0.MAJOR.MINOR"`。

> [!NOTE]
>
> 此处的 API 兼容性主要指与 [pdf2zh_next](https://pdf2zh-next.com/) 的兼容性。

- MAJOR：引入不兼容的 API 变更，或实现了值得自豪的重大改进时加 1。

- MINOR：任何保持 API 兼容的变更时加 1。

## 已知问题

1. 作者栏与参考文献部分可能出现解析错误，翻译后被合并为同一个段落。
2. 暂不支持线条元素。
3. 暂不支持首字下沉（drop caps）。
4. 超大尺寸页面会被跳过。

## 如何贡献

BabelDOC 采用维护者主导（maintainer-led）的开发模式。无论译文 PDF 是通过哪个前端或服务生成的，只要属于核心 PDF 翻译引擎的问题都欢迎反馈——提供原始 PDF（或公开链接）、涉及页码以及简短的现象说明就足够开始。无论是人工编写还是借助 AI 辅助完成的贡献都同样欢迎，无需说明是否使用了 AI。

- **贡献流程、受理范围与署名致谢**：[docs/CONTRIBUTING.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CONTRIBUTING.zh.md)
- **从源码构建、架构地图与本地调试**：[docs/DEVELOPMENT.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/DEVELOPMENT.zh.md)
- **面向编程代理的仓库指南**：[AGENTS.md](https://github.com/funstory-ai/BabelDOC/blob/main/AGENTS.md)
- **行为准则**：[docs/CODE_OF_CONDUCT.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CODE_OF_CONDUCT.zh.md)
- **贡献者奖励**：[沉浸式翻译](https://immersivetranslate.com)为月度活跃贡献者赞助 Pro 会员兑换码，详见 [docs/CONTRIBUTOR_REWARD.zh.md](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CONTRIBUTOR_REWARD.zh.md)。

## 致谢

BabelDOC 仍处于早期发展阶段，还有许多细节尚未打磨到位。我们由衷感谢每一位在 BabelDOC 及相关上下游项目中提交 Bug 报告、提出批评与建议、分享可复现 PDF、反馈下游集成经验以及贡献代码和文档的伙伴。我们会持续迭代、逐个修复问题，把 BabelDOC 一步步做得更好。

- [PDFMathTranslate](https://github.com/PDFMathTranslate/PDFMathTranslate)
- [DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO)
- [pdfminer](https://github.com/pdfminer/pdfminer.six)
- [PyMuPDF](https://github.com/pymupdf/PyMuPDF)
- [Asynchronize](https://github.com/multimeric/Asynchronize/tree/master?tab=readme-ov-file)
- [PriorityThreadPoolExecutor](https://github.com/oleglpts/PriorityThreadPoolExecutor)

<h2 id="star_hist">Star History</h2>

<a href="https://star-history.dera.page/#funstory-ai/babeldoc&type=Date">
 <picture>
   <source media="(prefers-color-scheme: dark)" srcset="https://star-history.dera.page/svg?repos=funstory-ai/babeldoc&type=Date&theme=dark" />
   <source media="(prefers-color-scheme: light)" srcset="https://star-history.dera.page/svg?repos=funstory-ai/babeldoc&type=Date" />
   <img alt="Star History Chart" src="https://star-history.dera.page/svg?repos=funstory-ai/babeldoc&type=Date"/>
 </picture>
</a>
