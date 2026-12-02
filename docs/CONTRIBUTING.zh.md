# 向 BabelDOC 贡献

> **语言**：[English](https://github.com/funstory-ai/BabelDOC/blob/main/docs/CONTRIBUTING.md) | **简体中文**

BabelDOC 是一个由维护者主导开发（maintainer-led）的开源 PDF 翻译引擎。你可以按自己的时间与精力选择参与深度：小到反馈单个出错的 PDF 页面，大到定位根因，或者提交一个聚焦的修复或概念验证（PoC）PR，都非常欢迎。

无论是人工编写还是借助 AI 辅助完成的贡献都同样欢迎，无需说明是否使用了 AI。

## 反馈 PDF 引擎问题：提供原 PDF、页码和现象即可

如果译文 PDF 出现漏字、公式损坏、复制文本乱码、排版重叠或运行崩溃，可以直接在 [Issues](https://github.com/funstory-ai/BabelDOC/issues/new?template=bug_report.yaml) 中提交问题报告（如果模板不适用，也可以直接新建空白 Issue）。无论该 PDF 是通过哪个前端或服务生成的——包括沉浸式翻译、[PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next)、Zotero 插件或直接调用 Python API——只要属于核心 PDF 翻译引擎的问题，都欢迎在这里反馈。

- **最小可用反馈**：附上原始 PDF（或提供 arXiv 等公开链接），说明出现问题的页码，并简短描述哪里显示异常即可。你不需要安装 Rust、不需要用 `babeldoc` CLI 复现，也不需要猜测是哪个内部阶段出错。
- **有帮助的补充材料**：如果你手头已有截图、译文输出 PDF、非默认参数、日志或更进一步的根因定位，也欢迎一并附上。如果原始 PDF 因版权或隐私限制无法公开上传，可以描述页面结构、附上截图并说明限制，不必因此留空。
- **阶段转储文件请留在本地**：如果本地调试时使用了 `--capture-stages`，请勿将数 GB 的转储归档上传到 GitHub Issue。
- **前端与上层服务问题归属**：自部署 WebUI/CLI 工作流或额外翻译服务的问题，请提交到 [PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next/issues)；Zotero 插件问题请提交到 [zotero-pdf2zh](https://github.com/guaguastandup/zotero-pdf2zh/issues) 或 [zotero-immersivetranslate](https://github.com/immersive-translate/zotero-immersivetranslate/issues)；在线服务的账号、额度或计费问题请联系沉浸式翻译客服。

## 维护者的开发模式与社区贡献采纳方式

BabelDOC 的日常主线开发在私有仓库中进行，发版时再将引擎源码树同步到公开仓库 `funstory-ai/BabelDOC`（因此公开检出包含完整引擎源码，不包含 `tests/` 目录）。

由于两次公开同步之间私有代码库演进较快，维护者通常会把社区补丁或 PoC 移植、调整，或按内部架构重新实现到私有仓库中，而不是直接在 GitHub 上合并 PR。

- **署名与发版说明**：被采纳的代码、补丁与概念验证（PoC）会在发布提交中记录致谢信息（适用时附带 `Co-authored-by:`），并在 [docs/release-notes/](https://github.com/funstory-ai/BabelDOC/tree/main/docs/release-notes) 的手写发版说明中署名致谢。有重要价值的 Bug 报告、复现样本与根因分析同样会在发版说明中致谢。
- **贡献者激励**：沉浸式翻译为月度活跃贡献者赞助 Pro 会员月卡兑换码，范围也涵盖获得维护者认可的未合并 PoC PR 或 Issue 补丁作者。详见 [CONTRIBUTOR_REWARD.zh.md](CONTRIBUTOR_REWARD.zh.md)。
- **最容易顺畅落地的贡献**：聚焦的 Bug 修复、针对性的几何/匹配/编码补丁、附带可复现 PDF 的扎实根因分析，以及文档改进，维护者最容易验证并采纳。
- **何时建议先提 Issue 对齐**：大范围重构，或涉及核心解析、版面分析、公式保护、翻译编排、PDF 生成的架构级改动，很容易与内部进行中的工作冲突。建议先开 Issue（或使用 [Feature Request](https://github.com/funstory-ai/BabelDOC/issues/new?template=feature_request.yaml) 模板）对齐问题边界，节省双方时间。
- **不在 PR 受理范围内的方向**：维护者不接受面向维护者自用调试面的 PR 或功能请求（包括内置 `babeldoc` CLI、内置 `openai` 兼容连接器以及 `rpc_doclayout*` 后端），也不接受仅改提示词的 PR、面向最终用户的 GUI 功能，或 `onnxruntime` 之外的新版面推理加速后端（如需自定义版面模型，可在运行时通过 `babeldoc/format/pdf/translation_config.py` 中的 `TranslationConfig.doc_layout_model` 传入）。面向最终用户的使用流程和更多翻译服务支持，请移步 [PDFMathTranslate-next](https://github.com/PDFMathTranslate-next/PDFMathTranslate-next)。

## 本地构建、检查中间阶段与提交 PR

如果你想检查流水线各阶段产物、构建自定义分支，或准备一个补丁 / PoC PR：

- **本地构建、架构地图与验证方式**：请参阅 [DEVELOPMENT.zh.md](DEVELOPMENT.zh.md)，其中包含 Python + Rust（`1.100.1` / `maturin==1.15.0`）的构建步骤（含 Windows MSVC 下 `freetype-sys` 的处理方式）、Python/Rust 阶段架构、`--debug` / `--capture-stages` 检查方式，以及真实 PDF 验证步骤。
- **配合编程代理开发**：请参阅仓库根目录的 [AGENTS.md](https://github.com/funstory-ai/BabelDOC/blob/main/AGENTS.md)，了解面向编程代理的仓库导航与排障说明。
- **语言约定**：Issue 可用中文或英文撰写；PR 描述、Commit 信息与代码注释请使用英文。
- **提交规范与代码检查**：请遵循 [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) 规范（例如 `fix(parser): handle Type0 descendant fallback`）。修改 Python 文件时，提交 PR 前请运行 `uv run ruff check .`，并使用结构化日志（`logger.debug(...)`）而非 `print()`。
- **PR 描述中的验证说明**：由于公开仓库不包含 `tests/` 目录，请在能够复现问题的真实 PDF 上验证你的改动，并在 PR 描述中附上触发样本（或公开链接）、涉及页码、所用命令/配置以及修改前后的页面视觉对比。

## 联系方式与行为准则

- **提问或讨论**：在 [Issues](https://github.com/funstory-ai/BabelDOC/issues) 中新建议题，或发送邮件至维护者邮箱 `aw@funstory.ai`。
- **行为准则**：参与 Issue、PR 及社区交流需遵守 [行为准则（Code of Conduct）](CODE_OF_CONDUCT.zh.md)。
