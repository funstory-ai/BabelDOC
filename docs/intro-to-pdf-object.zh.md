> **语言**：[English](https://github.com/funstory-ai/BabelDOC/blob/main/docs/intro-to-pdf-object.md) | **简体中文**

# dpml 中的 PDF 对象定义简介

## 1. 理解 PDF 结构

从本质上讲，PDF 文件是一个带索引的对象集合，其中每个对象都代表一个结构化的数据单元。PDF 文件结构由四个主要部分组成：

1. 文件头（Header）
2. 对象定义（Object definitions）
3. 交叉引用表（Cross-reference table）
4. 文件尾（Trailer）

交叉引用表相当于一个查找目录，将每个带编号的对象映射到其在文件中的字节偏移位置。文件尾包含关键元数据，其中包括根对象（即文档目录 Catalog）的位置，它是解析 PDF 的入口点。文件最后以一个指向交叉引用表的字节偏移量收尾。

下面是一个典型的 PDF 文件结构示例：

```pdf
%PDF-2.0
1 0 obj
<<
  /Pages 2 0 R
  /Type /Catalog
>>
endobj
2 0 obj
<<
  /Count 1
  /Kids [
    3 0 R
  ]
  /Type /Pages
>>
endobj
3 0 obj
<<
  /Contents 4 0 R
  /MediaBox [ 0 0 612 792 ]
  /Parent 2 0 R
  /Resources <<
    /Font << /F1 5 0 R >>
  >>
  /Type /Page
>>
endobj
4 0 obj
<<
  /Length 44
>>
stream
BT
  /F1 24 Tf
  72 720 Td
  (Potato) Tj
ET
endstream
endobj
5 0 obj
<<
  /BaseFont /Helvetica
  /Encoding /WinAnsiEncoding
  /Subtype /Type1
  /Type /Font
>>
endobj

xref
0 6
0000000000 65535 f 
0000000009 00000 n 
0000000062 00000 n 
0000000133 00000 n 
0000000277 00000 n 
0000000372 00000 n 
trailer <<
  /Root 1 0 R
  /Size 6
  /ID [<42841c13bbf709d79a200fa1691836f8><b1d8b5838eeafe16125317aa78e666aa>]
>>
startxref
478
%%EOF
```

### PDF 文件解析流程

当 PDF 阅读器处理文件时，会按以下步骤进行：

1. 从文件末尾开始，定位交叉引用表的偏移量
2. 访问交叉引用表，查找各个对象的位置
3. 读取文件尾字典，确定文档目录（Document Catalog）
4. 通过文档目录访问文档的各个组成部分：
   - 页面（Pages）
   - 大纲（Outlines）
   - 缩略图（Thumbnails）
   - 批注（Annotations）
   - 其他 PDF 元素

其中，页面树（Pages tree）根节点尤为重要，因为阅读器正是通过它来定位和跳转文档中的具体页面。

### 示例解析流程

让我们按上述示例逐步追踪解析过程：

1. 交叉引用表从字节偏移量 478 开始（由 `startxref` 之后的值指定）
2. 文件尾指定对象 1 为文档目录（`/Root 1 0 R`）
3. 对象 1 位于字节偏移量 9 处
4. 文档目录指向对象 2，作为页面树的根节点
5. 对象 2 位于字节偏移量 62 处
6. 页面树指定对象 3 为第一页
7. 对象 3 位于字节偏移量 133 处
8. 对象 3 定义了页面属性，并链接到对象 4 以获取页面内容
9. 位于字节偏移量 277 处的对象 4 包含了绘制“Potato”的指令

这种结构使得阅读器能够高效地随机访问 PDF 文档中的任意部分。

## 2. PDF 对象

前文讨论了 PDF 对象并引入了字典（Dictionary）的概念。在 PDF 文件的顶层，对象由两个数字后接关键字 `obj` 来标识。第一个数字是对象编号（object number），第二个数字称为代数（generation number），通常为 `0`。这两个标识与关键字 `endobj` 之间的全部内容构成了对象的主体。

PDF 规范提供了一种通过追加对象更新和交叉引用表条目来修改文件的机制。当对象内容被完全替换（而非局部修改）时，可以递增其代数。这样既能复用对象编号，又能防止旧的间接引用误解析到新对象。不过在实际应用中这类文件非常少见，通常可以忽略代数；而在使用对象流（object streams）的现代 PDF 规范中，代数已被彻底取消。

PDF 对象与 JSON、YAML 以及现代编程语言中的数据结构有相似之处，但也包含一些 PDF 特有的对象类型。以下是可用的 PDF 对象类型：

- 字符串（String）：用圆括号括起来的文本序列，例如 `(potato)`。需要注意，PDF 字符串通常不直接支持完整的 Unicode 编码，但在特定情况下也可以实现。（字符编码的详细讨论超出了本文范围。）

- 数字（Number）：包括整数和浮点数（例如 `12`、`3.14159`）。虽然 PDF 规范区分整数和实数，但它们在实际使用中往往可以互换——在期望实数的地方可以使用整数，而当需要整数时，阅读器通常也能正确处理实数。

- 布尔值（Boolean）：简单的 `true`/`false` 值。

- 空值（Null）：由关键字 `null` 表示。

- 名称（Name）：以正斜杠（`/`）开头的关键字或字典键标识符，例如 `/Type`。

- 数组（Array）：用方括号括起来的有序对象集合，元素之间没有分隔符。数组支持嵌套结构，包括嵌套其他数组和字典。示例：`[1 (two) 3.14 false]`

- 字典（Dictionary）：键值对的集合，其中键必须是名称（Name），值可以是任意对象类型。字典用 `<<` 和 `>>` 括起来，条目之间没有分隔符。示例：`<< /A 1 /B [2, 3 <</Four 4>> ] >>`

- 间接对象引用（Indirect object reference）：指向文件中带编号对象的引用，由两个数字（对象编号和代数）后接 `R` 组成，例如 `1 0 R`。虽然 PDF 规范要求某些对象必须是直接对象，但大多数对象都可以在顶层定义并被间接引用。

- 流（Stream）：用于存放二进制数据的容器，其结构为一个字典（至少包含 `/Length` 键以及其他特定格式的条目），后接关键字 `stream` 与 `endstream` 之间指定字节数的数据。🔍 流的长度可以指定为一个间接对象，从而支持在事先不知道流长度的情况下进行单遍（single-pass）PDF 生成——这在 PDF 创建中非常常见。

## 3. dpml 中的 PDF 对象定义

### 坐标系定义

遵循标准数学惯例，x 轴正方向水平向右，y 轴正方向竖直向上。x 轴和 y 轴上的单位长度均定义为 1/72 英寸（即 1 磅 / 1 point）。

## 4. 参考资料

- [PDF32000_2008](https://opensource.adobe.com/dc-acrobat-sdk-docs/pdfstandards/PDF32000_2008.pdf) 第 111 页：表 51 - 运算符分类（Table 51 - Operator Categories）
