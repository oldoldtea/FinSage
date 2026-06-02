const { Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell,
        Header, Footer, AlignmentType, LevelFormat,
        HeadingLevel, BorderStyle, WidthType, ShadingType,
        PageNumber, PageBreak } = require('docx');
const fs = require('fs');

const border = { style: BorderStyle.SINGLE, size: 1, color: "CCCCCC" };
const borders = { top: border, bottom: border, left: border, right: border };

function h1(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
}
function h2(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
}
function h3(text) {
  return new Paragraph({ heading: HeadingLevel.HEADING_3, children: [new TextRun(text)] });
}
function p(text, opts = {}) {
  return new Paragraph({ spacing: opts.spacing || {}, children: [new TextRun({ text, font: "Microsoft YaHei", size: opts.size || 21 })] });
}
function bullet(text) {
  return new Paragraph({
    numbering: { reference: "bullets", level: 0 },
    children: [new TextRun({ text, font: "Microsoft YaHei", size: 21 })]
  });
}
function cell(text, width, header = false) {
  return new TableCell({
    borders,
    width: { size: width, type: WidthType.DXA },
    shading: header ? { fill: "1F4E79", type: ShadingType.CLEAR } : undefined,
    margins: { top: 60, bottom: 60, left: 120, right: 120 },
    children: [new Paragraph({ children: [new TextRun({ text, bold: header, color: header ? "FFFFFF" : "000000", font: "Microsoft YaHei", size: 21 })] })]
  });
}
function row(cells, widths, isHeader = false) {
  return new TableRow({
    children: cells.map((t, i) => cell(t, widths[i], isHeader))
  });
}
function table(widths, header, rows) {
  const total = widths.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: total, type: WidthType.DXA },
    columnWidths: widths,
    rows: [row(header, widths, true), ...rows.map(r => row(r, widths))]
  });
}

const doc = new Document({
  styles: {
    default: { document: { run: { font: "Microsoft YaHei", size: 21 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 36, bold: true, font: "Microsoft YaHei", color: "1F4E79" },
        paragraph: { spacing: { before: 400, after: 200 }, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 28, bold: true, font: "Microsoft YaHei", color: "2E75B6" },
        paragraph: { spacing: { before: 300, after: 150 }, outlineLevel: 1 } },
      { id: "Heading3", name: "Heading 3", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 24, bold: true, font: "Microsoft YaHei", color: "404040" },
        paragraph: { spacing: { before: 200, after: 100 }, outlineLevel: 2 } }
    ]
  },
  numbering: {
    config: [{
      reference: "bullets",
      levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
        style: { paragraph: { indent: { left: 720, hanging: 360 } } } }]
    }]
  },
  sections: [{
    properties: {
      page: { size: { width: 11906, height: 16838 }, margin: { top: 1440, right: 1440, bottom: 1440, left: 1440 } }
    },
    headers: {
      default: new Header({
        children: [new Paragraph({
          alignment: AlignmentType.RIGHT,
          children: [new TextRun({ text: "FinSage A\u80a1\u4e8b\u4ef6\u5206\u6790 RAG Agent", font: "Microsoft YaHei", size: 16, color: "888888" })]
        })]
      })
    },
    footers: {
      default: new Footer({
        children: [new Paragraph({
          alignment: AlignmentType.CENTER,
          children: [
            new TextRun({ text: "\u7b2c ", font: "Microsoft YaHei", size: 16, color: "888888" }),
            new TextRun({ children: [PageNumber.CURRENT], font: "Microsoft YaHei", size: 16, color: "888888" }),
            new TextRun({ text: " \u9875", font: "Microsoft YaHei", size: 16, color: "888888" })
          ]
        })]
      })
    },
    children: [
      // 封面
      new Paragraph({ spacing: { before: 2000 } }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "FinSage", font: "Microsoft YaHei", size: 72, bold: true, color: "1F4E79" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400 }, children: [new TextRun({ text: "A\u80a1\u4e8b\u4ef6\u5206\u6790 RAG Agent", font: "Microsoft YaHei", size: 36, color: "2E75B6" })] }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "\u4e1a\u52a1\u6d41\u7a0b\u4e0e\u7cfb\u7edf\u67b6\u6784\u8bf4\u660e\u6587\u6863", font: "Microsoft YaHei", size: 28, color: "666666" })] }),
      new Paragraph({ spacing: { before: 800 } }),
      new Paragraph({ alignment: AlignmentType.CENTER, children: [new TextRun({ text: "\u7248\u672c: v1.0.0  |  \u65e5\u671f: 2026-05-31", font: "Microsoft YaHei", size: 20, color: "888888" })] }),
      new Paragraph({ children: [new PageBreak()] }),

      // 目录
      h1("\u76ee\u5f55"),
      p("1. \u7cfb\u7edf\u6982\u8ff0", { spacing: { before: 200 } }),
      p("2. \u7cfb\u7edf\u67b6\u6784\u56fe"),
      p("3. \u6838\u5fc3\u4e1a\u52a1\u6d41\u7a0b"),
      p("4. \u5404\u6a21\u5757\u804c\u8d23\u8bf4\u660e"),
      p("5. \u6570\u636e\u6d41\u5411\u56fe"),
      p("6. \u5173\u952e\u8bbe\u8ba1\u51b3\u7b56"),
      p("7. \u6570\u636e\u5e93\u5b58\u50a8\u6c47\u603b"),
      p("8. \u914d\u7f6e\u6587\u4ef6\u8bf4\u660e"),
      new Paragraph({ children: [new PageBreak()] }),

      // 1. 系统概述
      h1("1. \u7cfb\u7edf\u6982\u8ff0"),
      p("FinSage \u662f\u4e00\u4e2a\u9762\u5411 A \u80a1\u5e02\u573a\u7684\u4e8b\u4ef6\u5206\u6790 RAG Agent\uff0c\u57fa\u4e8e\u5927\u8bed\u8a00\u6a21\u578b\uff08LLM\uff09\u548c\u68c0\u7d22\u589e\u5f3a\u751f\u6210\uff08RAG\uff09\u6280\u672f\uff0c\u5bf9\u8d22\u7ecf\u65b0\u95fb\u3001\u516c\u53f8\u516c\u544a\u7b49\u4e8b\u4ef6\u8fdb\u884c\u7ed3\u6784\u5316\u5206\u6790\u3002", { spacing: { before: 200, after: 200 } }),
      p("\u7cfb\u7edf\u7684\u6838\u5fc3\u7279\u8272\u5305\u62ec\uff1a"),
      bullet("RAG \u68c0\u7d22\u589e\u5f3a\uff1a\u57fa\u4e8e ChromaDB \u5411\u91cf\u5e93\u5b9e\u73b0\u77e5\u8bc6\u68c0\u7d22\uff0c\u589e\u5f3a LLM \u5206\u6790\u7684\u51c6\u786e\u6027\u548c\u6df1\u5ea6"),
      bullet("\u8ba4\u77e5\u8fed\u4ee3\u95ed\u73af\uff1a\u5206\u6790 \u2192 \u9a8c\u8bc1 \u2192 \u8fed\u4ee3 \u2192 \u518d\u5206\u6790\uff0c\u901a\u8fc7\u5386\u53f2\u9a8c\u8bc1\u7ed3\u679c\u4e0d\u65ad\u4f18\u5316\u601d\u7ef4\u6a21\u5f0f\u548c\u5206\u6790\u7b56\u7565"),
      bullet("\u51b2\u7a81\u6d88\u89e3\u673a\u5236\uff1a\u68c0\u6d4b\u5e76\u5904\u7406\u65b0\u65e7\u5206\u6790\u7ed3\u8bba\u7684\u51b2\u7a81\uff0c\u6c38\u4e0d\u8986\u76d6\u5386\u53f2\u7ed3\u8bba"),
      bullet("\u591a\u6e90\u6570\u636e\u91c7\u96c6\uff1aAkShare + Tushare \u53cc\u6570\u636e\u6e90\uff0c\u81ea\u52a8\u964d\u7ea7\u5907\u7528"),
      bullet("\u5b9e\u65f6\u884c\u60c5\u8054\u52a8\uff1a\u652f\u6301\u4e0e\u80a1\u7968\u4ee3\u7801\u5173\u8054\u7684\u589e\u5f3a\u5206\u6790\uff0c\u81ea\u52a8\u83b7\u53d6\u5e76\u6ce8\u5165\u884c\u60c5\u6570\u636e"),
      bullet("\u591a\u7ea7\u7f13\u5b58\u7b56\u7565\uff1aLLM \u54cd\u5e94\u7f13\u5b58\u3001\u5206\u6790\u7ed3\u679c\u7f13\u5b58\u3001Embedding \u7f13\u5b58\u3001\u6570\u636e\u91c7\u96c6\u7f13\u5b58"),
      new Paragraph({ children: [new PageBreak()] }),

      // 2. 系统架构图
      h1("2. \u7cfb\u7edf\u67b6\u6784\u56fe"),
      p("FinSage \u91c7\u7528\u5206\u5c42\u67b6\u6784\u8bbe\u8ba1\uff0c\u4ece\u4e0a\u5230\u4e0b\u5206\u4e3a CLI \u5165\u53e3\u5c42\u3001Agent \u5c42\u3001\u6838\u5fc3\u5206\u6790\u5c42\u3001\u77e5\u8bc6\u7ba1\u7406\u5c42\u3001\u6570\u636e\u91c7\u96c6\u5c42\u548c\u5de5\u5177\u5c42\u4e94\u4e2a\u5c42\u7ea7\u3002", { spacing: { before: 200, after: 200 } }),
      h2("2.1 \u67b6\u6784\u5c42\u7ea7\u8bf4\u660e"),
      table([2000, 3500, 3860],
        ["\u5c42\u7ea7", "\u6838\u5fc3\u7ec4\u4ef6", "\u4e3b\u8981\u804c\u8d23"],
        [
          ["CLI \u5165\u53e3\u5c42", "main.py", "\u547d\u4ee4\u884c\u53c2\u6570\u89e3\u6790\u3001\u4ea4\u4e92\u6a21\u5f0f\u3001\u6587\u4ef6\u5206\u6790\u3001\u8d44\u6e90\u5bfc\u5165"],
          ["Agent \u5c42", "EventAnalysisAgent", "\u7cfb\u7edf\u603b\u63a7\u3001\u7f13\u5b58\u7ba1\u7406\u3001\u7ed3\u679c\u4fdd\u5b58\u3001\u9884\u6d4b\u63d0\u53d6"],
          ["\u6838\u5fc3\u5206\u6790\u5c42", "EventAnalyzer, RAGPipeline, LLMProvider", "\u4e8b\u4ef6\u5206\u6790\u3001\u68c0\u7d22\u589e\u5f3a\u3001LLM \u8c03\u7528\u3001\u51b2\u7a81\u6d88\u89e3"],
          ["\u77e5\u8bc6\u7ba1\u7406\u5c42", "VectorStore, Indexer, ThinkingModels", "\u5411\u91cf\u5e93\u3001\u6587\u6863\u7d22\u5f15\u3001\u601d\u7ef4\u6a21\u5f0f\u7ba1\u7406"],
          ["\u6570\u636e\u91c7\u96c6\u5c42", "DataCollector, ResultStore", "\u591a\u6e90\u6570\u636e\u91c7\u96c6\u3001\u5206\u6790\u7ed3\u679c\u5b58\u50a8"],
          ["\u5de5\u5177\u5c42", "Backup, StockResolver, Logger", "\u6570\u636e\u5907\u4efd\u3001\u80a1\u7968\u89e3\u6790\u3001\u65e5\u5fd7\u7ba1\u7406"]
        ]
      ),
      new Paragraph({ children: [new PageBreak()] }),

      // 3. 核心业务流程
      h1("3. \u6838\u5fc3\u4e1a\u52a1\u6d41\u7a0b"),
      p("\u5355\u6b21\u4e8b\u4ef6\u5206\u6790\u7684\u5b8c\u6574\u6d41\u7a0b\u4ece\u7528\u6237\u8f93\u5165\u5f00\u59cb\uff0c\u7ecf\u8fc7\u7f13\u5b58\u68c0\u67e5\u3001\u6838\u5fc3\u5206\u6790\u3001\u7ed3\u679c\u4fdd\u5b58\u5230\u6700\u7ec8\u8f93\u51fa\uff0c\u5171\u5305\u542b 7 \u4e2a\u4e3b\u8981\u6b65\u9aa4\u3002", { spacing: { before: 200, after: 200 } }),

      h2("3.1 \u6d41\u7a0b\u603b\u89c8"),
      p("\u7528\u6237\u8f93\u5165 \u2192 CLI\u89e3\u6790 \u2192 Agent\u5165\u53e3 \u2192 \u7f13\u5b58\u68c0\u67e5 \u2192 Analyzer.analyze() \u2192 \u7ed3\u679c\u683c\u5f0f\u5316 \u2192 \u4fdd\u5b58&\u8f93\u51fa", { spacing: { before: 150, after: 150 }, size: 22 }),

      h2("3.2 \u8be6\u7ec6\u6b65\u9aa4\u8bf4\u660e"),

      h3("Step 0: \u8d44\u6e90\u5206\u7c7b"),
      p("\u8c03\u7528 ResourceClassifier.process_resource() \u5bf9\u8f93\u5165\u6587\u672c\u8fdb\u884c\u5206\u7c7b\u548c\u7279\u5f81\u63d0\u53d6\u3002"),
      bullet("classify_by_keywords(): \u5feb\u901f\u5173\u952e\u8bcd\u5339\u914d\uff0c\u7f6e\u4fe1\u5ea6 >= 0.8 \u65f6\u76f4\u63a5\u8fd4\u56de"),
      bullet("classify_by_llm(): LLM \u6df1\u5ea6\u5206\u7c7b\uff08\u964d\u7ea7\u5907\u7528\uff09"),
      bullet("extract_features(): \u6309\u5206\u7c7b\u63d0\u53d6\u56e0\u679c\u94fe\u3001\u6a21\u5f0f\u3001\u60c5\u7eea\u6307\u6807\u3001\u8fb9\u9645\u53d8\u5316"),

      h3("Step 1: \u52a8\u6001\u7b56\u7565\u68c0\u6d4b"),
      p("\u8c03\u7528 DynamicAnalyzer \u68c0\u6d4b\u5206\u6790\u65f6\u95f4\u5468\u671f\u548c\u5bf9\u5e94\u7b56\u7565\u3002"),
      bullet("detect_horizon(): \u5173\u952e\u8bcd\u5339\u914d short/medium/long/unknown"),
      bullet("get_strategy(): \u4f18\u5148\u4ece StrategyEvolutionStore \u52a0\u8f7d\u4f18\u5316\u7b56\u7565\uff0c\u56de\u9000\u5230\u9884\u5b9a\u4e49\u7b56\u7565"),

      h3("Step 2: \u601d\u7ef4\u6a21\u5f0f\u68c0\u7d22"),
      p("\u8c03\u7528 _retrieve_thinking_models() \u4ece\u5411\u91cf\u5e93\u68c0\u7d22\u76f8\u5173\u601d\u7ef4\u6a21\u5f0f\u3002"),
      bullet("ThinkingModelStore.vector_store.search(query, top_k=10)"),
      bullet("\u76f8\u4f3c\u5ea6\u9608\u503c\u8fc7\u6ee4: score >= 0.6"),
      bullet("\u53ea\u4fdd\u7559 is_active() \u72b6\u6001\u7684\u6a21\u5f0f"),

      h3("Step 3: \u5e76\u884c\u5206\u6790"),
      p("\u4f7f\u7528 ThreadPoolExecutor(max_workers=2) \u5e76\u884c\u6267\u884c\u5b9a\u6027\u548c\u5f71\u54cd\u63a8\u6f14\uff0c\u4e0d\u786e\u5b9a\u6027\u91cf\u5316\u4f9d\u8d56\u524d\u4e24\u8005\u7ed3\u679c\u4e32\u884c\u6267\u884c\u3002"),
      bullet("_classify_event(): \u4e8b\u4ef6\u5b9a\u6027\uff08\u5229\u597d/\u5229\u7a7a/\u4e2d\u6027 + \u7f6e\u4fe1\u5ea6\uff09"),
      bullet("_predict_impact(): \u5f71\u54cd\u63a8\u6f14\uff08\u77ed\u671f/\u4e2d\u671f/\u5173\u8054\u677f\u5757\uff09"),
      bullet("_assess_uncertainty(): \u4e0d\u786e\u5b9a\u6027\u91cf\u5316\uff08\u524d\u63d0\u5047\u8bbe + \u5173\u6ce8\u98ce\u9669\uff09"),

      h3("Step 4: \u903b\u8f91\u62c6\u89e3"),
      p("\u8c03\u7528 _analyze_logic() \u8fdb\u884c\u4e09\u7ef4\u5ea6\u903b\u8f91\u62c6\u89e3\uff0c\u4f9d\u8d56\u5b9a\u6027\u7ed3\u679c\uff0c\u4e32\u884c\u6267\u884c\u3002"),
      bullet("\u6784\u5efa\u601d\u7ef4\u6a21\u5f0f\u4e0a\u4e0b\u6587\uff08\u542b\u51b2\u7a81\u5386\u53f2\u6ce8\u5165\uff09"),
      bullet("RAG \u68c0\u7d22\u589e\u5f3a: RAGPipeline.augment_prompt()"),
      bullet("\u8fd4\u56de direct/indirect/capital \u4e09\u7ef4\u5ea6\u5206\u6790"),

      h3("Step 5: \u51b2\u7a81\u68c0\u6d4b\u4e0e\u6d88\u89e3"),
      p("\u8c03\u7528 _check_conflicts() \u68c0\u6d4b\u65b0\u7ed3\u8bba\u4e0e\u5386\u53f2\u7ed3\u8bba\u7684\u51b2\u7a81\u3002"),
      bullet("ConflictResolver.load_history(status=\"active\", limit=50)"),
      bullet("ConflictResolver.batch_resolve(): LLM \u5224\u65ad\u51b2\u7a81\u7c7b\u578b\uff0c\u964d\u7ea7\u5173\u952e\u8bcd\u68c0\u6d4b"),
      bullet("\u6c38\u4e0d\u8986\u76d6\u65e7\u7ed3\u8bba\uff0c\u65e7\u7248\u672c\u6807\u8bb0 deprecated"),

      h3("Step 6: \u7f6e\u4fe1\u5ea6\u6821\u51c6"),
      p("\u8c03\u7528 _calibrate_confidence() \u57fa\u4e8e\u5386\u53f2\u9a8c\u8bc1\u6570\u636e\u6821\u51c6 LLM \u539f\u59cb\u7f6e\u4fe1\u5ea6\u3002"),
      bullet("ConfidenceCalibrator.calibrate(): \u4e09\u7ef4\u6821\u51c6\u56e0\u5b50"),
      bullet("\u65f6\u95f4\u5468\u671f\u51c6\u786e\u7387 (\u6743\u91cd0.5)"),
      bullet("\u601d\u7ef4\u6a21\u5f0f\u7f6e\u4fe1\u5ea6 (\u6743\u91cd0.3)"),
      bullet("\u677f\u5757\u51c6\u786e\u7387 (\u6743\u91cd0.2)"),

      h3("Step 7: Agent \u540e\u5904\u7406"),
      p("\u5206\u6790\u5b8c\u6210\u540e\u7684\u540e\u5904\u7406\u6d41\u7a0b\u3002"),
      bullet("format_output(): Markdown \u683c\u5f0f\u5316\u8f93\u51fa"),
      bullet("_save_analysis_result(): \u4fdd\u5b58\u5230 ResultStore (SQLite)"),
      bullet("_extract_and_save_predictions(): \u63d0\u53d6\u9884\u6d4b\u4fe1\u53f7\u4fdd\u5b58\u4e3a PENDING"),
      bullet("ResultCache.set(): \u5199\u5165\u77ed\u671f\u7f13\u5b58"),
      new Paragraph({ children: [new PageBreak()] }),

      // 4. 各模块职责说明
      h1("4. \u5404\u6a21\u5757\u804c\u8d23\u8bf4\u660e"),

      h2("4.1 CLI \u5165\u53e3\u5c42 (main.py)"),
      p("\u63d0\u4f9b\u547d\u4ee4\u884c\u63a5\u53e3\uff0c\u652f\u6301\u5355\u6b21\u5206\u6790\u3001\u6279\u91cf\u5206\u6790\u3001\u4ea4\u4e92\u6a21\u5f0f\u3001\u8d44\u6e90\u5bfc\u5165\u3001\u9a8c\u8bc1\u3001\u5907\u4efd\u6062\u590d\u7b49\u591a\u79cd\u64cd\u4f5c\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["parse_args()", "\u89e3\u6790 20+ \u4e2a CLI \u53c2\u6570\uff0c\u652f\u6301\u5206\u6790\u3001\u5bfc\u5165\u3001\u9a8c\u8bc1\u3001\u8fed\u4ee3\u3001\u5386\u53f2\u3001\u5907\u4efd\u7b49"],
        ["interactive_mode()", "\u4ea4\u4e92\u5f0f\u5faa\u73af\uff0c\u652f\u6301\u5b9e\u65f6\u884c\u60c5\u67e5\u8be2\uff08\u81ea\u52a8\u8bc6\u522b\u80a1\u7968\u540d\u79f0\u5e76\u83b7\u53d6\u884c\u60c5\uff09"],
        ["handle_import()", "\u8d44\u6e90\u5bfc\u5165\u5230\u77e5\u8bc6\u5e93\uff08\u5206\u7c7b\u2192\u63d0\u53d6\u601d\u7ef4\u6a21\u5f0f\u2192\u7d22\u5f15\uff09"],
        ["handle_verify()", "\u5bf9\u5386\u53f2\u5206\u6790\u7ed3\u679c\u8fdb\u884c\u4eba\u5de5\u9a8c\u8bc1\uff0c\u89e6\u53d1\u8ba4\u77e5\u8fed\u4ee3"],
        ["handle_backup()", "\u6570\u636e\u5907\u4efd\u4e0e\u6062\u590d\uff08zip/tar.gz\uff09"]
      ]),

      h2("4.2 Agent \u5c42 (core/agent.py)"),
      p("\u7cfb\u7edf\u603b\u63a7\uff0c\u534f\u8c03\u6240\u6709\u5b50\u6a21\u5757\uff0c\u63d0\u4f9b\u7f13\u5b58\u3001\u6279\u91cf\u5206\u6790\u3001\u5f02\u6b65\u5206\u6790\u3001\u5065\u5eb7\u68c0\u67e5\u7b49\u80fd\u529b\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["EventAnalysisAgent", "\u7cfb\u7edf\u603b\u63a7\uff0c\u534f\u8c03\u6240\u6709\u5b50\u6a21\u5757"],
        ["ResultCache", "SQLite \u77ed\u671f\u7f13\u5b58\uff08MD5\u54c8\u5e0c\uff0c30\u5206\u949f TTL\uff09"],
        ["analyze_event()", "\u5355\u6b21\u5206\u6790\u5165\u53e3\uff1a\u9a8c\u8bc1\u2192\u7f13\u5b58\u2192\u5206\u6790\u2192\u4fdd\u5b58\u2192\u7f13\u5b58"],
        ["analyze_with_context()", "\u589e\u5f3a\u5206\u6790\uff1a\u5148\u83b7\u53d6\u884c\u60c5\u6570\u636e\uff0c\u518d\u8c03\u7528 analyze_event"],
        ["batch_analyze_async()", "\u5f02\u6b65\u5e76\u53d1\u6279\u91cf\u5206\u6790\uff08Semaphore \u9650\u6d41\uff0c\u9ed8\u8ba4 max_concurrency=5\uff09"]
      ]),

      h2("4.3 \u5206\u6790\u5668\u6838\u5fc3 (core/analyzer.py)"),
      p("\u4e8b\u4ef6\u5206\u6790\u6838\u5fc3\uff0c\u5b9e\u73b0 6 \u6b65\u5206\u6790\u6d41\u7a0b\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["EventAnalyzer", "\u4e8b\u4ef6\u5206\u6790\u6838\u5fc3\uff0c6 \u6b65\u5206\u6790\u6d41\u7a0b"],
        ["_classify_event()", "\u4e8b\u4ef6\u5b9a\u6027\uff1a\u5229\u597d/\u5229\u7a7a/\u4e2d\u6027 + \u7f6e\u4fe1\u5ea6"],
        ["_analyze_logic()", "\u903b\u8f91\u62c6\u89e3\uff1a\u76f4\u63a5\u5f71\u54cd/\u95f4\u63a5\u4f20\u5bfc/\u8d44\u91d1\u9762"],
        ["_predict_impact()", "\u5f71\u54cd\u63a8\u6f14\uff1a\u77ed\u671f/\u4e2d\u671f/\u5173\u8054\u677f\u5757"],
        ["_assess_uncertainty()", "\u4e0d\u786e\u5b9a\u6027\u91cf\u5316\uff1a\u524d\u63d0\u5047\u8bbe + \u5173\u6ce8\u98ce\u9669"],
        ["_parse_json_response()", "LLM JSON \u54cd\u5e94\u89e3\u6790\uff08\u652f\u6301\u4e2d\u6587\u5f15\u53f7\u3001\u4ee3\u7801\u5757\u63d0\u53d6\uff09"]
      ]),

      h2("4.4 RAG \u68c0\u7d22\u589e\u5f3a (core/rag_pipeline.py)"),
      p("\u57fa\u4e8e ChromaDB \u5411\u91cf\u5e93\u5b9e\u73b0\u77e5\u8bc6\u68c0\u7d22\u548c Prompt \u589e\u5f3a\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["RAGPipeline", "RAG \u5b8c\u6574\u6d41\u7a0b\u5c01\u88c5"],
        ["retrieve()", "\u76f8\u4f3c\u5ea6\u68c0\u7d22\u2192 VectorStore.search()"],
        ["augment_prompt()", "\u68c0\u7d22\u4e0a\u4e0b\u6587\u6ce8\u5165 Prompt\uff08\u652f\u6301 fallback \u964d\u7ea7\uff09"]
      ]),

      h2("4.5 LLM \u8c03\u7528\u5c42 (core/llm_provider.py)"),
      p("\u652f\u6301 Kimi API \u548c\u672c\u5730\u6a21\u578b\u4e24\u79cd\u6a21\u5f0f\uff0c\u5e26\u7f13\u5b58\u548c\u91cd\u8bd5\u673a\u5236\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["BaseLLM", "LLM \u62bd\u8c61\u57fa\u7c7b\uff0c\u63d0\u4f9b\u7f13\u5b58\u3001chat\u3001complete \u63a5\u53e3"],
        ["KimiLLM", "Moonshot API \u5b9e\u73b0\uff08\u652f\u6301\u6d41\u5f0f SSE\u3001\u6307\u6570\u9000\u907f\u91cd\u8bd5\uff09"],
        ["LocalLLM", "\u672c\u5730\u6a21\u578b\u5b9e\u73b0\uff08transformers \u61d2\u52a0\u8f7d\u3001Qwen2.5-7B\uff09"],
        ["LLMCache", "SQLite \u6301\u4e45\u5316\u7f13\u5b58\uff08TTL\u8fc7\u671f\u3001\u81ea\u52a8\u6e05\u7406\u3001\u547d\u4e2d\u7edf\u8ba1\uff09"]
      ]),

      h2("4.6 \u6570\u636e\u91c7\u96c6\u5c42 (data/collector.py)"),
      p("\u591a\u6e90\u6570\u636e\u91c7\u96c6\uff0c\u6309\u4f18\u5148\u7ea7\u81ea\u52a8\u964d\u7ea7\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["AkShareDataSource", "\u4e3b\u6570\u636e\u6e90\uff1a\u5b9e\u65f6\u884c\u60c5\u3001\u65b0\u95fb\u3001\u516c\u544a\uff08priority=1\uff09"],
        ["TushareDataSource", "\u964d\u7ea7\u5907\u7528\uff1a\u65e5\u7ebf\u6570\u636e\u3001\u516c\u544a\uff08priority=2\uff0c\u9700 Token\uff09"],
        ["DataCollector", "\u591a\u6e90\u7ba1\u7406\u5668\uff1a\u6309\u4f18\u5148\u7ea7\u81ea\u52a8\u9009\u62e9\u548c\u964d\u7ea7"]
      ]),

      h2("4.7 \u77e5\u8bc6\u7ba1\u7406\u5c42 (knowledge/)"),
      p("\u5411\u91cf\u5e93\u3001\u6587\u6863\u7d22\u5f15\u3001\u601d\u7ef4\u6a21\u5f0f\u7ba1\u7406\u3001\u8d44\u6e90\u5206\u7c7b\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["VectorStore", "ChromaDB \u5c01\u88c5\uff1a\u6279\u91cf\u5199\u5165\u3001\u6d41\u5f0f\u7f16\u7801\u3001\u914d\u989d\u7ba1\u7406"],
        ["DocumentIndexer", "\u6587\u6863\u7d22\u5f15\u5668\uff1a\u8bed\u4e49\u5207\u5206\u3001\u6279\u91cf\u7d22\u5f15\u3001\u65ad\u70b9\u7eed\u4f20"],
        ["ThinkingModelStore", "\u601d\u7ef4\u6a21\u5f0f\u5e93\uff1a\u7248\u672c\u7ba1\u7406\u3001\u51b2\u7a81\u68c0\u6d4b\u3001\u6c38\u4e0d\u5220\u9664"],
        ["ResourceClassifier", "\u4e09\u7ea7\u5206\u7c7b\u4f53\u7cfb\uff1a\u5b8f\u89c2/\u6280\u672f/\u66ff\u4ee3\uff0c\u542b\u5b50\u7c7b"]
      ]),

      h2("4.8 \u8ba4\u77e5\u8fed\u4ee3\u5c42 (core/cognitive_iterator.py)"),
      p("\u201c\u5206\u6790 \u2192 \u9a8c\u8bc1 \u2192 \u8fed\u4ee3 \u2192 \u518d\u5206\u6790\u201d\u7684\u5b8c\u6574\u95ed\u73af\u3002"),
      table([2500, 6860], ["\u7ec4\u4ef6", "\u804c\u8d23"], [
        ["CognitiveIterator", "\u8ba4\u77e5\u8fed\u4ee3\u5f15\u64ce\u4e3b\u63a7"],
        ["ModelEvolver", "\u601d\u7ef4\u6a21\u5f0f\u8fdb\u5316\uff1a\u6307\u6570\u5e73\u6ed1\u66f4\u65b0 confidence\u3001\u72b6\u6001\u8fc1\u79fb"],
        ["ConfidenceCalibrator", "\u7f6e\u4fe1\u5ea6\u6821\u51c6\u5668\uff1a\u4e09\u7ef4\u6821\u51c6\u56e0\u5b50"],
        ["StrategyOptimizer", "\u7b56\u7565\u4f18\u5316\u5668\uff1a\u52a8\u6001\u8c03\u6574\u5b8f\u89c2/\u6280\u672f/\u66ff\u4ee3\u6743\u91cd"]
      ]),
      new Paragraph({ children: [new PageBreak()] }),

      // 5. 数据流向图
      h1("5. \u6570\u636e\u6d41\u5411\u56fe"),
      p("\u7cfb\u7edf\u7684\u6570\u636e\u6d41\u5411\u5206\u4e3a\u4e09\u6761\u4e3b\u7ebf\uff1a\u5206\u6790\u4e3b\u7ebf\u3001\u8ba4\u77e5\u8fed\u4ee3\u95ed\u73af\u3001\u6570\u636e\u6301\u4e45\u5316\u3002", { spacing: { before: 200, after: 200 } }),

      h2("5.1 \u5206\u6790\u4e3b\u7ebf\u6570\u636e\u6d41"),
      p("\u7528\u6237\u8f93\u5165 \u2192 \u8d44\u6e90\u5206\u7c7b\u5668 \u2192 \u52a8\u6001\u7b56\u7565\u5668 \u2192 \u601d\u7ef4\u6a21\u5f0f\u5e93 \u2192 \u5e76\u884c\u5206\u6790\u5f15\u64ce \u2192 \u903b\u8f91\u62c6\u89e3\u5668 \u2192 \u51b2\u7a81\u6d88\u89e3\u5668 \u2192 \u7f6e\u4fe1\u5ea6\u6821\u51c6\u5668 \u2192 \u7ed3\u679c\u683c\u5f0f\u5316\u5668 \u2192 \u8f93\u51fa", { spacing: { before: 150, after: 150 }, size: 22 }),

      h2("5.2 \u8ba4\u77e5\u8fed\u4ee3\u95ed\u73af\u6570\u636e\u6d41"),
      p("\u7528\u6237\u9a8c\u8bc1\u8f93\u5165 \u2192 \u9a8c\u8bc1\u5173\u8054\u5668 \u2192 \u601d\u7ef4\u6a21\u5f0f\u8fdb\u5316\u5668 \u2192 \u7b56\u7565\u4f18\u5316\u5668 \u2192 \u8fed\u4ee3\u65e5\u5fd7\u5e93 \u2192 \u3010\u56de\u6d41\u5230\u4e0b\u6b21\u5206\u6790\u3011", { spacing: { before: 150, after: 150 }, size: 22 }),

      h2("5.3 \u6570\u636e\u6301\u4e45\u5316\u5b58\u50a8"),
      p("\u6240\u6709\u5173\u952e\u6570\u636e\u5747\u901a\u8fc7 SQLite \u6301\u4e45\u5316\u5b58\u50a8\uff1a"),
      table([3000, 3000, 3360], ["\u6570\u636e\u5e93\u6587\u4ef6", "\u6a21\u5757", "\u7528\u9014"], [
        ["results.db", "ResultStore", "\u5206\u6790\u7ed3\u679c\u6301\u4e45\u5316"],
        ["verification.db", "VerificationStore", "\u9a8c\u8bc1\u8bb0\u5f55"],
        ["iteration_log.db", "IterationLogStore", "\u8ba4\u77e5\u8fed\u4ee3\u65e5\u5fd7"],
        ["strategy_evolution.db", "StrategyEvolutionStore", "\u7b56\u7565\u8fdb\u5316\u5386\u53f2"],
        ["conclusions.db", "ConclusionStore", "\u51b2\u7a81\u6d88\u89e3\u7ed3\u8bba"],
        ["llm_cache.db", "LLMCache", "LLM \u54cd\u5e94\u7f13\u5b58"],
        ["chroma_db/", "VectorStore", "ChromaDB \u5411\u91cf\u5e93"]
      ]),
      new Paragraph({ children: [new PageBreak()] }),

      // 6. 关键设计决策
      h1("6. \u5173\u952e\u8bbe\u8ba1\u51b3\u7b56"),

      h2("6.1 \u5e76\u884c\u5206\u6790\u67b6\u6784"),
      p("\u4f7f\u7528 ThreadPoolExecutor(max_workers=2) \u5e76\u884c\u6267\u884c\u5b9a\u6027\u548c\u5f71\u54cd\u63a8\u6f14\uff0c\u4e0d\u786e\u5b9a\u6027\u91cf\u5316\u4f9d\u8d56\u524d\u4e24\u8005\u7ed3\u679c\u4e32\u884c\u6267\u884c\u3002\u6027\u80fd\u6536\u76ca\uff1a\u5206\u6790\u8017\u65f6\u4ece ~3\u6b21\u4e32\u884c LLM \u8c03\u7528\u964d\u81f3 ~2\u6b21\u5e76\u884c+1\u6b21\u4e32\u884c\u3002"),

      h2("6.2 RAG \u68c0\u7d22\u589e\u5f3a"),
      p("\u57fa\u4e8e ChromaDB + BAAI/bge-large-zh Embedding\uff0c\u9ed8\u8ba4\u68c0\u7d22 top_k=5\u3002RAG \u4ec5\u5728\u903b\u8f91\u62c6\u89e3\u9636\u6bb5\u4f7f\u7528\uff0c\u786e\u4fdd\u6838\u5fc3\u5224\u65ad\u57fa\u4e8e\u539f\u59cb\u4e8b\u4ef6\u6587\u672c\u3002\u652f\u6301 fallback_on_error \u964d\u7ea7\u4e3a\u65e0\u4e0a\u4e0b\u6587\u6a21\u5f0f\u3002"),

      h2("6.3 \u8ba4\u77e5\u8fed\u4ee3\u95ed\u73af"),
      p("\u201c\u5206\u6790 \u2192 \u9a8c\u8bc1 \u2192 \u8fed\u4ee3 \u2192 \u518d\u5206\u6790\u201d\u7684\u5b8c\u6574\u95ed\u73af\u3002\u901a\u8fc7\u5386\u53f2\u9a8c\u8bc1\u7ed3\u679c\u4e0d\u65ad\u4f18\u5316\u601d\u7ef4\u6a21\u5f0f\u548c\u5206\u6790\u7b56\u7565\uff0c\u5b9e\u73b0\u7cfb\u7edf\u7684\u81ea\u6211\u8fdb\u5316\u3002"),

      h2("6.4 \u51b2\u7a81\u6d88\u89e3\u7b56\u7565"),
      p("\u6838\u5fc3\u539f\u5219\uff1a\u6c38\u4e0d\u8986\u76d6\u65e7\u7ed3\u8bba\u3002\u65e7\u7248\u672c\u6807\u8bb0 deprecated\uff0c\u65b0\u7ed3\u8bba\u6dfb\u52a0\u8fb9\u754c\u6761\u4ef6\u3002\u652f\u6301 direct/scope/temporal/none \u56db\u79cd\u51b2\u7a81\u7c7b\u578b\u7684\u5dee\u5f02\u5316\u5904\u7406\u3002"),

      h2("6.5 \u591a\u7ea7\u7f13\u5b58\u7b56\u7565"),
      p("\u56db\u5c42\u7f13\u5b58\u4f53\u7cfb\uff1aLLM \u54cd\u5e94\u7f13\u5b58\uff081\u5c0f\u65f6 TTL\uff09\u3001\u5206\u6790\u7ed3\u679c\u7f13\u5b58\uff0830\u5206\u949f TTL\uff09\u3001Embedding \u7f13\u5b58\uff08\u6301\u4e45\uff09\u3001\u6570\u636e\u91c7\u96c6\u7f13\u5b58\uff085\u5206\u949f TTL\uff09\u3002"),

      h2("6.6 \u6570\u636e\u6e90\u964d\u7ea7\u673a\u5236"),
      p("AkShare \u4e3b\u6570\u636e\u6e90 + Tushare \u964d\u7ea7\u5907\u7528\u3002\u542f\u52a8\u65f6\u5065\u5eb7\u68c0\u67e5\uff0c\u4e0d\u53ef\u7528\u65f6\u81ea\u52a8\u79fb\u9664\u3002\u83b7\u53d6\u884c\u60c5\u65f6\u6309\u4f18\u5148\u7ea7\u904d\u5386\uff0c\u4efb\u4e00\u6210\u529f\u5373\u8fd4\u56de\u3002"),

      h2("6.7 \u601d\u7ef4\u6a21\u5f0f\u7248\u672c\u7ba1\u7406"),
      p("\u601d\u7ef4\u6a21\u5f0f\u4fdd\u5b58\u4e3a {name}_v{version} \u7684\u6587\u6863 ID\u3002\u65b0\u7248\u672c\u4fdd\u5b58\u65f6\u65e7\u7248\u672c\u6807\u8bb0 deprecated\uff08\u5185\u5bb9\u6e05\u7a7a\uff0c\u72b6\u6001\u66f4\u65b0\uff09\u3002\u68c0\u7d22\u65f6\u8fc7\u6ee4 is_active() \u72b6\u6001\u3002\u6c38\u4e0d\u7269\u7406\u5220\u9664\uff0c\u652f\u6301\u5386\u53f2\u8ffd\u6eaf\u3002"),

      h2("6.8 \u7f6e\u4fe1\u5ea6\u6821\u51c6\u8bbe\u8ba1"),
      p("\u6821\u51c6\u516c\u5f0f\uff1acalibrated = raw_confidence * factor\u3002factor \u57fa\u4e8e\u5386\u53f2\u9a8c\u8bc1\u51c6\u786e\u7387\u504f\u79bb 0.5 \u7684\u7a0b\u5ea6\uff1afactor = 1.0 + (accuracy - 0.5) * 0.5\u3002\u6821\u51c6\u540e\u9650\u5236\u5728 [0.05, 0.99]\uff0c\u907f\u514d\u8fc7\u5ea6\u4fee\u6b63\u3002"),
      new Paragraph({ children: [new PageBreak()] }),

      // 7. 数据库存储汇总
      h1("7. \u6570\u636e\u5e93\u5b58\u50a8\u6c47\u603b"),
      p("\u7cfb\u7edf\u4f7f\u7528\u591a\u4e2a SQLite \u6570\u636e\u5e93\u548c ChromaDB \u5411\u91cf\u5e93\u5206\u522b\u5b58\u50a8\u4e0d\u540c\u7c7b\u578b\u7684\u6570\u636e\u3002", { spacing: { before: 200, after: 200 } }),
      table([3000, 3000, 3360], ["\u6570\u636e\u5e93\u6587\u4ef6", "\u6a21\u5757", "\u7528\u9014"], [
        ["results.db", "ResultStore", "\u5206\u6790\u7ed3\u679c\u6301\u4e45\u5316\uff0c\u652f\u6301 sentiment/horizon/stock_code \u7d22\u5f15"],
        ["verification.db", "VerificationStore", "\u9a8c\u8bc1\u8bb0\u5f55\uff0c\u652f\u6301\u7edf\u8ba1\u67e5\u8be2\u548c\u5f85\u9a8c\u8bc1\u5217\u8868"],
        ["iteration_log.db", "IterationLogStore", "\u8ba4\u77e5\u8fed\u4ee3\u65e5\u5fd7\uff0c\u652f\u6301\u5ba1\u8ba1\u548c\u56de\u6eda"],
        ["strategy_evolution.db", "StrategyEvolutionStore", "\u7b56\u7565\u8fdb\u5316\u5386\u53f2\uff0c\u4fdd\u5b58\u5404\u5468\u671f\u4f18\u5316\u540e\u7684\u6743\u91cd"],
        ["conclusions.db", "ConclusionStore", "\u51b2\u7a81\u6d88\u89e3\u7ed3\u8bba\uff0c\u652f\u6301\u8de8\u4f1a\u8bdd\u8ffd\u6eaf"],
        ["llm_cache.db", "LLMCache", "LLM \u54cd\u5e94\u7f13\u5b58\uff0cTTL\u8fc7\u671f\u3001\u81ea\u52a8\u6e05\u7406"],
        ["chroma_db/", "VectorStore", "ChromaDB \u5411\u91cf\u5e93\uff0c\u542b\u91d1\u878d\u77e5\u8bc6\u548c\u601d\u7ef4\u6a21\u5f0f\u96c6\u5408"]
      ]),
      new Paragraph({ children: [new PageBreak()] }),

      // 8. 配置文件说明
      h1("8. \u914d\u7f6e\u6587\u4ef6\u8bf4\u660e"),
      p("\u7cfb\u7edf\u914d\u7f6e\u6587\u4ef6\u4f4d\u4e8e config/settings.yaml\uff0c\u652f\u6301 YAML + \u73af\u5883\u53d8\u91cf\u63d2\u503c\u3002", { spacing: { before: 200, after: 200 } }),
      table([3500, 2500, 3360], ["\u914d\u7f6e\u9879", "\u9ed8\u8ba4\u503c", "\u8bf4\u660e"], [
        ["llm.provider", "kimi", "LLM \u63d0\u4f9b\u5546\uff08kimi/local\uff09"],
        ["knowledge.vector_db.path", "./chroma_db", "\u5411\u91cf\u5e93\u8def\u5f84"],
        ["knowledge.embedding.model", "BAAI/bge-large-zh", "Embedding \u6a21\u578b"],
        ["analysis.top_k_retrieval", "5", "RAG \u68c0\u7d22\u6761\u6570"],
        ["cognitive_iteration.enabled", "true", "\u8ba4\u77e5\u8fed\u4ee3\u5f00\u5173"],
        ["cognitive_iteration.learning_rate", "0.1", "\u601d\u7ef4\u6a21\u5f0f\u5b66\u4e60\u7387"],
        ["cognitive_iteration.model_suspend_threshold", "0.3", "\u601d\u7ef4\u6a21\u5f0f\u6302\u8d77\u9608\u503c"],
        ["cognitive_iteration.auto_iterate_on_verify", "true", "\u9a8c\u8bc1\u540e\u81ea\u52a8\u8fed\u4ee3"],
        ["conflict_resolution.auto_resolve", "true", "\u81ea\u52a8\u51b2\u7a81\u6d88\u89e3"],
        ["conflict_resolution.preserve_history", "true", "\u4fdd\u7559\u5386\u53f2\u7ed3\u8bba"]
      ]),

      new Paragraph({ spacing: { before: 400 } }),
      new Paragraph({
        alignment: AlignmentType.CENTER,
        children: [new TextRun({ text: "--- \u6587\u6863\u7ed3\u675f ---", font: "Microsoft YaHei", size: 20, color: "888888" })]
      })
    ]
  }]
});

Packer.toBuffer(doc).then(buffer => {
  fs.writeFileSync("FinSage_\u4e1a\u52a1\u6d41\u7a0b\u4e0e\u7cfb\u7edf\u67b6\u6784\u8bf4\u660e.docx", buffer);
  console.log("\u6587\u6863\u751f\u6210\u6210\u529f: FinSage_\u4e1a\u52a1\u6d41\u7a0b\u4e0e\u7cfb\u7edf\u67b6\u6784\u8bf4\u660e.docx");
});
