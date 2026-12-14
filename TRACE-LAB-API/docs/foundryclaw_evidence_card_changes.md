# FounDryClaw 侧改动记录：在对话里从论文建证据卡

本文件随 TRACE 分支 `embedding-evidence-card` 存放。FounDryClaw 一侧的改动不在任何 git 仓库里提交：git 跟踪的三个文件相对
FounDryClaw_Web `master` 0ff1ff3，git 忽略的 `skills/`、`tools/` 里的 trace-collab 工具和技能相对 tool-skills 34ad0e6
里的同名文件（这两处在 tool-skills 里最后一次修改是 265d4dc）。下面的补丁记录完整改动，需要时按“恢复步骤”打上。

版本：

- 第一版（12-07）：模型逐页读“阅读包”起草，一轮最多 3 篇论文。12-07 存档后在 FounDryClaw 一侧撤销，改试 FounDryClaw
  技能 pdf-to-evidence-card（不经 TRACE，已存档到 `301-group-agent-issue\evidence_card\archive\pdf-to-evidence-card_2026-12-08\`
  并从 `skills/` 删除）。
- 第二版（12-08，当前）：重新接回 TRACE，并让一次能处理更多论文。TRACE 给每篇论文生成约 9000 字符的摘要（摘要段、
  按行重建的表格和表注、带条件和产率的句子），模型读摘要而不是全文；一次调用最多 40 个 PDF，一条消息起草 20 篇，
  其余的下一条消息“继续”。本文件的补丁是第二版。

配套的 TRACE 改动在本分支：`/evidence/papers`、`/evidence/packets`、`/evidence/digests`、`/evidence/page`、`/evidence/drafts`、
`/evidence/sheet`、`/evidence/accept`、`/evidence/work`、`/evidence/remove`，`GET /evidence?include_hidden=true`，Excel 默认
CSV 保存后 “?” 字符的恢复（`restored_cells`），pdftotext 的查找顺序（`PDFTOTEXT`、PATH、Git for Windows 自带的那份），
以及第二版新加的 `chem_agent_bo/lab/paper_digest.py`（摘要、表格行重建、页视图）、论文编号（P1、P2……）、草稿里的
`no_findings` 行、引文小毛病的自动修正（`tidy_quote`）和 `quote_not_found` 的原因说明（`hint`），命令行 `evidence-page`。
FounDryClaw 的工具调用这些接口，所以用 FounDryClaw 改动时 TRACE 也要用本分支。

## 改动一览

| 文件（相对 FounDryClaw_Web 根目录） | 受 git 跟踪 | 作用 |
|---|---|---|
| `tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py` | 否（`tools/` 被 .gitignore 忽略） | 新增 8 个证据卡工具，改写 `import_evidence` 的撤销 |
| `tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md` | 否 | 工具说明同步 |
| `skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md` | 否（`skills/` 被 .gitignore 忽略） | “从论文起草证据卡”流程、只建证据卡时不生成推荐、撤销与重新上传、一条消息 20 篇 |
| `skills/Device/XmartChem/.claude/skills/trace-collab-skill/references/evidence-drafting.md` | 否（新文件） | 给模型的起草指南（读摘要、引用规则） |
| `api/app/services/chat_service.py` | 是 | MCP 工具结果里的 `written_files` 作为下载文件（审阅表的下载卡片） |
| `api/app/repositories/chat_repo.py` | 是 | 删除对话时一并删除 CLI 会话映射 |
| `web/src/app/sci/page.tsx` | 是 | 删除当前对话 / 当前项目后清空对话 ID |

基线：git 跟踪的文件相对 FounDryClaw_Web 0ff1ff3；`skills/`、`tools/` 下的文件相对 tool-skills 34ad0e6 里的同名文件
（补丁的 `a/` 一侧就是 tool-skills 的版本）。

## 1. trace-collab 工具（`tools/Device/XmartChem/.claude/tools/trace-collab/`）

`trace_collab.py`（+603 / -20）：

- 新增从论文建证据卡的 7 个工具：
  - `evidence_add_papers`：把上传的 PDF 逐个交给 TRACE `/evidence/papers`（每次调用最多 40 个，每个 20 MB 以内；不是 PDF
    的文件只让它自己失败），返回每篇的编号、TRACE 猜的标题和状态；扫描件返回 `needs_ocr`，加过的论文返回
    `already_added`。对还没起草的论文取 `/evidence/digests`，把前 20 篇的摘要按每文件约 4 篇 / 24000 字符写进用户工作区
    `trace_evidence/<项目>/digests/`（文件开头是引用规则），连同 `context.json`；其余的返回在 `waiting` 里。每一轮给出新的
    草稿文件名，并在 `rounds/<草稿文件名>.json` 里记下这一轮的论文编号。
  - `evidence_digests`：下一批（最多 20 篇）没起草的论文的摘要，或指定编号的论文；用户说“继续”时用。
  - `evidence_page`：`/evidence/page`，某篇论文一页的全部表格行和句子，摘要里写着 `see: evidence_page P2 3` 时用。
  - `evidence_check_drafts`：把模型写的草稿 `.jsonl` 交给 `/evidence/drafts`，返回核对结果（被拒的每条及原因，TRACE
    给出 `hint` 时附在 `Why:` 后）、`no_findings_papers`，以及 `left_out_this_round`（这一轮的论文里还没有任何草稿行的）
    和 `not_drafted_later`（不在这一轮、还没起草的）。
  - `evidence_review_sheet`：`/evidence/sheet` 生成审阅表 CSV（UTF-8 带 BOM），写进同一文件夹，并在 `written_files`
    里列出，后端据此给出下载卡片。
  - `evidence_accept`：读研究者填好的审阅表（UTF-8 或 GB18030），交给 `/evidence/accept`；有一行有问题就整张不导入。
  - `evidence_status`：`/evidence/work`，查看论文（各自的 `drafting` 状态、`not_drafted`）、草稿、审阅表进行到哪一步。
- 新增 `remove_evidence`：按 `card_id` 删除证据卡（TRACE `/evidence/remove`），可以删到一张不剩；删掉的卡存到工作区
  `trace_projects/_evidence_snapshots/<项目>_removed_<时间>.jsonl`，返回的 `undo` 能把它们追加回去。
- `import_evidence` 的撤销：追加导入、或原来没有卡的项目，`undo` 改为只删这次加入的卡的 `remove_evidence`；替换导入
  仍用快照整体替换。快照改用 `/evidence?include_hidden=true`，保存每张卡的全部字段；导入失败时删掉刚存的快照。
- `evidence_accept` 不存快照，`undo` 是只删这张表加入的卡的 `remove_evidence`（原来没有卡的项目也能撤销回 0 张）。
- 会改动项目的新工具（只读的 `evidence_status`、`evidence_digests`、`evidence_page` 除外）和原有工具一样先检查项目所有者；
  工具总数 19 → 27。

`TOOL.md`（+37 / -8）：同步说明上述工具、摘要、撤销方式和所有者限制。

## 2. trace-collab-skill（`skills/Device/XmartChem/.claude/skills/trace-collab-skill/`）

`SKILL.md`（+71 / -7）：

- 上传文件的类型里加上论文 PDF 和填好 `decision` 列的审阅表。
- 用户只想用论文建证据卡时：项目不存在就只用设计空间建项目，建成后直接进入“从论文起草证据卡”，整个过程不调用
  `ask_recommendations`。
- “从论文起草证据卡”分两轮：第一轮 `evidence_add_papers` → 读 `context.json` 和摘要文件 → 写草稿（这一轮每篇论文都要有
  行：发现或 `no_findings`）→ `evidence_check_drafts`（被拒的最多修正一次，补上 `left_out_this_round`）→
  `evidence_review_sheet`，按反应类型分组回复每篇的编号、标题、起草和通过条数、没有发现的原因和填表方法，本轮结束；
  还有论文没起草时用户说“继续”，`evidence_digests` 拿下一批。第二轮研究者上传审阅表 → `evidence_accept` →
  `evidence_preview`，说明 `undo`。撤销后恢复或重新上传改好的表时直接 `evidence_accept`；只有重新生成审阅表时才先再调用
  一次 `evidence_check_drafts`。
- 新增 `remove_evidence`、`evidence_digests`、`evidence_page` 的说明；所有者限制列表和工具速查加上新工具。

`references/evidence-drafting.md`（新文件，+119 / -0）：
给模型的起草指南：摘要的结构和前缀（`[pN]`、`[pN row]`、`[pN note]`、`★`）、草稿字段、编号代替 `source_id`、
`no_findings` 行、映射状态、逐字引用和页码、表格行和正文句子不能拼在一条引文里、`variable_scope` 只写比较过的变量、
summary 里的数字必须在引文里、变量名照 `context.json`、示例卡。

## 3. 后端：审阅表下载卡片（`api/app/services/chat_service.py`，+24 / -0）

MCP 工具自己写文件时（如 `evidence_review_sheet` 写审阅表），Write/Edit 和 shell 输出的检测都看不到这个文件。现在
记下本轮的 MCP 工具调用，读取其 JSON 结果里的 `written_files`，作为本轮生成的文件提供下载（回复下方的下载卡片）。

## 4. 删除对话后对话 ID 被沿用（`api/app/repositories/chat_repo.py`、`web/src/app/sci/page.tsx`）

测试中发现的通用问题，与证据卡本身无关：

- 页面：删除当前打开的对话、且它是项目里唯一的对话时，只清空了消息，没有清空对话 ID；下一条消息仍用被删对话的 ID
  发送，后端重新建出同 ID 的对话文件。删除当前项目时也一样。现在前者调用 `startNewConversation`，后者清空对话 ID。
- 后端：`delete_conversation` 只删对话 JSON，留下 `<项目>/claude/<id>.json`（CLI 会话映射），同 ID 重新建出的对话会
  接着已删除对话的 CLI 会话，模型能看到已删除的消息（12-07 bbb 的对话就是这样）。现在删除对话时一并删掉映射。
- 验证：临时目录下的自检 16 项通过（换回旧的 `delete_conversation` 时 4 项失败）；ESLint 和 tsc 通过。

## 恢复步骤

1. TRACE 切到（或合并）`embedding-evidence-card`，重启 TRACE。
2. 在 FounDryClaw_Web 根目录从本文件取出补丁并打上（`skills/`、`tools/` 不受 git 跟踪，补丁直接改工作区里的文件）：

```powershell
cd D:\Git_projects\FounDryClaw_Web
```

```powershell
python -c "import re,subprocess,pathlib; f=chr(96)*5; t=subprocess.run(['git','-C',r'D:\Git_projects\Trace_Lab','show','embedding-evidence-card:TRACE-LAB-API/docs/foundryclaw_evidence_card_changes.md'],capture_output=True,check=True).stdout.decode('utf-8'); pathlib.Path('evidence_card.patch').write_bytes(''.join(re.findall('^'+f+'diff\n(.*?)^'+f+'$', t, re.S|re.M)).encode('utf-8'))"
```

```powershell
git apply --check evidence_card.patch
```

```powershell
git apply evidence_card.patch
```

```powershell
Remove-Item evidence_card.patch
```

3. 重启 FounDryClaw 后端，前端重新加载（不是开发服务器时重新构建）。

## 相关测试材料（不在本分支）

- 测试计划与结果：`D:\Git_projects\301-group-agent-issue\evidence_card\trace_evidence_card_test_plan_2026-12-07.md`
- 开发自检：`D:\Git_projects\301-group-agent-issue\test_kit\dev_checks\validate_evidence_kit.py`、
  `validate_evidence_flow.py`（第一版时 39 + 33 项全部通过；第二版的结果见测试计划）。
- 第二版的 TRACE 测试：`tests/test_lab_paper_digest.py`（摘要、表格行、编号、`no_findings`、引文修正和原因说明）和
  `tests/test_lab_evidence_api.py` 里的 `/evidence/digests`、`/evidence/page`。
- 12-07 bbb 对话测试：E0–E4 通过；E3 用 Excel 默认“CSV（逗号分隔）”保存的路径（`restored_cells`）还没在对话里测到。

## 补丁

### `tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md`

`````diff
diff --git a/tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md b/tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md
index 90c1ad5..1bb2a91 100644
--- a/tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md
+++ b/tools/Device/XmartChem/.claude/tools/trace-collab/TOOL.md
@@ -1,6 +1,6 @@
 ---
 name: trace-collab
-description: 操作 TRACE Lab 闭环实验推荐工作流：创建/查询/检查项目（一次上传设计空间、描述符表、历史实验、证据卡，全有或全无）、导入已有项目（文件夹、zip 或上传的项目文件，连同历史推荐批次和 trace）、修改项目设置、补充描述符表、导入证据卡、生成候选推荐（ask）、提交实验结果（tell）、查看推荐/观测/证据/决策 trace，以及重置项目运行状态。
+description: 操作 TRACE Lab 闭环实验推荐工作流：创建/查询/检查项目（一次上传设计空间、描述符表、历史实验、证据卡，全有或全无）、导入已有项目（文件夹、zip 或上传的项目文件，连同历史推荐批次和 trace）、修改项目设置、补充描述符表、导入证据卡、从论文 PDF 起草证据卡（逐条核对后生成审阅表，研究者标注后导入）、生成候选推荐（ask）、提交实验结果（tell）、查看推荐/观测/证据/决策 trace，以及重置项目运行状态。
 ---
 
 # trace-collab (local/in-process tool)
@@ -17,13 +17,39 @@ its own tool call, returning structured JSON directly. Design-space, historical-
 and result rows can be passed either as JSON or as raw CSV text (parsed server-side), so an
 uploaded CSV can be forwarded as-is instead of being retyped as JSON.
 
-Tools (19): `health`, `list_projects`, `project_summary`, `create_project`, `import_project`, `unregister_project`,
+Tools (27): `health`, `list_projects`, `project_summary`, `create_project`, `import_project`, `unregister_project`,
 `import_observations`,
 `ask_recommendations`, `tell_results`, `get_recommendations`, `get_observations`, `get_evidence`,
 `evidence_preview`, `get_trace`, `reset_project`, plus `check_project` (errors/warnings/facts), `update_project_config`
 (change planner, seed, batch size, controller mode without recreating the project),
-`add_descriptor_table` (per-option numeric table for one variable, explicit aliases only) and
-`import_evidence` (strictly validated evidence cards).
+`add_descriptor_table` (per-option numeric table for one variable, explicit aliases only),
+`import_evidence` (strictly validated evidence cards), `remove_evidence` (by card_id, the undo of an import or an
+accepted sheet), and the evidence-from-papers steps `evidence_add_papers`, `evidence_digests`, `evidence_page`,
+`evidence_check_drafts`, `evidence_review_sheet`, `evidence_accept`, `evidence_status`.
+
+Evidence cards from papers (TRACE's `/evidence/papers`, `/digests`, `/page`, `/drafts`, `/sheet`, `/accept`, `/work`):
+`evidence_add_papers` sends uploaded PDFs (one request each, at most 40 per call, 20 MB each; a file that is not a PDF
+fails alone) and gets back each paper's label (P1, P2, ... per project), guessed title and status; scanned PDFs come
+back `needs_ocr` (no OCR), a paper added before comes back `already_added`. For up to 20 papers not drafted yet it writes
+the project's `context.json` and their digests into `workspace/<device>/<user>/trace_evidence/<project_id>/digests/`
+(4 papers / ~24k characters per file, each file headed by the quoting rules). A digest is TRACE's ~9000-character view
+of a paper: abstract, tables rebuilt one row per line (cells joined by " | ") with their notes, and the condition / yield
+sentences, all with `[pN]` / `[pN row]` / `[pN note]` prefixes; TRACE checks quotes against the same row text. Papers past
+20 come back as `waiting` for the next chat message, where `evidence_digests` (default: the ready papers with no line in
+any drafts file; or named labels) writes the next digests. `evidence_page` returns every row and sentence of one page
+for what a digest leaves out. The model drafts findings into the round's `drafts_file` by the skill's
+`references/evidence-drafting.md` (a paper with nothing for the project gets one `no_findings` line); the papers of each
+round are kept in `rounds/<drafts file>.json`. `evidence_check_drafts` sends that file and returns the check (counts,
+each rejected draft with its errors and TRACE's `Why:` hint, the no-findings papers, `left_out_this_round` = papers of
+the round with no line yet, `not_drafted_later`). `evidence_review_sheet` writes the review sheet CSV
+(UTF-8 with BOM) into the same folder and lists it in `written_files`, which the backend offers as a download.
+`evidence_accept` reads the filled sheet (UTF-8 or GB18030) and imports only the rows marked `accept` after TRACE
+re-checked them; any problem row stops the whole import. Its `undo` is `remove_evidence` with exactly the `card_ids` the
+sheet added (TRACE's `/evidence/remove`): cards added before or since stay, and a project that had no cards goes back to
+none -- also the way to build a project's cards from papers alone and start a round over. A sheet saved with Excel's plain
+"CSV" (GBK on Chinese Windows) has '?' for characters such as ﬀ, ∼, −; TRACE puts them back from the sheet it built
+(`restored_cells`, passed on with an `encoding_note`), and the fill instructions ask for CSV UTF-8. `evidence_status`
+shows progress (each paper's `drafting` state and `not_drafted`). TRACE needs `pdftotext` (poppler).
 
 `create_project` uploads the design space, descriptor tables, historical observations and evidence
 cards in one all-or-nothing request. `ask_recommendations` uses the project's own `controller_mode`
@@ -47,13 +73,16 @@ Uploaded files are read by the tool itself: `create_project` (`design_records_fi
 `add_descriptor_table` and `import_evidence` (`file`) take the absolute path from the upload note, restricted to the
 user's uploads/workspace (and `TRACE_IMPORT_ALLOWED_ROOTS`), UTF-8 or GB18030, at most 20 MB. A model copying a file
 into a text argument can rewrite it (it once imported made-up evidence cards), so the text arguments are only for
-data typed in the chat. `import_evidence` saves the current cards to `trace_projects/_evidence_snapshots/` first and
-returns `snapshot_file` plus an `undo` call.
+data typed in the chat. `import_evidence` saves the current cards (every card, every field: TRACE's
+`/evidence?include_hidden=true`) to `trace_projects/_evidence_snapshots/` first and returns `snapshot_file` plus an
+`undo` call: `remove_evidence` for the cards it added (append, or a project that had no cards), else a replace import
+of the snapshot. `remove_evidence` saves the cards it removed there too (`removed_cards_file`, from TRACE's
+`removed_cards`); its `undo` appends them back.
 
 Owners: the TRACE service is shared, so all projects stay visible, with `owner`/`yours` in `list_projects` and
 `project_summary` (recorded in `data/trace_project_owners.json` by `create_project`/`import_project`). Tools that change
-a project (ask, tell, import_observations, update_project_config, add_descriptor_table, import_evidence, reset,
-unregister, create with overwrite) refuse another user's project until the user confirmed and the call passes
+a project (ask, tell, import_observations, update_project_config, add_descriptor_table, import_evidence,
+remove_evidence, the evidence-from-papers steps except evidence_status, reset, unregister, create with overwrite) refuse another user's project until the user confirmed and the call passes
 `others_project_ok: true`. Projects from before the record have owner `unknown` and are not restricted.
 
 Keys: `ask_recommendations` and `tell_results` send the chat user's OPENAI-API-KEY (设置 → 密钥管理) to TRACE as `llm`
`````

### `tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py`

`````diff
diff --git a/tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py b/tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py
index 8dd4215..e3c0569 100644
--- a/tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py
+++ b/tools/Device/XmartChem/.claude/tools/trace-collab/trace_collab.py
@@ -26,8 +26,17 @@ import_evidence expose the project check, editable settings, descriptor tables a
 import. ask_recommendations no longer forces controller_mode (the project's own setting wins), and
 API errors are returned as readable lines (see _describe_error). The project setting
 evidence_selection ('score' / 'per_variable') is editable through update_project_config, and
-evidence_preview shows which cards the decision agent is actually given (the paper-to-card drafting
-commands stay in the TRACE Lab CLI: they need PDFs on the server).
+evidence_preview shows which cards the decision agent is actually given.
+
+Evidence cards from papers (evidence_add_papers -> evidence_check_drafts -> evidence_review_sheet -> the chemist's
+accept/reject -> evidence_accept; evidence_digests for the next papers, evidence_page for a whole page, evidence_status
+for progress) use TRACE's paper-to-card API: PDFs, drafts and the filled sheet are sent as content; each paper's
+digest (abstract, table rows and notes, condition and yield sentences, about 9000 characters), context.json and the
+review sheet are written into the user's workspace under `trace_evidence/<project_id>/`. Digests instead of whole
+papers let one chat message take about 20 papers. The model only drafts; TRACE checks every quote and number; only rows the chemist
+marked accept are imported. The review sheet is listed in `written_files`, which the backend offers for download.
+Undo of an accepted sheet (and of an append import) is remove_evidence with exactly the card_ids it added, so cards
+added since stay and a project that had no cards goes back to none.
 
 Readers return compact views by default (see "Output slimming"); full=true gives the API's whole answer.
 
@@ -44,6 +53,7 @@ Note for deployment: tool_backing_service re-executes this file for every new ch
 silently drops the whole tool if the import fails -- import it once with the app's venv after any edit.
 """
 
+import base64
 import csv
 import io
 import json
@@ -1494,8 +1504,8 @@ _IMPORT_EVIDENCE_SCHEMA = {
         "project_id": {"type": "string"},
         "file": {
             "type": "string",
-            "description": ("Absolute path of the uploaded evidence file (.jsonl or .csv), or a snapshot_file from an "
-                            "earlier import_evidence. Always use this for a file: the cards are imported exactly as "
+            "description": ("Absolute path of the uploaded evidence file (.jsonl or .csv), or a snapshot_file / "
+                            "removed_cards_file from an earlier import_evidence / remove_evidence. Always use this for a file: the cards are imported exactly as "
                             "the file holds them. Give exactly one of file, cards, jsonl, csv."),
         },
         "cards": {
@@ -1524,7 +1534,10 @@ _IMPORT_EVIDENCE_SCHEMA = {
         "be one of direct, same_start_end, same_reaction_family, variable_level, background, out_of_scope -- "
         "anything else is an error, never silently changed. The error lists every problem card. For a file the "
         "user uploaded, pass its path in `file`. Before importing, the current cards are saved to `snapshot_file`; "
-        "to undo, import_evidence(file=<snapshot_file>, mode=\"replace\"). Use get_evidence afterwards to see what is stored."
+        "`undo` reverses the import: remove_evidence for the cards it added (append, or a project that had no cards), "
+        "or a replace import of the snapshot. Use get_evidence afterwards to see what is stored. "
+        "Cards drafted from papers in this chat are never imported here: they go through evidence_review_sheet and "
+        "the chemist's review, then evidence_accept."
     ),
     _IMPORT_EVIDENCE_SCHEMA,
 )
@@ -1537,34 +1550,596 @@ async def import_evidence(args: dict) -> dict:
             payload["jsonl"] = payload["jsonl"].lstrip("﻿")
         if isinstance(payload.get("csv"), str):
             payload["csv"] = payload["csv"].lstrip("﻿")
-        payload["mode"] = str(args.get("mode") or "append")
-        snapshot = await _snapshot_evidence(project_id)
-        result = await _request("POST", _project_path(project_id, "/evidence/import"), payload, timeout=60.0)
-        if snapshot and isinstance(result, dict):
-            result = {**result, "snapshot_file": snapshot,
-                      "undo": f"import_evidence(project_id=\"{project_id}\", file=\"{snapshot}\", mode=\"replace\")"}
+        mode = payload["mode"] = str(args.get("mode") or "append")
+        snapshot, cards_before = await _snapshot_evidence(project_id)
+        try:
+            result = await _request("POST", _project_path(project_id, "/evidence/import"), payload, timeout=60.0)
+        except Exception:
+            _discard(snapshot)
+            raise
+        if not isinstance(result, dict):
+            return result
+        added = [str(card_id) for card_id in result.get("card_ids") or []]
+        result = {**result, **({"snapshot_file": snapshot} if snapshot else {})}
+        if added and (mode == "append" or cards_before == 0):
+            # Only the cards this import added go; cards added since stay (a replace of the snapshot would drop them).
+            result["undo"] = (_remove_call(project_id, added) if len(added) <= 30 else
+                              f"remove_evidence(project_id={json.dumps(project_id)}, card_ids=<the card_ids above>)")
+        elif snapshot:
+            result["undo"] = f"import_evidence(project_id=\"{project_id}\", file=\"{snapshot}\", mode=\"replace\")"
         return result
 
     return await _run(_do)
 
 
-async def _snapshot_evidence(project_id: str) -> str | None:
-    """Save the project's current cards as JSONL in the user's workspace, so an import can be undone exactly
-    (TRACE's own backup lives on the server where the chat cannot reach it). None when there is nothing to save."""
-    if not FOUNDRYCLAW_USER_ID:
-        return None
-    data = await _request("GET", _project_path(project_id, "/evidence"))
+async def _snapshot_evidence(project_id: str) -> tuple[str | None, int]:
+    """(file, card count): save the project's current cards as JSONL in the user's workspace, so a replace import
+    can be undone exactly (TRACE's own backup lives on the server where the chat cannot reach it). The file is None
+    when there is nothing to save or no chat user."""
+    data = await _request("GET", _project_path(project_id, "/evidence?include_hidden=true"))  # every card, every field
     cards = [card for card in (data or {}).get("cards", []) if isinstance(card, dict)] if isinstance(data, dict) else []
-    if not cards:
+    return _save_cards(project_id, cards), len(cards)
+
+
+def _save_cards(project_id: str, cards: list[dict], label: str = "") -> str | None:
+    """Write cards as JSONL under trace_projects/_evidence_snapshots/ in the user's workspace (None if no cards/user)."""
+    if not FOUNDRYCLAW_USER_ID or not cards:
         return None
     workdir, _ = _import_roots()
     folder = workdir / "trace_projects" / "_evidence_snapshots"
     folder.mkdir(parents=True, exist_ok=True)
-    path = folder / f"{project_id}_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
+    path = folder / f"{project_id}_{label}{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
     path.write_text("".join(json.dumps(card, ensure_ascii=False) + "\n" for card in cards), encoding="utf-8")
     return str(path)
 
 
+def _discard(path: str | None) -> None:
+    """Delete a snapshot that is not needed after all (the import failed)."""
+    if path:
+        Path(path).unlink(missing_ok=True)
+
+
+def _remove_call(project_id: str, card_ids: list[str]) -> str:
+    return f"remove_evidence(project_id={json.dumps(project_id)}, card_ids={json.dumps(card_ids, ensure_ascii=False)})"
+
+
+def _card_id_list(value: Any) -> list[str]:
+    """card_ids as a list, also when the model sent one id or a JSON array as a string."""
+    if isinstance(value, str):
+        text = value.strip()
+        if text.startswith("["):
+            try:
+                value = json.loads(text)
+            except ValueError:
+                value = [text]
+        else:
+            value = [text]
+    return [str(item).strip() for item in (value or []) if str(item).strip()] if isinstance(value, list) else []
+
+
+_REMOVE_EVIDENCE_SCHEMA = {
+    "type": "object",
+    "properties": {
+        "project_id": {"type": "string"},
+        "card_ids": {"type": "array", "items": {"type": "string"}, "description": "card_id of each card to remove."},
+        "others_project_ok": _OTHERS_OK_PROPERTY,
+    },
+    "required": ["project_id", "card_ids"],
+}
+
+
+@tool(
+    "remove_evidence",
+    (
+        "Remove evidence cards by card_id -- the `undo` of evidence_accept and of an append import calls it with "
+        "exactly the cards they added. Only these cards go (cards added since stay), and a project can go back to "
+        "having no cards. TRACE backs up the old evidence file; the removed cards are saved in the user's workspace "
+        "(`removed_cards_file`) and `undo` puts them back. Remove only cards the user asked to remove."
+    ),
+    _REMOVE_EVIDENCE_SCHEMA,
+)
+async def remove_evidence(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        _guard_owner(args, project_id, "remove_evidence")
+        card_ids = _card_id_list(args.get("card_ids"))
+        if not card_ids:
+            raise ValueError("card_ids is required: the card_id of each card to remove (see get_evidence).")
+        data = await _request("POST", _project_path(project_id, "/evidence/remove"), {"card_ids": card_ids},
+                              timeout=60.0)
+        keys = ("removed", "removed_count", "not_found", "card_count", "backup_dir")
+        result = {"project_id": project_id, **{key: data[key] for key in keys if key in data}}
+        saved = _save_cards(project_id, [card for card in data.get("removed_cards") or [] if isinstance(card, dict)],
+                            "removed_")
+        if saved:
+            result.update(removed_cards_file=saved,
+                          undo=f"import_evidence(project_id=\"{project_id}\", file=\"{saved}\", mode=\"append\")")
+        return result
+
+    return await _run(_do)
+
+
+# --- Evidence cards from papers --------------------------------------------------------------------
+# TRACE's paper-to-card steps over its API: papers -> digests (each paper's abstract, its tables one row per line with
+# their notes, and its condition / yield sentences, about 9000 characters) -> drafts checked against the paper text ->
+# review sheet -> the chemist's accept/reject -> import of the accepted rows only. PDFs, drafts and sheets are read
+# and written here by path, never through the model; digests, context.json and the sheet land in the user's workspace
+# under trace_evidence/<project>/, which the agent can read and write. Drafting from digests instead of whole papers
+# is what lets one chat message take many papers.
+_MAX_PAPERS_PER_CALL = 40  # one TRACE request per PDF, so this only bounds how long one call runs
+_PAPERS_PER_MESSAGE = 20  # digests written per call: what one chat message drafts (the rest wait for the next)
+_DIGEST_FILE_PAPERS = 4  # papers per digest file ...
+_DIGEST_FILE_CHARS = 24_000  # ... and characters, so that the Read tool shows a whole file at once
+_DRAFTING_RULES = "references/evidence-drafting.md of trace-collab-skill"
+_DIGEST_HEADER = """\
+EVIDENCE DIGESTS -- TRACE project {project}, file {part} of {parts}: papers {labels}
+Each paper is a digest: its abstract, its tables rebuilt one row per line (cells joined by " | ") with the table's
+note, and its sentences on conditions and yields. Draft by {rules}. In short:
+- Quote the text after a [..] prefix word for word; "page" is the number in the prefix ([p3 row] -> 3).
+- Join pieces with " ... " only from one page and of one kind: [pN row] lines with each other and with their table's
+  [pN note]; [pN] sentences with each other. Never a row with a sentence (TRACE checks them against different text
+  layouts): put the row and the sentence in two findings.
+- "source_id" may be the paper's label (P3) or its source_id.
+- A paper with nothing for this project gets one line instead: {{"source_id": "P3", "no_findings": "<why, one sentence>"}}
+- "see: evidence_page P2 3" names a page the digest leaves out: call the evidence_page tool (paper P2, page 3).
+"""
+_SHEET_HOW_TO = (
+    "Give the sheet to the chemist: in the `decision` column write accept or reject on each row (empty = undecided); "
+    "summary, mapping_status, confidence and transferability_note may be edited, supporting_excerpt must stay word for "
+    "word as in the paper. In Excel, save it with Save As > CSV UTF-8 (Comma delimited) (CSV UTF-8（逗号分隔）); the "
+    "plain CSV format turns characters such as ﬀ, ∼ or − into '?' (TRACE puts them back where it can). Then upload the "
+    "filled sheet and call evidence_accept."
+)
+
+
+def _read_upload_bytes(path_value: Any, what: str) -> tuple[Path, bytes]:
+    """(path, bytes) of an uploaded PDF, with the same location rules as _read_upload."""
+    _, roots = _import_roots()
+    path = _importable(path_value, roots)
+    if not path.is_file():
+        raise ValueError(f"{what}: {path} is not a file.")
+    if path.suffix.lower() != ".pdf":
+        raise ValueError(f"{what}: {path.name} is not a .pdf file.")
+    if path.stat().st_size > _MAX_UPLOAD_BYTES:
+        raise ValueError(f"{what}: {path.name} is larger than 20 MB.")
+    raw = path.read_bytes()
+    if not raw.startswith(b"%PDF-"):
+        raise ValueError(f"{what}: {path.name} is not a PDF file (it does not start with %PDF-).")
+    return path, raw
+
+
+def _evidence_dir(project_id: str) -> Path:
+    """The user's working folder for one project's paper-to-card work."""
+    if not _HANDLE_PATTERN.match(project_id):
+        raise ValueError(f"`{project_id}` is not a TRACE project handle (see list_projects).")
+    workdir, _ = _import_roots()
+    return workdir / "trace_evidence" / project_id
+
+
+def _write_workspace_text(path: Path, text: str, *, bom: bool = False) -> str:
+    path.parent.mkdir(parents=True, exist_ok=True)
+    with path.open("w", encoding="utf-8-sig" if bom else "utf-8", newline="") as handle:
+        handle.write(text)
+    return str(path)
+
+
+def _issues(items: Any) -> list[str]:
+    return [
+        f"[{item.get('code')}] {_cut(str(item.get('message', '')), 300)}"
+        + (f" Why: {_cut(str(item['hint']), 300)}" if item.get("hint") else "")
+        for item in items or [] if isinstance(item, dict)
+    ]
+
+
+def _slim_verify(data: Any) -> Any:
+    """Counts, every rejected draft with its errors, the warnings of the drafts that passed, the no-findings papers."""
+    if not isinstance(data, dict):
+        return data
+    records = [item for item in data.get("records", []) if isinstance(item, dict)]
+    slim = {key: data[key] for key in ("drafts_file", "mode", "checked", "ok", "rejected", "duplicate", "no_findings",
+                                       "with_warnings", "by_code", "unreadable_lines") if key in data}
+
+    def where(item):
+        return f"{item.get('_draft_file', '')} line {item.get('_draft_line', '?')}"
+
+    slim["rejected_drafts"] = [
+        {"card_id": item.get("card_id") or item.get("source_id"), "where": where(item), "errors": _issues(item.get("errors"))}
+        for item in records if item.get("status") == "rejected"
+    ]
+    slim["passed_with_warnings"] = [
+        {"card_id": item.get("card_id"), "warnings": _issues(item.get("warnings"))}
+        for item in records if item.get("status") == "ok" and item.get("warnings")
+    ]
+    slim["duplicates"] = [
+        {"card_id": item.get("card_id"), "where": where(item), "warnings": _issues(item.get("warnings"))}
+        for item in records if item.get("status") == "duplicate"
+    ]
+    slim["no_findings_papers"] = [
+        {"source_id": item.get("source_id"), "why": _cut(str(item.get("no_findings", "")), 300)}
+        for item in records if item.get("status") == "skipped"
+    ]
+    return slim
+
+
+def _paper_entry(paper: dict[str, Any]) -> dict[str, Any]:
+    """One paper as the agent needs it: label, ids, status, the guessed title, tables, drafting state."""
+    keys = ("label", "source_id", "file", "status", "already_added", "page_count", "doi", "tables", "readable_tables",
+            "drafting", "note", "error")
+    entry = {key: paper[key] for key in keys if paper.get(key) not in (None, "")}
+    if entry.get("status") != "ready":
+        entry.pop("drafting", None)  # nothing to draft from
+    if paper.get("title"):
+        entry["title"] = _cut(str(paper["title"]), 160)
+    return entry
+
+
+def _digest_files(folder: Path, project_id: str, papers: list[dict[str, Any]]) -> list[dict[str, Any]]:
+    """Write the papers' digests a few per file; returns [{file, papers: [labels]}] in order."""
+    groups: list[list[dict[str, Any]]] = []
+    size = 0
+    for paper in papers:
+        digest = str(paper.get("digest") or "")
+        if not groups or len(groups[-1]) >= _DIGEST_FILE_PAPERS or size + len(digest) > _DIGEST_FILE_CHARS:
+            groups.append([])
+            size = 0
+        groups[-1].append(paper)
+        size += len(digest) + 2
+    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
+    files = []
+    for number, group in enumerate(groups, start=1):
+        labels = [str(paper.get("label") or paper.get("source_id")) for paper in group]
+        header = _DIGEST_HEADER.format(project=project_id, part=number, parts=len(groups), labels=", ".join(labels),
+                                       rules=_DRAFTING_RULES)
+        body = "\n\n".join(str(paper["digest"]).rstrip() for paper in group)
+        file = _write_workspace_text(folder / "digests" / f"digests_{stamp}_{number:02d}.txt", f"{header}\n{body}\n")
+        files.append({"file": file, "papers": labels})
+    return files
+
+
+def _round_path(drafts_file: Path) -> Path:
+    """trace_evidence/<project>/rounds/<drafts file stem>.json: the labels of the papers given for that drafts file."""
+    return drafts_file.parent.parent / "rounds" / f"{drafts_file.stem}.json"
+
+
+def _round_papers(drafts_file: Path) -> list[str] | None:
+    try:
+        labels = json.loads(_round_path(drafts_file).read_text(encoding="utf-8"))
+    except (OSError, ValueError):
+        return None
+    return [str(label) for label in labels] if isinstance(labels, list) else None
+
+
+async def _digest_round(project_id: str, source_ids: list[str], labels: dict[str, str]) -> dict[str, Any]:
+    """Digests of the given papers (at most _PAPERS_PER_MESSAGE; the rest are returned as `waiting`) written into the
+    user's workspace with context.json, and a new drafts file name for this round."""
+    folder = _evidence_dir(project_id)
+    now, waiting = source_ids[:_PAPERS_PER_MESSAGE], source_ids[_PAPERS_PER_MESSAGE:]
+    data = await _request("GET", _project_path(project_id, "/evidence/digests")
+                          + f"?source_ids={quote(','.join(now), safe='')}", timeout=300.0)
+    context_file = _write_workspace_text(
+        folder / "context.json", json.dumps(data.get("context", {}), ensure_ascii=False, indent=2))
+    papers = [paper for paper in data.get("papers", []) if isinstance(paper, dict) and paper.get("digest")]
+    files = _digest_files(folder, project_id, papers)
+    drafts_file = folder / "drafts" / f"drafts_{datetime.now():%Y%m%d_%H%M%S}.jsonl"
+    # Which papers this drafts file is for, so that evidence_check_drafts can name the ones the round left out.
+    _write_workspace_text(_round_path(drafts_file), json.dumps(
+        [str(paper.get("label") or paper.get("source_id")) for paper in papers], ensure_ascii=False))
+    result: dict[str, Any] = {
+        "context_file": context_file,
+        "digest_files": files,
+        "drafts_file": str(drafts_file),
+        "rules": f"Read context.json and every digest file once, then draft by {_DRAFTING_RULES}: one finding per "
+                 "line (or one no_findings line per paper), quote word for word with its page, variable names exactly "
+                 "as in context.json, no numbers that are not in the quote. Then call evidence_check_drafts.",
+    }
+    if waiting:
+        result["waiting"] = [labels.get(sid, sid) for sid in waiting]
+        result["waiting_note"] = (f"{len(waiting)} more paper(s) wait for the next message: finish this round (check, "
+                                  "sheet, reply), tell the user, and when they say 继续 call evidence_digests.")
+    return result
+
+
+@tool(
+    "evidence_add_papers",
+    (
+        "Step 1 of drafting evidence cards from papers: send uploaded PDFs (absolute paths from the upload note, up "
+        f"to {_MAX_PAPERS_PER_CALL} per call) to TRACE, which extracts each paper's text and builds its digest. Returns "
+        "per paper its label (P1, P2, ...), source_id, guessed title and status (ready; needs_ocr = scanned, no text "
+        "layer, OCR is not supported; failed; already_added = the same paper was added before), and writes into the "
+        "user's workspace the project's context.json (exact variable names and options, existing cards) and digest "
+        f"files (a few papers each) for up to {_PAPERS_PER_MESSAGE} papers not drafted yet; later ones are listed as "
+        "`waiting` for the next message. Read context.json and every digest file once, write the findings as JSON "
+        f"lines into `drafts_file` following {_DRAFTING_RULES}, then call evidence_check_drafts."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "pdf_files": {"type": "array", "items": {"type": "string"},
+                      "description": "Absolute paths of the uploaded PDF files."},
+        "others_project_ok": _OTHERS_OK_PROPERTY},
+     "required": ["project_id", "pdf_files"]},
+)
+async def evidence_add_papers(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        files = args.get("pdf_files")
+        if isinstance(files, str):
+            files = [files]
+        if not isinstance(files, list) or not [item for item in files if _has_text(item)]:
+            raise ValueError("pdf_files must list the absolute paths of the uploaded PDFs.")
+        files = list(dict.fromkeys(item for item in files if _has_text(item)))
+        if len(files) > _MAX_PAPERS_PER_CALL:
+            raise ValueError(f"At most {_MAX_PAPERS_PER_CALL} PDFs per call; got {len(files)}. Add the rest in a "
+                             "second call.")
+        _guard_owner(args, project_id, "evidence_add_papers")
+        _evidence_dir(project_id)
+        papers: list[dict[str, Any]] = []
+        uploads = []
+        for index, item in enumerate(files, start=1):  # a bad file fails alone, not the whole call
+            try:
+                uploads.append(_read_upload_bytes(item, f"pdf_files[{index}]"))
+            except ValueError as exc:
+                papers.append({"file": Path(str(item)).name, "status": "failed", "error": str(exc)})
+        if not uploads:
+            raise ValueError("None of the files could be sent: " + " ".join(paper["error"] for paper in papers))
+        for path, raw in uploads:  # one request per PDF keeps each request below TRACE's size limit
+            payload = {"papers": [{"name": path.name, "content_b64": base64.b64encode(raw).decode("ascii")}]}
+            result = await _request("POST", _project_path(project_id, "/evidence/papers"), payload, timeout=300.0)
+            papers.extend(item for item in (result or {}).get("papers", []) if isinstance(item, dict))
+        status = await _request("GET", _project_path(project_id, "/evidence/work"))
+        drafting = {paper.get("source_id"): paper.get("drafting") for paper in status.get("papers", [])
+                    if isinstance(paper, dict)}
+        for paper in papers:
+            if paper.get("source_id") in drafting:
+                paper["drafting"] = drafting[paper["source_id"]]
+        to_draft = list(dict.fromkeys(
+            str(paper["source_id"]) for paper in papers
+            if paper.get("status") == "ready" and paper.get("source_id") and paper.get("drafting") == "not_drafted"
+        ))
+        result = {"project_id": project_id, "papers": [_paper_entry(paper) for paper in papers],
+                  "ready_count": sum(1 for paper in papers if paper.get("status") == "ready")}
+        if to_draft:
+            labels = {str(paper.get('source_id')): str(paper.get('label') or paper.get('source_id')) for paper in papers}
+            result.update(await _digest_round(project_id, to_draft, labels))
+        elif result["ready_count"]:
+            result["note"] = ("Every ready paper of this call was drafted before (see evidence_status); there is "
+                              "nothing new to draft.")
+        return result
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_digests",
+    (
+        "Write the digest files of the next papers to draft (default: the ready papers that have no line in any "
+        f"drafts file yet, in label order, up to {_PAPERS_PER_MESSAGE}; or the papers named by label or source_id) "
+        "and context.json into the user's workspace, with a new drafts file name. Use it to go on with the papers that "
+        "were `waiting` (the user says 继续) or to draft a paper again. Then read and draft as after evidence_add_papers."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "papers": {"type": "array", "items": {"type": "string"},
+                   "description": "Labels (P3) or source_ids; omit for the papers not drafted yet."}},
+     "required": ["project_id"]},
+)
+async def evidence_digests(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        _evidence_dir(project_id)
+        wanted = args.get("papers")
+        if isinstance(wanted, str):
+            wanted = [item for item in re.split(r"[,\s]+", wanted) if item]
+        wanted = [str(item).strip() for item in wanted or [] if _has_text(item)]
+        status = await _request("GET", _project_path(project_id, "/evidence/work"))
+        papers = [paper for paper in status.get("papers", []) if isinstance(paper, dict)]
+        if wanted:
+            by_name = {}
+            for paper in papers:
+                by_name[str(paper.get("source_id"))] = paper
+                if paper.get("label"):
+                    by_name[str(paper["label"]).upper()] = paper
+            missing = [item for item in wanted if item not in by_name and item.upper() not in by_name]
+            if missing:
+                raise ValueError(f"No paper {', '.join(missing)} in this project's evidence work (see evidence_status).")
+            chosen = [by_name.get(item) or by_name[item.upper()] for item in wanted]
+            not_ready = [str(paper.get("label") or paper.get("source_id")) for paper in chosen if paper.get("status") != "ready"]
+            if not_ready:
+                raise ValueError(f"{', '.join(not_ready)} has no text to digest (status is not ready).")
+            source_ids = list(dict.fromkeys(str(paper["source_id"]) for paper in chosen))
+        else:
+            source_ids = [str(paper["source_id"]) for paper in papers
+                          if paper.get("status") == "ready" and paper.get("drafting") == "not_drafted"]
+            if not source_ids:
+                return {"project_id": project_id, "note": "Every ready paper has drafts or a no_findings line; nothing "
+                        "is left to draft. Name papers to draft one again."}
+        entries = {str(paper.get("source_id")): _paper_entry(paper) for paper in papers}
+        result = {"project_id": project_id,
+                  "papers": [entries[sid] for sid in source_ids[:_PAPERS_PER_MESSAGE] if sid in entries]}
+        labels = {sid: str(entry.get('label') or sid) for sid, entry in entries.items()}
+        result.update(await _digest_round(project_id, source_ids, labels))
+        return result
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_page",
+    (
+        "Every table row (rebuilt one per line) and every sentence of one page of a paper, for what its digest leaves "
+        "out (the digest says `see: evidence_page P2 3`). Quote from it like from a digest: the text after the [..] "
+        "prefix, word for word."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "paper": {"type": "string", "description": "The paper's label (P2) or source_id."},
+        "page": {"type": "integer", "description": "Page number, from 1."}},
+     "required": ["project_id", "paper", "page"]},
+)
+async def evidence_page(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        paper = str(args.get("paper") or "").strip()
+        if not paper:
+            raise ValueError("paper must be a label (P2) or a source_id.")
+        try:
+            page = int(args.get("page"))
+        except (TypeError, ValueError) as exc:
+            raise ValueError("page must be a page number.") from exc
+        data = await _request("GET", _project_path(project_id, "/evidence/page")
+                              + f"?source_id={quote(paper, safe='')}&page={page}", timeout=120.0)
+        return {key: data[key] for key in ("label", "source_id", "page", "text") if key in data}
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_check_drafts",
+    (
+        "Step 2: send the drafted findings (a .jsonl file in the user's workspace, one finding per line) to TRACE, "
+        "which checks every quote, number and variable name against the paper text. Returns the counts, each "
+        "rejected draft with its errors (and `Why:` when TRACE knows why a quote was not found), warnings, the papers "
+        "given a no_findings line, and `not_drafted` (ready papers with no line in any drafts file yet). Fix a "
+        "rejected draft at most once (quote word for word, keep only numbers that are in the quote, use the exact "
+        "variable name) and check again with the same file; drop a finding that still fails. mode 'replace' "
+        "(default) replaces that file's earlier drafts, 'append' adds."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "drafts_file": {"type": "string", "description": "Absolute path of the drafts .jsonl file."},
+        "mode": {"type": "string", "enum": ["replace", "append"]},
+        "full": _FULL_PROPERTY,
+        "others_project_ok": _OTHERS_OK_PROPERTY},
+     "required": ["project_id", "drafts_file"]},
+)
+async def evidence_check_drafts(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        _guard_owner(args, project_id, "evidence_check_drafts")
+        drafts_file = str(args.get("drafts_file") or "")
+        text = _read_upload(drafts_file, "drafts_file")
+        payload = {"jsonl": text.lstrip("﻿"), "name": Path(drafts_file).stem,
+                   "mode": str(args.get("mode") or "replace")}
+        data = await _request("POST", _project_path(project_id, "/evidence/drafts"), payload, timeout=300.0)
+        if bool(args.get("full", False)):
+            return _full_or_compact(data, _slim_verify, "check report", "The compact view lists every rejected draft.")
+        result = _slim_verify(data)
+        status = await _request("GET", _project_path(project_id, "/evidence/work"))
+        not_drafted = [str(label) for label in (status.get("not_drafted") or [])] if isinstance(status, dict) else []
+        this_round = _round_papers(Path(drafts_file))
+        if this_round is not None:
+            left_out = [label for label in this_round if label in set(not_drafted)]
+            if left_out:
+                result["left_out_this_round"] = left_out
+                result["left_out_note"] = (
+                    "These papers of this round's digest files have no line in any drafts file: add their findings, "
+                    "or one no_findings line each, to the same drafts file and check that file again.")
+            not_drafted = [label for label in not_drafted if label not in set(this_round)]
+        if not_drafted:
+            result["not_drafted_later"] = not_drafted
+            result["not_drafted_note"] = ("Ready papers not in this round and not drafted yet: they wait for "
+                                          "evidence_digests in a later message (the user says 继续).")
+        return result
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_review_sheet",
+    (
+        "Step 3: have TRACE build the review sheet from the drafts that passed and save it as a CSV in the user's "
+        "workspace (opens in Excel) for download. Tell the user how many findings each paper gave, how many passed "
+        "and why the others were rejected, and how to fill the `decision` column; then end the turn. A sheet in which "
+        "decisions were already entered is only replaced with force=true."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "force": {"type": "boolean"},
+        "others_project_ok": _OTHERS_OK_PROPERTY},
+     "required": ["project_id"]},
+)
+async def evidence_review_sheet(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        _guard_owner(args, project_id, "evidence_review_sheet")
+        folder = _evidence_dir(project_id)
+        data = await _request("POST", _project_path(project_id, "/evidence/sheet"),
+                              {"force": bool(args.get("force", False))}, timeout=60.0)
+        sheet = _write_workspace_text(folder / f"review_sheet_{datetime.now():%Y%m%d_%H%M%S}.csv",
+                                      str(data.get("csv", "")).lstrip("﻿"), bom=True)
+        return {"project_id": project_id, "sheet_file": sheet,
+                **{key: data[key] for key in ("row_count", "skipped", "with_checks") if key in data},
+                "how_to_fill": _SHEET_HOW_TO, "written_files": [sheet]}
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_accept",
+    (
+        "Step 4: import the rows the chemist marked `accept` in the filled review sheet (absolute path of the "
+        "uploaded CSV). TRACE re-checks every accepted row against the paper; any problem stops the whole import and "
+        "each problem row is listed (tell the user, do not edit the sheet yourself). `undo` (a remove_evidence call) "
+        "removes exactly the cards this sheet added; cards added before or since stay. Then call evidence_preview "
+        "and pass its warnings on."
+    ),
+    {"type": "object", "properties": {
+        "project_id": {"type": "string"},
+        "sheet_file": {"type": "string", "description": "Absolute path of the filled review sheet (.csv)."},
+        "others_project_ok": _OTHERS_OK_PROPERTY},
+     "required": ["project_id", "sheet_file"]},
+)
+async def evidence_accept(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        _guard_owner(args, project_id, "evidence_accept")
+        sheet_csv = _read_upload(args.get("sheet_file"), "sheet_file").lstrip("﻿")
+        data = await _request("POST", _project_path(project_id, "/evidence/accept"), {"sheet_csv": sheet_csv},
+                              timeout=120.0)
+        keys = ("accepted", "rejected", "undecided", "imported_count", "card_count", "card_ids", "backup_dir",
+                "uploaded_sheet", "status_notes")
+        result = {"project_id": project_id, **{key: data[key] for key in keys if key in data}}
+        if data.get("restored_cells"):
+            result["restored_cells"] = data["restored_cells"]
+            result["encoding_note"] = (
+                "The sheet was saved as plain CSV, not CSV UTF-8, so some characters had become '?'; TRACE put them "
+                "back from the sheet it built. Tell the user, and to save as CSV UTF-8 next time.")
+        if not result.get("imported_count"):
+            result["note"] = "No row is marked accept, so nothing was imported."
+        elif result.get("card_ids"):
+            result["undo"] = _remove_call(project_id, [str(card_id) for card_id in result["card_ids"]])
+        return result
+
+    return await _run(_do)
+
+
+@tool(
+    "evidence_status",
+    (
+        "Where the paper-to-card work of a project stands: papers added (label, status, `drafting`: drafted, "
+        "no_findings or not_drafted), `not_drafted` (labels of ready papers still to draft: evidence_digests writes "
+        "their digests), draft files, the last check's counts, the current review sheet's decisions (`sheet.file` says which: the latest sheet the user "
+        "uploaded, or review_sheet.csv when a sheet was built after it), `accepted_cards` (accepted from sheets and "
+        "still in the project) and `accepted_removed` (accepted, later undone or replaced). Call it first when the "
+        "user wants to continue earlier evidence-card work."
+    ),
+    {"type": "object", "properties": {"project_id": {"type": "string"}}, "required": ["project_id"]},
+)
+async def evidence_status(args: dict) -> dict:
+    async def _do():
+        project_id = _require_project_id(args)
+        data = await _request("GET", _project_path(project_id, "/evidence/work"))
+        if isinstance(data, dict) and FOUNDRYCLAW_USER_ID and _HANDLE_PATTERN.match(project_id):
+            folder = _evidence_dir(project_id)
+            data["workspace_folder"] = str(folder)
+            data["review_sheets_in_workspace"] = sorted(str(path) for path in folder.glob("review_sheet_*.csv"))
+            data["drafts_in_workspace"] = sorted(str(path) for path in (folder / "drafts").glob("*.jsonl"))
+        if isinstance(data, dict) and isinstance(data.get("papers"), list):
+            data["papers"] = [_paper_entry(paper) for paper in data["papers"] if isinstance(paper, dict)]
+        return data
+
+    return await _run(_do)
+
+
 # --- Importing an existing project -----------------------------------------------------------------
 _HANDLE_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")  # TRACE's own handle rule
 _UPLOAD_COPY_SUFFIX = re.compile(r"\s*[（(]\d+[）)](?=\.[^.]+$)")  # "design_space（1）.csv" from a repeated upload
@@ -1574,7 +2149,7 @@ _SKIP_WHEN_COPYING = shutil.ignore_patterns(".git", "__pycache__", "*.lock", ".D
 def _import_roots() -> tuple[Path, list[Path]]:
     """(the user's workspace, the folders this user may import from)."""
     if not FOUNDRYCLAW_USER_ID:
-        raise ValueError("import_project needs the chat user's workspace, which is only known inside a FounDryClaw chat.")
+        raise ValueError("This needs the chat user's workspace, which is only known inside a FounDryClaw chat.")
     from app.services.storage_paths import agent_workdir_for_user, files_dir_for_user
 
     workdir = agent_workdir_for_user(FOUNDRYCLAW_USER_ID).resolve()
@@ -2001,6 +2576,14 @@ SERVER = create_sdk_mcp_server(
         update_project_config,
         add_descriptor_table,
         import_evidence,
+        remove_evidence,
+        evidence_add_papers,
+        evidence_digests,
+        evidence_page,
+        evidence_check_drafts,
+        evidence_review_sheet,
+        evidence_accept,
+        evidence_status,
         import_project,
         unregister_project,
     ],
`````

### `skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md`

`````diff
diff --git a/skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md b/skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md
index e0707fe..1e7feda 100644
--- a/skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md
+++ b/skills/Device/XmartChem/.claude/skills/trace-collab-skill/SKILL.md
@@ -55,6 +55,9 @@ TRACE 请求直接用本 skill，不经过 LabOntology：不要为 TRACE 请求
 - 单独的描述符表 CSV（如 `additive_descriptors.csv`）：用于 `create_project` 的 `descriptor_tables`，
   或给已有项目用 `add_descriptor_table`。
 - 证据卡（JSONL/CSV）：用于 `import_evidence(file=…)`，或建项目时用 `evidence_file` 一起传。
+- 论文 PDF，用户要用它给项目建或补证据卡（项目可以一张证据卡都还没有）：走第 7 步“从论文起草证据卡”
+  （`evidence_add_papers` 起）。
+- 填好 `decision` 列的审阅表（`review_sheet_*.csv`）：用 `evidence_accept` 导入，不要用 `import_evidence`。
 - 历史实验 CSV/JSON：用于 `import_observations`，在第一次 `ask_recommendations` 之前导入。
 - 用户自然语言实验结果：用于第二轮及以上推荐前，由 agent 解析为结果 JSON，交给 `tell_results`。
 - 实验结果字段至少包含 `recommendation_id`、`status`；`completed` 必须附带目标值（如 `yield`），
@@ -80,6 +83,10 @@ TRACE 请求直接用本 skill，不经过 LabOntology：不要为 TRACE 请求
   `ask_recommendations`。
 - 项目已存在 → 不要调用 `create_project` 覆盖，也不要因为用户又贴了一遍 `design_space.csv`
   或重复描述了一次设计空间就询问是要新建还是沿用；直接判定为沿用该项目，继续往下走。
+- 用户这次要的是用论文建证据卡（上传了论文 PDF，说“用这几篇论文给项目建证据卡”之类），没有要推荐 →
+  项目不存在时先按第 2 步建项目（只有设计空间就够，不需要证据卡文件），确认建成后直接到第 7 步
+  “从论文起草证据卡”。这时**不要**调用 `ask_recommendations`，也不用管下面两条 pending 规则；
+  用户之后要推荐时再按它们走。
 - 存在 pending 推荐（上一批由 `ask_recommendations` 生成、还没 `tell_results` 提交）→
   第 5 步，引导用户补齐上一轮结果。
 - 没有 pending 推荐 → 第 3 步 `ask_recommendations`。
@@ -309,12 +316,60 @@ agentic 模式的每条推荐带 `relation_to_measured`（由代码算出）：`
   `out_of_scope` 之内都会报错，并一次列出全部有问题的卡，什么都不导入，不会悄悄改成 `background`
   （别名 `same_redox_manifold`、`same_reaction` 会存成 `same_reaction_family`，返回的 `status_notes` 列出改了哪几张，转告用户）；
   报错时把问题逐条告诉用户，不要自己改卡再导入。导入后用 `get_evidence` 查看。
-  每次导入前工具都会把当前的卡存成 `snapshot_file`，返回里的 `undo` 就是撤销命令
-  （`import_evidence(file=<snapshot_file>, mode="replace")`）：导错了用它恢复，不要手工重写卡片。
-- **从 PDF 起草证据卡**：这是 TRACE 服务器上的命令行流程（`evidence-prepare` → `evidence-verify` →
-  `evidence-sheet` → 研究者审阅 → `evidence-accept`），需要管理员在服务器上运行，对话里做不了。
-  告诉用户这个流程；拿到审阅通过的卡片文件后，用 `import_evidence(file=…)` 导入。
-  注意：智能体每次 ask 只读得分最高的少数几张卡（默认 5 张，每张只保留前 400 字符），新导入的卡
+  每次导入前工具都会把当前的卡存成 `snapshot_file`，返回里的 `undo` 就是撤销命令：追加导入（或原来没有卡的
+  项目）是 `remove_evidence`，只删这次加入的卡；替换导入是 `import_evidence(file=<snapshot_file>, mode="replace")`。
+  导错了用它撤销，不要手工重写卡片。
+- **删除证据卡**：`remove_evidence(project_id, card_ids=[…])` 只删这几张，其余的卡（包括之后加入的）都保留，
+  项目可以删到一张不剩。删掉的卡存在工作区（`removed_cards_file`），返回的 `undo` 能把它们放回。只删用户要删的卡，
+  删之前说清楚是哪几张；`not_found` 里的是项目里没有的 id，转告用户。
+- **从论文起草证据卡**（用户上传论文 PDF，说“用这几篇论文给 <项目> 建/补证据卡”）：分两轮，起草规则见
+  `references/evidence-drafting.md`，开始前先读它。由模型起草、TRACE 用代码核对引文和数字、研究者决定是否采用。
+  项目不需要已有证据卡：只用设计空间建好的项目就能直接开始（`context.json` 里的已有证据卡为空，照常起草）。
+  用户只是来建证据卡时，整个过程不要调用 `ask_recommendations`。
+  1. **第一轮：起草，生成审阅表。** 一条消息最多起草 20 篇论文（TRACE 给每篇论文做一份约 9000 字的摘要，
+     模型读摘要而不是全文，所以一次能做很多篇）。
+     1. `evidence_add_papers(project_id, pdf_files=[上传的全部路径])`：一次最多 40 个 PDF。每篇论文得到编号
+        （P1、P2……，同一项目内不变）、`source_id`、TRACE 猜的标题和状态。`needs_ocr` 是扫描版，没有文字层，
+        告诉用户这篇暂时做不了（不支持 OCR）；`failed` 的文件转告原因；`already_added` 是以前加过的同一篇论文，
+        已经起草过的不会再给摘要。还没起草的论文里前 20 篇的摘要写进工作区 `trace_evidence/<项目>/digests/`
+        （每个文件 4 篇左右，见 `digest_files`），连同 `context.json`；超过 20 篇的列在 `waiting` 里，留给下一条消息。
+     2. 先读 `context.json`（变量的准确名称和选项、已有证据卡），再把 `digest_files` 里的每个文件读**一次**，
+        按 `references/evidence-drafting.md` 把发现逐行写进返回的 `drafts_file`（一行一个 JSON）。这一轮的**每篇**论文
+        都要有行：有发现就写发现，和项目无关或没有可用的条件/结果就写一行 `no_findings`（说明原因）。
+        摘要里写着 `see: evidence_page P2 3` 的表格或句子没有放进摘要，需要时调用 `evidence_page(project_id, paper="P2", page=3)`
+        读那一页；不要为了“看全文”逐页调用。
+     3. `evidence_check_drafts(project_id, drafts_file)`：TRACE 逐条核对。被拒的条目按报错**最多修正一次**
+        （引文逐字照抄、summary 里的百分数必须在引文里、变量名照 `context.json`；报错带 `Why:` 时照它改，
+        例如表格行和正文句子不能用 `...` 拼在一条引文里，要拆成两条），改完用同一个文件再核对一次；
+        仍不通过的就删掉这一条，不要反复试。`left_out_this_round` 里的论文是这一轮漏写的：补上它们的行
+        （发现或 `no_findings`）再核对同一个文件。
+     4. `evidence_review_sheet(project_id)`：生成审阅表 CSV，作为下载文件给出。
+     5. 回复用户（中文）：
+        - 按反应类型把论文分组，每篇写编号、标题（`title` 是 TRACE 从第 1 页猜的，看起来不对时用文件名）、
+          起草几条、通过几条、被拒几条及原因；
+        - 写了 `no_findings` 的论文，各用一句话说明为什么没有可用的发现；
+        - 怎么填 `decision` 列（`accept` / `reject`，留空表示未决定；引文列不要改），以及用 Excel 保存时选
+          “另存为 → CSV UTF-8（逗号分隔）”；
+        - 有 `waiting` / `not_drafted_later` 时，说还剩哪几篇没起草，回复“继续”就接着做。
+        **本轮结束。**
+     6. 用户说“继续”（还有没起草的论文）：调用 `evidence_digests(project_id)`，它把下一批（最多 20 篇）没起草的论文的
+        摘要写进工作区，再照第 2–5 步做；审阅表重新生成时会包含之前通过、还没导入的条目。
+  2. **第二轮：用户上传填好的审阅表。** `evidence_accept(project_id, sheet_file=<路径>)`：TRACE 先对照原文重新核对
+     每条 `accept` 的行，任何一行有问题就整张表都不导入，把 `problems` 逐条转告用户，不要自己改表再导入；
+     导入成功后转告导入了哪些卡，然后调用 `evidence_preview`（见下），并说明 `undo` 可以撤销：它是 `remove_evidence`，
+     只删这张表加入的卡，之前或之后加入的卡不受影响，原来没有卡的项目会回到没有卡。用户要撤销时就调用返回的 `undo`。
+     返回里有 `restored_cells` 时，用一句话告诉用户：表是按普通 CSV 保存的，部分字符被换成了“?”，TRACE 已按原表恢复，
+     下次请存为 CSV UTF-8。
+     - 撤销后想恢复、或研究者改好表**重新上传**时：直接对上传的表调用 `evidence_accept`，**不要**先调用
+       `evidence_check_drafts`（导入时 TRACE 会对照原文重新核对每条 `accept` 的行）。
+     - 只有要**重新生成审阅表**（`evidence_review_sheet`）时，才先用原来的草稿文件再调用一次 `evidence_check_drafts`
+       （不然撤销前已在项目里的卡仍按“重复”算，不会进表）。
+  - 从论文起草的卡**不能**用 `import_evidence` 直接导入（那会绕过研究者审阅），只能走审阅表和 `evidence_accept`。
+  - 一条消息最多起草 20 篇（`evidence_add_papers` / `evidence_digests` 一次只给 20 篇的摘要）；更多的论文分几条消息做，
+    不要在一条消息里连续调用 `evidence_digests` 把所有论文都读完。
+  - 用户说“继续上次的证据卡”时，先调用 `evidence_status`，看论文（`not_drafted` 是还没起草的编号）、草稿、
+    审阅表进行到哪一步，再接着做。
+- **导入后看智能体读到哪些卡**：智能体每次 ask 只读得分最高的少数几张卡（默认 5 张，每张只保留前 400 字符），新导入的卡
   不一定会被读到；导入后调用 `evidence_preview`，它列出智能体实际会读到的卡（含截断后的原文）、每张没被读到的卡的原因，
   以及 `warnings`（例如两张卡 summary 相同占两个名额），把 `warnings` 转告用户，不要凭猜测回答。
 - **证据选择方式**：项目设置 `evidence_selection` 默认 `score`（按得分排）；改成 `per_variable`
@@ -329,7 +384,8 @@ agentic 模式的每条推荐带 `relation_to_measured`（由代码算出）：`
 TRACE Lab 服务是所有用户共用的：`list_projects` 能看到所有项目，每个项目带 `owner`（创建或导入它的用户），
 `yours` 为 true 表示是当前用户自己的。读取（摘要、推荐、观测、证据、trace）不受限制；会改动项目的工具
 （`ask_recommendations`、`tell_results`、`import_observations`、`update_project_config`、`add_descriptor_table`、
-`import_evidence`、`reset_project`、`unregister_project`、带 `overwrite` 的 `create_project`）遇到别人的项目会拒绝并
+`import_evidence`、`remove_evidence`、`reset_project`、`unregister_project`、带 `overwrite` 的 `create_project`，以及从论文起草证据卡的
+`evidence_add_papers`、`evidence_check_drafts`、`evidence_review_sheet`、`evidence_accept`）遇到别人的项目会拒绝并
 说明属于谁。这时把项目属于谁告诉用户，问是否仍要修改；只有用户明确同意后，才带 `others_project_ok: true`
 再调用一次。`owner` 为 `unknown` 的是记录所有者之前建的旧项目，不受限制，但重置、覆盖前同样要先和用户确认。
 
@@ -363,6 +419,14 @@ TRACE 服务器自带的共享 key。`ask_recommendations`、`tell_results` 的
 - `update_project_config`：修改项目设置（如改成 `chunked_gp`），不用重建项目。
 - `add_descriptor_table`：给已有项目的某个变量补一张描述符表（每个选项一行）。
 - `import_evidence`：导入证据卡（上传的文件用 `file`；严格校验；返回 `snapshot_file` 和撤销命令 `undo`）。
+- `remove_evidence`：按 `card_id` 删除证据卡（只删这几张，可删到一张不剩；返回 `removed_cards_file` 和放回用的 `undo`）。
+- `evidence_add_papers`：从论文起草证据卡第 1 步，上传 PDF（一次最多 40 个），给每篇编号，前 20 篇没起草的论文的摘要和 `context.json` 写进工作区。
+- `evidence_digests`：写下一批（最多 20 篇）没起草的论文的摘要，用户说“继续”时用；也可以指定编号重新起草某几篇。
+- `evidence_page`：读某篇论文某一页的全部表格行和句子，摘要里写着 `see: evidence_page P2 3` 时用。
+- `evidence_check_drafts`：第 2 步，核对草稿文件里的每条发现（引文、数字、变量名），并列出这一轮漏写的论文。
+- `evidence_review_sheet`：第 3 步，生成审阅表 CSV 供下载，研究者填 `decision` 列。
+- `evidence_accept`：第 4 步，导入审阅表里标了 `accept` 的行（先重新核对；返回 `undo`，即只删这张表加入的卡的 `remove_evidence`）。
+- `evidence_status`：从论文起草证据卡的进度，接着上次做时先调用。
 
 ## Trace 查看
 
`````

### `skills/Device/XmartChem/.claude/skills/trace-collab-skill/references/evidence-drafting.md`

`````diff
diff --git a/skills/Device/XmartChem/.claude/skills/trace-collab-skill/references/evidence-drafting.md b/skills/Device/XmartChem/.claude/skills/trace-collab-skill/references/evidence-drafting.md
new file mode 100644
index 0000000..b54b98b
--- /dev/null
+++ b/skills/Device/XmartChem/.claude/skills/trace-collab-skill/references/evidence-drafting.md
@@ -0,0 +1,119 @@
+# 从论文起草证据卡（对话版）
+
+证据卡（evidence card）是给 TRACE 决策智能体看的、带出处的文献线索。起草由你完成，检查由 TRACE 的代码完成，是否采用由化学研究者决定。**你只负责“逐字引用 + 如实概括”，不负责判断这篇论文和项目是否“同一个反应”。**
+
+## 流程
+
+```text
+evidence_add_papers     PDF -> 每篇论文的编号（P1、P2……）、摘要、context.json  （TRACE，文件写进工作区）
+起草                    读 context.json 和摘要文件，写草稿 .jsonl               （你，按本指南）
+evidence_check_drafts   逐条核对引文、数字、变量名，列出这一轮漏写的论文        （TRACE）
+evidence_review_sheet   生成审阅表 CSV，作为下载文件给研究者                    （TRACE）
+—— 本轮结束；研究者在表里填 accept / reject，可改状态和措辞 ——
+evidence_accept         只导入 accept 的行（重新核对，旧证据卡自动备份）        （TRACE）
+evidence_preview        看智能体实际会读到哪几张卡                              （TRACE）
+```
+
+一条消息最多起草 20 篇论文。超过 20 篇时其余的列在 `waiting` 里，用户说“继续”时调用 `evidence_digests` 拿下一批的摘要，再从“起草”做起。
+
+你用到的文件都在工作区的 `trace_evidence/<项目>/` 下：`context.json`、`digests/digests_<时间>_NN.txt`（这一轮的摘要，每个文件 4 篇左右）、`drafts/*.jsonl`、`review_sheet_*.csv`。只有 `evidence_accept` 会改项目自己的证据卡。
+
+## 起草前先读
+
+1. `context.json`：项目的反应范围（`reaction_scope`）、目标、每个设计变量的**准确名称**和选项、已有证据卡。`variable_scope` 只能用这里的变量名（区分大小写，注意 `·` 等符号）。
+2. 返回的 `digest_files` 里的每个文件读**一次**。文件开头是引用规则的简要版，然后每篇论文一份摘要（约 9000 字符），由 TRACE 用代码从 PDF 文字层生成：
+
+   ```text
+   === PAPER P3 | source_id fe_no3_3_tempo_kcl_rt_8c3580f9 ===
+   file: ... | 7 pages (References from p6; later pages left out) | DOI ...
+   title (guessed from page 1): ...            （第 1 页猜的标题，可能不准）
+   -- abstract --
+   [p1] ...
+   -- tables (rows rebuilt from the PDF layout; check the paper if a row looks shifted) --
+   [p2 table] Table 1 Optimization of the reaction conditionsa
+   [p2 row] Entry | Fe (mol%) | Solvent | Yieldb (%)
+   [p2 row] 7 | 10 | Toluene | 87 (81c)
+   [p2 note] a Reaction conditions: 1a (1.0 mmol), ... 25 °C, 24 h. b NMR yield. c Isolated yield.
+   [p4 table] Table 2 ... -- rows not rebuilt reliably; see: evidence_page P3 4
+   -- condition / yield sentences (★ = optimized or standard conditions) --
+   [p2 ★] Under the optimized conditions, ... gave 2a in 87% yield ...
+   [p3] ...
+   ```
+
+   - 方括号前缀只是标记，**不属于引文**；引文照抄前缀后面的文字。`[pN row]` 是表格的一行（单元格之间是 ` | `），`[pN note]` 是表注（反应条件、产率说明），`[pN]` 是正文句子，`★` 表示句子里提到了优化/标准条件。
+   - 表注里写着反应条件，表格行里写着变量和产率：一条表格发现通常引用几行再加表注（`7 | 10 | Toluene | 87 (81c) ... a Reaction conditions: 1a (1.0 mmol), ...`）。
+   - 摘要只收了和条件、产率有关的句子；`see: evidence_page P3 4` 指出没放进摘要的内容（见规则 12）。
+3. `evidence_add_papers` 报告某篇 `needs_ocr`：它是扫描件，没有文字层，不能起草，告诉用户这篇暂时做不了（不支持 OCR）。
+
+## 每个发现写成一行 JSON
+
+写进 `evidence_add_papers`（或 `evidence_digests`）返回的 `drafts_file`（`trace_evidence/<项目>/drafts/` 下），一行一个发现：
+
+```json
+{"source_id": "P3",
+ "finding_id": "solvent_screen",
+ "page": 2,
+ "locator": "Table 1, entries 1-7",
+ "quote": "1 | 10 | 10 | DCE | 59 ... 3 | 10 | 10 | CH3CN | 65 ... 7 | 10 | 10 | Toluene | 87 (81b) ... a Reaction conditions: 1a (1.0 mmol), Fe(NO3)3·9H2O (10 mol%), TEMPO (10 mol%), KCl (10 mol%), solvent (2 mL), O2 balloon, 25 °C",
+ "summary": "Solvent screen for Fe(NO3)3·9H2O/TEMPO/KCl (10 mol% each) aerobic oxidation of butane-1,4-diol (1 mmol) with an O2 balloon at 25 °C. NMR yields: DCE 59%, CH3CN 65%, toluene 87% (81% isolated).",
+ "variable_scope": ["Solvent"],
+ "proposed_mapping_status": "same_reaction_family",
+ "confidence": 0.95,
+ "transferability_note": "Simple diol at 25 °C with KCl; this project runs substrate 1b at 60 °C with a varied additive, so use as a starting anchor for solvent choice only.",
+ "target_nodes": ["design_init_experiments", "hypothesis_action"]}
+```
+
+这一轮里没有可用发现的论文写一行 `{"source_id": "P5", "no_findings": "原因，一句话"}`（见规则 7）。
+
+| 字段 | 要求 |
+| --- | --- |
+| `source_id` | 论文编号（摘要头 `=== PAPER P3 \| source_id … ===` 里的 `P3`），或那一行写的 source_id |
+| `finding_id` | 同一篇论文内唯一，如 `solvent_screen`；卡片编号 = `<source_id>_<finding_id>`（写编号时也用论文真正的 source_id） |
+| `page` | 引文所在页：摘要里前缀的页码（`[p3 row]` → 3）；写错会被自动改正并提示 |
+| `quote` | **逐字**照抄摘要里前缀后面的文字（表格行连同 ` \| ` 一起抄），不超过 900 字符；空白、连字符、上下标差异不影响匹配。要跳过中间内容用 ` ... `，每一段都必须在同一页、同一类（见规则 11） |
+| `summary` | 做了什么、测到什么：底物、催化体系、溶剂、温度、产率，按论文原样写。至少 40 字符，**最好不超过约 300 字符，结论写在最前面**（原因见下面“智能体实际读到什么”） |
+| `variable_scope` | 这条发现里**真正比较过**的设计变量（只是条件里出现、没有变化的变量不写），名称必须与 `context.json` 一致 |
+| `proposed_mapping_status` | 只能是 `same_reaction_family`、`variable_level`、`background`、`out_of_scope` |
+| `confidence` | 0–1 的数，或 `high` / `medium` / `low` |
+| `transferability_note` | **必填**。这篇论文的底物、规模、温度、条件与本项目有何不同，为什么不能直接照搬 |
+| `target_nodes` | 可省略；默认 `design_init_experiments`、`hypothesis_action` |
+| `reaction_scope` | 可省略。论文自己研究的反应，如 `iron/nitroxyl aerobic oxidative lactonization of 1,4-diols`（不要照抄项目的 `reaction_scope`） |
+| `source` | 可省略。完整引用（作者、期刊、年份、DOI）；省略时用文件名和 DOI |
+
+## 规则
+
+1. **一条发现一张卡。** 溶剂筛选、对照实验、催化剂用量、放大实验分开写，每条 3–8 个数字为宜。
+2. **summary 里的每个百分数必须出现在同一条的 quote 里。** 这是最常见的被拒原因：例如 summary 写了“对照 80%（对比标准条件 87%）”，但 quote 里没有 87，就会被拒。要么把含 87 的那行用 ` ... ` 加进 quote，要么不写 87。其他数量（mol%、°C、h、mmol）要求出现在同一页，否则给警告。
+3. **不推断。** 不写论文没说的结论（“最佳溶剂”“普遍适用”），除非引文里原话就是这样。
+4. **说清差异。** `transferability_note` 用 `context.json` 里的项目条件对比论文条件。
+5. **不要自己声明“直接匹配”。** `direct`、`same_start_end` 需要化学研究者判断论文底物是否就是本项目底物，起草时写了也会被降为 `same_reaction_family` 并提示。
+6. **变量不在优化范围内（`optimized: false`）的发现用 `background`。** 否则智能体永远看不到这张卡（会给警告 `not_retrievable`）。
+7. **和项目无关、或没有可用条件/结果的论文，写一行 `no_findings`**：`{"source_id": "P3", "no_findings": "综述，只列文献，没有自己的实验条件"}`（原因一句话），回复里转告用户。不要为了凑数强写；也不要漏掉论文，这一轮的每篇论文都要有行。
+8. **不要把论文里的结果表逐行抄成查表。** 一条引文里同时给出本项目多个选项的产率时会出现警告 `lookup_like`：可以保留，但 summary 应说明趋势，而不是让智能体按表挑候选。
+9. **不重复。** 项目里已有卡引用同一篇论文时会提示 `paper_already_cited`，只保留确实补充了新信息的发现。
+10. **表格的数字对不上行时，不要按位置推断。** 表格行是 TRACE 按 PDF 版面重建的，有的表格在文字层里就错位（例如某一列的数值整体下移半行，摘要里出现只有一个数字的行，或一行的格数和表头对不上）。代码只能证明数字在引文里，不能证明它属于哪一行。这种表格改用正文里明写的句子起草，或在 summary 里注明“具体数值见原文 Table 1，此处未引用”，并让研究者对着 PDF 原图核对。
+11. **表格行和正文句子不能拼在一条引文里。** TRACE 把表格行（`[pN row]`、`[pN note]`）和正文句子（`[pN]`）放在不同的文字层里核对，用 ` ... ` 拼在一起一定找不到（报错会带 `Why:` 说明）。行可以和同一张表的其他行、和它的 `[pN note]` 拼；句子可以和同一页的其他句子拼；表格行加正文结论要写成两条发现。
+12. **摘要没有的内容用 `evidence_page`。** 摘要里 `see: evidence_page P2 3` 指出没放进摘要的表格或句子；需要时调用 `evidence_page(project_id, paper="P2", page=3)` 读那一页（同样带前缀，照样引用）。只在确实需要时调用，不要逐页读全文。
+
+## 核对结果怎么读
+
+`evidence_check_drafts` 返回：
+
+| 内容 | 含义 |
+| --- | --- |
+| `ok` | 引文和数字都核对过，会进入审阅表（`passed_with_warnings` 里的警告会写进表的 `checks` 列） |
+| `rejected_drafts` | 有错误，不会进入审阅表；`where` 是草稿文件的第几行，`errors` 是原因 |
+| `duplicates` | 项目里已有同一 card_id 或同一段引文 |
+| `no_findings_papers` | 写了 `no_findings` 的论文和原因 |
+| `left_out_this_round` | 这一轮的摘要里有、草稿里却没有任何一行的论文：补上（发现或 `no_findings`）后再核对同一个文件 |
+| `not_drafted_later` | 不在这一轮、还没起草的论文，留给下一条消息（用户说“继续”时调用 `evidence_digests`） |
+
+常见错误：`quote_not_found`（引文与论文不符或改过数字；带 `Why:` 时说明了原因，例如各段不在同一页，或把表格行和正文句子拼在了一起）、`number_not_in_quote`、`unknown_variable`（提示最接近的变量名）、`no_transferability_note`、`summary_too_short`。
+
+被拒的条目**最多修正一次**：按 `errors` 改草稿文件里那一行（引文逐字照抄摘要、删掉引文里没有的百分数、换成准确的变量名），用同一个文件再调用一次 `evidence_check_drafts`（默认 `mode: replace`，整份文件重新核对）。仍不通过的就从文件里删掉，在回复里说明。
+
+**核对通过不等于内容正确。** 代码能证明“这句话在论文里、这些数字在引文里”，不能证明“这个产率属于 summary 说的那个条件”。这一步由化学研究者对着引文判断，所以审阅表把引文和 summary 并排放。
+
+## 卡片会不会真被智能体读到？
+
+智能体每次 ask 只取得分最高的前几张卡（默认 5 张），而且每张只读前 400 个字符左右，顺序是 `summary`、映射状态、`transferability_note`、引文。所以**只有 summary 一定会被读到**：结论放在 summary 最前面，控制在约 300 字符内（超长会给 `summary_long` 警告）；不要把重要限制条件只写在 `transferability_note` 里。只涉及 1–2 个变量的精确卡片在已有宽泛卡片的项目里很难排进前 5，但不要为了排名把 `variable_scope` 写宽。导入后用 `evidence_preview` 看实际结果，把它的 `warnings` 转告用户。
`````

### `api/app/services/chat_service.py`

`````diff
diff --git a/api/app/services/chat_service.py b/api/app/services/chat_service.py
index cf44d49..5b619b1 100644
--- a/api/app/services/chat_service.py
+++ b/api/app/services/chat_service.py
@@ -285,6 +285,20 @@ def _tool_result_text(content: object) -> str:
     return str(content or "")
 
 
+def _tool_result_written_files(content: object) -> list[str]:
+    """Paths an MCP tool says it wrote: the `written_files` list of a JSON result (e.g. trace-collab's review sheet).
+
+    The tool writes the file itself, so neither the Write/Edit nor the shell-output detection sees it."""
+    try:
+        data = json.loads(_tool_result_text(content))
+    except ValueError:
+        return []
+    files = data.get("written_files") if isinstance(data, dict) else None
+    if not isinstance(files, list):
+        return []
+    return [item for item in files if isinstance(item, str) and item.strip()]
+
+
 def _labontology_output_json(text: str) -> dict | None:
     """The JSON object a LabOntology command printed (the mission and what to do next), or None."""
     start, end = text.find("{"), text.rfind("}")
@@ -694,6 +708,8 @@ async def _run_claude_background(
         # block is only the model's *request*, which may still be denied, fail, or be
         # discarded by an api_retry rollback before anything touches the disk.
         pending_file_writes: dict[str, tuple[str, str]] = {}
+        # MCP tool calls of this turn: a tool that writes a file itself lists it in its result's `written_files`.
+        mcp_tool_calls: set[str] = set()
         generated_file_index: dict[str, dict[str, object]] = {}
 
         def remember_generated_file(raw_path: str, source: str, min_mtime: float | None = None) -> None:
@@ -745,6 +761,8 @@ async def _run_claude_background(
             elif block.name in _SHELL_TOOLS and activity.id:
                 command = block.input.get("command") if isinstance(block.input, dict) else None
                 shell_commands[activity.id] = command if isinstance(command, str) else ""
+            elif str(block.name or "").startswith("mcp__") and activity.id:
+                mcp_tool_calls.add(activity.id)
 
         def note_tool_result_for_generated_files(block, activity: ToolActivity) -> None:
             pending = pending_file_writes.pop(block.tool_use_id, None)
@@ -752,6 +770,12 @@ async def _run_claude_background(
                 if not getattr(block, "is_error", False):
                     remember_generated_file(*pending)
                 return
+            if block.tool_use_id in mcp_tool_calls:
+                mcp_tool_calls.discard(block.tool_use_id)
+                if not getattr(block, "is_error", False):
+                    for raw_path in _tool_result_written_files(block.content):
+                        remember_generated_file(raw_path, "tool", min_mtime=turn_started_at - 2)
+                return
             if block.tool_use_id in shell_commands:
                 output = activity.content if isinstance(activity.content, str) else ""
                 for raw_path in _shell_path_candidates(shell_commands[block.tool_use_id], output):
`````

### `api/app/repositories/chat_repo.py`

`````diff
diff --git a/api/app/repositories/chat_repo.py b/api/app/repositories/chat_repo.py
index 20cc72e..0e8e2d4 100644
--- a/api/app/repositories/chat_repo.py
+++ b/api/app/repositories/chat_repo.py
@@ -255,6 +255,11 @@ def delete_conversation(conversation_id: str, user_id: int) -> bool:
     if conversation.get("userId") != user_id:
         return False
     path.unlink()
+    # Also forget the Claude CLI session the conversation resumes (<project>/claude/<id>.json): left behind, a later
+    # message under the same id would start a new conversation file but resume the deleted conversation's history.
+    project_dir = sessions_root_for_user(user_id) / sanitize_storage_id(conversation.get("projectId") or DEFAULT_PROJECT_ID)
+    for folder in {path.parent, project_dir}:
+        (folder / "claude" / path.name).unlink(missing_ok=True)
     return True
 
 
`````

### `web/src/app/sci/page.tsx`

`````diff
diff --git a/web/src/app/sci/page.tsx b/web/src/app/sci/page.tsx
index 341a94e..ab3833d 100644
--- a/web/src/app/sci/page.tsx
+++ b/web/src/app/sci/page.tsx
@@ -1102,6 +1102,10 @@ export default function OverviewPage() {
         if (activeProjectId === projId) {
             setNewChatLargeTools([]);
             setNewChatKnowledgeGraphs([]);
+            // The open conversation was deleted with the project: drop its id so the next message starts a new one.
+            currentConvIdRef.current = null;
+            setActiveConversationId(null);
+            sessionStorage.removeItem('active_conversation_id');
             const nextProj = updated[0];
             if (nextProj) {
                 setActiveProjectId(nextProj.id);
@@ -2883,8 +2887,8 @@ export default function OverviewPage() {
                     if (remaining.length > 0) {
                         await loadConversation(remaining[0].id);
                     } else {
-                        setMessages([]);
-                        setShowWelcomeScreen(true);
+                        // A new conversation, not just an empty screen: the deleted id must not be reused by the next message.
+                        startNewConversation(false, activeProjectId);
                     }
                 }
             }
`````
