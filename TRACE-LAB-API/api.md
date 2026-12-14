# TRACE Lab API 接口文档

**版本**: 0.1  
**基础 URL**: `http://127.0.0.1:8788`  
**协议**: HTTP/1.1  
**Content-Type**: `application/json`

---

## 接口总览

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/health` | 健康检查 |
| GET | `/api/projects` | 列出所有项目 |
| POST | `/api/projects` | 创建新项目 |
| GET | `/api/projects/{project_id}` | 获取项目摘要 |
| POST | `/api/projects/{project_id}/ask` | 生成实验批次推荐 |
| POST | `/api/projects/{project_id}/tell` | 提交实验结果 |
| POST | `/api/projects/{project_id}/reset` | 重置项目运行状态 |
| DELETE | `/api/projects/{project_id}` | 删除项目根目录下的项目（移入 `_backups/`） |
| POST | `/api/admin/projects/remove-all` | 管理员：清空项目根目录下的全部项目（默认关闭，需口令） |
| GET | `/api/projects/{project_id}/recommendations` | 获取所有推荐批次 |
| GET | `/api/projects/{project_id}/evidence` | 获取证据卡 |
| POST | `/api/projects/{project_id}/evidence/papers` | 从论文起草证据卡：上传 PDF，提取文本和阅读包 |
| GET | `/api/projects/{project_id}/evidence/packets` | 从论文起草证据卡：取起草上下文和某篇论文的阅读包 |
| GET | `/api/projects/{project_id}/evidence/digests` | 从论文起草证据卡：取起草上下文和论文摘要（一次多篇） |
| GET | `/api/projects/{project_id}/evidence/page` | 从论文起草证据卡：某篇论文一页的全部表格行和句子 |
| POST | `/api/projects/{project_id}/evidence/drafts` | 从论文起草证据卡：提交草稿并逐条核对 |
| POST | `/api/projects/{project_id}/evidence/sheet` | 从论文起草证据卡：生成审阅表 |
| POST | `/api/projects/{project_id}/evidence/accept` | 从论文起草证据卡：按填好的审阅表导入 |
| POST | `/api/projects/{project_id}/evidence/remove` | 按 `card_id` 删除证据卡（撤销导入的审阅表或导入） |
| GET | `/api/projects/{project_id}/evidence/work` | 从论文起草证据卡：进度 |
| GET | `/api/projects/{project_id}/observations` | 获取所有观测记录 |
| POST | `/api/projects/{project_id}/observations/import` | 导入历史观测数据 |
| GET | `/api/projects/{project_id}/trace/{round_id}` | 获取某轮决策追踪 |

---

## 1. 健康检查

### `GET /api/health`

检查服务是否正常运行。

**请求参数**: 无

**响应示例**:
```json
{
  "ok": true,
  "projects_root": "runs/lab_projects"
}
```

**响应字段说明**:

| 字段 | 类型 | 说明 |
|------|------|------|
| `ok` | `boolean` | 服务是否正常 |
| `projects_root` | `string` | 项目存储根目录路径 |

---

## 2. 列出所有项目

### `GET /api/projects`

列出当前所有已创建的实验项目。

**请求参数**: 无

**响应示例**:
```json
{
  "projects": [
    {
      "project_id": "oxidative_esterification_demo",
      "project_dir": "runs/lab_projects/oxidative_esterification_demo",
      "reaction_name": "oxidative_esterification",
      "objective_name": "yield",
      "goal": "maximize",
      "batch_size": 6,
      "planner_name": "atlas",
      "controller_mode": "agentic",
      "observation_count": 15,
      "completed_observation_count": 12,
      "batch_count": 3,
      "best_so_far": 87.5,
      "created_at": "2026-06-01T10:00:00Z",
      "updated_at": "2026-06-10T14:30:00Z"
    }
  ]
}
```

**响应字段说明**:

| 字段 | 类型 | 说明 |
|------|------|------|
| `projects` | `array` | 项目摘要列表 |
| `projects[].project_id` | `string` | 项目唯一标识 |
| `projects[].project_dir` | `string` | 项目目录完整路径 |
| `projects[].reaction_name` | `string` | 反应名称 |
| `projects[].objective_name` | `string` | 优化目标名称（如 yield） |
| `projects[].goal` | `string` | 优化方向：maximize / minimize |
| `projects[].batch_size` | `integer` | 每批推荐实验数 |
| `projects[].planner_name` | `string` | 优化器名称（atlas / random） |
| `projects[].controller_mode` | `string` | 控制模式：agentic / bo_only |
| `projects[].observation_count` | `integer` | 总观测数 |
| `projects[].completed_observation_count` | `integer` | 已完成观测数 |
| `projects[].batch_count` | `integer` | 已生成的推荐批次数 |
| `projects[].best_so_far` | `float` | 当前最优目标值 |
| `projects[].created_at` | `string` | 项目创建时间 (ISO 8601) |
| `projects[].updated_at` | `string` | 项目最后更新时间 (ISO 8601) |

---

## 3. 创建新项目

### `POST /api/projects`

创建一个新的实验优化项目。

**请求体**:
```json
{
  "project_id": "my_reaction_01",
  "overwrite": false,
  "config": {
    "reaction_name": "oxidative_esterification",
    "objective_name": "yield",
    "goal": "maximize",
    "batch_size": 6,
    "planner_name": "atlas",
    "seed": 7,
    "reaction_scope": "Homogeneous metal-catalyzed oxidative esterification of aldehydes with alcohols",
    "controller_mode": "agentic",
    "agent_config_path": "configs/agent_bo.yaml",
    "planner_use_descriptors": false
  },
  "design_records": [
    {
      "variable": "catalyst",
      "type": "categorical",
      "value": "Fe(NO3)3·9H2O",
      "role": "variable",
      "active": true
    },
    {
      "variable": "catalyst",
      "type": "categorical",
      "value": "CuCl",
      "role": "variable",
      "active": true
    },
    {
      "variable": "temperature",
      "type": "continuous",
      "low": 25.0,
      "high": 120.0,
      "unit": "°C",
      "role": "variable",
      "active": true
    }
  ]
}
```

**请求字段说明**:

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `project_id` | `string` | 是 | 项目唯一标识，将作为目录名 |
| `overwrite` | `boolean` | 否 | 是否覆盖已有项目（默认 false） |
| `config` | `object` | 是 | 项目配置 |
| `config.reaction_name` | `string` | 否 | 反应名称（默认 "untitled_reaction"） |
| `config.objective_name` | `string` | 否 | 优化目标名称（默认 "yield"） |
| `config.goal` | `string` | 否 | "maximize" 或 "minimize"（默认 "maximize"） |
| `config.batch_size` | `integer` | 否 | 每批推荐数量（默认 6） |
| `config.planner_name` | `string` | 否 | 优化器：chunked_gp / atlas / random（默认 "chunked_gp"；Atlas 在超过 10 万种组合时可能很久跑不完，这时 ask 本轮自动改用 chunked_gp） |
| `config.repeat_failed_conditions` | `boolean` | 否 | 是否允许再次推荐 skipped 和没有测量值的 failed 条件（默认 false：不再推荐）；带测量值的 failed（如 yield 0）和 completed 一样不会重复 |
| `config.seed` | `integer` | 否 | 随机种子（默认 7） |
| `config.reaction_scope` | `string` | 否 | 反应范围描述，用于证据匹配 |
| `config.controller_mode` | `string` | 否 | "agentic" / "bo_only"（默认 "agentic"） |
| `config.agent_config_path` | `string` | 否 | Agent 配置文件路径（默认 "configs/agent_bo.yaml"） |
| `config.planner_use_descriptors` | `boolean` | 否 | 是否使用描述符（默认 false） |
| `design_records` | `array` | 是 | 设计空间定义列表 |
| `design_records[].variable` | `string` | 是 | 变量/条件名称 |
| `design_records[].type` | `string` | 是 | categorical / continuous / discrete / fixed |
| `design_records[].value` | `string` | 见说明 | categorical 类型的选项值 |
| `design_records[].low` | `float` | 见说明 | continuous 类型的下界 |
| `design_records[].high` | `float` | 见说明 | continuous 类型的上界 |
| `design_records[].unit` | `string` | 否 | 单位 |
| `design_records[].role` | `string` | 否 | variable / controlled / fixed |
| `design_records[].active` | `boolean` | 否 | 是否为活跃优化变量 |
| `design_records[].stage` | `string` | 否 | 阶段标识（如 A、B） |

**响应**: 同项目摘要格式，参见 [获取项目摘要](#4-获取项目摘要)。

---

## 4. 获取项目摘要

### `GET /api/projects/{project_id}`

获取指定项目的完整状态摘要。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**响应示例**:
```json
{
  "project_id": "oxidative_esterification_demo",
  "project_dir": "runs/lab_projects/oxidative_esterification_demo",
  "reaction_name": "oxidative_esterification",
  "objective_name": "yield",
  "goal": "maximize",
  "batch_size": 6,
  "planner_name": "atlas",
  "controller_mode": "agentic",
  "observation_count": 15,
  "completed_observation_count": 12,
  "batch_count": 3,
  "best_so_far": 87.5,
  "pending_recommendation_count": 6,
  "variable_count": 5,
  "active_variables": ["catalyst", "solvent", "additive", "temperature", "time"],
  "created_at": "2026-06-01T10:00:00Z",
  "updated_at": "2026-06-10T14:30:00Z"
}
```

---

## 5. 生成实验批次推荐 (Ask)

### `POST /api/projects/{project_id}/ask`

核心接口：请求优化器为下一轮实验生成一个批次推荐。在 agentic 模式下会经过 LLM 决策层的审查和组合。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**请求体**:
```json
{
  "batch_size": 6,
  "planner_name": "atlas",
  "controller_mode": "agentic",
  "agent_config_path": "configs/agent_bo.yaml",
  "planner_use_descriptors": false
}
```

**请求字段说明**:

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `batch_size` | `integer` | 否 | 本批推荐数量（不填则使用项目默认值） |
| `planner_name` | `string` | 否 | chunked_gp / atlas / random（不填则使用项目设置；项目设置是 atlas 且组合数超过 10 万时，本轮改用 chunked_gp 并在响应的 `planner_switched` 里说明；请求里明确写 atlas 则照用） |
| `controller_mode` | `string` | 否 | agentic / bo_only（不填则使用项目默认值） |
| `agent_config_path` | `string` | 否 | agent 配置文件路径 |
| `planner_use_descriptors` | `boolean` | 否 | 是否启用描述符增强 |
| `llm` | `object` | 否 | 调用方自己的 LLM：`{"api_key": "...", "base_url": "...", "model": "..."}`（后两项可省略）。agentic 步骤用这把 key，而不是服务器的 `OPENAI_API_KEY`；只用于本次请求，不写入任何文件或日志。给出 `model` 时不使用配置里的备用模型 |

**两种控制模式说明**:
- **agentic**: BO 优化器生成候选池后，经 LLM 智能体决策层审查、组合，生成带策略说明的批次推荐。
- **bo_only**: 纯贝叶斯优化器直接输出推荐，无 LLM 介入。

**响应示例**:
```json
{
  "project": { "...项目配置..." },
  "round_id": "round_003",
  "controller_mode": "agentic",
  "planner_use_descriptors": false,
  "recommendations": [
    {
      "recommendation_id": "rec_001",
      "round_id": "round_003",
      "role": "exploit",
      "rationale": "在当前最优区域附近进行高置信度开发",
      "candidate": {
        "catalyst": "Fe(NO3)3·9H2O",
        "solvent": "MeCN",
        "additive": "TEMPO",
        "temperature": 50.0,
        "time": 12.0
      },
      "predicted_value": 85.3,
      "uncertainty": 4.2,
      "status": "pending",
      "created_at": "2026-06-10T15:00:00Z"
    }
  ],
  "trace_path": "runs/lab_projects/.../trace_round_003.jsonl",
  "recommendations_json_path": "runs/lab_projects/.../recommendations_round_003.json",
  "recommendations_csv_path": "runs/lab_projects/.../recommendations_round_003.csv",
  "oracle_evaluation_disabled": true
}
```

**响应字段说明**:

| 字段 | 类型 | 说明 |
|------|------|------|
| `project` | `object` | 项目配置快照 |
| `round_id` | `string` | 本轮标识（如 round_003） |
| `controller_mode` | `string` | 实际使用的控制模式 |
| `llm_source` | `string` | agentic 步骤用的 key：`request`（请求里的 `llm`）/ `server`（服务器的 `OPENAI_API_KEY`）/ `none`（bo_only） |
| `llm_model` | `string` | 仅 agentic：agentic 步骤实际使用的模型 |
| `llm_adjustments` | `array` | 仅 agentic：为让这个模型可用而做的调整。项目的 agent 配置按原样使用（要换模型参数就改配置文件）；只有模型以 400 拒绝某个参数（`temperature`、`reasoning_effort`、`top_p`）时，去掉该参数后重试一次，并在这里写明。tell 的响应同样包含这两个字段 |
| `planner_use_descriptors` | `boolean` | 是否启用了描述符（类别变量需要描述符表；数值变量没有表时用自身的数值） |
| `planner_switched` | `object` | 仅在自动换优化器时出现：`{from, to, combinations, message}` |
| `recommendations` | `array` | 推荐实验列表 |
| `recommendations[].recommendation_id` | `string` | 推荐唯一标识 |
| `recommendations[].round_id` | `string` | 所属轮次标识 |
| `recommendations[].role` | `string` | 策略角色：exploit / explore / diversity / scaffold |
| `recommendations[].rationale` | `string` | 推荐理由说明（agentic 模式下由 LLM 生成） |
| `recommendations[].candidate` | `object` | 实验条件键值对 |
| `recommendations[].model_estimate` | `object` | chunked_gp 的模型预测：`predicted`（目标值）、`uncertainty`（1 个标准差），单位同目标值；随机初始设计和 Atlas 没有此字段 |
| `recommendations[].proposed_by` | `string` | 选出它的采集函数：ei / ucb / ei+ucb / random |
| `recommendations[].relation_to_measured` | `object` | 仅 agentic：由代码算出的与已测实验的关系：`exact_duplicate_of`（完全相同的已测实验，没有则为 null）、`closest_measured`（差异最少的已测实验及逐变量差异）。理由里的“Compared with the closest measured run …”一句来自这里 |
| `recommendations[].semantic_assessment.consistency_warnings` | `array` | 仅在 LLM 评语与代码比较矛盾时出现（例如评语说“与已测条件完全相同”，实际有变量不同）；该评语不写进 `rationale`，同一条也列在 `planner_warnings` |
| `recommendations[].status` | `string` | pending / completed / failed / skipped |
| `recommendations[].created_at` | `string` | 推荐生成时间 |
| `trace_path` | `string` | 决策追踪文件路径 (.jsonl) |
| `recommendations_json_path` | `string` | 推荐 JSON 文件路径 |
| `recommendations_csv_path` | `string` | 推荐 CSV 文件路径 |
| `oracle_evaluation_disabled` | `boolean` | oracle 评估已禁用（生产环境固定为 true） |

---

## 6. 提交实验结果 (Tell)

### `POST /api/projects/{project_id}/tell`

将真实实验结果提交回系统。提交后优化器会更新模型，agentic 模式下会自动触发反思分析。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**请求体**:
```json
{
  "defer_reflection": false,
  "results": [
    {
      "recommendation_id": "rec_001",
      "yield": 82.4,
      "status": "completed",
      "failure_reason": "",
      "notes": "反应正常，后处理无明显损失",
      "observed_at": "2026-06-10T16:30:00Z",
      "stage": "lab_recommendation",
      "chemist_override": ""
    },
    {
      "recommendation_id": "rec_002",
      "yield": 0,
      "status": "failed",
      "failure_reason": "催化剂失活，无产物生成",
      "notes": "催化剂存放时间过长",
      "observed_at": "2026-06-10T16:35:00Z"
    }
  ]
}
```

**请求字段说明**:

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `defer_reflection` | `boolean` | 否 | 是否延迟反思（默认 false，同步完成） |
| `llm` | `object` | 否 | 同 ask：反思（包括延迟反思）用调用方自己的 key；响应里的 `llm_source` 说明用了哪把 key |
| `results` | `array` | 是 | 实验结果列表 |
| `results[].recommendation_id` | `string` | 是 | 对应的推荐标识 |
| `results[].{objective_name}` | `float` | 条件 | 目标值（如 yield），completed 时必填；failed 时如果测到了数值（例如没有产物，yield 0）也请填写，模型会从中学习，没有测量就不填 |
| `results[].status` | `string` | 是 | completed / failed / skipped。failed 和 skipped 的条件之后不再推荐（除非项目设置 `repeat_failed_conditions: true`） |
| `results[].failure_reason` | `string` | 否 | 失败原因（failed 时建议填写） |
| `results[].notes` | `string` | 否 | 实验备注 |
| `results[].observed_at` | `string` | 否 | 实验观测时间（ISO 8601） |
| `results[].stage` | `string` | 否 | 实验阶段标识 |
| `results[].chemist_override` | `string` | 否 | 化学家人工调整记录 |

**响应示例**:
```json
{
  "project_id": "oxidative_esterification_demo",
  "appended": [
    {
      "observation_id": "obs_00016",
      "round_id": "round_003",
      "recommendation_id": "rec_001",
      "source": "recommendation",
      "catalyst": "Fe(NO3)3·9H2O",
      "solvent": "MeCN",
      "yield": "82.4",
      "status": "completed",
      "failure_reason": "",
      "notes": "反应正常",
      "observed_at": "2026-06-10T16:30:00Z"
    }
  ],
  "observation_count": 16,
  "completed_observation_count": 13,
  "best_so_far": 87.5,
  "reflections": [
    {
      "recommendation_id": "rec_001",
      "observed_value": 82.4,
      "predicted_value": 85.3,
      "delta": -2.9,
      "assessment": "within_range",
      "insight": "预测准确，模型保持稳定"
    }
  ],
  "reflection_status": "completed",
  "reflection_recommendation_ids": []
}
```

**响应字段说明**:

| 字段 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |
| `appended` | `array` | 已追加的观测记录列表 |
| `observation_count` | `integer` | 更新后总观测数 |
| `completed_observation_count` | `integer` | 更新后已完成观测数 |
| `best_so_far` | `float` | 更新后当前最优值 |
| `reflections` | `array` | 反思分析结果（仅 agentic 模式 + completed 结果） |
| `reflections[].recommendation_id` | `string` | 对应的推荐标识 |
| `reflections[].observed_value` | `float` | 实际观测值 |
| `reflections[].predicted_value` | `float` | 原始预测值 |
| `reflections[].delta` | `float` | 预测偏差 |
| `reflections[].assessment` | `string` | 评估结论 |
| `reflections[].insight` | `string` | 反思洞察 |
| `reflection_status` | `string` | completed / deferred / none |
| `reflection_recommendation_ids` | `array` | 待后台完成的反思推荐 ID 列表 |

---

### `DELETE /api/projects/{project_id}`

删除项目根目录（`runs/lab_projects`）下的项目：整个文件夹移到 `_backups/deleted_<项目>_<时间>/`，管理员可以移回恢复。原位登记的项目（`import_project`）不在这里删除，返回 400，提示改用 `DELETE /api/projects/{project_id}/registration`。有 ask 正在运行时返回 409，不存在时返回 404。

响应：`{"handle": "...", "deleted": true, "backup_dir": "..."}`

---

## 7. 重置项目运行状态

### `POST /api/projects/{project_id}/reset`

清除项目的运行数据（推荐、追踪、日志），保留项目配置和证据卡。用于调试或重新开始优化。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**请求体**:
```json
{
  "backup": true,
  "keep_historical": false
}
```

**请求字段说明**:

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `backup` | `boolean` | 否 | 是否备份当前状态（默认 true） |
| `keep_historical` | `boolean` | 否 | 是否保留 source=historical 的观测记录（默认 false） |

**响应示例**:
```json
{
  "project_id": "oxidative_esterification_demo",
  "backup_dir": "runs/lab_projects/_backups/oxidative_esterification_demo_reset_20260610_150000",
  "removed_files": ["recommendations_round_001.csv", "trace_round_001.jsonl"],
  "cleared_observations": true,
  "keep_historical": false,
  "preserved_historical_observation_count": 0,
  "removed_observation_count": 15,
  "summary": { "...项目摘要..." },
  "preserved_files": ["project.yaml", "design_space.csv", "evidence_cards.jsonl"]
}
```

---

## 8. 获取所有推荐批次

### `GET /api/projects/{project_id}/recommendations`

获取该项目所有历史推荐批次及其详情。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**响应示例**:
```json
{
  "batches": [
    {
      "round_id": "round_001",
      "created_at": "2026-06-01T10:05:00Z",
      "recommendations": [
        {
          "recommendation_id": "rec_001",
          "role": "explore",
          "rationale": "初始探索阶段，覆盖设计空间多样性",
          "candidate": { "catalyst": "Fe(NO3)3·9H2O", "...": "..." },
          "predicted_value": 72.1,
          "uncertainty": 12.5,
          "status": "completed",
          "result": "68.3",
          "observed_at": "2026-06-01T14:00:00Z"
        }
      ],
      "trace_records": [ "...决策追踪记录..." ]
    }
  ]
}
```

---

## 9. 获取证据卡

### `GET /api/projects/{project_id}/evidence`

获取项目中经过审核、用于辅助决策的文献证据卡。默认仅返回 UI 可见范围和非封禁状态的卡，字段如下例。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**查询参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `include_hidden` | `bool` | 默认 `false`。为 `true` 时返回全部卡（包括 `out_of_scope` 和封禁的）及每张卡的全部字段（如 `source_path`），即证据卡文件的完整副本，可作为快照，之后用 `mode: replace` 的导入原样恢复 |

**响应示例**:
```json
{
  "evidence_path": "runs/lab_projects/.../evidence_cards.jsonl",
  "count": 5,
  "cards": [
    {
      "card_id": "evid_001",
      "source": "Fe(NO3)3+TEMPO+KCl-rt.pdf",
      "summary": "Fe(NO3)3/TEMPO/KCl 体系在室温下可实现醛的氧化酯化，收率 85-92%",
      "reaction_scope": "Homogeneous metal-catalyzed oxidative esterification",
      "variable_scope": ["catalyst", "additive"],
      "target_nodes": ["stagnation_diagnosis", "hypothesis_action"],
      "mapping_status": "direct",
      "confidence": "high",
      "allowed_use": "advisory",
      "source_type": "literature",
      "doi": "10.xxxx/xxxx",
      "supporting_excerpt": "Under optimized conditions, the reaction afforded...",
      "transferability_note": "底物范围相似，预计可迁移",
      "leakage_risk": "clean_literature_prior",
      "notes": ""
    }
  ]
}
```

**证据卡字段说明**:

| 字段 | 类型 | 说明 |
|------|------|------|
| `card_id` | `string` | 证据卡唯一标识 |
| `source` | `string` | 来源名称（文件名或引用） |
| `summary` | `string` | 证据摘要 |
| `reaction_scope` | `string` | 反应范围，用于匹配当前项目 |
| `variable_scope` | `array` | 涉及的设计变量 |
| `target_nodes` | `array` | 适用的决策节点 |
| `mapping_status` | `string` | 映射状态：direct / same_start_end / same_reaction_family / variable_level / background / out_of_scope。别名 same_redox_manifold、same_reaction 按 same_reaction_family 处理（direct / same_start_end 由化学家判定） |
| `confidence` | `string` | 置信度：high / medium / low |
| `allowed_use` | `string` | 允许的使用方式：advisory / decision_active |
| `source_type` | `string` | 来源类型：literature / expert / curated |
| `doi` | `string` | 数字对象标识符 |
| `supporting_excerpt` | `string` | 支撑性原文摘录 |
| `transferability_note` | `string` | 可迁移性说明 |
| `leakage_risk` | `string` | 数据泄露风险级别 |
| `notes` | `string` | 额外备注 |

---

## 9b. 从论文起草证据卡

命令行 `evidence-prepare` → `evidence-verify` → `evidence-sheet` → 化学家审阅 → `evidence-accept` 的 HTTP 版，供拿不到项目文件夹的调用方使用（FounDryClaw 的 trace-collab 工具）。论文、草稿、审阅表都按内容传；中间文件和命令行一样放在 `<项目>/evidence_work/`，只有审阅表里标了 `accept` 的行才会进入项目的证据卡文件。起草规则见 `trace-lab-skill/references/evidence-drafting.md`。

共同规则：
- 项目按 handle 指定，不存在时返回 404。
- 会写入的接口（papers、drafts、sheet、accept、remove）在项目有 ask 正在运行时返回 409，等它结束再调用。
- 出错时返回 400，`detail` 是一句说明；审阅表和导入的错误是 `{message, problems}`，`problems` 逐行列出问题。
- 服务器需要 `pdftotext`（poppler，Docker 镜像已装）。查找顺序：环境变量 `PDFTOTEXT`、PATH、Git for Windows 自带的 `<Git>\mingw64\bin\pdftotext.exe`（按 PATH 上的 git 和常见安装目录找），所以装了 Git for Windows 的 Windows 机器从 PowerShell 启动也不用另外设置。都找不到时 papers 返回 400，什么都不存；`PDFTOTEXT` 指向不存在的文件时报错里会写明。

### `POST /api/projects/{project_id}/evidence/papers`

```json
{"papers": [{"name": "Fe(NO3)3+4-OH-TEMPO-rt.pdf", "content_b64": "<PDF 的 base64>"}]}
```

- 每次最多 10 篇，每篇不超过 20 MB，内容必须是 PDF（以 `%PDF-` 开头）。
- PDF 存到 `evidence_work/pdfs/`，随后提取逐页文本、重建表格行、写摘要（`evidence_work/digests/<source_id>.txt`）、切分阅读包并刷新 `context.json`。
- 每篇论文按加入顺序得到项目内的编号 `label`（`P1`、`P2`……，重新加入时不变）；草稿、`digests`、`page` 里都可以用编号代替 `source_id`。
- 按内容哈希去重：同一篇论文换了文件名再传，返回原来的记录并带 `"already_added": true`；同一请求里重复的那篇标为 `duplicate`。
- 扫描版 PDF（几乎没有文字层）的 `status` 为 `needs_ocr`，没有阅读包；暂不支持 OCR。读不了的文件 `status` 为 `failed`，带 `error`。

返回：`{"handle", "papers": [{"source_id", "label", "file", "status", "title", "page_count", "doi", "references_from_page", "tables", "readable_tables", "packets", "note"?, "error"?, "already_added"?}], "ready_count"}`。`title` 是从第 1 页猜的标题（pdftotext 不给字号，可能猜错或为空），`tables` 是找到的 `Table N` 表格数，`readable_tables` 是其中按行重建可靠的（至少 3 个编号行）。

### `GET /api/projects/{project_id}/evidence/packets?source_id=<source_id>`

返回 `context`（项目的反应范围、目标、每个设计变量的准确名称和选项、已有证据卡）和该论文的阅读包 `packets: [{"name", "text"}]`，以及论文记录本身。论文不存在返回 404；不是 `ready`（例如 `needs_ocr`）返回 400。

### `GET /api/projects/{project_id}/evidence/digests?source_ids=<P1,P2,...>`

返回 `context`（同上）和 `papers`：每篇的记录（同上，不含 `packets`）、`drafting`（`drafted` 有发现行、`no_findings` 只有一行 `no_findings`、`not_drafted` 还没有任何草稿行），`ready` 的论文还有 `digest`。`source_ids` 用逗号分隔，可写编号或 `source_id`，省略时给全部论文；有不认识的返回 404。

摘要是起草时代替全文读的文本，每篇不超过约 9000 字符，由 `chem_agent_bo/lab/paper_digest.py` 用 pdftotext 的两种输出（`-layout` 版面和阅读顺序）生成，不调用模型：
- 头部 `=== PAPER P3 | source_id … ===`、文件名、页数（参考文献从哪页起，之后的页不收）、DOI、猜的标题。
- `-- abstract --`：第 1 页的摘要段。
- `-- tables --`：每个 `Table N` 标题下的行，单元格用 ` | ` 连接（`[p2 row] 7 | 10 | Toluene | 87 (81c)`），表注为 `[p2 note]`；两栏排版的页先找两栏之间的空白列，只取表格所在那一栏。重建不可靠的表只写一行指引 `see: evidence_page P3 4`；表格是图片、只有表注时写表注。
- `-- condition / yield sentences --`：正文里带条件或产率的句子（`[p3]`），提到优化/标准条件的标 `★` 排在前面；放不下的按页列出，指向 `evidence_page`。

核对引文时，表格行（含标题行和表注）是和版面、阅读顺序并列的第三种文字（`rows`）：一条引文的各段必须在同一页、同一种文字里，所以表格行和正文句子不能用 `...` 拼在一条引文里。

### `GET /api/projects/{project_id}/evidence/page?source_id=<P3>&page=<N>`

返回 `{"handle", "source_id", "label", "page", "text"}`：这一页的全部表格行、表注和句子，每行带前缀，最多约 12000 字符。论文不存在 404；不是 `ready` 或页码超出范围 400。

### `POST /api/projects/{project_id}/evidence/drafts`

```json
{"jsonl": "<每行一个发现的 JSON>", "name": "round1", "mode": "replace"}
```

写入 `evidence_work/drafts/<name>.jsonl`（`name` 只保留字母、数字和下划线），`mode` 为 `replace`（默认，覆盖同名文件）或 `append`，然后核对 `drafts/` 下的全部草稿。返回与 `evidence-verify --json` 相同的报告：`checked`、`ok`、`rejected`、`duplicate`、`no_findings`、`with_warnings`、`by_code`、`unreadable_lines`、逐条的 `records`（`status`、`errors`、`warnings`），另加 `drafts_file`、`mode`。还没有上传论文时返回 400。

- `source_id` 可以写编号（`P3`），核对时换成真正的 `source_id`。
- `{"source_id": "P3", "no_findings": "<原因>"}` 一行表示这篇论文读过、没有可用的发现：记为 `skipped`（计入 `no_findings`，不进审阅表）；编号不认识时 `rejected`（`unknown_source`）。
- 引文核对前先改掉不影响字词的小毛病：`...` 前多打的句号（`air....Without`）、某一段首尾多加的句号、漏掉的引用编号（`(Scheme 12). In contrast` 对 `(Scheme 12).26 In contrast`）和括号旁的空格；改后必须逐字找到，否则按原样核对。
- `quote_not_found` 在各段都能在论文里找到时带 `hint`：各段不在同一页，或在同一页但一段是表格行、一段是正文句子。

### `POST /api/projects/{project_id}/evidence/sheet`

请求体可为空或 `{"force": true}`。用核对通过的草稿生成 `review_sheet.csv`（UTF-8 带 BOM，Excel 直接打开），返回 `{"handle", "sheet_file", "csv", "row_count", "skipped", "with_checks"}`（`skipped` 是被拒和重复的草稿数，不含 `no_findings` 行）。现有的审阅表里已经填了决定时返回 400，除非 `force`（旧表另存为 `review_sheet_<时间>.csv`）。

### `POST /api/projects/{project_id}/evidence/accept`

```json
{"sheet_csv": "<化学家填好 decision 列的审阅表全文>"}
```

把表存为 `evidence_work/review_sheet_uploaded_<时间>.csv`，再按命令行 `evidence-accept` 的规则导入：每条 `accept` 的行先对照原文重新核对（改过的引文必须逐字出现在论文里），任何一行有问题就整张表都不导入（400，`problems` 列出各行）；通过后经严格导入追加到项目证据卡，旧文件自动备份。`decision` 只能是 `accept`、`reject` 或空。

用 Excel 普通“CSV”格式保存的表（中文 Windows 上是 GBK）会把 GBK 没有的字符（`ﬀ`、`ﬁ`、`∼`、`−`、窄空格等）换成 `?`。核对前，TRACE 按 `card_id` 把每个单元格和自己生成的审阅表（当前的和强制重建时保留的旧表）对比，只把恰好落在这些字符位置上的 `?` 换回原字符，研究者自己的改动保持不变；换回过的单元格列在返回的 `restored_cells`（如 `row 3 supporting_excerpt`）里。换不回来的 `?` 让引文对不上时，`problems` 里会提示另存为 CSV UTF-8。

返回：`accepted`、`rejected`、`undecided`、`imported_count`、`card_ids`、`card_count`、`backup_dir`、`uploaded_sheet` 等。同一张卡导入第二次会因 `card_id` 已存在返回 400。撤销这张表：把 `card_ids` 交给下面的 remove。

### `POST /api/projects/{project_id}/evidence/remove`

```json
{"card_ids": ["fe_no3_3_tempo_kcl_rt_8c3580f9_toluene"]}
```

按 `card_id` 删除证据卡，用来撤销一张导入的审阅表（accept 返回的 `card_ids`）或一次导入（`POST /evidence/import` 也返回本次加入的 `card_ids`）。只删这些卡，之后加入的卡保留；项目可以删回一张卡都没有（`mode: replace` 的导入不接受空卡组，做不到这一点）。旧的证据卡文件先备份到 `_backups/`，CSV 格式的证据文件会转成 `evidence_cards.jsonl`（同导入）。

- `card_ids` 为空或缺失返回 400；一个都不在项目里返回 400；部分不在的列在 `not_found`，其余照删。重复的 id 只算一次。
- 返回：`handle`、`removed`、`removed_count`、`not_found`、`card_count`（删除后剩下的卡数）、`removed_cards`（删掉的卡，全部字段，用 `mode: append` 的导入可原样放回）、`evidence_file`、`converted_from`、`backup_dir`。
- 删掉的从审阅表导入的卡在 `/evidence/work` 里计入 `accepted_removed`。

### `GET /api/projects/{project_id}/evidence/work`

进度：`started`（是否已上传过论文）、`papers`（每篇的编号、状态、阅读包数和 `drafting`）、`not_drafted`（还没有任何草稿行的 `ready` 论文的编号）、`drafts`（草稿文件和行数）、`verified`（最近一次核对的计数，含 `skipped` = `no_findings` 行）、`sheet`（当前这一轮审阅表：`file`、行数和 accept / reject / 未填数。研究者的标注在上传的表里，所以有上传过的表时读最近上传的那份；之后又重新生成过审阅表，就读新生成的 `review_sheet.csv`，即新一轮）、`uploaded_sheets`（按上传先后）、`accepted_cards`（从审阅表导入、现在仍在项目里的卡数）、`accepted_removed`（导入过但后来被撤销或替换掉的卡数）。

文件名和备份目录名里的时间都用 TRACE 所在机器的本地时间（Docker 里未设 `TZ` 时就是 UTC）。

---

## 10. 获取所有观测记录

### `GET /api/projects/{project_id}/observations`

获取项目中的所有实验观测记录（含已完成、失败、跳过的实验）。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**响应示例**:
```json
{
  "observations": [
    {
      "observation_id": "obs_00001",
      "round_id": "round_001",
      "recommendation_id": "rec_001",
      "source": "recommendation",
      "stage": "lab_recommendation",
      "catalyst": "Fe(NO3)3·9H2O",
      "solvent": "MeCN",
      "additive": "TEMPO",
      "temperature": "50.0",
      "time": "12.0",
      "yield": "68.3",
      "status": "completed",
      "failure_reason": "",
      "notes": "",
      "observed_at": "2026-06-01T14:00:00Z",
      "chemist_override": ""
    }
  ]
}
```

---

## 11. 导入历史观测数据

### `POST /api/projects/{project_id}/observations/import`

将非 TRACE 推荐产生的历史实验数据导入系统，作为模型的先验知识。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |

**请求体**:
```json
{
  "source": "historical",
  "allow_duplicates": false,
  "rows": [
    {
      "catalyst": "CuCl",
      "solvent": "EtOH",
      "additive": "NHPI",
      "temperature": 80.0,
      "time": 24.0,
      "yield": 55.2,
      "status": "completed",
      "notes": "文献条件复现",
      "observed_at": "2026-01-15T09:00:00Z"
    }
  ]
}
```

**请求字段说明**:

| 字段 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `source` | `string` | 否 | 数据来源标识（默认 "historical"） |
| `allow_duplicates` | `boolean` | 否 | 是否允许重复条件导入（默认 false） |
| `rows` | `array` | 是 | 历史数据行列表 |
| `rows[].{variable}` | `string` | 是 | 各设计变量/条件的值 |
| `rows[].{objective}` | `float` | 条件 | completed 状态时目标值 |
| `rows[].status` | `string` | 否 | completed / failed / skipped（默认 completed） |
| `rows[].observed_at` | `string` | 否 | 观测时间 |
| `rows[].notes` | `string` | 否 | 备注 |

**响应示例**:
```json
{
  "project_id": "oxidative_esterification_demo",
  "imported": [ "...导入的记录..." ],
  "skipped": [],
  "imported_count": 3,
  "skipped_count": 0,
  "source": "historical",
  "observation_count": 18,
  "previous_observation_count": 15,
  "completed_observation_count": 15,
  "best_so_far": 87.5,
  "summary": { "...项目摘要..." }
}
```

---

## 12. 获取决策追踪

### `GET /api/projects/{project_id}/trace/{round_id}`

获取指定轮次的完整决策追踪记录，用于审查智能体在每个决策节点的推理过程。

**路径参数**:

| 参数 | 类型 | 说明 |
|------|------|------|
| `project_id` | `string` | 项目标识 |
| `round_id` | `string` | 轮次标识（如 round_003） |

**响应示例**:
```json
{
  "round_id": "round_003",
  "trace": [
    {
      "node": "stagnation_diagnosis",
      "timestamp": "2026-06-10T15:00:00Z",
      "input": { "...节点输入..." },
      "output": {
        "is_stagnating": false,
        "diagnosis": "优化仍在进展中，上轮 best_so_far 提升 3.2%",
        "recommended_action": "continue_exploit"
      }
    },
    {
      "node": "hypothesis_action",
      "timestamp": "2026-06-10T15:00:01Z",
      "input": { "...节点输入..." },
      "output": {
        "hypothesis": "铁盐催化剂在中等温度下活性最佳，应在 40-60°C 范围精细搜索",
        "confidence": "medium",
        "evidence_support": ["evid_001"]
      }
    }
  ]
}
```

**决策追踪结构说明**: 追踪记录为 `.jsonl` 格式的按行 JSON 数组，每行为一个决策节点记录。节点类型包括：
- `design_init_experiments` - 实验初始化设计
- `stagnation_diagnosis` - 停滞诊断
- `hypothesis_action` - 假设生成
- `semantic_assessment` - 语义评估
- `verification_pass` - 验证环节
- `reflection_action` - 反思分析
- `lab_batch_composition` - 实验室批次组装

---

## 管理员接口：清空全部项目

### `POST /api/admin/projects/remove-all`

一次清掉项目根目录下的所有项目，用于测试或换批次。只供管理员直接调用，不在 FounDryClaw 的 trace-collab 工具里。

**启用**：在 TRACE 的 `.env` 里设置 `TRACE_ADMIN_TOKEN=<一段足够长的随机字符串>` 并重启 TRACE。没有设置时接口返回 404。请求头 `X-Trace-Admin-Token` 必须与之一致，否则返回 403。

**请求体**：

| 字段 | 默认 | 说明 |
|------|------|------|
| `dry_run` | `true` | 只列出将要处理的项目，什么都不改 |
| `confirm` | — | 正式执行时必须为 `"remove all projects"`，并同时传 `"dry_run": false`，否则返回 400 |
| `keep` | `[]` | 保留的项目名 |
| `purge` | `false` | `true` 时直接删除，不留备份 |

**执行**（全有或全无）：
- 有任何项目正在 ask 时返回 409，什么都不改；
- 项目根目录下的项目移到 `_backups/remove_all_<时间>/`（`purge` 时直接删除）；
- 原位登记的项目只从 `registry.yaml` 注销，它们在 FounDryClaw 用户工作区里的文件不动；
- 根目录下不是项目的文件和文件夹只在 `skipped` 里列出，不处理；`_backups/` 不动。

**响应**：`dry_run`、`purge`、`removed`（`handle`、`bytes`）、`unregistered`（`handle`、`project_dir`）、`kept`、`skipped`、`backup_dir`。

**示例**（保留仓库自带的演示项目）：

```bash
# 先看清单
curl -s -X POST http://127.0.0.1:8788/api/admin/projects/remove-all \
  -H "Content-Type: application/json" -H "X-Trace-Admin-Token: $TRACE_ADMIN_TOKEN" \
  -d '{"keep": ["oxidative_esterification_demo"]}'
# 正式执行
curl -s -X POST http://127.0.0.1:8788/api/admin/projects/remove-all \
  -H "Content-Type: application/json" -H "X-Trace-Admin-Token: $TRACE_ADMIN_TOKEN" \
  -d '{"keep": ["oxidative_esterification_demo"], "dry_run": false, "confirm": "remove all projects"}'
```

**命令行**（服务器上，不需要口令，TRACE 不运行也能用）：

```bash
python experiments/run_lab_bo.py remove-all-projects --projects-root runs/lab_projects --keep oxidative_esterification_demo        # 只列出
python experiments/run_lab_bo.py remove-all-projects --projects-root runs/lab_projects --keep oxidative_esterification_demo --yes  # 执行
```

**恢复**：把 `_backups/remove_all_<时间>/<项目>/` 移回 `runs/lab_projects/`。登记的项目需要重新登记（FounDryClaw 里重新 `import_project`）。演示项目误删时，也可以用 `git checkout -- runs/lab_projects/oxidative_esterification_demo` 恢复。

---

## 典型工作流

