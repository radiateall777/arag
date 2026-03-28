下面我直接按你要的格式，写成一份可落地的**四段式实现文档**。我默认你最终采用这两个研究点：

**研究点 1：证据缺口驱动的闭环问题扩展**
**研究点 2：桥接证据修复检索**

这样选的原因是：A-RAG 本身已经把检索能力组织成 `keyword_search`、`semantic_search`、`chunk_read` 三个层级工具，并通过 ReAct 式多轮循环让模型自主决定检索动作；但当前公开实现里，`AgentContext` 主要只维护 `total_retrieved_tokens`、`retrieval_logs`、`read_chunk_ids` 和 `search_history`，还没有显式建模“原问题被拆成了哪些子问题、哪些已被证据覆盖、哪些仍有缺口”。这意味着它很适合在**状态层**和**修复层**往前加两步，而不是推翻重写整个框架。([GitHub][1])

---

# 一、研究点 1：证据缺口驱动的闭环问题扩展

## 1. 研究问题

A-RAG 已经具备多轮分层检索能力，但当前框架里“会搜”不等于“知道还缺什么”。从公开代码结构看，A-RAG 的核心仍是 `BaseAgent` 驱动的 ReAct 循环，加上 `keyword_search / semantic_search / chunk_read` 三个工具；而 `AgentContext` 只显式追踪已读 chunk、检索日志和历史搜索，没有维护“问题级证据覆盖状态”。这会带来三个实际问题：第一，多轮检索容易围绕相近问法反复召回同类证据；第二，系统无法明确判断原问题中的哪一个子问题仍未被证据支持；第三，停止条件更偏向“模型不再调工具”或“达到预算”，而不是“证据已经足够”。([GitHub][1])

这个问题与 FAIR-RAG 指出的缺口高度一致。FAIR-RAG 认为，复杂多跳查询中的核心障碍不是“没有迭代检索”，而是**缺少系统化识别与填补 evidence gaps 的机制**；它通过 Structured Evidence Assessment 把问题拆成 checklist，再根据显式信息缺口做 targeted query refinement。你这里的目标不是重复 FAIR-RAG，而是把这套思想**内嵌进 A-RAG 的工具级状态循环**，让它不只会多轮搜，还会围绕“未满足的信息需求”继续搜。([arXiv][2])

一句话概括这个研究问题：

> 如何在 A-RAG 现有层级检索接口不变的前提下，把 query expansion 从一次性静态改写，升级为面向证据覆盖状态的闭环问题扩展机制。

---

## 2. 方法模块

这个点建议拆成 5 个模块，形成一个完整闭环。

### 模块 1：锚定式问题分解器

输入原问题 `q`，只在第 0 轮执行一次，把复杂问题拆成 2–5 个**可独立检索验证**的锚定子问题，记作：

[
Q^{(0)}={q_1,q_2,\dots,q_m}
]

这些子问题不是每轮都重写，而是作为整个检索过程的“参照系”。这样后续所有 coverage 判断都有固定对象，不会因为每轮都重新分解而漂移。

建议输出格式：

```python
[
  {"subq_id": "sq1", "text": "...", "type": "bridge|target|attribute", "priority": 1.0},
  ...
]
```

这里的 `type` 先简单分为桥接型、目标型、属性型，后面第二个研究点会用到。

---

### 模块 2：证据池构建器

每次 `chunk_read` 返回内容后，不只把 chunk 标为已读，而是进一步切成句子级证据单元，写入 `evidence_bank`：

[
E_t={(s_j, c_j, r_j, u_j)}_{j=1}^{n_t}
]

其中：

* (s_j)：证据句
* (c_j)：来源 chunk_id
* (r_j)：轮次
* (u_j)：由哪个查询召回

最小实现只需要：

1. 按句号/换行切句
2. 去重
3. 过滤极短句
4. 给每句挂来源元数据

这样你就把 `chunk_read` 从“读整段文本”变成“沉淀可计算的证据单元”。

---

### 模块 3：子问题覆盖评估器

对每个锚定子问题 (q_i)，用 embedding 计算它与证据池中句子的最大相似度：

[
\text{cov}*i^{(t)}=\max*{s \in E_t}\cos(e(q_i),e(s))
]

若 (\text{cov}_i^{(t)} > \tau)，则认为该子问题已被支持；否则视为未覆盖。由此得到当前未覆盖集合：

[
U_t={q_i \mid \text{cov}_i^{(t)} \le \tau}
]

输出建议：

```python
{
  "sq1": {"score": 0.82, "covered": True,  "best_evidence": "...", "chunk_id": "12"},
  "sq2": {"score": 0.47, "covered": False, "best_evidence": "...", "chunk_id": "31"}
}
```

这一层是整个闭环的“传感器”。

---

### 模块 4：缺口感知扩展器

下一轮 query 不再围绕原问题整体改写，而是只针对 `U_t` 中的未覆盖子问题生成新查询：

[
Q^{(t+1)}=g(q, U_t, E_t, H_t)
]

其中 (H_t) 是搜索历史。
Prompt 的核心约束是：

* 只围绕未覆盖子问题生成查询
* 避免重复已经覆盖的方面
* 优先生成更具体、更可检索的问法
* 必要时先问桥接问题，再问最终属性问题

这一步的本质不是“多写几种问法”，而是“对剩余信息缺口做定向修复”。

---

### 模块 5：证据充分性停止器

停止条件从“没 tool call 了”升级成“证据是否足够”。建议使用三类信号：

1. `all_covered`：所有锚定子问题都覆盖
2. `low_gain`：最近两轮 coverage 提升低于阈值
3. `high_redundancy`：新增证据大多来自重复 chunk 或重复句

停止判据可以写成：

[
\text{Stop}*t = \mathbb{1}\big[|U_t|=0 ;\lor; \Delta\text{Cov}*{t-k:t}<\epsilon \big]
]

这样你就把闭环补完整了：
**分解 → 检索 → 读证据 → 覆盖评估 → 缺口扩展 → 再检索 → 停止**

这个思路和 FAIR-RAG 的“显式 gap analysis + adaptive refinement”是一致的，但你的实现对象不是一个外部 refinement 流程，而是 A-RAG 的内部工具状态。([arXiv][2])

---

## 3. 代码改动点

### 需要新增/修改的文件

#### `src/arag/core/context.py`

这是第一优先级。当前 `AgentContext` 只维护 token 统计、检索日志、已读 chunk 和 search_history。这里要新增闭环所需字段：([GitHub][3])

```python
self.original_query: str = ""
self.original_subqueries: List[Dict[str, Any]] = []
self.evidence_bank: List[Dict[str, Any]] = []
self.coverage_scores: List[Dict[str, Any]] = []
self.uncovered_subqueries: List[str] = []
self.expansion_history: List[Dict[str, Any]] = []
self.stop_signal: Dict[str, Any] = {}
self.query_to_chunks: Dict[str, List[str]] = {}
```

---

#### 新增 `src/arag/core/question_decomposer.py`

职责：原问题 → 锚定子问题。
建议暴露：

```python
class QuestionDecomposer:
    def decompose(self, query: str) -> List[Dict[str, Any]]:
        ...
```

---

#### 新增 `src/arag/core/evidence_builder.py`

职责：`chunk_read` 结果 → 句子级 evidence units。
建议暴露：

```python
class EvidenceBuilder:
    def build(self, chunk_id: str, text: str, source_query: str, round_id: int) -> List[Dict[str, Any]]:
        ...
```

---

#### 新增 `src/arag/core/coverage_scorer.py`

职责：子问题 × 证据池 → coverage 状态。
建议暴露：

```python
class CoverageScorer:
    def score(self, subqueries, evidence_bank) -> Dict[str, Any]:
        ...
```

---

#### 新增 `src/arag/core/gap_aware_expander.py`

职责：未覆盖子问题 → 下一轮定向 queries。
建议暴露：

```python
class GapAwareExpander:
    def expand(self, original_query, uncovered_subqueries, evidence_bank, search_history) -> List[str]:
        ...
```

---

#### `src/arag/agent/base.py`

这里是第二优先级。A-RAG 的项目结构显示 `base.py` 就是 ReAct loop 的入口，应该在这里插入**每轮工具后状态更新**。([GitHub][1])

建议改动顺序：

1. `run()` 初始化时：

   * `context.original_query = query`
   * `context.original_subqueries = decomposer.decompose(query)`

2. 每次 tool 调用后：

   * 若是 `chunk_read`，调用 `evidence_builder`
   * 更新 `coverage_scores`
   * 刷新 `uncovered_subqueries`

3. 下一轮进 LLM 前：

   * 注入一个 gap summary 到 messages，而不是直接改 tool schema

例如注入：

```text
Evidence audit:
- Covered subquestions: ...
- Remaining gaps: ...
- Next retrieval should focus on the uncovered gaps only.
```

---

#### `src/arag/tools/read_chunk.py`

这里不一定要大改逻辑，但需要让它返回更容易被 `evidence_builder` 消化的结构，比如：

```python
{
  "chunks": [...],
  "new_chunks_read": [...],
  "already_read": [...],
  "texts": {...}
}
```

如果当前已经有这些字段，就只需要在 agent loop 层取出来处理。

---

#### `src/arag/tools/semantic_search.py`

建议增加两个能力：

1. 支持一次接收多个子查询并做融合打分
2. 返回句子位置/span 信息，方便后面 evidence_builder 回溯证据句

如果你不想第一版就改太多，这个文件可以先不动，只在 agent 层多次调用。

---

## 4. 实验设计

A-RAG 仓库已经支持 MuSiQue、HotpotQA、2WikiMultiHopQA，这三个正好足够验证闭环扩展在多跳任务上的效果。([GitHub][1])

### 主实验

对比：

* 原始 A-RAG
* A-RAG + 闭环问题扩展（你的方法）

指标：

* EM / F1 / Containment
* 平均检索轮数
* 平均 retrieved tokens
* 重复读取 chunk 比例
* 子问题平均 coverage 上升速度

你最想看到的结果是：
**在相同或更低 token 成本下，coverage 更快收敛，重复检索减少，最终准确率上升。**

---

### 过程分析实验

这是这个研究点最关键的证据。

做三张图：

1. **Coverage 曲线**：每轮平均 coverage 提升
2. **未覆盖子问题数量曲线**：随轮次下降
3. **重复 chunk 召回比例**：原版 vs 改进版

如果你的方法成立，这三张图会比最终 F1 更有说服力。

---

### 消融实验

至少做这三个：

1. 去掉 `coverage_scorer`，只做问题分解
2. 去掉 `gap_aware_expander`，只做 evidence_bank
3. 去掉 `evidence_bank`，只保留已读 chunk 去重

这样你才能证明真正起作用的是“闭环缺口驱动”，而不是某个单独 prompt。

---

# 二、研究点 2：桥接证据修复检索

## 1. 研究问题

即使有了“证据缺口闭环扩展”，系统仍可能出现一种更深层失败：
它知道某个子问题还没解决，但就是搜不到真正有用的中间证据。

这在多跳检索里尤其常见。REPAIR 指出，很多 reasoning-intensive retrieval 失败，不是因为最终答案相关文档全没被召回，而是因为缺少**bridge documents**——也就是对推理链条关键、但对原始 query 并不直接显眼的中间文档。传统相似度检索和普通 reranking 往往难以把这类桥接文档拉出来，于是系统会围绕原问题反复检索，却始终无法补上关键 hop。([arXiv][4])

A-RAG 的三层工具结构其实很适合解决这个问题：
`keyword_search` 适合做实体锚定，`semantic_search` 适合做候选扩展，`chunk_read` 适合深读局部上下文。问题不在工具缺失，而在于**当前没有一条专门面向 bridge gap 的修复式检索路径**。([GitHub][1])

一句话概括这个研究问题：

> 如何在发现“某个子问题长期无法覆盖”时，判断它缺失的是桥接证据而非终局证据，并触发专门的修复式检索策略来补回关键中间文档。

---

## 2. 方法模块

这个点最好做成**接在研究点 1 后面的修复分支**，而不是独立框架。

### 模块 1：桥接缺口识别器

输入是研究点 1 产出的 `uncovered_subqueries`。
目标是判断这些未覆盖子问题里，哪些属于 `bridge_gap`。

最简单的判别规则有三类：

1. 子问题答案明显是中间实体，而不是最终属性
   例如：“Who is the author of Jacob?”
2. 子问题语义上承担关系连接作用
   例如：“Which organization is X affiliated with?”
3. 当前原问题若直接回答，缺少一个显式前提实体

第一版可以用：

* 规则模板 + few-shot prompt
* 输出 `gap_type = bridge | target | attribute`

---

### 模块 2：桥接查询生成器

对于被判为 `bridge_gap` 的子问题，不直接按普通 gap-aware expansion 走，而是生成更偏向“找中介实体/关系”的 query。

例如，针对桥接缺口：

* 原问题：Where was the author of *Jacob* born?
* bridge gap：Who is the author of *Jacob*?

生成器不该直接继续问“Where was ... born?”，而应先生成：

* `"author of Jacob novel"`
* `"Jacob by whom"`
* `"who wrote Jacob book"`

这一步的核心是：**先补桥，再问终点。**

---

### 模块 3：桥接候选召回器

这里复用 A-RAG 原有三类工具，但改调用策略：

1. `keyword_search`：优先做实体和别名锚定
2. `semantic_search`：围绕 bridge query 召回候选句
3. `chunk_read`：对桥接候选所在 chunk 做局部深读，必要时扩展相邻 chunk

这一步的重点不在“搜更多”，而在“让工具组合服务于 bridge recovery”。

---

### 模块 4：桥接效用打分器

REPAIR 的核心思想是：桥接文档未必对原 query 最相关，但对关键 reasoning plan 最有用。你这里可以先做一个轻量版 bridge utility score：

[
u(d)=\alpha \cdot \text{Rel}(d, q_b)+\beta \cdot \text{Link}(d, E_t)+\gamma \cdot \text{NextHop}(d)
]

其中：

* `Rel(d, q_b)`：对 bridge query 的相关性
* `Link(d, E_t)`：与当前证据链的一致性
* `NextHop(d)`：是否可能引出下一跳实体/属性

这一步先不需要训练模型，用规则和 embedding 组合就够。

---

### 模块 5：修复反馈器

桥接修复得到的新证据，不是直接喂给最终答案生成，而是要先写回：

* `evidence_bank`
* `search_history`
* `subquery_status`

然后重新跑一次 `coverage_scorer`。
这样第二个点就能和第一个点接成一条链：

**发现 gap → 判断是否 bridge gap → 修复式检索 → 回写证据池 → 重新评估 coverage**

---

## 3. 代码改动点

### 需要新增/修改的文件

#### 新增 `src/arag/core/bridge_gap_detector.py`

职责：判别未覆盖子问题是否属于桥接缺口。

```python
class BridgeGapDetector:
    def detect(self, uncovered_subqueries, original_query, evidence_bank) -> List[Dict[str, Any]]:
        ...
```

输出示例：

```python
[
  {"subq_id": "sq1", "is_bridge": True, "reason": "...", "confidence": 0.82}
]
```

---

#### 新增 `src/arag/core/bridge_query_generator.py`

职责：bridge gap → bridge-specific queries。

```python
class BridgeQueryGenerator:
    def generate(self, bridge_gap, original_query, evidence_bank) -> List[str]:
        ...
```

---

#### 新增 `src/arag/core/bridge_utility.py`

职责：对桥接候选做 utility 打分。

```python
class BridgeUtilityScorer:
    def score(self, candidates, bridge_gap, evidence_bank) -> List[Dict[str, Any]]:
        ...
```

---

#### `src/arag/agent/base.py`

在研究点 1 的 `coverage_scorer` 之后，插入一个分支：

```python
if context.uncovered_subqueries:
    bridge_gaps = bridge_gap_detector.detect(...)
    if bridge_gaps:
        bridge_queries = bridge_query_generator.generate(...)
        # 调 keyword_search / semantic_search / chunk_read
        # 更新 evidence_bank
        # 重新算 coverage
```

也就是说，agent loop 变成：

**常规检索 → coverage audit → bridge repair branch（可选）→ 重新 coverage audit**

---

#### `src/arag/tools/keyword_search.py`

如果第一版要做桥接修复，建议给 keyword_search 增加一个可选参数：

```python
mode="normal" | "bridge_anchor"
```

`bridge_anchor` 模式下可优先返回：

* 含有实体别名的 chunk
* 标题/前几句高命中的 chunk
* 出现 “by / author / affiliated / founded by” 等关系词的 chunk

如果你不想改工具内部逻辑，也可以先在 agent 层多发几次 keyword_search。

---

#### `src/arag/tools/semantic_search.py`

建议增加：

* 接收 `bridge_query=True`
* 返回 top sentences + chunk ids + sentence spans

方便后续 bridge utility scoring。

---

## 4. 实验设计

### 主实验

对比：

* 原始 A-RAG
* A-RAG + 研究点 1
* A-RAG + 研究点 1 + 研究点 2

这样你能清楚看出第二个点的增益是不是独立成立。

---

### 针对性数据集

重点在 MuSiQue、HotpotQA、2WikiMultiHopQA 上分析，因为这些数据集本来就是多跳 QA，最容易出现 bridge evidence 缺失。A-RAG 仓库本身也已支持这几个 benchmark。([GitHub][1])

---

### 关键指标

除了 EM/F1，建议额外统计：

1. **Bridge Recall@k**
   已知 bridge 支撑文档是否出现在前 k 个候选中

2. **Bridge Gap Resolution Rate**
   被判为 bridge gap 的子问题中，最终成功覆盖的比例

3. **Repair Efficiency**
   每成功修复一个 bridge gap 需要新增多少 retrieved tokens / loops

---

### 关键案例分析

这个研究点特别适合做案例图。

展示一个失败样例：

* 原版 A-RAG：围绕原问题反复检索，但一直没有找到关键中介实体
* 加研究点 1：知道有个子问题没覆盖，但仍未修好
* 加研究点 2：识别为 bridge gap，先补中介实体，再顺利完成下一跳

这类图会比单纯报一个 F1 更有说服力。

---

### 消融实验

建议至少做：

1. 去掉 `bridge_gap_detector`，所有 gap 都按普通方式扩展
2. 去掉 `bridge_utility_scorer`，只做 bridge query 生成
3. 去掉 `keyword_search` 的桥接锚定，只用 semantic search 修复

这样你能证明“桥接修复”不是一句空话，而是一个有效模块。

---

# 三、推荐实现顺序

为了保证能做出来，我建议顺序一定是：

**第一阶段：先实现研究点 1 的 MVP**
只做问题分解、证据池、coverage 评估、gap-aware expansion。

**第二阶段：再实现研究点 2 的 MVP**
只做 bridge gap 判别、bridge queries、桥接候选深读。

**第三阶段：再做联合实验与消融。**

原因很简单：
第二个点必须建立在第一个点已经能稳定产出 `uncovered_subqueries` 的基础上，否则 bridge repair 没有输入对象。

---

# 四、你论文里可以直接用的总述句

你可以把这两个点统一写成：

> 本文面向 A-RAG 的分层工具式多轮检索框架，提出一种由“证据缺口发现”与“桥接证据修复”构成的双层改进机制。前者通过对子问题覆盖状态的显式建模，将问题扩展由静态改写转化为围绕剩余信息缺口的闭环检索过程；后者进一步针对多跳任务中难以直接召回的桥接证据，引入修复式检索分支，以提升关键中间证据的可达性与多跳推理的完整性。([arXiv][2])

如果你要，我下一步可以继续把这份文档再往下落一层，直接写成**“代码类设计 + 伪代码流程图 + 消融实验表头”**。

[1]: https://github.com/Ayanami0730/arag "GitHub - Ayanami0730/arag: A-RAG: Agentic Retrieval-Augmented Generation via Hierarchical Retrieval Interfaces. State-of-the-art RAG framework with keyword, semantic, and chunk read tools for multi-hop QA. · GitHub"
[2]: https://arxiv.org/abs/2510.22344?utm_source=chatgpt.com "FAIR-RAG: Faithful Adaptive Iterative Refinement for Retrieval-Augmented Generation"
[3]: https://github.com/Ayanami0730/arag/blob/main/src/arag/core/context.py "arag/src/arag/core/context.py at main · Ayanami0730/arag · GitHub"
[4]: https://arxiv.org/abs/2601.04618?utm_source=chatgpt.com "Adaptive Retrieval for Reasoning-Intensive Retrieval"
