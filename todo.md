可以，而且我觉得这是比“直接把整段 messages 丢给模型收尾”更稳的一条路。
从你现在这份 `AgentContext` 看，它已经具备这个思路需要的大部分结构了。

你现在手里其实已经有三类很关键的信息：

1. 原问题：`original_query`。
2. 拆解后的子问题：`original_subqueries`，以及必要时的 `resolved_subqueries`。
3. 每个子问题对应的证据：`evidence_bank`，而且每条 evidence 是按 `subquery_idx` 关联的，还提供了 `get_evidence_for_subquery()` 和 `get_evidence_summary()`。

这其实已经非常接近一个“answer-ready state”了。
所以你的想法不是补丁，而是很自然的下一步：

**先按子问题整理证据，再让模型只基于这些证据做最终回答。**

---

## 为什么这个思路是对的

因为现在的 `BaseAgent` 里，`context` 主要被拿来做：

* 检索状态管理
* coverage 判断
* gap 分类
* bridge entity 追踪
* stop signal 记录

但最后答案仍然主要来自一次 `llm.chat(messages=...)` 的自由生成。

这会有两个问题：

### 第一，历史 `messages` 太脏

里面混了很多东西：

* 原问题
* 子问题
* coverage guidance
* tool result
* auto-executed results
* bridge chase results
* 各种中间提示

这些内容对“过程控制”很有用，但对“最后答题”不一定是最好的输入。

### 第二，最后缺少“按子问题对齐证据”的约束

而你的 `context` 恰好已经能做这件事，因为 evidence bank 就是围绕 subquery 存的。
这意味着你可以把最终回答改成：

* 子问题 1：有哪些证据
* 子问题 2：有哪些证据
* 子问题 3：有哪些证据
* 哪些子问题仍未覆盖

然后再让模型综合。这样模型更不容易乱跳。

---

## 这份 `AgentContext` 为什么已经支持这种做法

你这份定义里，最重要的是这几个字段和方法：

* `original_subqueries`：固定的子问题锚点。
* `resolved_subqueries`：可以把代词补全后再作为最终显示文本。
* `evidence_bank`：每条 evidence 都带 `subquery_idx`。
* `get_evidence_for_subquery()`：能直接按子问题取证据。
* `get_evidence_summary()`：已经提供了按子问题分组的 summary。
* `stop_signal`：能告诉你为什么停止。

换句话说，当前 `context` 已经不是单纯的“日志”，而是一个**可以被编译成最终回答依据**的结构化中间层。

---

## 最合理的做法不是“直接拿 context 原样回答”，而是先做一层编译

我建议加一个步骤，比如叫：

* `build_final_brief(context)`
* 或 `compile_answer_context(context)`

它做的事很简单：

### 1. 遍历所有子问题

对每个 `subquery_idx`：

* 取 `resolved_subquery`，没有就退回 `original_subqueries[idx]`
* 取 `get_evidence_for_subquery(idx)`

### 2. 过滤和压缩证据

不要把所有 evidence 原样塞给模型，最好做：

* 去重
* 取最强的 1 到 3 条
* 保留 chunk/source 信息
* 标记冲突证据
* 标记缺失证据

### 3. 形成一个 final brief

大概结构可以是：

```text
Original question:
Who was born first out of Aivar Kuusmaa and Andy Summers?

Subquery 1:
What is Aivar Kuusmaa's birth date?
Evidence:
- "Aivar Kuusmaa (born 12 June 1967)" [chunk 5]

Subquery 2:
What is Andy Summers' birth date?
Evidence:
- No grounded evidence found

Coverage:
- Subquery 1 covered
- Subquery 2 uncovered

Instruction:
Answer only from the evidence above. If any subquery lacks evidence, say so explicitly.
```

然后最后再调一次 LLM，但只喂：

* system prompt
* original question
* final brief

而不是整段历史 `messages`。
这样会稳很多。

---

## 这种方案比现在的好在哪里

### 1）更 grounded

模型最后看到的不是一堆松散过程，而是“子问题—证据”的对齐结构。
这样更不容易把没证据的常识偷偷补进去。

### 2）更容易发现缺口

如果某个子问题没有 evidence，就会很明显。
例如你前面那个 Andy Summers 的 case，这种设计下会直接暴露：

* Aivar 的 birth date 有证据
* Andy 的 birth date 没证据

那最后模型就不该自信地下结论。

### 3）更适合做可解释答案

你甚至可以让输出强制分成两部分：

* Final answer
* Support by subquery

这会让整个系统更像“证据驱动问答”，而不是“检索增强但最终靠感觉写”。

---

## 但要注意一个前提

这个设计成立的关键前提是：

**`evidence_bank` 必须真的可靠。**

而你前面那个错误 case 恰恰暴露了一点：
`read_chunk` 之后虽然读了内容，但 `evidence_deposited` 是 0。也就是说，系统并没有把读到的内容成功沉淀成结构化 evidence。

所以如果你要走“subquery + evidence 支撑最终回答”的路线，必须把这一步做扎实：

* `read_chunk` 后要稳定抽 evidence
* evidence 要能绑定到正确 subquery
* evidence 最好带 source / chunk_id / confidence
* 对冲突证据要能标出来

不然 final brief 还是空的。

---

## 我会怎么改

我会把当前流程改成两段式：

### 第一段：检索阶段

保持现在的逻辑：

* decompose
* search
* read
* extract evidence
* coverage / gap / bridge tracking

### 第二段：回答阶段

新增一个 `context -> final_brief -> answer`：

1. 从 `context.original_subqueries` 遍历
2. 用 `get_evidence_for_subquery()` 取证据
3. 生成结构化 brief
4. 调用一个专门的 answerer prompt：

   * 只能依据 brief
   * 缺证据要明确说
   * 禁止补外部常识
   * 先做子问题结论，再合成总答案

---

## 一个更直接的结论

你的想法可以概括成一句话：

**把 context 从“过程状态容器”升级成“最终答案的证据编排层”。**

我觉得这条路是对的，而且从这份 `AgentContext` 来看，已经走到一半了。
差的不是理念，而是最后这一层：

* 把 subquery 和 evidence 组织成 final brief
* 再基于 brief 输出最终答案

这样会比现在单纯依赖 `messages` 收尾更稳。

我可以直接给你写一个 `build_final_brief(context)` 和 `answer_from_context(context)` 的伪代码版本。
