[← 项目首页](../README.md)

# 设计与实现节选

[![AI Tutor 应用层架构，展示整课生成、段落修订、共享服务和独立评测](../assets/architecture.png)](../assets/architecture.png)

教师工作台通过 FastAPI 提交任务，通过 SSE 接收进度。图中两条工作流共享当前教材与草稿，离线评测单独运行。公开展示站只提供静态导览。

| 入口 | 执行边界 | 结束条件 |
| --- | --- | --- |
| 整课生成 | 教师选定原文后，写作与复核围绕已确认的证据进行 | 可修复的段落最多重写一次，证据不足或复查仍有疑点时保留初稿 |
| 段落修订 | LangGraph 在工具选择与执行之间循环，工具结果写回当前任务状态 | 取得所需信息或达到执行预算时停止。修改建议由教师确认，保存后才更新版本 |

## 从目标规划到教师确认

下图展开整课生成中的可选协同复核，并展示生成后的段落修订入口。

```mermaid
flowchart TD
    A[教师输入目标或云端规划] --> B[逐目标检索]
    B --> C[Dense 与 BM25 召回]
    C --> D[RRF 融合与按需精排]
    D --> E[教师核对出处]
    E --> F[本地模板或云端分段写作]
    F --> G[结构与引用校验]
    G --> H{开启协同复核}
    H -->|否| I[生成可编辑草稿]
    H -->|是| J[检查数学推理、条件与证据]
    J -->|通过| I
    J -->|可修订| K[仅重写当前段一次]
    K --> L[复查引用与内容]
    L -->|通过| I
    J -->|证据不足| M[保留初稿并标记疑点]
    L -->|未通过| M
    M --> I
    I --> N[段落助手与修改预览]
    N --> O[教师确认后保存]
```

云端规划、写作与复核通过同一模型的不同调用实现。演示中的本地模板不需要调用模型。段落助手通过 LangGraph 管理状态与工具选择，可以单独执行出处定位、检索、核对、改写。只查不改的请求不会自动应用建议。

## 设计一　什么时候值得算 Cross-Encoder

在 32 个候选片段的小型应用评测库里，我比较了固定精排与按需精排。固定策略对最多 12 条候选打分。按需策略检查双路首位是否一致，只在需要时对前五条打分。

以下节选自应用层的排序分支，保留原变量名，省略外围索引构建和返回值组装。

```python
ids = [i for i,_ in fused.most_common(5 if adaptive else 12)]
agree=bool(ranks[0] and ranks[1] and ranks[0][0][0]==ranks[1][0][0])
if adaptive and (agree or len(ids)<2):
    chosen=fused
    reason="single" if len(ids)<2 else "agree"
    extra={i:dict(rrf_rank=rank,candidates=0,route=reason)
           for rank,i in enumerate(ids,1)}
else:
    scores = cross_scores(query, [self.chunks[i]["text"] for i in ids])
    chosen = Counter(dict(zip(ids,scores,strict=True)))
```

首位一致只是启发式信号。两路可能同时把同一条错误证据排在第一位，见[样本 R006](evaluation.md#检索排序)。

## 设计二　多个目标可以共享一个出处

教师显式输入“分别检索”时，系统解析 2–3 个目标。每个目标最多查两次。即使某一项没有找到证据，仍保留其他项的结果。下列实现把展示片段去重，目标到出处的映射仍逐项保留。取回证据期间如果草稿发生变化，当前任务停止。

```python
for goal in goals:
    if not current():
        raise HTTPException(409,"草稿已更新，停止检索。")
    found,log=await lookup(book,goal,mode,original)
    attempts.extend(log)
    hit=found[0] if found else None
    if hit:
        key=(hit["page"],hit["chunk"])
        if key not in seen:
            hits.append(hit)
            seen.add(key)
    groups.append(dict(goal=goal,attempts=log,page=hit["page"] if hit else None,
                       chunk=hit["chunk"] if hit else None))
```

本地模式只把文字匹配视为候选。云端示例允许模型指出证据缺口并给出新检索词。若模型重复原查询，流程提前结束。模型返回的页码必须属于该次候选集，摘录必须能在正文中逐字找到。

## 设计三　长期要求与近期对话分开管理

- **本轮指令**优先于当前会话固定要求，固定要求优先于所选默认偏好。
- **最近四轮**保留问题与回答摘要。移出窗口时，累计核对次数、建议类型和已用追问编号。早期未采纳的修改稿不会自动写回教案。
- **跨会话偏好**由教师主动保存到当前浏览器，跨教案使用前再次确认。运行记录仅保存步骤和用量等元数据。

12 轮本地回放中，全部历史摘要约 568 Token，四轮窗口约 223 Token，窗口加结构化摘要约 297 Token。我选择多用 74 Token 保留早期追问编号等信息。该数字由本地分词器估算，未计教材与系统指令。

