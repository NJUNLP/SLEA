# LU-LAFNs 来源审计（2026-10-22）

## 可获得性

LU-LAFNs **已开源**：作者仓库是
[`XZhang00/LU-LAFNs`](https://github.com/XZhang00/LU-LAFNs)，本审计锁定
`6841e99120b20618f47aba5802ff5b812e551aac`（2025-09-11）。对应论文为
[Zhang et al., COLING 2025](https://aclanthology.org/2025.coling-main.385/)。
因此不需要从论文反推一个“作者从未公开的”实现。

## 作者资料中可作为算法规格的共同部分

论文、README 和 `Bi-ZsRE/easyeditor/models/key/key_main.py` 的 MKEYPG 路径一致地
支持下列机制：

1. 以 gated MLP 激活 `act_fn(gate_proj(x))` 的正激活频率定位事实神经元；
2. 对语言集合取 LAFN 交集；
3. 在 subject-last token 向 gated activation 加入共享 `delta_key[layer, intermediate]`，
   不修改参数矩阵；
4. 每步把 `delta_key` 投影回 LAFN mask；
5. 用各语言的 bare + 四个 prefix rewrite 项与 KL 项优化同一个 Δ；
6. 将每条事实的 Δ 存为 `case_i_delta-key.pt`，评测代码在 prompt 含 subject 时才临时
   装载该 Δ。

这六项是本仓库新实现的不可变内核。

## 公开资料的内部不一致（必须显式处理）

这不是对作者结果的否定，而是决定我们不能把“直接运行 HEAD”叫作论文复现：

| 位置 | 与论文/README 的关系 | 本适配的处理 |
|---|---|---|
| README | 说明以 Qwen2-72B-Instruct 为每问题、每语言生成 30 个 paraphrases | 采用该 30 条要求，并冻结独立定位语料 |
| `Neurons/get_activations_pgs.py` 的活动分支 | `cur_list` 实际只使用 `subject + alt`；含 pgs 的列表在注释中 | 不沿用这一缩减分支；按论文/README 的 30 条要求实现 |
| `Neurons/analysis_pgs.py` | hard-code `cur_lang = en`，当前版本不做跨语言交集 | 实现五语 strict intersection，并保存每语 mask 以供审计 |
| MKEYPG hparams | Qwen2 设 `layers: []`，而 analysis 脚本给 Qwen2 `[19,20,21,27]` | 以后一组为论文/代码实际定位层；按归一化深度映射至 Qwen3 `[25,26,27,35]` |
| 评测 | 原 benchmark 为英中 Bi-ZsRE/MzsRE，且 cache 逐 case 评估 | 使用全 N-fact cache + subject routing audit；SLEA E/G/L 不冒充原 ICL 指标 |

## 旧 port 的裁决

`knowledge-editing/experiments/02_baseline_reproduction/methods/lu_lafns/` 是项目内
探索代码，并非作者仓库的直接实现。它使用 soft intersection、极少 E/G rephrases、
MLP-output `.data` hook、无条件 cache hook；故它的历史 N=50 数值只保留作 debug
痕迹，不能写入论文比较。

## 目前的唯一阻塞项

作者所用的 Qwen2-72B-Instruct 不在本环境；现已下载官方后训练模型
`Qwen/Qwen3-8B`（revision `b968826d9c46dd6066d109eabc6255188de91218`）作为明确记录的
生成器替代。它与 Qwen3-8B-Base 不同，带 chat template 和 instruction-following 后训练。
尚未生成通过语义审计的 30×5 定位 paraphrase artifact。新 runner 会拒绝
`review_status != approved` 的 artifact，也不会退回借用 Multi-CounterFact 的 E/G
paraphrase。LU-LAFNs 当前状态仍为 **implementation ready, data preflight no-go**，直到
该替代生成器的 N=1 候选通过审计。

该 no-go 已有一次直接反例：Qwen3-8B-Base 作为 same-model generator 为 strict-eligible
case 3661 生成了 30×5 个通过格式、exact-subject 和 E/G-no-overlap gate 的候选；人工
语义审计发现英文已有大量 “play instrument” → “play a role” 漂移，中文/法文/德文更
频繁变成“乐队主唱、音乐风格、角色、游戏或词义”。该 artifact 保持
`needs_manual_semantic_review`，没有、也不会被 runner 读取。Qwen3.5-35B-A3B-Base
权重虽在本地，但当前 transformers 不识别其架构；而其
[官方 model card](https://huggingface.co/Qwen/Qwen3.5-35B-A3B-Base) 明确把 Base
定位为预训练模型、并不建议直接交互。因此不能以更大 Base 偷换原作者的 Instruct
生成器。现改用上列 Qwen3-8B 后训练模型，并强制通过其 chat template 生成；之后仍须
从零生成并审核定位语料。

另一个已量化的数据前置条件是 subject surface form：在全部 4,000 对齐 facts 上，
五语 edit prompt 同时含其标注 subject 的比例为 90.7%，而再要求全部 E/G rephrase
也含 subject 后为 **3,560/4,000 (89.0%)**。例如德语 subject 的格变化会令 string
match 失效，另有少数 prompt 完全省略 subject。为不发明未经验证的 alias aligner，
新 runner 在生成定位语料前冻结 `strict_subject_complete` 子集；所有待比较基线也必须
重跑同一 case IDs。

## 已完成的真实模型结构干跑（非论文分数）

在 Qwen3-8B 上、首个 strict-eligible case 3661、每语仅一条原始 prompt（**不是**
正式的 30-paraphrase corpus）时，新 SwiGLU hook 和两步 masked-Δ 优化均成功：loss
从 8.537 降到 6.727，四层的 mask 外坐标仍为零。`beta=0` 的 strict mask 密度为
66.4%、66.5%、67.2%、28.9%（layers 25/26/27/35）。这只验证代码路径；也提示正式
30 条定位语料可能令 mask 更稠密，必须把每 case 的密度作为结果，而不能事后调 β。

## 研究范围结论

LU-LAFNs 的核心操作是在推理时按 subject 路由并临时注入 activation cache；它的
locality 同时依赖路由命中、误触发和未触发。SLEA、两种 mean merge 与 LangEdit-style
适配则永久写入基座权重。因此，即使补齐定位语料，也不应把 LU-LAFNs 的 E/G/L 与
永久权重编辑器混成单一排名。

本仓库保留论文忠实的适配代码、来源审计和 fail-closed preflight，作为后续独立
cache-editor 研究的可复用起点；当前 SLEA 永久权重编辑论文不再为它启动 paper-scale
N=1/N=50 运行。这个范围决定不改变本文件对公开资料不一致、Qwen3 架构适配和数据
审核门槛的记录。
