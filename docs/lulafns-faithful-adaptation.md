# LU-LAFNs 忠实适配规格（Qwen3-8B / 五语 Multi-CounterFact）

本文件规定 SLEA 共同评测协议下 LU-LAFNs 的唯一有效实现。它取代旧
`knowledge-editing/.../run_lu_lafns.py` 的探索性 port；后者的分数不进入论文
表格或任何比较。

## 来源与边界

- 原方法：Zhang et al., *Language-Agnostic Factual Neurons for Multilingual
  Knowledge Editing*，COLING 2025；作者代码
  [`XZhang00/LU-LAFNs`](https://github.com/XZhang00/LU-LAFNs)，锁定 commit
  `6841e99120b20618f47aba5802ff5b812e551aac`。
- 原论文的主设置为 Qwen2-7B / Llama-3.1-8B、英中 Bi-ZsRE/MzsRE；此处是
  **paper-faithful algorithm adaptation**，不是作者原表数值的 exact replication。
- 共同评测仍为 Qwen3-8B-Base、五语（en/zh/fr/ja/de）Multi-CounterFact 与本仓库
  E/G/L。因为 LU-LAFNs 是 retrieval/cache editor，主表必须将它与永久权重编辑
  分栏，并同时报告路由审计。

## 必须保留的算法不变量

| 成分 | 本适配的固定定义 | 作者实现/论文依据 |
|---|---|---|
| 定位语料 | 每事实、每语言 **30** 条冻结 paraphrase；绝不混用 E/G 的评测 paraphrase | README 要求 Qwen2-72B-Instruct 为每问题生成 30 条 |
| 神经元统计 | 对所有语料 token 统计 `act_fn(gate_proj(x)) > 0` 的次数 `n_j` | `Neurons/get_activations_pgs.py` 与论文定义 |
| 每语筛选 | `n_j / max_j n_j > beta` | 原文 LAFN 定义 |
| 跨语规则 | 五种活动语言的 **严格交集**；禁止 `min_langs < 5` | 原文的 intersection；不保留旧 port 的 soft vote |
| Qwen 阈值 | `beta = 0.0`，与作者 Qwen2 配置相同；同时记录各层 mask 密度 | `hparams/MKEYPG/qwen2-7b.yaml` |
| 编辑变量 | 各选层共享一个 `delta[layer, intermediate]`，非 LAFN 坐标在每次 Adam step 后置零 | `apply_multikey_to_model_v4` |
| 注入位置 | Qwen SwiGLU 的 `activation = act_fn(gate_proj(x))`；每个样本的 subject-last token 加入该层 Δ | 同上；不是 `mlp` 输出 hook，也不使用 `.data` |
| 编辑损失 | 全部语言 ×（bare prompt + 四个 prefix）的 rewrite NLL，语言 KL anchor，`lambda_KL=.0625` | 原实现 MKEYPG |
| 优化 | Adam `lr=.5`，最多 30 steps，`clamp_norm_factor=4`，原实现的非平方 L2 项 `1e-3 * ||Δ|| / ||a_0||^2` | 原 hparams / `key_main.py` |
| 存储与检索 | 每事实存稀疏 Δ 与五语 subject aliases；只有恰有一个 case 的 alias 命中 prompt 时注入 | `case_i_delta-key.pt` 与 `compute_key_edit_quality` 的 subject check |

## 有意、明确的适配

1. **模型与层。** 原 Qwen2-7B 的 `[19,20,21,27]`（28 层，零基）按照归一化层深度
   映射到 Qwen3-8B 的 `[25,26,27,35]`（36 层）。该映射在所有 pilot/main run 前冻结；
   不能事后按 E/G 选层。另做无编辑 LAFN census，只用于报告 mask 密度和检查 Qwen3
   架构钩子，绝不按其结果搜索层。
2. **语言。** 从英中 strict intersection 扩展到 en/zh/fr/ja/de strict intersection。
   这通常更苛刻，故每个 case 都保存每语言 mask 数和最终交集数；空交集是有效的
   fail-closed 结果，不允许自动换成 soft intersection。
3. **prefix 与 KL anchor。** 原作者为英中提供固定的四个无关 prefix 和一个短 KL
   anchor。五语版本在正式编辑前一次性用固定 seed 生成/审核四个 prefix 与一个
   anchor/语言，并保存原文；每 case 复用。这是接口扩展，M=4 和 KL 目标不变。
4. **paraphrase generator。** 作者使用 Qwen2-72B-Instruct API。本适配使用官方后训练
   模型 `Qwen/Qwen3-8B`（revision `b968826d9c46dd6066d109eabc6255188de91218`）作为
   明确记录的替代，并强制使用其 chat template（non-thinking mode）。Qwen3-8B-Base
   的候选已因语义漂移拒绝，Qwen3.5-35B-A3B-Base 也不作为替代。生成语料必须经格式/
   语义审计、固定 version/decoding seed 后写入外部只读 artifact。论文中不能将它写成
   作者的 exact data pipeline；若候选不能稳定生成合格的五语问题，则 baseline 保持
   no-go，而不是悄悄借用 E/G 测试 rephrase。
5. **评测。** E/G/L 和被测 prompt 是 SLEA 共同协议，不改写为原论文 ICL 指标。
   定位用的 30 条句子不可回流为 E/G。
6. **subject eligibility。** LU-LAFNs 的写入与读取都需要 prompt 中有精确 subject
   span；而该 Multi-CounterFact 版本有变格与省略 subject 的译文。因此在数据生成
   **之前** 冻结 `strict_subject_complete` 子集：五种语言的 edit prompt 与全部 E/G
   rephrase 都必须含各自标注 subject。它保留 3,560/4,000 个对齐 facts（89.0%）。
   这使 LU-LAFNs 的结果暂时不能和当前 contiguous-case SLEA 主表直接比较；如要比较，
   必须在同一已冻结 case-ID 子集上重新运行所有权重编辑方法。

## 不变量测试（全部通过才允许 N=50）

1. 统计单测：严格交集、阈值严格不等号、跨 token 计数必须成立。
2. 注入单测：模型输出仅在指定 layer、样本、subject token 改变；无匹配 prompt
   的 logits 与原模型 bit-identical；patch scope 退出后 forward 恢复。
3. 优化单测：Δ 获得非零梯度，mask 外坐标始终为零，所有五种语言都进入 rewrite
   loss 和 KL loss。
4. cache 单测：同 case 的五语 alias 都命中；零命中不编辑；两个不同 case 同时命中
   时 fail closed 并计为 collision，绝不任意选第一个。
5. data audit：每 case/语言恰有 30 个唯一、非空定位 paraphrase；不与该 case 的
   E/G prompts 字符串重合；记录生成器、prompt、seed、hash。
6. N=1 dry run：保存 Δ、mask、逐步 loss、原/后 E/G/L 与路由审计；执行前后原权重
   哈希完全相同。

## 主结果必须附带的 cache 审计

除 E/G/L 外，报告：

- edit/rephrase 的 alias routing recall；
- 邻域 prompts 的 false-trigger rate；
- 多 case prompt 的 collision 数与 fail-closed 数；
- 每层/每 case 的 LAFN 数、mask 密度、Δ 范数；
- 单事实 cache 与 N-fact 共同 cache 的分离结果。

因此，若它以“未触发 cache”取得高 locality，这不会被误写成编辑本身具有更好的
局部性；只有 E/G 命中与上述路由量共同成立才算有效结果。

## 当前状态

- [x] 作者论文、公开仓库与实现 commit 锁定。
- [x] 旧 port 判定为无效历史诊断。
- [x] 实现 `slea.lulafns` 与不变量测试。
- [x] 下载并结构验证 Qwen3-8B 后训练生成器（chat template 可用）。
- [ ] 生成并冻结五语 30-paraphrase artifact（Qwen3-8B-Base N=1 候选语义审计失败，未批准；Qwen3-8B 后训练替代未启动正式审计）。

### 范围决策

LU-LAFNs 在推理时依据 prompt 中的 subject 把每个事实的 activation delta 临时注入
MLP；它不是对基座权重的离线永久修改。其原论文中的 locality 因而包含 cache 命中、
误触发与未触发三类行为，不能与 SLEA/mean-merge/LangEdit-style 的永久权重 locality
同表排名。

本项目因此将这一实现保留为经过测试的相关工作适配和未来 cache-editor 轨道的起点，
但停止为当前永久权重编辑论文进行 N=1/N=50 paper-scale 运行。只有未来明确单开该
轨道、完成定位语料审核，并将 routing recall、false-trigger、collision 与 E/G/L
一并报告时，才可解除本文件的 data preflight 门槛。
