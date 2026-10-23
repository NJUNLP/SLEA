# 多语知识编辑基线审计（2026-10-22）

本文件记录与 SLEA 共同协议相邻、但不能自动视作「同一实验」的三个外部
方法。目标是防止将已有历史输出误写成论文级复现。原始运行输出、模型、数据
与缓存均在仓库外；本文件只保存可追溯的判断和汇总数字。

## 共同协议与术语

除非另有标注，下述数字采用 Qwen3-8B-Base、Multi-CounterFact、五种语言
（en/zh/fr/ja/de）、相同的对齐事实 ID，以及本项目的 E/G/L 度量：

- **Efficacy (E)**：编辑提示上，新答案相对旧答案的对数似然比较是否成功；
- **Generality (G)**：改写提示上的同一比较；
- **Locality (L)**：邻域提示的贪心下一 token 是否保持不变。

这不是任何外部论文的原始 benchmark。因此，以下除已有 SLEA 自身方法外，
都称作 **adaptation**（适配）或 **bridge baseline**（桥接基线），不称作
外部论文的报告值复现。

## 结论表：哪些结果可以进入什么位置

| 方法 | 当前可用规模 | 可否进共同协议的比较表 | 结论 |
|---|---:|---|---|
| LangEdit-style dynamic projection | 50、100、200、500、1000（50/500/1000 为 clean rerun） | 可以，标为 Qwen3/Multi-CounterFact adaptation | 最接近的动态投影权重编辑基线；高规模 clean rerun 已完成 |
| `merge_avg` | 50、200、500、1000 | 可以，但只可写作 *SLEA-aligned mean merge* | 是 clean-start 平均合并，不是 Lee et al. 的完整 Merging Methods 实现 |
| `merge_mean_native` | 50、200、500、1000 | 可以，但只可写作 *native-target mean merge* | 与 `merge_avg` 的唯一算法差别是每语言 native target；仍不是 Sum-Cov/TSVM-Cov 的复现 |
| LU-LAFNs legacy port | 历史 50 | 不可以 | 当前实现违反其缓存/批量语义；仅作失败诊断，不可引用性能数字 |
| LU-LAFNs paper-faithful adaptation | 实现与 unit test 完成，尚无合格数据 artifact | 不进入永久权重编辑主表 | 它是 prompt subject 路由的在线 activation-cache editor；保留为相关工作/独立轨道，而非与离线权重编辑混排 |
| Merging Methods 的 Sum-Cov / TSVM-Cov | 无 | 尚不可以 | 需要按 native per-language value 重写 solve 并实现 shared covariance；不能用 `merge_avg` 代替 |

## LangEdit：可用的适配基线

`knowledge-editing/experiments/02_baseline_reproduction/scripts/run_langedit_sequential.py`
将 VRCMF/LangEdit release commit `1c33ab9` 的动态 covariance/projector
recurrence 移植到本共同协议：每个对齐事实在每种语言均编辑一次，共 `5N` 个
语言特定写入；按 `en → zh → fr → ja → de` 的 100 条 round-robin block 执行。
它与官方代码一致的关键部分是每个 block 后将写入 key 的二阶矩纳入 covariance，
并由它重新得到 null-space projector。官方 release 未给 Qwen3 或
Multi-CounterFact runner，故这是 adaptation，而非论文表格的 exact reproduction。

已有完整历史运行：

| 每语言对齐事实数 N | E | G | L | 解释 |
|---:|---:|---:|---:|---|
| 50 | .9840 | .9780 | .7072 | 完整历史输出，可由当前脚本重跑核验 |
| 100 | .9780 | .9850 | .6012 | 完整历史输出；与 fixed-projector AlphaEdit 的同协议配对报告已保存 |
| 200 | .9730 | .9825 | .5024 | 完整历史输出 |

同一 case-ID 的 SLEA 历史比较为 N=50: `.9720/.9740/.9084`，N=200:
`.9650/.9575/.8652`。配对的 SLEA–LangEdit locality 差为 `+.2012` (N=50) 和
`+.3628` (N=200)。这支持「动态保护空间不足以保住本协议的 greedy locality」
这一经验性结果；它**不**支持对 LangEdit 在原论文 benchmark 上的任何结论。

在本次审计中，从 clean model 重新执行的三个尺度如下。它们各自独立建立
pre-locality cache、covariance/projector 状态，且不与历史作业共享模型状态：

| 每语言对齐事实数 N | E | G | L | runtime artifact |
|---:|---:|---:|---:|---|
| 50 | .9800 | .9760 | .7076 | `baseline-audit-v1/langedit_n50_confirm` |
| 500 | .9332 | .9286 | .3127 | `baseline-audit-v1/langedit_n500_clean_20261022` |
| 1000 | .6962 | .6883 | .1245 | `baseline-audit-v1/langedit_n1000_clean_20261022` |

N=50 clean rerun 与上表历史 N=50 的绝对差为 `.0040/.0020/.0004`，未发现协议或
实现不一致；两份记录均保留，不能平均。N=100/200 目前只有历史 artifact，仍标为
历史结果。N=500/1000 的新结果表明，在这个 adaptation 和该共同协议下，随着写入
规模扩大，E/G/L 都显著下降；这是测得的本协议 trade-off，不是对 LangEdit 原论文
benchmark 的结论。

## Merging Methods：已有的平均合并和缺失的正式桥接

SLEA 的 `merge_avg` 做的是五份 **从同一干净权重出发** 的单语写入，将各自的
参数增量平均后一次施加。该实现使用 SLEA 的 shared aligned target，而非每语言
native target。因此它是很有价值的「是否必须共享 key」对照，但与
Merging Methods for Multilingual Knowledge Editing 的 `Mean` 亦非完全相同；更
不是该工作最强的 `Sum-Cov` / `TSVM-Cov` 变体。

已有独立 SLEA runtime 运行（均标记 `result_origin=new_execution`）：

| N | E | G | L | 正确标签 |
|---:|---:|---:|---:|---|
| 50 | .9560 | .9520 | .7636 | SLEA-aligned five-clean-start mean merge |
| 200 | .9640 | .9615 | .6588 | 同上 |
| 500 | .9448 | .9382 | .5385 | 同上 |
| 1000 | .9248 | .9125 | .4366 | 同上 |

同一新执行网格的 SLEA 行为：N=200 `.9640/.9570/.8593`，N=500
`.9148/.8950/.8354`，N=1000 `.8092/.7802/.8267`。因而在 N≥200，平均合并的
locality 落后 SLEA `.2005/.2969/.3901`；同时，N=500/1000 的 E/G 更高。这是
清晰的 trade-off，不应把它压缩成单一「SLEA 胜过 merging」的说法。

为形成严谨的 Merging-style bridge，仓库新增 `merge_mean_native`：保持 SLEA 的数据
与评测不变，但对每种语言从 clean start 用 `Vw_lang + delta` 的 native target 计算
写入，之后平均五个增量。它通过了 target-policy 与 clean-start 单元测试，并完成四个
规模的独立运行：

| N | E | G | L | runtime run ID |
|---:|---:|---:|---:|---|
| 50 | .9560 | .9560 | .7740 | `merge-native-audit-n50` |
| 200 | .9610 | .9630 | .6687 | `merge-native-audit-n200-exec1` |
| 500 | .9404 | .9354 | .5486 | `merge-native-audit-n500-rerun1` |
| 1000 | .9212 | .9090 | .4429 | `merge-native-audit-n1000-exec1` |

这不能与 `merge_avg` 混成同一个方法：它们的 target policy 不同。后续若要追近
Merging Methods 的完整算法，仍需：

1. `sum_cov_native`：每语言求解共享的 `Σ_l K_l K_l^T` 协方差项、再求和；
2. 可选的缩放系数扫描；TSVM 只有在前两者稳定后再引入。

它必须在论文中标作 **Merging-style adaptation to SLEA protocol**，因为模型、
数据、语言数和 E/G/L 定义都不同于外部论文。

## LU-LAFNs：为什么现有数字不可用

旧仓库的 `run_lu_lafns.py` 产生过 N=50 的 `.320/.292/1.000`（五语言平均 E/G/L）。
该数值不能成为 baseline，原因可由实现直接核验：

1. 它只有 prompt/rephrase，未遵循方法所需的每编辑每语言 30 条 paraphrase；
2. 用 `min_langs=3` 的 soft intersection，未建立/验证原方法的 LAFN 选择语义；
3. hook 对所有评测 prompt 注入当前 cache，未按 subject 精确路由；
4. 编辑按事实逐个处理且不保留完整的多事实共同 cache，因此不对应 batch 或
   continual multi-edit；
5. Qwen3 的层选择与 interceptor 是从 Qwen2 设置临时迁移，缺少架构核验。

特别是第 3 点会使 locality 接近 1 变得没有意义：如果不相关 prompt 也得到
cache 注入，或每次只带当前事实 cache，测到的不是一个真实多编辑记忆系统的
局部性。这个历史结果应保留用于 debug，但在正文、图表和主张中完全排除。

作者仓库现已审计并锁定，但其 README/论文的 30-paraphrase、跨语交集流程与 HEAD 中
活动的 neuron 脚本不完全一致；完整逐项证据见
[`lulafns-source-audit.md`](lulafns-source-audit.md)。因此本项目实现的是按论文与
MKEYPG 共同内核的 *paper-faithful adaptation*，而不把直接跑作者 HEAD 误称为复现。

一个可比较的 LU-LAFNs adaptation 必须将 cache 的 scope 定义为所有 N 个联合编辑，
在 exact subject/alias 路由下额外评估 false-trigger 与 alias recall，并把其
「检索/缓存编辑」属性与永久权重编辑分栏呈现。完成前，LU-LAFNs 应在论文中作为
直接相关工作和待补基线，而不是以无效分数参与排名。

截至本次审计，LU-LAFNs 新实现的 unit test 和真实 Qwen3 SwiGLU two-step dry run 已
通过；但 30-paraphrase data preflight 是 **no-go**。same-model Qwen3-8B-Base 的
N=1 候选在格式、subject、泄漏检查后仍未通过人工语义审计，故没有正式 N=1/N=50
编辑结果。进一步的范围审计还确认 LU-LAFNs 属于按 prompt subject 路由的在线
activation-cache 注入，而非永久参数写入。因此本项目不再为把它塞入永久权重编辑
主表而继续投入 paper-scale 运行；若未来单开 cache-editor 研究轨道，仍须先通过
上述 data preflight 与 routing audit。

## 当前统一数值表（五语宏平均）

下表仅用于同一 Qwen3-8B / Multi-CounterFact / E-G-L 协议下的数值核对，**不**把
adaptation 写成外部论文复现，也不将不同 provenance 的条目伪装成多随机种子平均。

| 方法 | N=50 | N=200 | N=500 | N=1000 |
|---|---|---|---|---|
| SLEA（含 protection） | .9720/.9740/.9084 | .9640/.9570/.8593 | .9148/.8950/.8354 | .8092/.7802/.8267 |
| SLEA w/o protection | .9720/.9740/.6688 | .9760/.9775/.4917 | .9632/.9576/.3866 | .9222/.9105/.2677 |
| SLEA-aligned mean merge (`merge_avg`) | .9560/.9520/.7636 | .9640/.9615/.6588 | .9448/.9382/.5385 | .9248/.9125/.4366 |
| Native-target mean merge (`merge_mean_native`) | .9560/.9560/.7740 | .9610/.9630/.6687 | .9404/.9354/.5486 | .9212/.9090/.4429 |
| LangEdit-style dynamic projection | .9800/.9760/.7076† | .9730/.9825/.5024‡ | .9332/.9286/.3127† | .6962/.6883/.1245† |

数值顺序为 E/G/L。† 为本审计的 clean rerun；‡ 为只保留历史 artifact 的 adaptation
记录。SLEA N=50 是 cache-replay 支持的记录，其他 SLEA/no-protection/`merge_avg`
行均有新的 runtime execution artifact。完整路径、命令、语言细分和验证记录在
外部 runtime 的 `baseline-audit-v1/README.md`；不将原始 outputs 复制进源码仓库。

## 执行门槛

- LangEdit：N=50/500/1000 clean rerun 已完成；N=100/200 若进入正文，必须明确其
  历史 provenance，或重新 clean rerun。
- Merging：`mean_native` 的单元测试、N=2 dry run 和四尺度 manifest 已齐全；
  `sum_cov_native` 仍须在实现、数值单测和 N=2 dry run 后再扩大规模。
- LU-LAFNs：其路线仍为 **no-go**，并且不属于永久权重编辑主表；不以旧
  `.320/.292/1.000` 作任何比较。
