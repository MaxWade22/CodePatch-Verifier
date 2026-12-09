# CodePatch-Verifier：面向代码修复的 Outcome Reward Model、Test-Time Scaling 与 `verl` RLVR 技术路线文档

> **项目定位**：面向仓库级自动化代码修复，聚焦后训练算法栈中关键的 **Outcome Reward Modeling / Verifier**、**Test-Time Compute Scaling** 与 **工业级 `verl` 分布式 RLVR 框架**三块核心能力，与上游多轮代码修复 Policy 后训练及实证评测形成完整闭环。

---

## 1. 研究动机与系统定位

在仓库级代码修复（SWE / CodeFix）中，现有后训练工作普遍面临两个核心瓶颈：

1. **Generator 的 `Pass@1` 与 `Pass@K` 之间存在巨大选优鸿沟**：上游多轮 SFT 后的 `Qwen2.5-Coder-7B` 虽具备生成正确补丁的能力，但单次贪心采样（`Pass@1`）与多采样上界（`Pass@N`）之间仍存在显著选优差距。
2. **弱公开测试的高假阳性瓶颈**：前期实证研究 *Execution Feedback, Test-Tool Polling, and Stopping Gates in Bounded Repository-Level Repair* 在 201 道 SWE-Gym 任务上发现，弱公开测试存在 **35.25% 假阳性率**，且在缺少更强外部 Verifier 时，`Stop-on-Green` 严格支配盲续跑、回滚与知情续跑。

由此自然引出本项目的核心命题：
> **在不暴露隐藏测试集（Hidden Tests）的前提下，如何训练高校准度、跨仓库泛化的 Patch Verifier（ORM / Pairwise RM / Generative Critique-RM），通过 Test-Time Scaling（Best-of-N / 加权聚类投票）把 7B Code Agent 的修复率大幅推近 `Pass@N` 上界，并拦截弱公开测试的假阳性补丁？**

### 端到端代码修复系统分层

| 系统层级 | 核心角色 | 解决的核心问题 | 覆盖的关键技术栈 |
| :--- | :--- | :--- | :--- |
| **评测与诊断层** | **Eval & Harness** | 揭示 1-bit 轮询陷阱、被动防呆测试回避、弱 Oracle 35.25% 假阳性与接口失配 | SWE-Gym 201 issues、Docker 隔离、SHA-256 同父分支消融、预注册统计学检验 |
| **Policy 生成层** | **Policy Post-Training** | 从 Base 到 SFT/DPO/GRPO 提升单次修复能力，攻克 `<tool_call>` 死 token 与单卡显存墙 | Assistant-only SFT、Two-Phase DPO、Observation-Masked GRPO、Model & Data Scaling |
| **Verifier 验证与扩展层（本项目）** | **Verifier + TTS + RLVR 框架** | 用 ORM / Generative Critic 缩小 `Pass@1 → Pass@N` 差距、拦截弱测试假阳性，打通工业 RL 框架 | Pointwise ORM、Pairwise BT-RM、Generative Critique-RM、Test-Time Scaling、`verl` (Ray+FSDP+vLLM) |

---

## 2. 系统总体架构

```text
                       ┌───────────────────────────────────────────────┐
                       │  Policy Model (7B SFT v2 / 3B DPO / Teacher)  │
                       │    温度采样 N ∈ {1, 2, 4, 8, 16} 条修复轨迹      │
                       └───────────────────────┬───────────────────────┘
                                               │ 提取 (Issue, Code Context, Unified Diff, Optional Weak-Test Log)
                                               ▼
                 ┌───────────────────────────────────────────────────────────┐
                 │           Candidate Pool & Weak-Oracle Simulator          │
                 │  1. Diff 规范化 + SHA-256 去重 & 语义等价聚类 (Maj@N)        │
                 │  2. 仅暴露弱公开测试子集 (模拟真实场景 30%+ 假阳性难负样本)     │
                 │  3. 隐藏全量 pytest 严格隔离，仅用于训练标签与最终离线上界评测  │
                 └─────────────────────────────┬─────────────────────────────┘
                                               │
           ┌───────────────────────────────────┼───────────────────────────────────┐
           ▼                                   ▼                                   ▼
┌─────────────────────┐             ┌─────────────────────┐             ┌─────────────────────────┐
│ Model 1: Pointwise  │             │ Model 2: Pairwise   │             │ Model 3: Generative     │
│ Discriminative ORM  │             │ Bradley-Terry RM    │             │ Critique-RM (GRM 范式)  │
│ Qwen2.5-Coder-7B    │             │ 同题 (y+, y-) 排序   │             │ 先生成代码审查 Critique   │
│ + Linear Head + BCE │             │ Hard-Neg 加权 BT Loss│             │ 再取 P(PASS)/[P+F] Logit │
│ + Temp Scaling 校准  │             │ + L2 Score Reg      │             │ 支持 K-sample 自洽打分    │
└──────────┬──────────┘             └──────────┬──────────┘             └────────────┬────────────┘
           └───────────────────────────────────┼─────────────────────────────────────┘
                                               ▼
                 ┌───────────────────────────────────────────────────────────┐
                 │           Test-Time Scaling & Gating Selection            │
                 │  • Best-of-N (argmax score)                               │
                 │  • Hybrid Weighted Voting (同簇 Diff 累加 Verifier 概率)    │
                 │  • Weak-Public-Test + Verifier 双重门控 (拦截假阳性)        │
                 └─────────────────────────────┬─────────────────────────────┘
                                               │
                                               ▼
                 ┌───────────────────────────────────────────────────────────┐
                 │        Phase 4 (Bonus): verl 工业级 RLVR 闭环验证          │
                 │  Ray + FSDP + vLLM Rollout Engine (gpu5090 32GB)          │
                 │  对接 CodeFix Reward / Verifier Reward，输出吞吐与显存复盘   │
                 └───────────────────────────────────────────────────────────┘
```

---

## 3. 数据工程与防泄露协议

### 3.1 严格跨仓库划分（零数据泄露）

完全沿用 `RL-CodeFix Agent` 的仓库级隔离标准，**严禁验证集与未见测试集仓库以任何形式进入 Verifier 训练或超参挑选**：

- **Verifier 训练集（14 个训练仓库，来自 `mini_repo_v3`）**：
  - 复用现有 rollout 资产（零额外推理成本）：
    - 3B `Pass@8` 轨迹（`stage2_rollout`，1,280 条）
    - 7B SFT v1 `Pass@4` 轨迹（`stage2_7b_rollout`，640 条）
    - DeepSeek 教师合成正/负轨迹（`sft_v1` + `sft_v2_new`，~540 条）
  - 增量多温度采样：用 7B SFT v2 在 14 仓库（392 tasks）上执行 `Pass@4`（`T=0.7` / `T=0.9`），补充 ~1,568 条跨多领域（SQL/Markdown/TOML/JSON Query/Crypto/Functional）的候选补丁。
  - 合并并按 `(task_id, sha256(unified_diff))` 去重，预期获得 **3,000–3,800 条**带精确全量 pytest 真值标签的独立候选补丁。
- **独立跨仓评测集（严禁训练接触）**：
  - **Val（`cachetools`，40 tasks）** & **Unseen Test（`colorama`，40 tasks）**；
  - 用 7B SFT v2 统一执行一次 **`N = 16` 候选采样**（1 条贪心 `T=0.0` + 15 条随机 `T=0.7`），固化 `80 × 16 = 1,280` 条候选补丁与真值快照（SHA-256 锁定）。
  - 所有 `N ∈ {1, 2, 4, 8, 16}` 曲线和全部 Verifier 方案都在同一份冻结候选池上**同父集配对评测**，零重复 Policy 采样开销，并用任务聚类 Bootstrap 计算 95% 置信区间。

### 3.2 弱公开测试模拟器与三级难负样本分级（核心差异化设计）

为了呼应论文中的“弱公开测试 35.25% 假阳性”场景并大幅提升 Verifier 判别力，对每个任务的测试套件构造模拟弱公开测试（`Weak Public Test`：仅暴露 `failing_tests` 中的第 1 条测试或 20% 子集，隐藏剩余 80% 回归与边界测试）：

| 样本层级 | 定义（`public_pass` / `hidden_pass`） | 典型缺陷特征 | 训练采样/权重策略 |
| :--- | :---: | :--- | :--- |
| **Positive ($y^+$)** | `1 / 1` | 真正修复根因且无回归 | 基准正样本 |
| **Tier-1 Easy Neg** | `0 / 0`（语法错、空 diff、明显崩溃） | 易被基础规则筛掉 | 下采样（占负样本 ≤ 20%），防模型学成“语法检查器” |
| **Tier-2 Medium Neg** | `0 / 0`（语法合法，但测试仍失败） | 定位偏差、边界条件错 | 常规负样本（占负样本 ~45%） |
| **Tier-3 Hard Neg（核心）** | **`1 / 0`（过了弱公开测试，但隐藏测试挂）** | **补丁过拟合、漏边界、破坏其他函数回归** | **高权重过采样（2× 权重，Pairwise 优先配对）** |

### 3.3 统一输入表示（控制长度在 2K–4K tokens，4090 高速训练）

与多轮 Policy 轨迹（8K+ tokens）不同，Verifier 只需要审查最终候选补丁，因此单样本长度高度可控：

- **Execution-Free 模式（`Diff-only`）**：
  - `Issue / Initial Failing Symptom`（截断至 ≤ 600 tokens）
  - `Target Source Hunk Context`（补丁前后 ±40 行源码，提供语义上下文）
  - `Candidate Unified Diff`（完整补丁，通常 5–30 行）
- **Execution-Aware 模式（`Diff + Weak-Test Log`）**：
  - 在上述基础上追加**仅弱公开测试**的执行结果与截断日志（≤ 500 tokens，**严格零隐藏测试信息**，配合 pre-train wire assertion 校验无泄露）。

---

## 4. 三大 Verifier 建模范式（核心算法与训练配方）

统一以 `Qwen2.5-Coder-7B-Instruct`（4-bit NF4 QLoRA, `r=32, alpha=64, all-linear`, `PagedAdamW8bit`, 峰值显存 ~14–17 GB，完全适配单卡 RTX 4090 24GB，单次训练 15–25 分钟）为底座，做严格同底座公平对比：

### 4.1 Model 1：Pointwise Discriminative ORM（标量概率判别器 + 温度校准）
- **结构**：在序列最后一个有效 token（或专用判定 token）隐藏状态上接 `Linear(hidden_size, 1)`，输出标量 logit $s_\phi(x, y)$。
- **损失函数**：难负样本加权二元交叉熵（Hard-Negative Weighted BCE）：
  $$\mathcal{L}_{\text{ORM}}(\phi) = -\frac{1}{B}\sum_{i=1}^{B} w_i \left[ y_i \log \sigma(s_i) + (1 - y_i)\log(1 - \sigma(s_i)) \right]$$
  其中 $w_i = 2.0$ 当样本为 Tier-3 Hard Negative，其余 $w_i = 1.0$。
- **后校准（Post-hoc Temperature Scaling）**：在验证集上拟合单一温度参数 $T^* > 0$ 最小化 NLL，使 $\hat{p} = \sigma(s_\phi / T^*)$ 具备良好概率校准（降低 ECE），支持后续作为门控阈值或加权投票权重。

### 4.2 Model 2：Pairwise Bradley-Terry RM（同题相对排序模型）
- **动机**：Best-of-N 选优本质是**同题候选补丁间的相对排序（Ranking）**而非跨题绝对打分；Pointwise BCE 容易被不同仓库的先验难度干扰。
- **配对策略**：在同一 `task_id` 下，将每个 `Positive` 与同题的 `Hard Negative` / `Medium Negative` 配对（每题最多采样 6 对，防止高样本题主导梯度）。
- **损失函数**：带边际项与分数正则化的 Bradley-Terry Loss：
  $$\mathcal{L}_{\text{BT}}(\phi) = -\mathbb{E}_{(x, y^+, y^-)} \left[ \log \sigma\!\left( r_\phi(x, y^+) - r_\phi(x, y^-) - m \right) \right] + \lambda \, \mathbb{E}\!\left[ r_\phi(x, y^+)^2 + r_\phi(x, y^-)^2 \right]$$
  默认超参：$m = 0.2$（对 Hard Negative 对施加更清晰排序间隔），$\lambda = 0.01$（防止 reward logit 无界漂移）。

### 4.3 Model 3：Generative Verifier / Critique-RM（生成式审查 + Logit 连续打分）
- **为什么这是最大亮点**：标量 RM 缺乏推理过程，容易过拟合表面 diff 长度或代码风格；工业界前沿（DeepSeek-GRM / Generative Verifier）证明，让模型先输出显式代码审查推理（Critique）再判分，跨仓库泛化显著优于纯标量头。
- **高质量 Critique 数据合成（复用 `gpu5090` DeepSeek API）**：
  - 使用 `deepseek-flash` 为训练集中约 **1,800 条平衡样本**（含全部 Tier-3 Hard Negative）生成短小精悍的结构化审查：
    ```text
    <critique>
    1. Root-cause alignment: ...
    2. Edge-case & regression check: ...
    </critique>
    <verdict>PASS</verdict>  (或 FAIL)
    ```
  - **严格一致性 Rejection Sampling**：仅保留 `<verdict>` 与隐藏全量 pytest 真值 100% 一致的 Critique 轨迹（过滤模型编造理由的脏数据）。
- **训练方式**：直接复用项目一的 **Assistant-only Loss Mask QLoRA SFT**，零新增分类头，完整保留底座代码推理能力。
- **推理打分（Continuous Logit Scoring + Verifier-side Scaling）**：
  - 先自回归生成 `<critique>...</critique>\n<verdict>`，再读取紧随其后的首 token 位置上 `PASS` 与 `FAIL` 两个 token 的 logit，计算连续置信分：
    $$s_{\text{gen}}(x, y) = \frac{\exp(\ell_{\text{PASS}})}{\exp(\ell_{\text{PASS}}) + \exp(\ell_{\text{FAIL}})}$$
  - 支持 **Verifier-side Scaling ($K \in \{1, 4\}$)**：对同一个候选补丁采样 $K$ 份不同视角的 Critique 并对 $s_{\text{gen}}$ 取均值，实证对比 **“把推理算力花在多采补丁（Policy $N$）” vs “花在多审几次（Verifier $K$）”** 的最优配比！

---

## 5. Test-Time Scaling 选优策略与实验设计

### 5.1 选优策略完整矩阵（统一在冻结 `N=16` 跨仓池上评测）

1. **`Pass@1 (Greedy)`**：单次 `T=0` 基线；
2. **`Random@N`**：无验证器时随机抽取 1 条；
3. **`Diff-Cluster Majority Vote (Maj@N)`**：对 AST/空白规范化后的 diff 聚类，取频次最高簇（无训练成本的强工程基线）；
4. **`Weak-Public-Test Filter + Random`**：先过滤出通过弱公开测试的子集再随机挑（模拟现实无 Verifier 场景）；
5. **`Pointwise ORM Best-of-N`**：$\arg\max_{y_j} \hat{p}_{\text{ORM}}(x, y_j)$；
6. **`Pairwise BT-RM Best-of-N`**：$\arg\max_{y_j} r_{\text{BT}}(x, y_j)$；
7. **`Generative Critique-RM Best-of-N`**：$\arg\max_{y_j} s_{\text{gen}}(x, y_j)$；
8. **`Hybrid Verifier-Weighted Voting（融合创新点）`**：对等价 diff 簇 $C_k$ 累加成员的 Verifier 概率得分 $S(C_k) = \sum_{y_j \in C_k} s_\phi(x, y_j)$，同时吃掉**多数投票的稳定性**与**Verifier 的语义判别力**；
9. **`Weak-Test + Verifier Dual Gate`**：在通过弱公开测试的候选中，若最高 Verifier 分低于阈值 $\tau$ 则触发拒绝/重采样，实测假阳性拦截率；
10. **`Oracle Pass@N`**：理论上限，计算 **Gap Recovery Ratio**：
    $$\text{GapRecovery}@N = \frac{\text{FixRate}_{\text{BoN}@N} - \text{Pass}@1}{\text{Pass}@N - \text{Pass}@1}$$

### 5.2 必出 4 张核心消融表/图

| 编号 | 实验名称 | 核心研究问题 |
| :--- | :--- | :--- |
| **Exp 1** | **跨仓 Verifier 范式对比表**（`cachetools` + `colorama`） | Pointwise BCE ORM vs Pairwise BT-RM vs Generative Critique-RM：谁的 AUROC、Top-1 准确率、ECE 和弱测假阳性拦截率最高？ |
| **Exp 2** | **Test-Time Scaling 曲线（`N = 1, 2, 4, 8, 16`）** | 随算力增加，`Maj@N`、标量 ORM、生成式 Critique-RM 与加权投票分别能追回多少 `Pass@1 → Pass@16` 差距？ |
| **Exp 3** | **特征与算力分配消融** | ① `Diff-only` vs `Diff + Weak-Test Log` 增益几何？② 固定总 token 预算下，提高 Policy 采样数 $N$ 还是提高 Verifier 审查数 $K$ 更划算？ |
| **Exp 4** | **`verl` 工业级 RLVR 闭环实测** | 在 `gpu5090` 上跑通 `verl`（Ray + FSDP + vLLM），对比自研单卡 GRPO 与工业分布式框架的吞吐、显存调度和 Reward 曲线（含 Rule-only vs Rule + Verifier 辅助信号）。 |

---

## 6. Phase 4：`verl` 工业级 RLVR 框架打通计划

为了在工业级分布式 RL 框架上验证代码修复 RLVR 闭环，在 RTX 5090（32GB）上完成一次基于 `verl`（Ray + FSDP + vLLM）的端到端工程落地：

1. **环境搭建（严守 `/data` 磁盘规范）**：在 `/data/lhy/rl_workspace/envs/verl_env` 安装 `verl` + `ray` + `vllm`，所有缓存指向 `/data/lhy/rl_workspace/cache/`。
2. **Reward Bridge 对接**：实现仓库级隔离沙箱 pytest 规则奖励 `verl_integration/reward_fn.py`，同时支持接入本项目训练好的 Verifier 得分作为有界 dense / tie-break 信号。
3. **标准 RLVR 闭环跑通**：使用 `Qwen2.5-Coder-3B-Instruct`（32GB 5090 可稳定共置 FSDP2 Actor + vLLM Rollout），跑通完整 GRPO 训练并记录 `actor/entropy`、`critic/rewards/mean`、`perf/throughput` 与显存调度数据。
4. **沉淀架构复盘笔记**：记录 Ray WorkerGroup 通信、vLLM sleep/wake 显存切换、FSDP2 参数分片与权重同步（Hybrid Engine）的关键配置与排障记录。

---

## 7. 推荐代码仓库结构

```text
CodePatch-Verifier/
├── TECHNICAL_ROADMAP.md           # 本文档
├── README.md                      # 项目总览、核心图表与复现命令
├── configs/
│   ├── orm_pointwise_7b.yaml      # Model 1: Pointwise BCE ORM 配置
│   ├── rm_pairwise_7b.yaml        # Model 2: Pairwise BT-RM 配置
│   ├── grm_critique_7b.yaml       # Model 3: Generative Critique-RM 配置
│   └── verl_grpo_5090.yaml        # Phase 4: verl 工业框架 RLVR 配置
├── data/
│   ├── build_verifier_pool.py     # 从 RL-CodeFix rollout 汇总、diff SHA-256 去重与跨仓划分
│   ├── simulate_weak_oracle.py    # 弱公开测试拆分与 Tier-1/2/3 难负样本标注（含零泄露断言）
│   ├── sample_eval_n16.py         # 在 cachetools/colorama 上冻结 N=16 跨仓候选池
│   └── synth_critiques.py         # DeepSeek 并发合成结构化 Critique + 一致性 Rejection Sampling
├── training/
│   ├── train_pointwise_orm.py     # QLoRA + 分类头 + Hard-Neg Weighted BCE + Temp Scaling
│   ├── train_pairwise_rm.py       # QLoRA + 同题配对 Bradley-Terry Margin Loss + L2 Reg
│   └── train_generative_rm.py     # QLoRA Assistant-only Loss Mask Critique-RM 训练
├── eval/
│   ├── score_candidates.py        # 统一批量打分接口（ORM / BT-RM / Critique-RM K-sample logit）
│   ├── eval_tts_scaling.py        # N=1..16 Best-of-N / Maj@N / Weighted Voting + 95% Bootstrap CI
│   ├── eval_calibration_fp.py     # AUROC / AUPRC / ECE / 弱测假阳性拦截率评测
│   └── plot_scaling_curves.py     # 生成高质量消融图（Scaling 曲线、Reliability Diagram、Pareto 图）
├── verl_integration/
│   ├── run_verl_grpo_5090.sh      # gpu5090 一键启动脚本
│   ├── reward_fn.py               # verl 自定义 Reward 函数（Rule / Hybrid Verifier）
│   └── VERL_NOTES.md              # 架构剖析、显存分时与吞吐复盘
├── scripts/
│   └── run_all_verifiers_4090.sh  # 端到端单卡 4090 训练与评测流水线
└── tests/
    ├── test_no_leakage.py         # 校验隐藏测试与验证/测试仓库零泄露
    ├── test_losses.py             # BCE / BT-Margin / Critique Logit 数值与梯度单测
    └── test_tts_selection.py      # Diff 聚类、Weighted Voting 与 Gap Recovery 单测
```

---

## 8. 阶段里程碑与验收标准

| 阶段 | 周期 | 核心交付物 | 验收里程碑（Done 标准） |
| :--- | :---: | :--- | :--- |
| **Phase 1：数据与基准池** | Day 1–3 | `build_verifier_pool.py`、`simulate_weak_oracle.py`、`sample_eval_n16.py` + 单元测试 | 训练集 ~2,000+ 去重补丁（含标注好的 Tier-3 难负样本）；冻结 `cachetools`/`colorama` `N=16` 候选池；产出 `Pass@1`、`Maj@N`、`Weak-Filter`、`Oracle Pass@16` 四条基线 |
| **Phase 2：标量 Verifier** | Day 4–6 | `train_pointwise_orm.py`、`train_pairwise_rm.py`、`eval_tts_scaling.py`、`eval_calibration_fp.py` | 单卡 4090 完成 ORM 与 BT-RM 训练与后校准；拿到跨仓 AUROC、ECE、假阳性拦截率及 `N=1..16` Best-of-N 曲线 |
| **Phase 3：生成式 Critique-RM 与消融** | Day 7–9 | `synth_critiques.py`、`train_generative_rm.py`、`plot_scaling_curves.py` | 合成一致 Critique 并训练 Generative Verifier；完成 `Diff-only vs Execution-aware`、`Policy N vs Verifier K`、`Hybrid Weighted Voting` 全部消融与出图 |
| **Phase 4：`verl` 落地与收口** | Day 10–12 | `verl_integration/`、`README.md`、`VERL_NOTES.md` | RTX 5090 跑通 `verl` 标准 GRPO 闭环并记录吞吐/显存指标；冻结所有指标表与图表，完成文档与复现验收 |

---

## 9. 关键工程风险与防坑清单

1. **严格防数据泄露（最高红线）**：
   - 任何 Verifier 输入文本不得包含隐藏测试名称、隐藏 traceback 或测试目录断言；用自动化单测 `test_no_leakage.py` 强制校验。
   - 任何 `cachetools` / `colorama` 轨迹严禁混入训练集、Critique 合成池或温度校准验证集（温度校准只在训练仓库内部切出的 held-out fold 上拟合）。
2. **防 Verifier 学成“长度/格式捷径（Reward Hacking）”**：
   - 负样本中如果包含大量空 diff、格式错或明显短 diff，ORM 会轻松学到“diff 越长分越高”的伪相关；必须控制 Easy Negative 占比 ≤ 20%，并单独统计 **Tier-3 Hard Negative 子集上的 AUROC** 作为核心诊断指标。
3. **单卡显存与磁盘安全**：
   - 所有模型、数据集、Ray 临时目录与 HuggingFace 缓存严格放在数据盘独立工作区下。
   - Generative Critique-RM 在 1,280 条 `N=16` 候选上推理时使用 `vLLM 0.12.0` + `logprobs` + `--enable-prefix-caching`（同一 task 的 16 个候选共享 issue/源码前缀，Prefix Caching 可显著加速）。
4. **实验范围与收口控制**：
   - 聚焦 **ORM vs BT-RM vs Critique-RM 对比 + `N=1..16` Test-Time Scaling 曲线 + 弱测假阳性拦截 + `verl` 跑通** 四大核心产出，保证每组对比公平可复现。
