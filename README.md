# CodePatch-Verifier

**简体中文** | [English](./README_EN.md)

> **面向仓库级 Python 代码修复的 Outcome Reward Modeling、Generative Critique-RM、Test-Time Compute Scaling（`N = 1..16`）与工业级 `verl 0.10.0` RLVR 闭环系统**

[![Unit Tests](https://img.shields.io/badge/pytest-30%2F30%20passed-brightgreen)](#7-复现与单元测试)
[![Zero Leakage](https://img.shields.io/badge/cross--repo%20leakage-0%20verified-blue)](#1-研究动机与零泄露协议)
[![Backbone](https://img.shields.io/badge/Verifier-Qwen2.5--Coder--7B-purple)](#2-三种-verifier-范式与单卡-24gb-训练配方)
[![RLVR](https://img.shields.io/badge/RLVR-verl%200.10%20(Ray%2BFSDP2%2BvLLM)-orange)](#5-exp-4工业级-verl-0100-rlvr-闭环实测)

---

## 1. 研究动机与零泄露协议

在仓库级自动化代码修复（Repository-Level Code Repair）任务中，多轮修复 Policy Agent 面临两个核心实证瓶颈：
1. **巨大的选优鸿沟（`Pass@1 → Pass@16`）**：即便是在 14 个开源仓库上微调后的 7B 修复模型（`Qwen2.5-Coder-7B-Instruct` SFT v2），在严格未见仓库上的贪心 `Pass@1` 仅为 **30.0%**，而 `Oracle Pass@16` 高达 **75.0%**，存在 **+45.0 pp** 的未释放选优空间。
2. **弱公开测试的假阳性陷阱（Weak-Test False Positives）**：真实 CI 或 Issue 复现场景中，可见公开测试往往不完整。在我们的严格弱公开测试模拟器（Weak-Oracle Simulator，Rollout 期间仅暴露 1 条或 20% 的失败测试，其余作为不可变隐藏回归测试集严格隔离）下，通过弱公开测试的候选补丁中有 **14.40%**（`70 / 486`，`colorama` 仓库高达 **18.01%**）为**假阳性补丁（Tier-3 Plausible Patches）**，无法通过完整隐藏回归测试。

### 严格零泄露保障（由 `tests/test_no_leakage.py` 自动化强制校验）
- **仓库级严格隔离划分**：
  - **训练池（14 个训练仓库，392 题）**：汇聚 8 个多策略 Rollout 来源（原始 `5,736` 条 → 按 `(task_id, sha256(diff))` 去重至 **`2,145`** 条，0 标签冲突、0 评测仓泄露）：
    - `train_core_balanced.jsonl`（12 个训练仓库，344 题）：**1,806 条补丁**（`489` 条正样本、`64` 条 Tier-3 弱测假阳性、`990` 条 Tier-2 中等负样本、`263` 条 Tier-1 简单负样本；Easy-Neg 占负样本比例严控为 **19.97% ≤ 20%**，防止 Verifier 学成长度/格式捷径）。
    - `train_cal.jsonl`（训练仓内部切出的校准折：`inflection` + `itsdangerous`，42 题）：**164 条补丁**，**专门**用于拟合 post-hoc Temperature Scaling 温度参数，严禁任何评测仓库参与校准。
  - **冻结跨仓评测池（2 个完全未见仓库，80 题 × `N=16` = 1,280 条补丁）**：
    - `val_cachetools_n16.jsonl`（`cachetools`，40 题，`640/640`，SHA-256 锁定）。
    - `test_colorama_n16.jsonl`（`colorama`，40 题，`640/640`，SHA-256 锁定）。
    - 在真实 **Weak-Oracle 工具级隔离**下生成（`WeakOracleToolExecutor` 阻断 `read_file`/`search_code`/`run_tests` 访问任何隐藏测试），每题包含 1 条贪心（`T=0.0`）+ 15 条温度采样（`T=0.7`）轨迹。
- **Prompt 线级防火墙**：所有训练与评测 Prompt 均经 `assert_no_prompt_leakage()` 强制校验，确保零隐藏测试节点名、零隐藏 traceback 泄露，且 `diff_only` 模式绝对不包含执行日志。

---

## 2. 三种 Verifier 范式与单卡 24GB 训练配方

全部 6 个 Verifier 变体均基于 `Qwen2.5-Coder-7B-Instruct`，在单卡 RTX 4090（24GB）上使用 **4-bit NF4 QLoRA（`r=32, alpha=64`）** + 零填充 Flash-SDPA（`bs=1, attention_mask=None`）+ BF16 冻结词表 + `PagedAdamW8bit` + 梯度检查点训练完成：

| Verifier 范式 | 损失函数与打分机制 | 4090 峰值显存 | 核心优势 |
| :--- | :--- | :---: | :--- |
| **Model 1: Pointwise ORM** (`train_pointwise_orm.py`) | 去掉 `lm_head` 的 `Qwen2Model` + FP32 线性头；Hard-Neg 加权 BCE（`w_tier3=3.0, w_tier2=1.2, w_tier1=0.6`）+ 仅在内部 `train_cal` 上拟合 **Temperature Scaling**。 | **8.35 GB** | 最佳概率校准度（**ECE `0.0490`**）；`diff_only` 变体消除锚定捷径（**Tier-3 AUROC `0.9009`**）。 |
| **Model 2: Pairwise BT-RM** (`train_pairwise_rm.py`) | 同题配对 Bradley-Terry Margin Loss `softplus(m - (r+ - r-)) + λ(r+² + r-²)`，优先采样 `(pos, tier3_hard_neg)` 对（416 对，支持直接检查点反向传播与两阶段精确反向传播）+ `train_cal` 校准。 | **9.39 GB** | 最高全局排序判别力（**AUROC `0.9841`**、**AUPRC `0.9602`**）及 **`73.8%`** 加权聚类投票修复率（Gap Recovery `97.2%`）。 |
| **Model 3: Generative Critique-RM** (`train_generative_rm.py`) | 使用 DeepSeek 并发合成结构化代码审查链并经 Verdict 一致性拒绝采样（`1,256/1,700 = 73.9%` → `844` 条正负基率匹配唯一 Critique），Assistant-only Mask SFT → 无损 CPU BF16 合并 → **vLLM 0.12 Prefix Caching** 读取 `PASS`/`FAIL` 首 token 连续 logprob 打分（`K=1, 2, 4`）。 | **10.05 GB** | **全场最高纯 `Best-of-16 = 73.8%`**（`cachetools 72.5% = 100% Oracle`），输出可读根因审查链精准揪出链表/不变量 Bug；Prefix Caching 下 `K=4` 仅耗时 `K=1` 的 **2.15×**（`0.82` vs `1.76 cand/s`）。 |

---

## 3. 核心跨仓实测结果（严格未见仓库：`cachetools` + `colorama`）

### Exp 1：三种 Verifier 范式与校准 / 难负样本全面对比（80 题，1,280 条补丁）

| Verifier 模型 / 基线 | 输入模式 | AUROC ↑ | AUPRC ↑ | Tier-3 难负 AUROC ↑ | ECE ↓ | Brier ↓ | 假阳性拦截 `@90% TP` ↑ | 假阳性拦截 `@85% TP` ↑ | 纯 `BoN@16` ↑ | `Hybrid Vote@16` ↑ | `WeakFilt+Hyb@16` ↑ | Gap Recovery ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Pass@1 (Greedy)* | — | — | — | — | — | — | — | — | 30.0% | — | — | 0.0% |
| *Random@16* | — | — | — | — | — | — | — | — | 32.5% | — | — | 5.6% |
| *Diff-Cluster Maj@16* | — | — | — | — | — | — | — | — | 58.8% | — | 72.5% | 64.0% |
| *Weak-Filter + Random@16* | — | — | — | — | — | — | — | — | — | — | 71.4% | 92.0% |
| **Pointwise ORM** | Exec-Aware | 0.9778 | 0.9414 | 0.7266 | **0.0490** | 0.0533 | 37.1% | 41.4% | 71.2% | 71.2% | 71.2% | 91.7% |
| **Pairwise BT-RM** | Exec-Aware | **0.9841** | **0.9602** | 0.8038 | 0.0547 | **0.0525** | 47.1% | 75.7% | 71.2% | **73.8%** | **73.8%** | **97.2%** |
| **Pointwise ORM** | Diff-Only | 0.9274 | 0.8406 | **0.9009** | 0.0991 | 0.1200 | **78.6%** | **90.0%** | 60.0% | 61.3% | **73.8%** | **97.2%*** |
| **Pairwise BT-RM** | Diff-Only | 0.9235 | 0.8720 | 0.7947 | 0.1118 | 0.1348 | 28.6% | 30.0% | 55.0% | 60.0% | **73.8%** | **97.2%*** |
| **Critique-RM (`K=1`)** | Exec-Aware | 0.9773 | 0.9316 | 0.7335 | 0.1767 | 0.1240 | 32.9% | 40.0% | 71.2% | 72.5% | 72.5% | 94.4% |
| **Critique-RM (`K=4`)** | Exec-Aware | 0.9757 | 0.9321 | 0.7143 | 0.1812 | 0.1294 | 25.7% | 38.6% | **73.8%** | **73.8%** | **73.8%** | **97.2%** |
| *Oracle Pass@16（理论上界）* | — | — | — | — | — | — | — | — | *75.0%* | — | — | *100.0%* |

*\*Diff-Only 验证器的 `97.2%` Gap Recovery 对应正交组合策略 **`Weak-Filter + Diff-Only Hybrid Voting`**（`73.8%`：`cachetools 72.5% = 100.0% Oracle`，`colorama 75.0%`）。*

#### 分仓库明细（`cachetools` 40 题 vs `colorama` 40 题）
- **`cachetools`**（`Pass@1=22.5%`、`Maj@16=50.0%`、`Weak+Maj=70.0%`、`Oracle@16=72.5%`，含 12 条弱测假阳性）：
  - `BT-RM (Exec-Aware) Hybrid Vote`、`Critique-RM (K=4) BoN/Hyb` 与 `Weak-Filter + ORM (Diff-Only)` **全部触达 `72.5%` = `100.0%` Oracle 上界**（超 `Maj@16` **+22.5 pp**）。
  - `ORM (Diff-Only)` 取得 **`0.9808` Tier-3 AUROC**，即使在 **95% TP 保留率**下也拦截了 **`100.0%`（12/12）** 全部弱测假阳性。
- **`colorama`**（`Pass@1=37.5%`、`Maj@16=67.5%`、`Weak+Rand=72.7%`、`Oracle@16=77.5%`，含 58 条弱测假阳性）：
  - `BT-RM (Exec-Aware)` 取得 **`0.9824` AUROC**、**`0.8860` Tier-3 AUROC**、**`81.0%`** 假阳性拦截（`@85% TP`）及 **`75.0%`（`93.8%` Gap Recovery）**，`Critique-RM (K=4)` 与 `Weak-Filter + ORM (Diff-Only)` 同样达到 `75.0%`。

---

### Exp 2：Test-Time Compute Scaling 曲线（`N = 1, 2, 4, 8, 16`）

![Cross-Repo Test-Time Scaling](assets/tts_scaling_combined.png)

| 选优策略（合并 80 题） | `N=1` | `N=2` | `N=4` | `N=8` | `N=16` | 相对 `Pass@1` 增益 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Random@N` | 30.0% | 30.0% | 30.0% | 30.0% | 32.5% | +2.5 pp |
| `Diff-Cluster Maj@N` | 30.0% | 32.5% | 36.2% | 45.0% | 58.8% | +28.8 pp |
| `Weak-Filter + Random@N` | 30.0% | 43.1% | 53.8% | 62.5% | 71.4% | +41.4 pp |
| `ORM (Exec-Aware) BoN` | 30.0% | 42.5% | 53.8% | 63.7% | 71.2% | +41.2 pp |
| `BT-RM (Exec-Aware) Hybrid Vote` | 30.0% | 42.5% | 53.8% | **63.7%** | **73.8%** | **+43.8 pp** |
| `ORM (Diff-Only) + Weak-Filter` | 30.0% | 42.5% | **55.0%** | **63.7%** | **73.8%** | **+43.8 pp** |
| `Critique-RM (K=1) Hybrid Vote` | 30.0% | **43.8%** | **55.0%** | **63.7%** | 72.5% | +42.5 pp |
| `Critique-RM (K=4) Pure BoN / Hyb` | 30.0% | 42.5% | 53.8% | **63.7%** | **73.8%** | **+43.8 pp** |
| *Oracle Pass@N* | *30.0%* | *43.8%* | *55.0%* | *63.7%* | *75.0%* | *+45.0 pp* |

- **Hybrid Verifier-Weighted Voting（`S(C_k) = Σ_{y ∈ C_k} p_ver(x, y)`）** 在所有 Verifier 范式上均稳定持平或超越纯 Best-of-N（如 `BT-RM Exec-Aware` 从 `71.2% → 73.8%`，`cachetools` 从 `67.5% → 72.5%`；`BT-RM Diff-Only` 在 `colorama` 从 `62.5% → 72.5%`）。
- 分仓库 Scaling 曲线见 [assets/tts_scaling_cachetools.png](assets/tts_scaling_cachetools.png) 与 [assets/tts_scaling_colorama.png](assets/tts_scaling_colorama.png)。

---

## 4. Exp 3：关键科学发现与消融分析

### Exp 3A：核心发现 — *Weak-Oracle Anchoring Bias*（`Diff-Only` vs `Execution-Aware`）

![Weak-Oracle Anchoring Bias Ablation](assets/ablation_diff_vs_exec_combined.png)

将弱公开测试通过状态（`Weak Public Test: PASSED`）直接拼接进 Pointwise BCE ORM 会诱发显著的**捷径锚定偏置**：
- **捷径陷阱**：由于训练集中 88.6% 通过弱测试的补丁最终确实正确，`ORM (Exec-Aware)` 虽借 `"PASSED"` 将全局 AUROC 从 `0.9274` 抬升至 `0.9778`，但在最关键的**通过弱测试的子集内部**判别力大幅退化（**Tier-3 难负 AUROC 仅 `0.7266`**，`@85% TP` 假阳性拦截率仅 `41.4%`）。
- **语义解耦**：彻底移除执行日志后（`ORM Diff-Only`），模型被迫执行纯代码语义与缺陷根因审查，**Tier-3 难负 AUROC 飙升至 `0.9009`**（`cachetools` 达 `0.9808`），**弱测假阳性拦截率跃升至 `78.6%`（`@90% TP`）与 `90.0%`（`@85% TP`，精准拦截 `63/70` 条假阳性补丁）**。
- **架构启示**：将**执行硬过滤**与**无日志语义验证器**正交解耦（**`Weak-Filter + ORM Diff-Only`**），在零额外测试成本下同时消除锚定偏置并实现 **`73.8%` 修复率（`97.2%` Gap Recovery、`cachetools 100% Oracle`）**。

### 概率校准可靠性对比（Reliability Diagram）

![Verifier Reliability Diagram](assets/reliability_combined.png)

- **Pointwise ORM + 内部 `train_cal` Temperature Scaling** 取得最优校准度 **`ECE = 0.0490`**（`cachetools` 低至 `0.0207`），紧密贴合理想对角线。
- **原始 Generative Critique-RM（`K=1/4`）** 跨分箱严格单调递增（实际通过率 `0.00 → 0.50 → 0.72 → 0.84 → 0.91 → 0.97 → 1.00`），但系统性**欠自信**（`ECE = 0.1767–0.1812`），解释了其为何纯排序极强（`BoN@16 = 73.8%`），而用于置信度阈值拒答（Dual Gate）时仍需标量后校准。

### Exp 3B：算力分配 Pareto — Policy 采样数 `N` vs Verifier 审查数 `K`

![Compute Allocation Pareto](assets/pareto_n_vs_k.png)

- **中低算力预算（`cost < 15`）**：优先将算力分配给 **Policy 探索（在 `K=1` 下将 `N` 从 `2 → 4 → 8`）** 严格优于堆叠验证次数（例如 `N=4, K=1` 以 `4.6` 算力达 `55.0%`，优于 `N=4, K=4` 的 `6.4` 算力 / `53.8%`）。
- **高候选池预算（`N=16`）**：候选歧义与假阳性累积后，将 Verifier 自洽采样从 **`K=1 → K=2 → K=4`** 单调抬升纯 `Best-of-16`（**`71.2% → 72.5% → 73.8%`**，`+2.6 pp`，`cachetools` 达 `100% Oracle`）；而 **Hybrid Critique-Weighted Voting** 在 **`K=2`** 即饱和至 `73.8%`（较 `K=4` 节省 19% 算力）。

### 定性案例：未见仓库 `cachetools` 零样本揪出 Tier-3 假阳性补丁
在 `cachetools__logic_flip__027`（sample `13`）上，Agent 生成的补丁**通过了弱公开测试（`public_pass=True`）**，却破坏了隐藏淘汰测试（`hidden_pass=False`）。从未见过 `cachetools` 的 7B Generative Critique-RM 给出了 `prob = 0.0001`（`FAIL`）并精准定位根因：
> *`<critique>` The patch does not fix the reported failure. The crash occurs when `popitem()` reaches an empty cache (`curr is root`), but the diff modifies `LFUCache.__touch()`, which is unrelated to `popitem()` behavior. It replaces creation of a new count-link with reusing the existing link, so `link.next` points at itself and insertion corrupts the linked list. This would likely break normal eviction...*

---

## 5. Exp 4：工业级 `verl 0.10.0` RLVR 闭环实测

我们在 `Qwen2.5-Coder-3B-Instruct` 上完整打通了 **`verl 0.10.0` V1（Ray + TransferQueue + FSDP2 + vLLM 0.34 Async Hybrid Engine）** GRPO RLVR 训练闭环，奖励函数直接接入基于 `/dev/shm` tmpfs 的真实仓库级 `IsolatedSandbox` pytest 验证（14 训练仓库切分 `306` 训练题 / `37` 内部验证题，严格隔离 `cachetools`/`colorama`）：

- **硬件与运行记录**：单卡共享 RTX 5090（Blackwell `sm_120`，可用显存仅 ~19.0 GB，同卡其他进程零受影响），**完整跑通 `6/6` 步（总耗时 `17m 52s`）**，零 OOM、系统盘 `/` 零写入。
- **Hybrid Engine 分时显存调度（实时 `nvidia-smi`）**：
  - Rollout 阶段：`VLLM::Worker` 占 `8.60 GB` + `ray::WorkerDict`（FSDP2 Offload）仅占 **`1.13 GB`**（整卡保留 `9.21 GB` 安全余量）。
  - Actor 更新阶段：`VLLM::Worker` 自动睡眠释放至 **`0.75 GB`（释放 `7.85 GB`）**，FSDP2 Actor 峰值锁定 **`3.41 GB` allocated / `6.30 GB` reserved**（整卡保留 `11.00 GB` 余量），全 6 步零显存增长。
- **吞吐、权重同步与数值一致性**：
  - 稳态吞吐（Steps 2–5）：**`233.7 – 291.8 tok/s`**（单步 32 条异步 Rollout + `/dev/shm` 并发真实仓库 pytest 仅 `14–16s`）。
  - FSDP2 DTensor → vLLM 内存直传权重同步：**`0.28 – 0.53s`**（`update_weights`）。
  - vLLM 0.34 与 FSDP2 SDPA 概率数值一致性：**皮尔逊相关 `r = 0.9994 – 0.9997`**。
  - 训练奖励分布在 `0.081–0.309`（`max=1.0`，`actor/entropy = 0.087–0.139`，`grad_norm = 0.193–0.479`），内部验证集（37 题）Step 0 与 Step 4 真实仓库通过率 **`21.6%`（`54.1%` AST 合法、`0.0%` hack 行为）**，并成功序列化 `global_step_6` checkpoint。

完整架构拓扑、5 项生产排障记录（`TransferQueue`、无 `flash_attn` 下 `attn_implementation=sdpa`、FSDP2 `CPUOffloadPolicy` 懒流式同步立省 `10.7 GB`、Blackwell `sm_120a` TileLang 规避、以及 50× 分块熵显存压缩）及与自研单卡 GRPO 的详细对比见 [verl_integration/VERL_NOTES.md](verl_integration/VERL_NOTES.md)。

---

## 6. 仓库目录结构

```text
CodePatch-Verifier/
├── README.md                         # 中文项目总览、核心图表与复现命令
├── README_EN.md                      # English documentation
├── TECHNICAL_ROADMAP.md              # 技术路线与零泄露设计规范
├── assets/                           # 6 张核心消融图（TTS、锚定偏置、校准曲线、Pareto）
├── results/                          # 全部 6 个 Verifier 的冻结评测 JSON 报告
├── verifier/                         # 零泄露核心基础库
│   ├── constants.py                  # HELD_OUT_REPOS 与 DEFAULT_CALIBRATION_REPOS 强约束
│   ├── diff_utils.py                 # 纯 Python Unified Diff 应用、±40 行上下文、AST 规范聚类
│   ├── weak_oracle.py                # 确定性 1-test/20% 弱测试切分与 Tier-1/2/3 分层标注
│   ├── prompt_builder.py             # diff_only / execution_aware 模板与线级防泄露防火墙
│   └── sandbox_runner.py             # IsolatedSandbox (/dev/shm) 与 rg 加速 Weak-Oracle Agent
├── data/                             # Phase 1 与 Phase 3A 数据流水线
│   ├── simulate_weak_oracle.py       # 472/472 任务弱测试初始失败校验
│   ├── sample_eval_n16.py            # 冻结跨仓 N=16 评测池（cachetools + colorama）
│   ├── sample_train_rollouts.py      # Weak-Oracle 多轮训练轨迹采样
│   ├── build_verifier_pool.py        # SHA-256 去重、三级难负标注与 <=20% Easy-Neg 均衡
│   └── synth_critiques.py            # DeepSeek 异步 Critique 合成与 Verdict 拒绝采样
├── training/                         # Phase 2 与 Phase 3B 模型训练脚本
│   ├── losses.py                     # 加权 BCE、Temperature Scaling、BT-Margin、Critique Logit
│   ├── scalar_model.py               # 无 lm_head QLoRA Qwen2Model + FP32 标量头
│   ├── train_pointwise_orm.py        # Model 1：Pointwise ORM + 内部 train_cal 温度校准
│   ├── train_pairwise_rm.py          # Model 2：同题配对 Pairwise BT-RM
│   └── train_generative_rm.py        # Model 3：Assistant-Mask Critique-RM + CPU BF16 无损合并
├── eval/                             # 统一打分、Bootstrap TTS 评测与可视化
│   ├── score_candidates.py           # 标量打分 + vLLM Prefix Caching K-sample 首 token logit 打分
│   ├── eval_tts_scaling.py           # 嵌套 N=1..16 配对评测与 95% 任务簇 Bootstrap CI
│   ├── eval_calibration_fp.py        # AUROC / AUPRC / Tier-3 AUROC / ECE / 弱测假阳性拦截
│   ├── analyze_n_vs_k_pareto.py      # Policy N vs Verifier K 算力分配 Pareto 矩阵分析
│   └── plot_scaling_curves.py        # 生成 TTS、Reliability Diagram 与 Anchoring Bias 图表
├── verl_integration/                 # Phase 4：工业级 verl 0.10.0 RLVR 闭环
│   ├── prepare_verl_dataset.py       # AST 函数抽取 → 零泄露 Parquet 数据集构建
│   ├── reward_fn.py                  # 真实仓库级 IsolatedSandbox pytest + 有界 Verifier 塑形奖励
│   ├── run_verl_grpo_5090.sh         # RTX 5090 32GB FSDP2 + vLLM Hybrid Engine 启动脚本
│   ├── run_verl_grpo_4090.sh         # RTX 4090 24GB 单卡适配启动脚本
│   └── VERL_NOTES.md                 # 系统架构、显存分时调度与生产排障复盘
├── configs/                          # 可复现 YAML 配置（ORM / BT-RM / Critique-RM / verl）
├── scripts/                          # 端到端远端训练、评测与出图脚本
└── tests/                            # 30 项自动化单元测试（防泄露、Diff/Oracle、Loss、TTS）
```

---

## 7. 复现与单元测试

```bash
# 运行全部 30 项自动化单测（零泄露防火墙、Diff/AST 聚类、损失函数、TTS 与 verl reward_fn）
python -m pytest -v

# 在 RTX 4090 上复现 Phase 2（4 个标量 Verifier）与 Phase 3（Generative Critique-RM K=1, 4）
STAGE=phase2 bash scripts/run_all_verifiers_4090.sh
STAGE=phase3 bash scripts/run_all_verifiers_4090.sh

# 基于冻结 JSON 报告重新生成全部 6 张消融图表
bash scripts/generate_phase3_figures_4090.sh

# 在 RTX 5090 上运行 Phase 4 工业级 verl 0.10.0 GRPO RLVR 闭环
TOTAL_STEPS=6 TRAIN_BS=8 ROLLOUT_N=4 GPU_MEM_UTIL=0.25 bash verl_integration/run_verl_grpo_5090.sh
```
