# CodePatch-Verifier

[简体中文](./README.md) | **English**

> **Outcome Reward Modeling, Generative Critique-RM, Test-Time Compute Scaling (`N = 1..16`), and Industrial `verl 0.10.0` RLVR Integration for Repository-Level Python Code Repair**

[![Unit Tests](https://img.shields.io/badge/pytest-30%2F30%20passed-brightgreen)](#7-reproduction--unit-tests)
[![Zero Leakage](https://img.shields.io/badge/cross--repo%20leakage-0%20verified-blue)](#1-motivation--zero-leakage-protocol)
[![Backbone](https://img.shields.io/badge/Verifier-Qwen2.5--Coder--7B-purple)](#2-three-verifier-paradigms--single-gpu-24gb-recipe)
[![RLVR](https://img.shields.io/badge/RLVR-verl%200.10%20(Ray%2BFSDP2%2BvLLM)-orange)](#5-exp-4-industrial-verl-0100-rlvr-closed-loop)

---

## 1. Motivation & Zero-Leakage Protocol

In repository-level automated code repair, two empirical bottlenecks limit multi-turn policy agents:
1. **Large Selection Gap (`Pass@1 → Pass@16`)**: Even a 14-repo fine-tuned 7B repair agent (`Qwen2.5-Coder-7B-Instruct` SFT v2) achieves only **30.0% `Pass@1`** on unseen repositories while reaching **75.0% `Oracle Pass@16`** (**+45.0 pp** unrealized headroom).
2. **Weak-Test False Positives**: In real CI / issue-reproduction pipelines, publicly visible tests are incomplete. Under our strict Weak-Oracle simulator (exposing only 1 test or 20% of failing tests during agent rollout while holding back the rest as an immutable hidden suite), **14.40%** of public-passing patches (`70 / 486`, rising to **18.01%** on `colorama`) are **false positives** that fail hidden regression tests.

### Strict Zero-Leakage Guarantees (Automated by `tests/test_no_leakage.py`)
- **Repository-Level Disjoint Splits**:
  - **Training Pool (14 repos, 392 tasks)**: 8 multi-policy sources merged (`5,736` raw -> **`2,145`** unique `(task_id, sha256(diff))`, 0 label conflicts, 0 held-out leaks).
    - `train_core_balanced.jsonl` (12 repos, 344 tasks): **1,806 patches** (`489` positive, `64` Tier-3 weak-test false positives, `990` Tier-2 medium negatives, `263` Tier-1 easy negatives capped at **19.97% ≤ 20%** to prevent length/format reward hacking).
    - `train_cal.jsonl` (internal calibration fold: `inflection` + `itsdangerous`, 42 tasks): **164 patches** used **exclusively** for Temperature Scaling calibration.
  - **Frozen Cross-Repo Evaluation Pool (2 completely unseen repos, 80 tasks × `N=16` = 1,280 patches)**:
    - `val_cachetools_n16.jsonl` (`cachetools`, 40 tasks, `640/640`, SHA-256 locked).
    - `test_colorama_n16.jsonl` (`colorama`, 40 tasks, `640/640`, SHA-256 locked).
    - Generated under true **Weak-Oracle Isolation** (`WeakOracleToolExecutor` blocks `read_file`/`search_code`/`run_tests` from touching hidden tests) with 1 greedy (`T=0.0`) + 15 stochastic (`T=0.7`) trajectories.
- **Wire-Level Prompt Firewall**: Every single training and evaluation prompt passes `assert_no_prompt_leakage()` verifying zero hidden test IDs, zero hidden tracebacks, and zero leakage of execution logs in `diff_only` mode.

---

## 2. Three Verifier Paradigms & Single-GPU 24GB Recipe

All 6 Verifier variants are trained on `Qwen2.5-Coder-7B-Instruct` using **4-bit NF4 QLoRA (`r=32, alpha=64`)** on a single RTX 4090 (24GB) with zero-padding Flash-SDPA (`bs=1, attention_mask=None`), BF16 frozen embeddings, `PagedAdamW8bit`, and gradient checkpointing:

| Paradigm | Loss & Scoring Formulation | Peak VRAM (4090) | Key Strengths |
| :--- | :--- | :---: | :--- |
| **Model 1: Pointwise ORM** (`train_pointwise_orm.py`) | Hard-Negative Weighted BCE (`w_tier3=3.0, w_tier2=1.2, w_tier1=0.6`) on no-`lm_head` `Qwen2Model` + FP32 linear head + **Temperature Scaling** fit strictly on internal `train_cal`. | **8.35 GB** | Best probability calibration (**ECE `0.0490`**); `diff_only` variant eliminates shortcut bias (**Tier-3 AUROC `0.9009`**). |
| **Model 2: Pairwise BT-RM** (`train_pairwise_rm.py`) | Same-task Bradley-Terry Margin Loss `softplus(m - (r+ - r-)) + λ(r+² + r-²)` prioritizing `(pos, tier3_hard_neg)` pairs (416 pairs, direct checkpointed backward) + `train_cal` calibration. | **9.39 GB** | Highest overall ranking discrimination (**AUROC `0.9841`**, **AUPRC `0.9602`**) and **`73.8%`** Hybrid Weighted Voting (`97.2%` Gap Recovery). |
| **Model 3: Generative Critique-RM** (`train_generative_rm.py`) | Rejection-sampled DeepSeek critiques (`1,256/1,700 = 73.9%` verdict-consistent -> `844` base-rate-matched unique critiques) trained via Assistant-only masked SFT -> lossless CPU BF16 merge -> **vLLM 0.12 Prefix Caching** continuous `PASS`/`FAIL` first-token logprob scoring (`K=1, 2, 4`). | **10.05 GB** | **#1 Pure `Best-of-16 = 73.8%`** (`cachetools 72.5% = 100% Oracle`), human-readable root-cause critiques catching linked-list/invariant bugs; Prefix Caching runs `K=4` in only **2.15×** wall-clock of `K=1` (`0.82` vs `1.76 cand/s`). |

---

## 3. Core Experimental Results (Strictly Unseen Cross-Repo: `cachetools` + `colorama`)

### Exp 1: Three Verifier Paradigms & Calibration / Hard-Negative Comparison (80 Tasks, 1,280 Patches)

| Verifier Model | Prompt Mode | AUROC ↑ | AUPRC ↑ | Tier-3 Hard-Neg AUROC ↑ | ECE ↓ | Brier ↓ | FP Catch @90% TP ↑ | FP Catch @85% TP ↑ | Pure `BoN@16` ↑ | `Hybrid Vote@16` ↑ | `WeakFilt+Hyb@16` ↑ | Gap Recovery ↑ |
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
| *Oracle Pass@16 (Upper Bound)* | — | — | — | — | — | — | — | — | *75.0%* | — | — | *100.0%* |

*\*For Diff-Only verifiers, Gap Recovery `97.2%` corresponds to orthogonal **Weak-Filter + Diff-Only Hybrid Voting** (`73.8%`: `cachetools 72.5% = 100.0% Oracle`, `colorama 75.0%`).*

#### Per-Repository Breakdown (`cachetools` 40 tasks vs `colorama` 40 tasks)
- **`cachetools`** (`Pass@1=22.5%`, `Maj@16=50.0%`, `Weak+Maj=70.0%`, `Oracle@16=72.5%`, 12 weak-test FPs):
  - `BT-RM (Exec-Aware) Hybrid Vote`, `Critique-RM (K=4) BoN/Hyb`, and `Weak-Filter + ORM (Diff-Only)` **all hit `72.5%` = `100.0%` of Oracle Pass@16** (`+22.5 pp` over `Maj@16`)!
  - `ORM (Diff-Only)` achieves **`0.9808` Tier-3 AUROC** and intercepts **`100.0%` (12/12)** of weak-test false positives even at **95% TP retention**!
- **`colorama`** (`Pass@1=37.5%`, `Maj@16=67.5%`, `Weak+Rand=72.7%`, `Oracle@16=77.5%`, 58 weak-test FPs):
  - `BT-RM (Exec-Aware)` reaches **`0.9824` AUROC**, **`0.8860` Tier-3 AUROC**, **`81.0%`** FP catch `@85% TP`, and **`75.0%` (`93.8%` Gap Recovery)**, matched by `Critique-RM (K=4)` (`75.0%` pure BoN) and `Weak-Filter + ORM (Diff-Only)` (`75.0%`).

---

### Exp 2: Test-Time Compute Scaling Curves (`N = 1, 2, 4, 8, 16`)

![Cross-Repo Test-Time Scaling](assets/tts_scaling_combined.png)

| Selection Strategy (Combined 80 Tasks) | `N=1` | `N=2` | `N=4` | `N=8` | `N=16` | Gain vs `Pass@1` |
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

- **Hybrid Verifier-Weighted Voting (`S(C_k) = Σ_{y ∈ C_k} p_ver(x, y)`)** consistently matches or outperforms pure Best-of-N across every paradigm (e.g., `BT-RM Exec-Aware` `71.2% -> 73.8%` combined, `67.5% -> 72.5%` on `cachetools`; `BT-RM Diff-Only` `62.5% -> 72.5%` on `colorama`).
- Per-repository scaling curves are also archived in [assets/tts_scaling_cachetools.png](assets/tts_scaling_cachetools.png) and [assets/tts_scaling_colorama.png](assets/tts_scaling_colorama.png).

---

## 4. Exp 3: Key Scientific Findings & Ablations

### Exp 3A: Headline Discovery — *Weak-Oracle Anchoring Bias* (`Diff-Only` vs `Execution-Aware`)

![Weak-Oracle Anchoring Bias Ablation](assets/ablation_diff_vs_exec_combined.png)

Feeding weak public test outcomes (`Weak Public Test: PASSED`) directly into a Pointwise BCE ORM creates a striking **shortcut anchoring effect**:
- **Shortcut Trap**: Because 88.6% of public-passing patches in training are truly correct, `ORM (Exec-Aware)` boosts overall AUROC (`0.9274 -> 0.9778`) by heavily weighting `"PASSED"`, which degrades discrimination *among* public-passing patches (**Tier-3 Hard-Neg AUROC = `0.7266`**, FP Interception `@85% TP = 41.4%`).
- **Semantic Decoupling**: Stripping execution logs (`ORM Diff-Only`) forces pure semantic patch-vs-bug inspection, surging **Tier-3 Hard-Neg AUROC to `0.9009`** (`0.9808` on `cachetools`) and **Weak-Test FP Interception to `78.6%` (`@90% TP`) / `90.0%` (`@85% TP`, catching `63/70` false positives)**!
- **Architectural Implication**: Combining **Execution Filtering orthogonally with a Diff-Only Semantic Verifier (`Weak-Filter + ORM Diff-Only`)** captures the best of both worlds — zero anchoring bias AND **`73.8%` Fix Rate (`97.2%` Gap Recovery, `100%` Oracle on `cachetools`)**!

### Reliability & Calibration Contrast

![Verifier Reliability Diagram](assets/reliability_combined.png)

- **Pointwise ORM + Internal `train_cal` Temperature Scaling** achieves **`ECE = 0.0490`** (`0.0207` on `cachetools`), tightly tracking the diagonal.
- **Raw Generative Critique-RM (`K=1/4`)** is **strictly monotonic** (`0.00 -> 0.50 -> 0.72 -> 0.84 -> 0.91 -> 0.97 -> 1.00` empirical pass rate across bins) yet systematically **under-confident** (`ECE = 0.1767–0.1812`), explaining why raw generative first-token probabilities excel at ranking (`BoN@16 = 73.8%`) while benefiting from scalar calibration for calibrated Dual-Gate thresholding.

### Exp 3B: Compute Allocation Pareto — Policy Budget `N` vs Verifier Critiques `K`

![Compute Allocation Pareto](assets/pareto_n_vs_k.png)

- **Small/Medium Budgets (`cost < 15`)**: Spending compute on **Policy exploration (`N: 2 -> 4 -> 8` at `K=1`)** strictly dominates deeper critique sampling (`N=4, K=1` achieves `55.0%` at cost `4.6` vs `N=4, K=4` at `53.8%` / cost `6.4`).
- **Large Candidate Pools (`N=16`)**: Increasing Verifier self-consistency **`K=1 -> K=2 -> K=4`** monotonically lifts pure `Best-of-16` from **`71.2% -> 72.5% -> 73.8%`** (`+2.6 pp`, reaching `100%` Oracle on `cachetools`), while **Hybrid Critique-Weighted Voting** already saturates **`73.8%`** at **`K=2`** (saving 19% compute vs `K=4`).

### Qualitative Case Study: Zero-Shot Tier-3 False Positive Caught on Unseen `cachetools`
On `cachetools__logic_flip__027` (sample `13`), the agent's patch **passed the weak public test (`public_pass=True`)** yet broke hidden eviction tests (`hidden_pass=False`). Our 7B Generative Critique-RM (never trained on `cachetools`) caught it with `prob = 0.0001` (`FAIL`):
> *`<critique>` The patch does not fix the reported failure. The crash occurs when `popitem()` reaches an empty cache (`curr is root`), but the diff modifies `LFUCache.__touch()`, which is unrelated to `popitem()` behavior. It replaces creation of a new count-link with reusing the existing link, so `link.next` points at itself and insertion corrupts the linked list. This would likely break normal eviction...*

---

## 5. Exp 4: Industrial `verl 0.10.0` RLVR Closed-Loop

We validated an end-to-end **`verl 0.10.0` V1 (`Ray + TransferQueue + FSDP2 + vLLM 0.34 Hybrid Engine`)** GRPO RLVR loop on `Qwen2.5-Coder-3B-Instruct` using real repository-level pytest rewards inside `/dev/shm` tmpfs `IsolatedSandbox` (`306` train tasks / `37` internal val tasks across 14 training repos, strictly zero leakage of `cachetools`/`colorama`).

- **Runtime & Hardware**: Single shared RTX 5090 (Blackwell `sm_120`, only ~19.0 GB free VRAM, co-tenant jobs 100% unaffected), **`6/6` steps completed in `17m 52s`**, zero OOM, zero disk writes to `/`.
- **Hybrid Engine Memory Scheduling (Live `nvidia-smi`)**:
  - Rollout phase: `VLLM::Worker` `8.60 GB` + `ray::WorkerDict` (FSDP2 offloaded) **`1.13 GB`** (`9.21 GB` free headroom).
  - Actor update phase: `VLLM::Worker` slept down to **`0.75 GB` (`-7.85 GB` freed)**, FSDP2 Actor peaked at **`3.41 GB` allocated / `6.30 GB` reserved** (`11.00 GB` free headroom) with zero memory creep across all 6 steps.
- **Throughput, Sync & Numerical Fidelity**:
  - Steady-state throughput (Steps 2–5): **`233.7 – 291.8 tok/s`** (`14–16s` per 32 rollouts + parallel real repo `IsolatedSandbox` pytest in `/dev/shm`).
  - FSDP2 DTensor -> vLLM in-memory weight sync: **`0.28 – 0.53s`** (`update_weights`).
  - vLLM 0.34 vs FSDP2 SDPA log-prob fidelity: **`Pearson r = 0.9994 – 0.9997`**.
  - Train rewards ranged `0.081–0.309` (`max=1.0`, `actor/entropy = 0.087–0.139`, `grad_norm = 0.193–0.479`), with internal val (`37` tasks) at **`21.6%` real-repo pass rate (`54.1%` AST valid, `0.0%` hack attempts)** at Step 0 & Step 4 (`global_step_6` checkpoint serialized cleanly).

See [verl_integration/VERL_NOTES.md](verl_integration/VERL_NOTES.md) for the complete `verl 0.10.0` architecture diagram, 5 production debugging war stories (`TransferQueue`, `attn_implementation=sdpa`, FSDP2 `CPUOffloadPolicy` lazy DTensor weight sync saving `10.7 GB`, `use_fused_kernels=False` on Blackwell `sm_120a`, and 50× chunked entropy VRAM reduction), and comparison against custom single-GPU GRPO.

---

## 6. Repository Structure

```text
CodePatch-Verifier/
├── README.md                         # Chinese documentation (default)
├── README_EN.md                      # English documentation
├── TECHNICAL_ROADMAP.md              # Design specification & zero-leakage protocol
├── assets/                           # Publication-grade figures (TTS, Ablation, Calibration, Pareto)
├── results/                          # Frozen JSON evaluation reports for all 6 Verifier models
├── verifier/                         # Core zero-leakage library
│   ├── constants.py                  # Strict HELD_OUT_REPOS & DEFAULT_CALIBRATION_REPOS guards
│   ├── diff_utils.py                 # Pure-Python unified diff applier, ±40-line context, AST clustering
│   ├── weak_oracle.py                # Deterministic 1-test/20% weak split + Tier-1/2/3 annotation
│   ├── prompt_builder.py             # diff_only & execution_aware templates + wire-level firewall
│   └── sandbox_runner.py             # IsolatedSandbox (/dev/shm) + rg-accelerated Weak-Oracle agent
├── data/                             # Phase 1 & Phase 3A data pipelines
│   ├── simulate_weak_oracle.py       # Verify 472/472 initial-fail weak specs
│   ├── sample_eval_n16.py            # Freeze N=16 cross-repo eval pool (cachetools + colorama)
│   ├── sample_train_rollouts.py      # Weak-Oracle multi-turn train rollouts
│   ├── build_verifier_pool.py        # SHA-256 dedup, Tier-1/2/3 labeling, <=20% Easy-Neg balancing
│   └── synth_critiques.py            # DeepSeek async critique synthesis + verdict rejection sampling
├── training/                         # Phase 2 & Phase 3B training pipelines
│   ├── losses.py                     # Weighted BCE, Temperature Scaling, BT-Margin, Critique logit
│   ├── scalar_model.py               # No-lm_head QLoRA Qwen2Model + FP32 linear head
│   ├── train_pointwise_orm.py        # Model 1: Pointwise ORM + internal train_cal Temp Scaling
│   ├── train_pairwise_rm.py          # Model 2: Same-task Pairwise BT-RM (direct & 2-phase backward)
│   └── train_generative_rm.py        # Model 3: Assistant-masked Critique-RM + CPU BF16 merge
├── eval/                             # Unified scoring, Bootstrap TTS eval & plotting
│   ├── score_candidates.py           # Scalar + vLLM Prefix Caching K-sample logit scoring
│   ├── eval_tts_scaling.py           # Paired nested N=1..16 evaluation + 95% Bootstrap CI
│   ├── eval_calibration_fp.py        # AUROC / AUPRC / Tier-3 AUROC / ECE / FP Interception
│   ├── analyze_n_vs_k_pareto.py      # Policy N vs Verifier K compute-allocation Pareto matrix
│   └── plot_scaling_curves.py        # Publication-grade TTS, Reliability & Anchoring-Bias figures
├── verl_integration/                 # Phase 4: Industrial verl 0.10.0 RLVR loop
│   ├── prepare_verl_dataset.py       # AST function extraction -> zero-leakage Parquet splits
│   ├── reward_fn.py                  # Repo-level IsolatedSandbox pytest + bounded Verifier shaping
│   ├── run_verl_grpo_5090.sh         # RTX 5090 32GB FSDP2 + vLLM Hybrid Engine launcher
│   ├── run_verl_grpo_4090.sh         # RTX 4090 24GB single-GPU fallback launcher
│   └── VERL_NOTES.md                 # Systems engineering, VRAM scheduling & war stories
├── configs/                          # Reproducible YAML configs (ORM / BT-RM / Critique-RM / verl)
├── scripts/                          # End-to-end remote pipeline & figure generation scripts
└── tests/                            # 30 automated unit tests (zero-leakage, diff/oracle, losses, TTS)
```

---

## 7. Reproduction & Unit Tests

```bash
# Run all 30 unit tests (zero-leakage firewall, diff/AST clustering, losses, TTS & verl reward_fn)
python -m pytest -v

# Re-run full Phase 2 (4 scalar Verifiers) & Phase 3 (Generative Critique-RM K=1, 4) on RTX 4090
STAGE=phase2 bash scripts/run_all_verifiers_4090.sh
STAGE=phase3 bash scripts/run_all_verifiers_4090.sh

# Regenerate all 6 ablation figures from frozen JSON results
bash scripts/generate_phase3_figures_4090.sh

# Run Phase 4 industrial verl 0.10.0 GRPO RLVR closed-loop on RTX 5090
TOTAL_STEPS=6 TRAIN_BS=8 ROLLOUT_N=4 GPU_MEM_UTIL=0.25 bash verl_integration/run_verl_grpo_5090.sh
```
