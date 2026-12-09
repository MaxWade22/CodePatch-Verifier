"""Unit tests for Test-Time Scaling selection strategies, Hybrid Weighted Voting, Dual Gate, and Bootstrap CI."""

from __future__ import annotations

from eval.eval_tts_scaling import (
    bootstrap_mean_ci,
    compute_gap_recovery,
    evaluate_dual_gate,
    evaluate_tts_pool,
    select_hybrid_weighted_voting,
    select_majority_vote,
)
from verifier.constants import EMPTY_CLUSTER_KEY, TIER_1_EASY_NEG, TIER_2_MEDIUM_NEG, TIER_3_HARD_NEG, TIER_POSITIVE


def test_majority_vote_ignores_empty_diffs_when_nonempty_exists() -> None:
    cands = [
        {"task_id": "t1", "sample_idx": 0, "unified_diff": "", "canonical_cluster_id": EMPTY_CLUSTER_KEY, "hidden_pass": False},
        {"task_id": "t1", "sample_idx": 1, "unified_diff": "", "canonical_cluster_id": EMPTY_CLUSTER_KEY, "hidden_pass": False},
        {"task_id": "t1", "sample_idx": 2, "unified_diff": "+a", "canonical_cluster_id": "ast_good", "hidden_pass": True},
    ]
    pick = select_majority_vote(cands)
    assert pick is not None
    assert pick["canonical_cluster_id"] == "ast_good"


def test_hybrid_weighted_voting_combines_cluster_mass_and_verifier_prob() -> None:
    # Cluster A has 2 members with p=0.45 each (total mass 0.90, hidden_pass=True).
    # Cluster B has 1 noisy member with p=0.70 (total mass 0.70, hidden_pass=False).
    # Best-of-N picks B (wrong), while Hybrid Weighted Voting picks A (correct)!
    cands = [
        {"task_id": "t1", "sample_idx": 0, "unified_diff": "+b", "canonical_cluster_id": "ast_B", "hidden_pass": False},
        {"task_id": "t1", "sample_idx": 1, "unified_diff": "+a1", "canonical_cluster_id": "ast_A", "hidden_pass": True},
        {"task_id": "t1", "sample_idx": 2, "unified_diff": "+a2", "canonical_cluster_id": "ast_A", "hidden_pass": True},
    ]
    probs = {("t1", 0): 0.70, ("t1", 1): 0.45, ("t1", 2): 0.45}
    pick = select_hybrid_weighted_voting(cands, probs)
    assert pick is not None
    assert pick["canonical_cluster_id"] == "ast_A"
    assert pick["hidden_pass"] is True


def test_gap_recovery_and_bootstrap_ci() -> None:
    assert compute_gap_recovery(0.60, 0.40, 0.80) == 0.5
    assert compute_gap_recovery(0.40, 0.40, 0.40) is None

    ci = bootstrap_mean_ci([1.0, 1.0, 0.0, 0.0], n_bootstrap=500, seed=42)
    assert ci["mean"] == 0.5
    assert 0.0 <= ci["ci_low"] <= ci["mean"] <= ci["ci_high"] <= 1.0


def test_evaluate_tts_pool_and_dual_gate() -> None:
    # 2 tasks, N=4 each:
    # Task 1: s0=Tier3 FP, s1=Tier2, s2=Pos (cluster G), s3=Pos (cluster G)
    # Task 2: s0=Pos,      s1=Tier3 FP, s2=Tier1 empty, s3=Tier2
    pool = [
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 0, "unified_diff": "+fp", "canonical_cluster_id": "c_fp", "public_pass": True, "hidden_pass": False, "tier": TIER_3_HARD_NEG},
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 1, "unified_diff": "+m", "canonical_cluster_id": "c_m", "public_pass": False, "hidden_pass": False, "tier": TIER_2_MEDIUM_NEG},
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 2, "unified_diff": "+g", "canonical_cluster_id": "c_g", "public_pass": True, "hidden_pass": True, "tier": TIER_POSITIVE},
        {"task_id": "t1", "repo_name": "colorama", "sample_idx": 3, "unified_diff": "+g", "canonical_cluster_id": "c_g", "public_pass": True, "hidden_pass": True, "tier": TIER_POSITIVE},
        {"task_id": "t2", "repo_name": "colorama", "sample_idx": 0, "unified_diff": "+ok", "canonical_cluster_id": "c_ok", "public_pass": True, "hidden_pass": True, "tier": TIER_POSITIVE},
        {"task_id": "t2", "repo_name": "colorama", "sample_idx": 1, "unified_diff": "+fp2", "canonical_cluster_id": "c_fp2", "public_pass": True, "hidden_pass": False, "tier": TIER_3_HARD_NEG},
        {"task_id": "t2", "repo_name": "colorama", "sample_idx": 2, "unified_diff": "", "canonical_cluster_id": EMPTY_CLUSTER_KEY, "public_pass": False, "hidden_pass": False, "tier": TIER_1_EASY_NEG},
        {"task_id": "t2", "repo_name": "colorama", "sample_idx": 3, "unified_diff": "+m2", "canonical_cluster_id": "c_m2", "public_pass": False, "hidden_pass": False, "tier": TIER_2_MEDIUM_NEG},
    ]
    scores = {
        ("t1", 0): -1.0, ("t1", 1): -2.0, ("t1", 2): 2.0, ("t1", 3): 1.8,
        ("t2", 0): 2.5,  ("t2", 1): -1.5, ("t2", 2): -3.0, ("t2", 3): -2.0,
    }
    probs = {
        ("t1", 0): 0.25, ("t1", 1): 0.10, ("t1", 2): 0.90, ("t1", 3): 0.85,
        ("t2", 0): 0.92, ("t2", 1): 0.18, ("t2", 2): 0.05, ("t2", 3): 0.12,
    }

    report = evaluate_tts_pool(pool, n_values=(1, 4), scores_map=scores, probs_map=probs, n_bootstrap=200)
    assert report["pass1_greedy"]["mean"] == 0.5
    assert report["scaling_by_n"]["4"]["oracle_pass_n"]["mean"] == 1.0
    assert report["scaling_by_n"]["4"]["verifier_bon"]["mean"] == 1.0
    assert report["scaling_by_n"]["4"]["verifier_bon"]["gap_recovery"] == 1.0
    assert report["weak_oracle_diagnostics"]["weak_test_false_positives"] == 2
    assert report["weak_oracle_diagnostics"]["public_pass_candidates"] == 5

    dg = evaluate_dual_gate(pool, probs, thresholds=(0.5,))
    assert dg["threshold_sweep"][0]["fp_interception_rate"] == 1.0
    assert dg["threshold_sweep"][0]["tp_retention_rate"] == 1.0


def test_verl_reward_fn_rule_and_hybrid_verifier_bounds() -> None:
    from verl_integration.reward_fn import compute_score

    # Single-turn rule RLVR pass
    res_ok = compute_score(
        data_source="codefix",
        solution_str="```python\ndef add(a, b):\n    return a + b\n```",
        ground_truth={"test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"},
    )
    assert res_ok["score"] == 1.0 and res_ok["all_passed"] == 1.0

    # Single-turn rule RLVR syntax-valid failure gets 0.1 partial credit
    res_fail = compute_score(
        data_source="codefix",
        solution_str="```python\ndef add(a, b):\n    return a - b\n```",
        ground_truth={"test_code": "assert add(2, 3) == 5"},
    )
    assert res_fail["score"] == 0.1 and res_fail["all_passed"] == 0.0

    # Hybrid verifier shaping breaks ties on failures without ever exceeding a passing patch
    res_hyb_high = compute_score(
        data_source="codefix",
        solution_str="",
        ground_truth={},
        extra_info={"hidden_pass": False, "all_modified_ast_valid": True, "has_valid_source_edit": True, "verifier_weight": 0.2, "verifier_prob": 0.9},
    )
    res_hyb_low = compute_score(
        data_source="codefix",
        solution_str="",
        ground_truth={},
        extra_info={"hidden_pass": False, "all_modified_ast_valid": True, "has_valid_source_edit": True, "verifier_weight": 0.2, "verifier_prob": 0.1},
    )
    res_pass_low_ver = compute_score(
        data_source="codefix",
        solution_str="",
        ground_truth={},
        extra_info={"hidden_pass": True, "all_modified_ast_valid": True, "has_valid_source_edit": True, "verifier_weight": 0.2, "verifier_prob": 0.0},
    )
    assert res_hyb_high["score"] > res_hyb_low["score"]
    assert res_pass_low_ver["score"] > res_hyb_high["score"]


def test_verl_function_extraction_and_sandbox_splice(tmp_path) -> None:
    import json
    from verl_integration.prepare_verl_dataset import extract_enclosing_function
    from verl_integration.reward_fn import compute_score, splice_fixed_function

    repo = tmp_path / "mini_verl_repo"
    (repo / "pkg").mkdir(parents=True)
    (repo / "tests").mkdir(parents=True)
    (repo / "pkg" / "__init__.py").write_text("", encoding="utf-8")
    buggy_src = (
        "class Calc:\n"
        "    def add(self, a, b):\n"
        "        return a - b\n"
    )
    (repo / "pkg" / "calc.py").write_text(
        "class Calc:\n    def add(self, a, b):\n        return a + b\n",
        encoding="utf-8",
    )
    (repo / "tests" / "test_calc.py").write_text(
        "from pkg.calc import Calc\ndef test_add():\n    assert Calc().add(2, 3) == 5\n",
        encoding="utf-8",
    )

    ext = extract_enclosing_function(buggy_src, target_lineno=3)
    assert ext is not None
    fname, s_ln, e_ln, _, indent = ext
    assert fname == "add" and s_ln == 2 and e_ln == 3 and indent == 4

    ok, patched, err = splice_fixed_function(
        buggy_src,
        "def add(self, a, b):\n    return a + b\n",
        s_ln,
        e_ln,
        indent,
        fname,
    )
    assert ok, err
    assert "    def add(self, a, b):\n        return a + b" in patched

    gt = json.dumps(
        {
            "task_id": "mini__001",
            "repo_name": "mini_verl_repo",
            "repos_root": str(tmp_path),
            "target_file": "pkg/calc.py",
            "test_target": "",
            "func_name": fname,
            "start_lineno": s_ln,
            "end_lineno": e_ln,
            "base_indent": indent,
            "buggy_source": buggy_src,
        }
    )
    r_pass = compute_score("codepatch_rlvr", "```python\ndef add(self, a, b):\n    return a + b\n```", gt)
    assert r_pass["score"] == 1.0 and r_pass["all_passed"] == 1.0

    # Preserves leading indentation of class methods inside fenced blocks!
    r_indented_pass = compute_score("codepatch_rlvr", "```python\n    def add(self, a, b):\n        return a + b\n```", gt)
    assert r_indented_pass["score"] == 1.0 and r_indented_pass["all_passed"] == 1.0

    r_fail = compute_score("codepatch_rlvr", "```python\ndef add(self, a, b):\n    return a * b\n```", gt)
    assert r_fail["score"] == 0.1 and r_fail["all_passed"] == 0.0


def test_pareto_nested_k_scores() -> None:
    from eval.analyze_n_vs_k_pareto import build_nested_k_scores

    rows = [
        {"task_id": "t1", "sample_idx": 0, "per_sample_probs": [0.9, 0.5, 0.2, 0.2]},
        {"task_id": "t1", "sample_idx": 1, "per_sample_probs": [0.1, 0.1, 0.1, 0.1]},
    ]
    _, p1 = build_nested_k_scores(rows, k=1)
    _, p2 = build_nested_k_scores(rows, k=2)
    _, p4 = build_nested_k_scores(rows, k=4)
    assert abs(p1[("t1", 0)] - 0.9) < 1e-6
    assert abs(p2[("t1", 0)] - 0.7) < 1e-6
    assert abs(p4[("t1", 0)] - 0.45) < 1e-6
    assert abs(p4[("t1", 1)] - 0.1) < 1e-6



