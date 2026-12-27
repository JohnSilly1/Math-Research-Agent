# math-research-agent-benchmark

Cases: 2
Attempts per case: 2
Mode: agent

## Pass rate by expected verification level

| Level | Eligible | Attempted | Passed | Success@k | Attempts | Attempt pass | Units | LLM requests | LLM tokens | Reasoning tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| UNCHECKED | 0 | 0 | 0 | n/a | 0 | n/a | 0 | 0 | 0 | 0 |
| LLM_ONLY | 0 | 0 | 0 | n/a | 0 | n/a | 0 | 0 | 0 | 0 |
| SAMPLED_TESTS | 1 | 1 | 1 | 1.000 | 2 | 1.000 | 0 | 0 | 0 | 0 |
| BOUNDED_EXHAUSTIVE | 0 | 0 | 0 | n/a | 0 | n/a | 0 | 0 | 0 | 0 |
| SYMBOLIC | 1 | 1 | 1 | 1.000 | 2 | 1.000 | 0 | 0 | 0 | 0 |
| FORMAL | 0 | 0 | 0 | n/a | 0 | n/a | 0 | 0 | 0 | 0 |

## Observed verification levels

- UNCHECKED: 0
- LLM_ONLY: 0
- SAMPLED_TESTS: 1
- BOUNDED_EXHAUSTIVE: 0
- SYMBOLIC: 1
- FORMAL: 0

## Run configuration

- agent_config: {'brute_force_min': -100, 'brute_force_max': 100, 'base_margin': 0.2, 'decay_factor': 0.95, 'min_evidence_for_deprecation': 3, 'symbolic_proof_sufficient': False, 'tool_timeout_seconds': 5.0, 'max_symbolic_modulus': 500, 'llm_enabled': False, 'llm_hypothesis_min': 3, 'llm_hypothesis_max': 5, 'formal_enabled': False, 'formal_tool_timeout_seconds': 120.0, 'iterative_refinement_enabled': False, 'max_iterations': 3, 'max_experiments': 100, 'max_run_seconds': 300.0, 'swarm_enabled': False, 'swarm_agent_count': 3, 'swarm_max_concurrent': 3, 'swarm_hypotheses_per_agent': 1, 'swarm_timeout_seconds': 60.0, 'swarm_max_candidates': 12, 'strategy_memory_enabled': False, 'strategy_memory_path': ':memory:', 'strategy_memory_top_k': 5, 'strategy_memory_candidate_limit': 500, 'strategy_memory_min_similarity': 0.0, 'strategy_memory_min_write_level': 4, 'memory_embedding_backend': 'hash', 'memory_embedding_model': 'sentence-transformers/all-MiniLM-L6-v2', 'negative_knowledge_enabled': False, 'negative_knowledge_path': ':memory:', 'negative_knowledge_top_k': 5, 'negative_knowledge_candidate_limit': 500, 'negative_knowledge_min_similarity': 0.0, 'verification_cascade_enabled': False, 'compute_budget_units': 500, 'budget_evi_threshold': 0.0005, 'budget_exploration_epsilon': 0.1, 'budget_ucb_coefficient': 0.05, 'budget_random_seed': 0, 'counterexample_cost_units': 1, 'critic_cost_units': 2, 'bounded_cost_units': 5, 'symbolic_cost_units': 20, 'formal_cost_units': 100, 'formal_min_confidence': 0.7, 'cascade_require_symbolic_before_formal': True, 'audit_enabled': False, 'audit_log_path': None, 'audit_fail_closed': False, 'audit_buffer_size': 1, 'audit_fsync': False}
- attempts_per_case: 2
- benchmark_mode: agent
- deepseek_json_mode: None
- deepseek_thinking_mode: None
- formal_candidate_source: none
- lean_command: None
- lean_project_dir: None
- llm_base_url: None
- llm_model: None
- llm_provider: none
- shared_memory_across_attempts: False

- Pass rates are reported per expected verification level; no aggregate accuracy is computed.
- A case passes its level bucket when at least one of its configured separate runs meets observed_level >= expected_level and the optional verdict requirement.
- success_at_k is the observed any-success indicator for the executed attempts; it is not the unbiased pass@k estimator used with a larger sample pool.
- Compute units and LLM tokens are reported per level bucket for calibration; they are not treated as evidence.
