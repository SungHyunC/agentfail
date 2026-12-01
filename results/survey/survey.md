# Dataset survey

| dataset | Hub id | framework | label | shards | GB (files) | rows | columns |
|---|---|---|---|---:|---:|---:|---|
| nebius_sweagent | `nebius/SWE-agent-trajectories` | swe-agent | labeled | 12 | 1.11 | 80,036 | instance_id, model_name, target, trajectory, exit_status, generated_patch, eval_logs |
| swerebench_openhands | `nebius/SWE-rebench-openhands-trajectories` | openhands | labeled | 1 | 2.08 | 67,074 | trajectory_id, instance_id, repo, trajectory, tools, model_patch, exit_status, resolved, gen_tests_correct, pred_passes_gen_tests |
| swesmith | `SWE-bench/SWE-smith-trajectories` | swe-agent | labeled | 24 | 3.17 | 76,002 | messages, instance_id, resolved, model, traj_id, patch |
| swezero | `nvidia/SWE-Zero-openhands-trajectories` | openhands | unlabeled | 64 | 12.21 | 318,115 | instance_id, repo, license, trajectory_id, trajectory, model_patch, dataset |
| swehero | `nvidia/SWE-Hero-openhands-trajectories` | openhands | unlabeled | 14 | 2.40 | 34,269 | instance_id, repo, license, trajectory_id, trajectory, model_patch, dataset |
| minisweagent | `Kwai-Klear/SWE-smith-mini_swe_agent_plus-trajectories-66k` | mini-swe-agent | success_only | 47 | 1.58 | 65,994 | instance_id, messages |
| mast | `mcemri/MAST-Data` | multi-agent | llm-judge | 1 | 0.20 | 1,642 | mas_name, llm_name, benchmark_name, trace_id, trace, mast_annotation |
