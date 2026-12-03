# Run history and current status (server and laptop)

One place to see what ran where, on which commit, with what result. Newest first. Update this file after every run.
Numbers here are copied from result files or pasted logs; the files named in the "evidence" column are the source of truth.
Rules that came out of this history: one GPU chain at a time (bug 32), `CLEAN_SINCE` before each clean chain, never `pixi run` / `pixi install`
on the server while its env has the hand-built Sage (see "Environment" below).

## Current status (update at the top)
| item | state | where to look |
|---|---|---|
| Server chain smoke -> slot1 | started 2026-11-28 02:25 on commit f2c3de6, PixArt only; smoke W100/W104/W299 PASS when last checked | server `results_smoke/eval3/STATUS.md`, `results/eval3/STATUS.md` |
| Result upload | waiter `~/push_eval3.sh` pushes to branch `results-eval3-<stamp>` when the chain ends | GitHub branches `results-eval3-*`, server `~/push_eval3.log` |
| Laptop (RTX 5060) PixArt runs | smoke started 02:46, long run chained after it (about 7 h), insights built at the end | `rtx5000_next/results_laptop/eval3/STATUS.md`, `INSIGHTS.md` |
| Environment | `pixi.toml` / `pixi.lock` with direct-URL nightly pins: verified on the laptop, NOT yet committed, NOT on the server | `docs/LAPTOP_5060.md`, `env/` |
| Open bugs | `run_eval3.sh` final "Failed stages" line reads `results/eval3/.fail` even in smoke mode (cosmetic) | `rtx5000_next/BUGS.md` |

## How to read the status of a server run (copy-paste)
- `cd ~/PAA_Proj/rtx5000_next && tail -n 5 logs/eval3/chain.log`: last lines of the smoke -> slot1 chain.
- `cat results_smoke/eval3/STATUS.md`: smoke gate stage table and verdict.
- `cat results/eval3/STATUS.md results/eval3/VERIFY.md`: slot-1 stage table, verdict, verification and archive path.
- `git fetch origin && git branch -r | grep results-eval3`: result branches pushed by the waiter (laptop side).

## Server runs (RTX PRO 5000 Blackwell, 47 GB, sm_120)
| date / time | commit | what | verdict | key outcome | issues | evidence |
|---|---|---|---|---|---|---|
| 11-28 02:25 | f2c3de6 | `orchestrate.py --mode smoke` then `--mode slot1` (unattended chain, PixArt only) | running | first run of the eval3 orchestrator | `check_env.py` warning (server `pixi.toml` is the old one; expected) | `logs/eval3/chain.log` |
| 11-27 17:26 | 091eb51^ | W200-W203 (wave 2, clean GPU) | W200 PASS, W201-W203 FAIL | conversion check ran for PixArt, SD3.5, FLUX | bug 33 (SDPA keyword args), bug 34 (FP4 roof timed through `F.linear`), both fixed in 091eb51, not yet rerun | `logs/eval3/W20*.log` |
| 11-27 16:47 | 1e54c12 | W110-W112 round 2 (clean chain, `CLEAN_SINCE` set) | PASS | key rows with 3 repeats; new combos (fp8+sage2, final stack); quality at 512 and 1024 | none | `results/step_target.jsonl` since `CLEAN_SINCE`, `results/eval3/quality/round2_*` |
| 11-27 15:11 / 15:13 | 1e54c12 | `--queue2` started twice + wave 2 | INVALID | two chains shared the GPU | bug 32: OOM, contaminated timings; rows of this window must not be used | `logs/eval3/queue2*.log` |
| 11-27 14:37 | 7fc4457 | W106-W109 (baselines, microbench, lever steps, lever quality) | PASS | first lever table (below) | single repeats on lever rows | `results/eval3/quality/levers_512` |
| 11-27 14:01 | 743d2a2 | wave 1: W100-W106 (preflight, downloads, embeddings, roofs, noise floor, baselines) | PASS after fix | noise floor at 512 px; roof sweep | W101 FID weights needed torchmetrics (installed with uv, outside pixi) | `results/eval3/quality/noise_floor_512` |
| 11-20 | eval2 | eval2 pipeline E01-E16 | partial | eval2 report | bugs 25-30 | `results_eval2.tgz` |

### Key server numbers so far (re-verify against the files before quoting)
Step time, one transformer forward, batch 2 (CFG), CUDA Graph, median:
| config | 512 px ms | 1024 px ms |
|---|---|---|
| bf16 compiled | 22.8 | 101.8 |
| fp8 compiled | 15.2 | 78.6 |
| stock NVFP4 compiled | 15.3 | 76.8 |
| our module stack | 12.8 | 65.4 |
| + concat + trim + cuDNN cross-attn | 9.8 | 59.5 |
| + Sage2 | 8.4 | 34.9 |
| bf16 + Sage2 | 20.7 | 76.2 |
Quality at 512 px, 30 prompts x 2 seeds, LPIPS to bf16 eager: compile-only noise floor 0.126, other seed 0.627, fp8 0.230, stock NVFP4 0.430,
our stack 0.427, + selective 0.355, bf16 + Sage2 0.093.

## Laptop runs (RTX 5060 Laptop, 8 GB, sm_120)
| date / time | commit | what | verdict | key outcome | issues | evidence |
|---|---|---|---|---|---|---|
| 11-28 08:38 | f2c3de6 + local fixes | long `--mode laptop` run (10 h budget) started by `laptop_chain.sh` after a GREEN smoke; `insights.py` at the end | running | | | `results_laptop/eval3/STATUS.md`, `INSIGHTS.md` |
| 11-28 08:25 | f2c3de6 + local fixes | `--mode laptop_smoke` rerun | GREEN | all 11 stages PASS at 256 px | | `results_laptop_smoke/eval3/STATUS.md` |
| 11-28 02:46 | f2c3de6 + local edits | `orchestrate.py --mode laptop_smoke`, then `eval3/laptop_chain.sh 10` | RED (chain correctly did not start the long run) | W104, W300, W303, W306 PASS | W302 torchao compiled vs eager not bit-exact (a finding, checker fixed); W301 CLIP not cached (downloaded); W201/W202/W305 fp8 `cutlass cannot initialize` on the RTX 5060 (SKIP_FP8 for laptop); W203 DRAM floor flagged for L2-resident data (fixed) | PixArt 256/512 (roofline 1024), 6 prompts x 5 seeds, no static rows (calibration embeddings are server-only) | GPU memory cap 85%, 10 GB RAM scope per stage | `rtx5000_next/results_laptop_smoke/eval3/STATUS.md`, `results_laptop/eval3/{STATUS,VERIFY,INSIGHTS}.md`, `logs/eval3/laptop_chain.log` |
| 11-28 02:40 | local | `pixi run build-sage2` (C++20 fix as `env/patches/sage2.patch`, applied with `git apply`) | PASS | sageattention 2.2.0 built from SHA d1a57a5, imports with INT8/FP8 kernels | first attempt with `sed -i` in the script was blocked by the permission check | `logs/laptop/build_sage2.log` |
| 11-28 | f2c3de6 + local env | env gate by the sub-agent: CPU + GPU checks, smokes, kernel build | PASS | fresh pixi env from direct-URL pins builds and passes; CUDA kernel bit-exact vs Triton | Sage 2/3 not built (C++17 hard-coded upstream), flash-attn 2 build timed out | `docs/LAPTOP_5060.md` |

## Environment history
- Server env: built from the old `pixi.toml` (torch/torchao/triton pins) plus packages added by hand with uv (torchmetrics, torch-fidelity,
  psutil, ...) and a source-built `sageattention` 2.x. Works; not reproducible from the manifest alone.
- 11-28: the nightly index stopped listing the pinned versions; `pixi.toml` now pins the same wheels by direct URL, and lists every import.
  Locks to the same 145 packages as the env that passed the laptop gate. To move the server to it: build Sage through `pixi run build-sage2`
  first (on the laptop), then commit, then on the server `pixi install --locked` + `pixi run build-sage2` OUTSIDE a GPU slot, then the smoke gate.
