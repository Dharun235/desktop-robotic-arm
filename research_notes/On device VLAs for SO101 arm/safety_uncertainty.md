# Safety Bounds and Uncertainty Quantification for VLA-Controlled SO-101 Arms

Scope: how to make a SmolVLA/pi0-class policy driving a 6-DoF SO-101 (Feetech STS3215 servos, MuJoCo sim + real arm, consumer PC) safe for ordinary users, and how to detect when the policy is unsure or failing. Research done 2026-12-05. Web tools had rate limits, so roughly 18 sources were read in depth. LeRobot facts come from the locally installed source, lerobot 0.4.4, at `/Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/`.

## 1. Hard safety layers independent of the model, safety filters, and VLA-specific safety work

### Takeaway
LeRobot gives you only a thin layer of safety. Per-joint step clamping (`max_relative_target`) exists but is off by default. Torque and current limits are set only on the gripper, and torque is turned off on disconnect. Everything else has to be added as a separate "shield" between the policy and the bus: joint, velocity and acceleration limits, a workspace box, collision checks against MuJoCo, a watchdog, and servo-register limits. Recent VLA work shows CBF-based filters can be bolted onto flow-matching VLAs, including SmolVLA on an SO-101. The cost is significant extra compute unless you use a cheap QP projection.

### Cited Findings
**What LeRobot provides (verified in local source, lerobot 0.4.4)**
- `ensure_safe_goal_position()` clamps each joint's goal to `present_pos ± max_relative_target`, so the arm moves at most that far per command. It logs a warning ("Relative goal position magnitude had to be clamped to be safe") whenever it clips. It takes one float or a per-motor dict. — [lerobot/robots/utils.py L83-117 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/utils.py)
- For the SO follower, `max_relative_target` defaults to `None`, so no clamping happens unless you set it. `disable_torque_on_disconnect=True` and `use_degrees=True` are the defaults. — [lerobot/robots/so_follower/config_so_follower.py L32-43 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/config_so_follower.py)
- `SOFollower.configure()` puts every motor in position mode with P=16 ("to avoid shakiness", default 32), I=0 and D=32. Only the gripper gets `Max_Torque_Limit=500` ("50% of max torque to avoid burnout"), `Protection_Current=250` and `Overload_Torque=25`. Arm joints keep the factory torque and current limits. — [so_follower.py L156-170 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/so_follower.py)
- Calibration records each joint's min/max range of motion (`record_ranges_of_motion`) and writes it as `range_min`/`range_max`. These are the joint position limits the bus normalises against. — [so_follower.py L138-149 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/so_follower.py)
- The Feetech STS control table that LeRobot exposes includes servo-side protection registers: `Min/Max_Position_Limit`, `Max_Temperature_Limit`, `Max/Min_Voltage_Limit`, `Max_Torque_Limit`, `Protection_Current`, `Protective_Torque`, `Protection_Time`, `Overload_Torque`, `Over_Current_Protection_Time`, `Acceleration`, `Goal_Velocity`, `Torque_Limit`. — [lerobot/motors/feetech/tables.py L50-100 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/motors/feetech/tables.py)
- LeRobot ships an end-effector-bounds clip, `np.clip(pos, end_effector_bounds["min"], end_effector_bounds["max"])`, in the SO kinematic processor. This is a Cartesian workspace box, but only for EE-space control pipelines. It also has gripper clip limits (0-100). — [robot_kinematic_processor.py L195-222, L354-388 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/robot_kinematic_processor.py)
- A comment in `lerobot_record.py` warns that the recorded action may differ from the policy output because of `max_relative_target` clipping. The in-code TODO says the clamp should move into a processor-pipeline step. — [lerobot_record.py L403; utils.py L80 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/scripts/lerobot_record.py)

**Safety filters (CBF / shields) applied to VLAs**
- "Safe VLA Models via Barrier Enhanced Flow Matching" (Sinaei, Wu, Ebeigbe, arXiv 2607.29569) changes the flow-matching denoising ODE at inference. At each step a QP enforces a smooth log-sum-exp aggregate barrier over the whole action chunk. It was tested with **pi0 and SmolVLA, including on an SO-101 arm**. Reported results: SO-101 pick-and-place at 100% safety and 77.4% success; QArm table cleanup at 100% safety and 100% success. Compute in Maze2D was 10.65 s per plan, against 1.38 s unconstrained, 14.41 s for SafeDiffuser and 14.14 s for SafeFM. No code link was found; it builds on LeRobot. — [arXiv 2607.29569](https://arxiv.org/html/2607.29569v1)
- "Neuro-Symbolic Safety Guidance for VLA Models via Constrained Flow Matching" (arXiv 2607.01378) proposes safety guidance for flow-matching VLAs that enables predictive collision avoidance. Only the abstract snippet was read. — [arXiv 2607.01378](https://arxiv.org/html/2607.01378v1); [project page](https://willenglish.tech/SafetyGuidedFlowMatching/)
- VLSA / AEGIS (Hu et al., arXiv 2512.11891) adds a plug-and-play safety-constraint layer, built from control barrier functions, to existing VLAs. It introduces the SafeLIBERO benchmark and reports more than 50% better obstacle avoidance and about 10% higher task success. Code, benchmark and materials are public. — [arXiv 2512.11891](https://arxiv.org/abs/2512.11891); [vlsa-aegis.github.io](https://vlsa-aegis.github.io/)
- A 2026 VLA-safety survey groups runtime mechanisms into four kinds. (a) CBF/geometric safety filters that project VLA actions onto safe sets (e.g. AEGIS, ATACOM). (b) Shields and guardrails that turn language safety rules into formal logic such as STL, or block hazardous commands (RoboGuard, HazardArena, modular MPC). (c) Runtime monitors (REFLECT, FailSafe, BYOVLA, RC-NF). (d) Uncertainty calibration, measured by ECE plus latent failure detectors such as SAFE. — [VLA Safety survey, arXiv 2604.23775](https://arxiv.org/html/2604.23775v2)
- VLA safety benchmarks named in that survey include VLA-Risk (296 scenarios / 3,784 episodes), VLATest (fuzzing scenes), VLA-Arena (170 tasks with a safety axis), LIBERO-PRO (perturbations), SafeLIBERO, ASIMOV (robot-constitution alignment), SAFE-SMART (STL trajectory checks), and SafeAgentBench (750 tasks, 10 hazard categories) for embodied LLM planners. — [arXiv 2604.23775](https://arxiv.org/html/2604.23775v2)

**Constrained RL / safety alignment for VLAs**
- SafeVLA (Zhang et al., NeurIPS 2025 spotlight, arXiv 2503.03480) poses VLA safety alignment as a CMDP and solves it with safe RL ("integrated safety approach": model the requirements, elicit unsafe behaviour, constrain, then evaluate). It reports **83.58% lower cumulative safety cost** than the prior SOTA, with task success up 3.85%. Evaluation is on long-horizon mobile manipulation in simulation. Data, models and a benchmark are released. — [arXiv 2503.03480](https://arxiv.org/abs/2503.03480); [pku-safevla.github.io](https://pku-safevla.github.io/)

### Inferences
- SO-101 recommendation: build a **policy-independent shield process** that every command passes through, in sim and on hardware. It should contain:
  1. Joint position limits set inside the calibrated `range_min/max`, with a few degrees of margin.
  2. Velocity limits via `max_relative_target` per motor. At 30 Hz, about 2-5° per step gives roughly 60-150°/s. These numbers are illustrative and must be tuned on your arm.
  3. An acceleration/jerk limit: the shield differences successive commands. LeRobot has none.
  4. A Cartesian workspace box and table plane (z > table + margin), checked with forward kinematics. MuJoCo's `mj_kinematics` plus contact queries can also check self- and table-collision of the target pose before it is sent.
  5. Servo registers written once at setup as a last line of defence that holds even if the PC crashes: `Max_Torque_Limit`/`Protection_Current` on every joint, not just the gripper, plus `Min/Max_Position_Limit`, `Max_Temperature_Limit` and `Acceleration`.
  6. A watchdog: no new valid action within N ms → hold position, then torque off. Also stop on stale camera frames or a serial-read error.
- The SO-101 CBF paper shows the idea works on this exact hardware. But inference-time QP-in-the-loop guidance is about 8x slower than plain FM in their Maze2D timings. On a laptop, a **post-hoc projection** fits better: clip or QP-project the final chunk into joint/workspace limits. Guidance inside the denoiser is the expensive option.
- For a hobby arm, SafeVLA-style constrained RL is out of reach for a laptop budget. It needs large-scale RL in simulation. Treat it as background.

### Gaps
- No primary source was found giving STS3215 current/torque register units or safe numeric values for the SO-101's arm joints. Check the Feetech datasheet.
- No public MPC-shield implementation for the SO-101 was found. The classic CBF/MPC safety-filter literature (Ames et al.; Wabersich & Zeilinger; Hsu et al.'s "safety filter" tutorials) was not fetched in this session for citation.
- Code availability for 2607.29569 and 2607.01378 is unconfirmed.

## 2. Uncertainty quantification for VLAs and imitation policies

### Takeaway
For a flow-matching VLA like SmolVLA, the cheapest and best-supported signal is to **sample several action chunks from different noise seeds and measure their spread**, ideally in end-effector space as FIPER does. Then turn the score into a stop/slow threshold with **conformal calibration on a few dozen successful rollouts**. In the SAFE benchmark, token entropy (for autoregressive VLAs) and raw sample variance were only modest failure predictors. Latent-feature probes and OOD scores in embedding space did better.

### Cited Findings
- SAFE's benchmark compared uncertainty baselines on OpenVLA, pi0, pi0-FAST and pi0* across LIBERO-10, SimplerEnv and real Franka/WidowX. Approximate ROC-AUC ranges across splits:
  - Token uncertainty (max/avg probability, entropy): about 44-69%.
  - Sample consistency (action total variance, translation/rotation/gripper variance, cluster entropy): about 47-80%.
  - STAC temporal action consistency: about 38-85%.
  - Embedding distance (Mahalanobis, k-NN): about 52-93%.
  - RND: about 45-88%.
  - LogpZO: about 52-91%.

  These ranges are taken from an extraction of the paper's tables, so treat them as approximate. — [SAFE, arXiv 2506.09937](https://arxiv.org/html/2506.09937v2)
- FIPER (Römer et al., NeurIPS 2025) introduces **Action Chunk Entropy (ACE)**. It is an entropy score over a batch of sampled action chunks, computed in end-effector space, that captures persistent ambiguity in what the robot intends to do. It is paired with an OOD score from Random Network Distillation in the policy's own observation-embedding space. — [FIPER project](https://tum-lsy.github.io/fiper_website/); [arXiv 2510.09459](https://arxiv.org/abs/2510.09459)
- FIPER calibrates its thresholds by conformal prediction using **only successful trajectories: 50 in simulation, 10 on the real robot**. It aggregates over short moving windows and alarms only when both scores exceed their thresholds. It was tested on diffusion and flow-matching policies. Code: github.com/learnsyslab/fiper. — [FIPER project](https://tum-lsy.github.io/fiper_website/); [GitHub](https://github.com/learnsyslab/fiper)
- FAIL-Detect (Xu et al., RSS 2025) treats failure detection as sequential OOD detection learned from successful demos only. It distils policy inputs and outputs into scalar scores, learned or post hoc, and thresholds them with conformal prediction. A flow-based density estimator was the most consistently effective score. — [arXiv 2503.08558](https://arxiv.org/abs/2503.08558)
- KnowNo (Ren et al., CoRL 2023 oral) applies conformal prediction to an LLM planner's multiple-choice next-step probabilities. It produces a prediction set; if the set has more than one option, the robot asks for help. This gives a statistical guarantee on task completion while minimising human help, with no fine-tuning. — [arXiv 2307.01928](https://arxiv.org/abs/2307.01928); [robot-help.github.io](https://robot-help.github.io/)
- SCALE (Choi et al., ICML 2026) computes a VLA's self-uncertainty in one forward pass and uses it to modulate visual attention and action-sampling temperature: explore more when uncertain, act deterministically when confident. Tested on OpenVLA, LIBERO and real pick-and-place. No extra training or verifier. Code: github.com/snumprlab/scale. — [SCALE project](https://dcahn12.github.io/projects/scale/)
- A 2026 study ("Mirage of Calibrated Confidence") reports that verbalized confidence from VLMs can stay high even after a wrong self-correction. This is a warning against trusting a VLM's self-reported confidence. — [alphaxiv 2609.18453](https://www.alphaxiv.org/abs/2609.18453)
- The VLA safety survey lists ECE (expected calibration error) as the standard calibration metric for VLA confidence. — [arXiv 2604.23775](https://arxiv.org/html/2604.23775v2)

**SmolVLA implementation facts (local source)**
- `VLAFlowMatching.sample_actions()` draws the initial noise per batch element as `(bsize, chunk_size, max_action_dim)`. It computes the VLM prefix KV cache once per call and integrates `num_steps` Euler steps (`x_t = x_t + dt * v_t`) of the action expert. Defaults are `chunk_size=50`, `n_action_steps=50`, `num_steps=10`. `select_action`/`_get_action_chunk` accept an explicit `noise` tensor. — [modeling_smolvla.py L275-342, L609-617, L800-868 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/policies/smolvla/modeling_smolvla.py); [configuration_smolvla.py L32-66 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/policies/smolvla/configuration_smolvla.py)

### Inferences
- **Chunk-variance recipe for SmolVLA.** These steps come from the code structure above and have not been benchmarked.
  1. Repeat the preprocessed observation batch K times (K = 4-8), or better, compute the prefix KV cache once and `repeat_interleave` it along the batch dimension. The expensive VLM prefix then runs once, and only the small action expert runs K×10 times.
  2. Pass distinct noise seeds and get K chunks of shape (K, 50, D).
  3. Unnormalise to joint degrees. Optionally map to EE positions with SO-101 forward kinematics, which is FIPER's choice.
  4. Score the chunk. Options: the mean over the first H executed steps of the per-step std (or determinant / trace of the covariance) across K, the max pairwise distance, or an entropy estimate like FIPER's ACE. Treat the gripper dimension separately.
  5. Smooth the score over a short window.
  6. Set the threshold to the conformal quantile: the ⌈(n+1)(1-α)⌉-th smallest score from n successful calibration rollouts. Following FIPER, about 10 real or about 50 sim rollouts.
- Add a second, cheap OOD signal: Mahalanobis or k-NN distance of the pooled VLM prefix embedding to training-set embeddings, or a tiny RND head. SAFE found embedding-distance scores among the stronger baselines, and FIPER requires both signals to agree in order to suppress false alarms in benign OOD situations.
- Ensembles and MC dropout: SmolVLA does not use dropout at inference, and training several 450M-parameter VLAs is costly. Sampling noise seeds is the "free ensemble" for flow-matching policies. Note it captures aleatoric multimodality as well as epistemic uncertainty, which is why the papers pair it with OOD scores.
- Token entropy applies only to autoregressive or FAST-token VLAs such as OpenVLA or pi0-FAST. It does not apply to SmolVLA's continuous flow head, and SAFE found it weak.

### Gaps
- No published evaluation of chunk-variance or ACE specifically on SmolVLA or the SO-101 was found. Per-sample latency on a laptop GPU or Apple MPS must be measured locally.
- No VLA-specific ECE numbers were found. The paper by Zollo et al. on VLA confidence calibration was not located in this session.
- "Conformal policy learning" papers beyond KnowNo, SAFE and FIPER (e.g. adaptive conformal for policies) were not fetched.

## 3. Runtime failure detection and OOD detection (accuracy, lead time, code, compute)

### Takeaway
Four laptop-friendly detectors with released code exist:
- **SAFE**: needs failure rollouts to train a tiny probe; adds under 1 ms per step.
- **FIPER**: success-only calibration; RND plus action-chunk entropy.
- **FAIL-Detect**: success-only; learned scores with conformal thresholds.
- **Sentinel**: STAC temporal consistency plus a slow VLM progress check.

Combining a fast consistency or uncertainty detector with a slow VLM success check catches more failures than either alone. Sentinel reports +18% from combining.

### Cited Findings
- **SAFE** (Gu et al., NeurIPS 2025). An MLP or LSTM probe on the VLA's final-layer hidden features outputs a failure score. It is trained on both successful and failed rollouts and evaluated on unseen tasks. Thresholds come from functional conformal prediction with a time-varying one-sided band calibrated on successful seen-task rollouts. It reports SOTA accuracy versus the baselines above and the best accuracy/detection-time trade-off. It can flag up to about 40% of failures after the first timestep (pi0-FAST on LIBERO). Overhead is under 1 ms (SAFE-LSTM about 0.73 ms, under 1% of pi0 inference). Code: github.com/vla-safe/SAFE. — [arXiv 2506.09937](https://arxiv.org/html/2506.09937v2); [vla-safe.github.io](https://vla-safe.github.io/)
- **FIPER** (NeurIPS 2025): no failure data needed. It better separates real failures from benign OOD situations and predicts failures more accurately and earlier than existing methods. The project page gives no exact numbers or runtime overhead. — [arXiv 2510.09459](https://arxiv.org/abs/2510.09459); [code](https://github.com/learnsyslab/fiper)
- **FAIL-Detect** (RSS 2025): success-only training. The abstract says it detects failures more accurately and faster than SOTA baselines, with no numbers there. — [arXiv 2503.08558](https://arxiv.org/abs/2503.08558)
- **Sentinel** (Agia et al., CoRL 2024). STAC (statistical temporal action consistency between overlapping action chunks) catches "erratic" failures quickly at negligible compute. A VLM monitor catches "task-progression" failures, where the policy is confident but wrong, and is used only for less time-sensitive checks. Combined, it detects 18% more failures than either detector alone. Tested with diffusion policies on mobile manipulation, in sim and real. — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640); [project](https://sites.google.com/stanford.edu/sentinel)
- Earlier work on PAC-Bayes / conformal failure prediction with statistical guarantees for vision-based policies reports tight guarantees relative to true failure rates. — [arXiv 2202.05894](https://arxiv.org/html/2202.05894v2)
- Runtime monitors catalogued for VLAs include REFLECT, FailSafe, BYOVLA and RC-NF. The survey says some give sub-100 ms OOD signals. — [arXiv 2604.23775](https://arxiv.org/html/2604.23775v2)

### Inferences
- For a laptop SO-101 stack:
  - STAC or chunk-variance on every chunk: cost is K extra action-expert passes, or just overlap comparison of consecutive chunks for STAC.
  - An embedding-distance or RND OOD score: microseconds.
  - Later, once you have about 50-100 labelled failed rollouts from sim or real, a SAFE-style probe: under 1 ms.
  - A VLM success check (local small VLM or API) only at sub-task boundaries or every few seconds, because of latency.
- MuJoCo sim lets you generate failed rollouts cheaply (perturbed objects, lighting, instructions) to train and calibrate SAFE-style probes. The sim-to-real calibration shift then has to be re-checked on a few real successes.

### Gaps
- No precise lead-time (seconds before failure) or TPR/FPR figures for FIPER, FAIL-Detect or Sentinel were extracted. The full papers are needed.
- No published failure detector was found evaluated on SmolVLA or SO-100/101 hardware.

## 4. When to stop, slow down, or ask the human, and how to show it to users

### Takeaway
The literature supports tiered responses tied to calibrated thresholds:
- **Hard-limit violation**: immediate hold or torque-off, handled by the shield and needing no model.
- **Elevated uncertainty or OOD**: slow down, shorten the executed chunk, or re-plan.
- **Persistent or alarmed state**: stop and ask the user, KnowNo-style, when the prediction set is ambiguous.

Conformal calibration lets you choose the false-alarm rate (α) explicitly.

### Cited Findings
- KnowNo asks for help exactly when the conformal prediction set over candidate actions has more than one element. This guarantees a user-chosen success level while minimising help requests. — [arXiv 2307.01928](https://arxiv.org/abs/2307.01928)
- SAFE and FIPER both use conformal thresholds calibrated on successful rollouts, so a failure flag carries nominal 1-α confidence. α trades off false alarms against detection. — [SAFE](https://arxiv.org/html/2506.09937v2); [FIPER](https://tum-lsy.github.io/fiper_website/)
- SCALE adapts behaviour continuously with uncertainty, sampling more exploratively when uncertain, rather than only stopping. — [SCALE](https://dcahn12.github.io/projects/scale/)
- Conformal Decision Theory produces safe decisions from imperfect predictions by calibrating decisions directly against a risk or loss. — [arXiv 2310.05921](https://arxiv.org/html/2310.05921v3)
- Sentinel routes time-critical erratic failures to the fast detector and slower semantic failures to a VLM. — [arXiv 2410.04640](https://arxiv.org/abs/2410.04640)

### Inferences
- Suggested UX for a desktop arm:
  - A traffic-light status: green = nominal; amber = uncertainty above the α=0.2 quantile → speed scaled to about 50% and a shorter executed horizon; red = above the α=0.05 quantile or OOD and uncertainty both high → hold pose and ask the user.
  - A live uncertainty sparkline, plus "why I stopped" text: joint limit, workspace, low confidence, or unfamiliar scene.
  - A prominent software e-stop and a physical power switch.
  - On a red state, offer options: retry, rephrase the instruction, take over teleop, or abort. Log the interventions as new training data.
- Speed scaling is easy in this stack. Shrink `max_relative_target` dynamically in proportion to the uncertainty score.

### Gaps
- No user-study evidence was found on how robot uncertainty should be displayed to novice users of desktop arms. HRI literature on this was not fetched.

## 5. Concrete low-cost implementation notes (LeRobot / SmolVLA)

### Takeaway
Everything needed for a first safety and uncertainty layer runs on a laptop. It needs: LeRobot's existing clamp, plus a custom shield, plus servo registers, plus K-sample chunk spread from SmolVLA with conformal thresholds, plus an optional SAFE probe. The heaviest published option, CBF guidance inside the denoiser, has been shown on SO-101 with SmolVLA but costs roughly 8x more inference time in the authors' benchmark.

### Cited Findings
- Set `max_relative_target` (float or per-motor dict) in the SO follower config to enable step clamping. It is None by default. — [config_so_follower.py (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/config_so_follower.py)
- Torque, current and position-limit registers can be written with `bus.write(<register>, motor, value)`, the same pattern LeRobot uses for the gripper. — [so_follower.py L156-170 (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/robots/so_follower/so_follower.py)
- SmolVLA noise is injectable (`noise=` argument). The KV cache is built once per `sample_actions` call, and 10 Euler steps are the default. — [modeling_smolvla.py (local)](file:///Users/dharunkumar/Dev/desktop-arm/.venv/lib/python3.11/site-packages/lerobot/policies/smolvla/modeling_smolvla.py)
- Compute and code status of the methods:

  | Method | Code | Compute |
  |---|---|---|
  | SAFE | [github.com/vla-safe/SAFE](https://github.com/vla-safe/SAFE) | Under 1 ms ([arXiv 2506.09937](https://arxiv.org/html/2506.09937v2)) |
  | FIPER | [github.com/learnsyslab/fiper](https://github.com/learnsyslab/fiper) | Needs batched action samples plus a small RND network |
  | AEGIS/VLSA | [vlsa-aegis.github.io](https://vlsa-aegis.github.io/) | Not checked |
  | SCALE | [github.com/snumprlab/scale](https://github.com/snumprlab/scale) | Single pass |
  | SafeVLA | [pku-safevla.github.io](https://pku-safevla.github.io/) | Large-scale RL; not laptop-feasible |
  | Barrier-enhanced FM (SO-101/SmolVLA) | Not found | About 7.7x the plain-FM time in Maze2D ([2607.29569](https://arxiv.org/html/2607.29569v1)) |
  | Sentinel | Project page only (code status not verified) | STAC negligible; VLM costly |

### Inferences
- Minimal pipeline, as pseudo-steps:
  1. obs → SmolVLA with K noise seeds → K chunks.
  2. Score = mean EE-space std over the first 10 steps.
  3. Combine with a prefix-embedding Mahalanobis distance.
  4. Tier the response using conformal thresholds from 10-50 successful rollouts.
  5. Take the median or first-sample chunk → shield (joint limits, Δ-clamp, accel clamp, FK workspace box, MuJoCo collision check of the targets) → servo bus.
  6. A watchdog thread holds or turns off torque on timeout.
- K=4 with a shared prefix should add well under 2x latency, because SmolVLA's action expert is small relative to the VLM prefix. This is an estimate to verify by timing on the target PC and MPS.
- Keep the shield's clipping events in logs. They are both a safety audit trail and a failure signal: frequent clamping usually means the policy is going wrong.

### Gaps
- No measured timings for K-sample SmolVLA inference on consumer laptops were found.
- No LeRobot documentation page on safety was fetched; LeRobot facts come from the installed source code only.
