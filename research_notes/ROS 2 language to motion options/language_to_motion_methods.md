# Language-to-Motion Methods Other Than End-to-End VLAs (for SO-101 + Mac M2 16GB)

Scope: modular and hybrid ways to turn a natural-language tabletop pick-and-place command into motion on a cheap 6-DoF arm (SO-101, parallel gripper, 1-3 RGB(-D) cameras), compared with VLAs (SmolVLA, pi0/pi0.5). Researched 2026-12-05. Tooling note: the Firecrawl search API hit its rate limit partway through, so the work fell back to WebSearch/WebFetch. Several primary sources were read only at abstract level (flagged below).

## Q1. LLM planner + skill library (SayCan, Code as Policies, ProgPrompt, Inner Monologue, LLM-BT / BTGenBot, LLM+P): how reliable, especially with small local LLMs?

### Takeaway
LLM planners over a fixed skill library are mature and reliable at the *planning* layer. Execution success is capped by the skills underneath: SayCan planned 84% correctly but executed only 74%. Small open models (1B-13B) can produce valid structured plans such as behavior trees if they are fine-tuned or tightly constrained (BTGenBot-2 1B: 90-98% in simulation). Without that, they lag frontier models on success rate. Having the LLM emit a formal spec for a classical planner (LLM+P / PDDL) is consistently more reliable than having it plan directly.

### Cited Findings
- **SayCan, PaLM-540B planner + learned affordance values:** 84% planning success and 74% execution success on 101 real kitchen tasks. FLAN-based variant: 70% plan / 61% execution. Plain PaLM without affordance grounding: 67% planning. — [SayCan project](https://say-can.github.io); [Google Research blog](https://research.google/blog/towards-helpful-robots-grounding-language-in-robotic-affordances/); [arXiv 2204.01691](https://arxiv.org/pdf/2204.01691.pdf)
- **Text2Motion (LLM planning + geometric feasibility checking):** 82% success on challenging tabletop manipulation problems vs 13% for prior language-based planners. — [arXiv 2303.12153](https://www.arxiv.org/pdf/2303.12153)
- **Code as Policies:** demonstrated on multiple real robot platforms. A third-party 2026 paper quotes CaP at 50.0% simulated and 25.6% "task-equal" real-robot success, but warns the hardware scenarios don't match its tasks, so the comparison is descriptive only (secondhand, unverified against the original). — [Code as Policies site](https://code-as-policies.github.io); [arXiv 2603.22435](https://arxiv.org/pdf/2603.22435)
- **Agentic code-as-policy, 2026 (URAI):** one agent writes reusable robot tools and an execution agent calls them step by step. In simulation (RoboDojo, 5 tasks, 4 frozen LLM agents), aggregate success rose from 18.0% with direct low-level control to 53.0% with tools. With the same tools, a program written up front reached 24%, versus 56% when agents decided after each tool call. — [arXiv 2609.39018](https://arxiv.org/abs/2609.39018) (abstract only; real-robot numbers not in the abstract)
- **LLM+P:** the direct LLM planner gives a plan for every problem, but most are infeasible because it "lacks the ability to reason about preconditions". Translating to PDDL and calling a classical planner fixes this. — [LLM+P arXiv 2304.11477](https://arxiv.org/pdf/2304.11477)
- **Follow-up formalizer results:** 66% solve rate vs 29% for GPT-4 chain-of-thought planning. PDDLego+ with o3-mini: 86% / 38% vs 52% / 5% for the LLM-as-planner baseline. BlocksWorld LLM-as-planner baseline: 33/100 correct. Caveat: some success may be recall of solutions from pretraining. — [arXiv 2505.13126](https://arxiv.org/html/2505.13126v2); [arXiv 2507.23589](https://arxiv.org/html/2507.23589v1); [arXiv 2412.09879](https://arxiv.org/pdf/2412.09879)
- **LLM-as-BT-Planner:** in-context learning plus SFT for behavior-tree generation, tested in simulation and on a real assembly task. For smaller fine-tuned LLMs (LLaMA2-13B-Chat, Mistral-7B), fine-tuning improved executability but had minimal effect on success rate compared with GPT-4. — [arXiv 2409.10444](https://arxiv.org/html/2409.10444v2)
- **BTGenBot:** behavior-tree generation with ≤7B models (Llama-2-7b, Llama-2-7b-chat, CodeLlama-7b-Instruct), validated in simulation and on a real robot. — [arXiv 2403.12761](https://arxiv.org/pdf/2403.12761v2.pdf)
- **BTGenBot-2 (2026, 1B model):** average success 90.38% zero-shot and 98.07% fine-tuned on a 52-task NVIDIA Isaac Sim benchmark. Reported to beat GPT-5, Claude Opus 4.1 and larger open models on that benchmark, and to beat its 7B predecessor at lower inference cost. Real-robot validation is claimed, but no numbers appeared in the snippets. — [arXiv 2602.01870](https://arxiv.org/html/2602.01870v1)
- **ReAcTree:** 61% goal success with Qwen 2.5 72B vs 31% for ReAct. Lightweight LLMs (<7B) reported able to generate effective robot BTs (snippet from an aggregator listing). — [ResearchGate listing](https://www.researchgate.net/publication/395228397_LLM-as-BT-Planner_Leveraging_LLMs_for_Behavior_Tree_Generation_in_Robot_Task_Planning)
- **ROS 2 latency/benchmark study of LLMs for natural-language navigation:** measures inference latency, parsing/task success and token use, i.e. local small-LLM reliability is being measured in ROS 2 contexts (numbers not extracted). — [PMC12846292](https://pmc.ncbi.nlm.nih.gov/articles/PMC12846292/)

### Inferences
- For single-step tabletop commands ("put the red block in the bowl"), the planner's job is mostly argument extraction into `pick(obj)` / `place(target)`. A 7-8B model (Qwen 2.5/3 7-8B, Llama 3.1 8B) with JSON-schema / grammar-constrained output should be adequate. Planner failures matter more for multi-step or ambiguous commands.
- Constrained structured output (fixed skill API, JSON schema, BT XML grammar) plus a validator/retry loop seems to be what gives small models their reliability. Both BTGenBot-2 and the LLM+P line point that way.
- On an M2 16GB, a 4-bit 7-8B LLM (about 5 GB) fits alongside perception models. A 1B BT model is almost free.

### Gaps
- No real-robot success rates were found for ProgPrompt or Inner Monologue, and none at all for small local LLMs on real tabletop pick-place (the BTGenBot real-robot numbers were not extracted).
- The original Code as Policies real-robot numbers could not be confirmed.
- No head-to-head of Qwen 2.5/3 7B vs Llama 3.x 8B vs Phi vs Gemma on robot planning was found.

## Q2. Open-vocabulary perception + analytic or learned grasping + IK/motion planning

### Takeaway
"Detect by text (Grounding DINO / OWL-ViT/OWLv2 / YOLO-World) → segment (SAM/SAM2) → grasp (geometry or a grasp net) → IK" is the best-documented training-free route. Real-world end-to-end success is roughly 58-82% (OK-Robot, homes). Errors compound across stages: retrieval/grounding, grasp pose, and hardware/calibration each cost about 8-9 points. Learned grasp nets reach about 80% grasp success zero-shot on unseen robots (GraspGen 81.3%, GraspGen-X 79.0%), but they need GPU-class compute and good depth.

### Cited Findings
- **OK-Robot** (OWL-ViT detection, CLIP semantic voxel memory, SAM mask refinement, LangSAM for filtering/drop surfaces, AnyGrasp grasp generation, linear state machine, *no training*): 58.5% success on open-ended pick-and-drop in 10 real homes (about 1.8x prior state of the art), rising to 82% in cleaner, uncluttered environments. — [arXiv 2401.12202](https://arxiv.org/abs/2401.12202)
- **OK-Robot failure modes:** semantic memory retrieval 9.3% (ambiguous queries, look-alike objects), manipulation/grasp 8.0% (hard or unreachable pose), hardware 7.5% (payload, reach, miscalibration). As scenes were cleaned up, manipulation errors fell from 25% to 13% and navigation errors from 15% to 4%. Lessons: integration details matter, errors compound (about 80% per module gives under 60% overall), retries and asking users to disambiguate help, and a static memory is a limitation. — [arXiv 2401.12202 HTML](https://arxiv.org/html/2401.12202)
- **Grounded SAM** (Grounding DINO + SAM): 48.7 mean AP on the SegInW zero-shot benchmark with Grounding DINO-Base + SAM-Huge. — [arXiv 2401.14159](https://arxiv.org/abs/2401.14159); [GitHub](https://github.com/IDEA-Research/Grounded-Segment-Anything)
- **GraspGen** (NVIDIA; diffusion-transformer grasp generator + discriminator, trained on more than 53-57M simulated grasps): 81.3% overall real-robot grasp success (UR10 + Robotiq; tabletop, basket, shelf), beating M2T2 by 28% and AnyGrasp by 17.6%. It struggled more in the shelf and basket scenes. — [arXiv 2507.13097](https://arxiv.org/abs/2507.13097); [GitHub NVlabs/GraspGen](https://github.com/NVlabs/GraspGen); [NVIDIA blog](https://developer.nvidia.com/blog/r2d2-adapting-dexterous-robots-with-nvidia-research-workflows-and-models/)
- **GraspGen-X** (cross-embodiment): 79.0% overall, zero-shot on a Robotiq 2F-140 arm it was never trained on, beating GraspGen and AnyGrasp. — [arXiv 2606.00998](https://arxiv.org/pdf/2606.00998)
- **GraspMolmo** (Molmo fine-tuned for task-semantic grasp prediction): about 70% prediction success on complex tasks vs 35% for the next-best alternative. Zero-shot real world: 70.4% prediction, 61.1% overall success on unseen objects and tasks. — [arXiv 2505.13441](https://arxiv.org/pdf/2505.13441v1)

### Inferences
- SO-101 tabletop picking is mostly small, rigid objects grasped top-down by a narrow parallel gripper. Here a geometric top-down grasp is probably enough: take the mask centroid from depth, set yaw from the mask's principal axis, and close the gripper across the object's short side. Learned 6-DoF grasp nets add value mainly in clutter or for odd shapes.
- GraspGen and AnyGrasp target CUDA GPUs, so they are unlikely to run comfortably on an M2. Grounding DINO / OWLv2 / YOLO-World plus SAM2-tiny/small should run on MPS or CPU at interactive (sub-second to a few seconds) rates. This is unverified; no Mac benchmark was found.
- The SO-101's 5-DoF arm plus gripper, low payload and backlash make IK reachability and calibration the main risks. OK-Robot's "hardware 7.5%" category is the analogue.
- The main failure modes to design for are wrong-object grounding with ambiguous phrases, depth noise on small or shiny objects, unreachable grasp orientations, and hand-eye calibration error. Mitigations: ask the user to clarify, verify grasps (gripper width or re-detection), and retry.

### Gaps
- No published SO-101/SO-100 study was found that measures a Grounding DINO + SAM + top-down-grasp pipeline.
- No published Mac M2 latency figures were found for Grounding DINO, OWLv2, YOLO-World or SAM2 within a robot loop.
- No Contact-GraspNet real-robot number was found in this session.

## Q3. VLM-based spatial reasoning for manipulation (VoxPoser, ReKep, MOKA, CoPa, OmniManip, MolmoAct, PIVOT, RoboPoint, Gemini-ER-style pointing): which work zero-shot with open small models?

### Takeaway
Constraint and keypoint methods (VoxPoser, ReKep, MOKA, CoPa, OmniManip) work zero-shot but were built around frontier models (ReKep uses GPT-4o). Fully automatic real-world success is modest: ReKep scored 44% across 7 tasks, against 10% for VoxPoser. Open, smaller pointing models are the practical route on local hardware. RoboPoint (13B) beats GPT-4o + PIVOT, and Molmo-family models are strong at pointing. Use them to choose *which object and where*, and let geometry or a controller do the motion.

### Cited Findings
- **ReKep:** constraints are Python functions mapping 3D keypoints to costs. GPT-4o writes them, DINOv2 + SAM propose keypoints, and a hierarchical optimizer (Dual Annealing + SLSQP) runs the first solve in about 1 s, then about 10 Hz, with keypoint tracking at 20 Hz. Real-world results (10 trials per task, 7 tasks): VoxPoser 10.0%, ReKep fully automatic 44.3%, ReKep with annotated constraints 68.6%. Under disturbances: 6.7%, 26.7% and 46.7%. The point tracker is the largest error source, followed by keypoint proposal and the VLM; the optimizer contributes least. — [arXiv 2409.01652](https://arxiv.org/html/2409.01652v2)
- **RoboPoint** (open VLM instruction-tuned from Vicuna-v1.5-13B on synthetic + real spatial-affordance data): beats GPT-4o and PIVOT by 21.8% on spatial-affordance accuracy and by 30.5% on downstream task success. — [arXiv 2406.10721](https://arxiv.org/html/2406.10721v1); [project page](https://robopoint.github.io)
- **MolmoAct** (fully open action-reasoning model, 7B; SigLIP2 + Qwen2.5-7B backbone): 72.1% out-of-distribution success in SimplerEnv simulation, 86.6% LIBERO average with parameter-efficient fine-tuning, and 70.5% zero-shot on SimplerEnv Visual Matching (reported above pi0 and GR00T N1.5). — [Ai2 blog](https://allenai.org/blog/MolmoAct); [arXiv 2508.07917](https://arxiv.org/html/2508.07917v4)
- **MolmoAct2 authors' caveat:** zero-shot performance "remains brittle", and success on realistic tasks stays limited even after task-specific fine-tuning. — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- **Pointing benchmarks:** models explicitly trained for grounding (RoboRefer, Qwen2.5-VL, Molmo) consistently outperform general-purpose VLMs on language-guided pointing. — [PointArena arXiv 2505.09990](https://arxiv.org/html/2505.09990v1); [Point-It-Out arXiv 2509.25794](https://arxiv.org/html/2509.25794v1)
- **MolmoBot** (March 2026, built on Molmo2 and trained on simulated data): reports zero-shot sim-to-real transfer to unseen objects and environments and claims to beat pi0.5 in its real-world evaluations. — [arXiv 2603.28069](https://arxiv.org/html/2603.28069)

### Inferences
- Of these, only the pointing and grounding models (Molmo-7B, Qwen2.5-VL-7B / Qwen3-VL, RoboPoint-13B) are realistic on an M2 16GB, quantized to 4-bit. ReKep and VoxPoser style code or cost generation needs a strong code-writing VLM; small local VLMs will degrade the "Auto" numbers further, and these methods also need RGB-D plus a point tracker.
- For pick-and-place, the "VLM points at target pixel → depth → 3D → IK" pattern (Gemini Robotics-ER-style pointing) captures most of the benefit at low cost. It also handles spatial phrases ("the cup left of the plate") that pure detectors miss.

### Gaps
- No MOKA, CoPa, OmniManip or PIVOT real-robot numbers were fetched this session. They are known zero-shot frontier-VLM methods, but their figures are not verified here.
- Gemini Robotics-ER pointing accuracy was not fetched, and in any case it is a cloud model, not local.
- No study ran ReKep or VoxPoser with a small open VLM.

## Q4. Hybrid systems: VLM planner + VLA low-level skills (Hi Robot, pi0.5, RT-H), or a VLM picks the target and a classical controller executes

### Takeaway
Hierarchy helps. Hi Robot (a PaliGemma-3B high-level policy over a pi0 low-level policy) follows instructions over 40% more accurately than a GPT-4o high-level planner. It still needs robot demonstrations for the low-level policy plus synthetic language data, and was run on an RTX 4090. For a no-data hobbyist, the cheaper hybrid is a VLM or LLM choosing targets and parameters, with a classical IK controller executing.

### Cited Findings
- **Hi Robot:** both levels start from PaliGemma-3B. The high-level policy is trained on human-labeled skill segments plus synthetic prompts and responses generated by a large VLM (about 2 h on 8×H100). Low level is pi0 with a flow-matching action expert. It averages over 40% higher instruction accuracy than GPT-4o as the high-level planner (per-method numbers only in a figure). Latency on an RTX 4090: low-level 73 ms per step; high-level prefill 47 ms and decode 13.2 ms per step. That supports about 10 Hz control, or about 50 Hz with action chunking. The high level reruns every second or when the user interjects. — [arXiv 2502.19417](https://arxiv.org/html/2502.19417v2)
- **URAI:** agents that decide between tool calls (56%) beat pre-written programs using the same tools (24%), which supports closed-loop hybrid execution over open-loop code generation. — [arXiv 2609.39018](https://arxiv.org/abs/2609.39018)

### Inferences
- A practical hybrid on SO-101: a local LLM parses the command into skill calls; Molmo or Qwen-VL (or Grounding DINO + SAM2) grounds the object and target; scripted top-down grasp, IK and placement do the motion; a verification step re-detects and retries. Optionally, swap in a small VLA (SmolVLA) only for skills that geometry handles badly, trained on about 50 demos for that skill.
- pi0.5's high-level/low-level co-training and RT-H's language-motion hierarchy are not runnable on an M2 without heavy compromises. Treat them as a design pattern, not a deployable option.

### Gaps
- RT-H and pi0.5 hierarchical numbers were not fetched this session.

## Q5. Head-to-head: modular pipelines vs end-to-end VLAs (generalization, reliability, data needs, explainability)

### Takeaway
No controlled head-to-head on the same SO-101 tasks was found. Indirect evidence: VLAs fine-tuned with 50-100 demos per task reach about 33-78% on SO-100/101, with steep drops out of distribution (SmolVLA 90% → 50%). Training-free modular systems reach about 58-82% on open-vocabulary pick-place with zero robot data, and their failures can be traced to a specific module.

### Cited Findings
- **SmolVLA paper (0.45B):** with 50 demos per dataset, real-world SO-100 success was SmolVLA 78.3% average (pick-place 75, stacking 90, sorting 70), pi0 (3.5B) 61.7%, ACT 48.3%. On SO-101 pick-place-Lego, SmolVLA scored 90% in-distribution and 50% out-of-distribution; ACT scored 70% and 40%. LIBERO averages: SmolVLA-0.45B 87.3, pi0 86.0, OpenVLA-7B 76.5. Designed for consumer GPUs or even CPUs, but no Mac/CPU latency is reported. — [arXiv 2506.01844](https://arxiv.org/html/2506.01844v1); [HF blog](https://huggingface.co/blog/smolvla)
- **Independent 2026 SO-101 benchmark** (100 teleop demos per task, 4 tasks, 20 trials each): average success pi0.5 56.25%, Wall-X 51.25%, ACT 33.75%, SmolVLA 32.5%. Selective color sorting, a language-conditioned task, was near 0-10% for every model. Recovery from failure: pi0.5 30.8%, SmolVLA 3.2%. Execution instability (grasp instability, repetition loops) was the dominant failure. — [arXiv 2606.08881](https://arxiv.org/html/2606.08881)
- **Hobbyist report:** about 0% success on a first SO-101 VLA apple pick-place attempt with a 20-episode dataset (anecdotal; model unclear). — [blog](https://justintiensmith.github.io/vla-research/2026/04/10/are-vlas-overhyped-first-results-on-a-real-robot.html)
- **Training-free modular OK-Robot:** 58.5% in cluttered homes and 82% in uncluttered ones, with failures attributable to retrieval, grasping or hardware. — [arXiv 2401.12202](https://arxiv.org/html/2401.12202)
- **ReKep fully automatic:** 44.3% zero-shot on harder multi-stage tasks. — [arXiv 2409.01652](https://arxiv.org/html/2409.01652v2)

### Inferences
- **Generalization:** modular stacks inherit open-vocabulary generalization from internet-scale detectors and VLMs, while small VLAs generalize poorly beyond their demos (OOD drop; near-zero on selective color sorting). For "pick X, put in Y" with new objects, modular should generalize better.
- **Reliability:** VLAs fail through execution instability; modular stacks fail through compounding perception and calibration errors. Modular failures are detectable and retryable.
- **Data:** modular needs zero demos, only camera calibration. VLAs need roughly 50-100 demos per task plus GPU fine-tuning (SmolVLA claims single-GPU training).
- **Explainability:** modular gives inspectable intermediate outputs (boxes, masks, grasp pose, plan). A VLA is opaque.
- **Where VLAs win:** contact-rich, deformable or dynamic skills that geometry cannot script.
- The task suites differ (homes and mobile vs a fixed SO-101 tabletop), so these numbers are not directly comparable.

### Gaps
- No paper was found that runs a modular pipeline and SmolVLA/pi0 on the same SO-101 tasks.

## Q6. Which approach gives reliable results with no robot-specific training data for a hobbyist?

### Takeaway
The best-supported zero-data option is a modular pipeline. A local LLM (7-8B, constrained JSON or BT output) maps the command to `pick(object) / place(target)`. An open-vocabulary detector plus SAM2, or a pointing VLM (Molmo / Qwen-VL), grounds the objects. Depth gives a geometric top-down grasp, and IK executes on the SO-101, inside a verify-and-retry loop. Expect roughly 60-80% on simple tabletop pick-place if calibration is good (extrapolated from OK-Robot; not measured on SO-101). VLAs only become competitive after collecting about 50-100 demos per task.

### Cited Findings
- **Zero-training modular stacks work in the real world:** OK-Robot needed no training and reached 58.5-82%. — [arXiv 2401.12202](https://arxiv.org/abs/2401.12202)
- **Robot-agnostic grasping:** grasp generators transfer zero-shot to unseen grippers and arms (GraspGen-X 79.0%). — [arXiv 2606.00998](https://arxiv.org/pdf/2606.00998)
- **Small models can plan reliably:** small fine-tuned or constrained models produce reliable structured plans (BTGenBot-2 1B, 90-98% in simulation). — [arXiv 2602.01870](https://arxiv.org/html/2602.01870)
- **Formal specs beat direct planning:** formal plan specs (PDDL) beat direct LLM planning on feasibility. — [arXiv 2304.11477](https://arxiv.org/pdf/2304.11477)
- **VLAs need data:** VLAs on SO-101 need 50-100 demos per task and still average 32-56% in an independent benchmark. — [arXiv 2606.08881](https://arxiv.org/html/2606.08881); [arXiv 2506.01844](https://arxiv.org/html/2506.01844v1)

### Inferences
- **Recommended M2 16GB stack.** Each component below is assumed to fit; joint memory use was not measured:
  - LLM: Qwen2.5/3-7B or Llama-3.1-8B, 4-bit, via llama.cpp, MLX or Ollama, with grammar/JSON-constrained skill calls.
  - Grounding: Grounding DINO-tiny, OWLv2 or YOLO-World, plus SAM2-tiny. Add a Molmo-7B or Qwen2.5-VL-7B pointer only for relational phrases.
  - Grasp: top-down grasp from mask + depth.
  - Motion: SO-101 IK, e.g. via ikpy/placo or MoveIt in ROS 2.
  - Loop: re-detect after the grasp and retry on failure.
- **Hybrid upgrade path:** keep the modular front end and add a SmolVLA skill fine-tuned for the hard sub-skill (precise placement, odd objects) once demos exist.
- **Biggest practical risks:** hand-eye calibration and depth quality from cheap cameras (RGB-only setups would need monocular depth or a fixed table plane), SO-101 reach and backlash, and ambiguous grounding.

### Gaps
- No measured success rate exists for this exact pipeline on SO-101.
- No M2 latency or memory benchmark was found for running a 7B LLM, a VLM and SAM2 together.
