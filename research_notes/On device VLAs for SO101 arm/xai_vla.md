# Explainable AI and Interpretability for VLA Robot Policies (SmolVLA / SO-101 / MuJoCo context)

Scope note: Research run on 2026-12-05 with about 16 search/fetch calls. Most primary sources were opened directly (arXiv abstract/HTML, GitHub, HF blog). Items marked "secondary" come from search-result summaries or blogs and were not checked against the original paper. Several 2026 papers were found only via abstracts. Their full compute appendices were not read.

## 1. Attention-based explanations (attention maps / rollout over image patches and language tokens)

### Takeaway
Attention maps are the cheapest explanation, since they come free with the forward pass, and the only one with ready LeRobot tooling. That tooling covers ACT, not SmolVLA. For SmolVLA, community attempts found noisy maps that do not focus clearly on image tokens. The one VLA-specific faithfulness comparison found raw attention clearly less faithful than interventional masking (on pi0.5). Treat attention heatmaps as a rough "where it looked" hint, not a causal explanation.

### Cited Findings
- **physical-AI-attention-mapper** (Ville Kuosmanen), `pip install physical-ai-interpretability`, built on LeRobot. It explicitly supports only ACT via an `ACTPolicyWithAttention` plugin. The author says pi0 and SmolVLA support is wanted "at some point", so it is not available yet. Modes: post-hoc (run a policy over recorded dataset episodes, no robot needed) and test-time plugin. It also ships SAE feature extraction, a Gradio feature-labeling UI and an SAE-based OOD detector. The README warns the SAE script was tested only on the author's LeRobot fork. For consumer GPUs such as the RTX 4090, it suggests training a smaller ACT (`dim_model` 124) for feature extraction — [GitHub](https://github.com/villekuosmanen/physical-AI-attention-mapper)
- **SmolVLA attention blog** (HF community, "Beegbrain", June 2025). Logged attention from SmolVLA's action-expert cross-attention layers (noisy action tokens attending to image+text+state embeddings) and also self-attention layers, on curated pretraining-dataset demos. Finding: "unlike ACT", SmolVLA does not appear to focus strongly on image tokens. Maps were noisy and inconclusive, and the author calls the work experimental. No code was released, and a commenter's code request got no reply — [HF blog](https://huggingface.co/blog/Beegbrain/smolvla-attention)
- SmolVLA paper and LeRobot code location (SmolVLA lives in the huggingface/lerobot repo) — [arXiv 2506.01844](https://arxiv.org/html/2506.01844v1)
- **Faithfulness evidence (VLA-specific), Embodied Interpretability (ICML 2026).** On pi0.5 fine-tuned on AGNOSTOS, Pearson correlation between saliency change and action-MSE change under perturbation: ISS (interventional masking) 0.78 / 0.64 / 0.72 (texture / geometric / patch). Raw attention score (ATT): 0.64 / 0.49 / 0.56. Token norm: 0.47 / 0.33 / 0.40. Attention is moderately faithful but clearly worse than causal masking. Attention rollout, Grad-CAM and IG were not compared — [arXiv HTML 2605.00321v2](https://arxiv.org/html/2605.00321v2); [ICML poster](https://icml.cc/virtual/2026/poster/63997)
- "Visual context dominates action generation across all six architectures" (pi0.5, OpenVLA-OFT, X-VLA, SmolVLA, GR00T N1.5, ACT). Language matters mainly when the scene is ambiguous. pi0.5 completed the task 96.7% of the time even with counterfactual "do not" prompts. This implies that language-token attention can look meaningful while having little effect on behavior — [arXiv 2603.19233](https://arxiv.org/html/2603.19233)
- GuidedAttention (2026) builds an explicit, correctable visual-attention representation between perception and a CNN diffusion policy, making attention interpretable by design rather than post-hoc — [arXiv 2607.21049](https://arxiv.org/pdf/2607.21049)
- Background on attention-explanation reliability. Attention weights are not reliably explanations ([Jain & Wallace 2019, arXiv 1902.10186](https://arxiv.org/abs/1902.10186)). Attention rollout was proposed to aggregate attention across layers ([Abnar & Zuidema 2020, arXiv 2005.00928](https://arxiv.org/abs/2005.00928)). These are NLP and vision results, not robot results. They were cited from prior knowledge and not re-fetched in this session.

### Inferences
- For SmolVLA, the natural hook point is the action expert's cross-attention (action queries attending to VLM KV) and the VLM's self-attention over image patches. Capturing weights adds roughly zero extra forward passes, and only memory for the maps, so it is laptop-feasible. You would need to write forward hooks yourself, perhaps adapting the ACT attention-mapper plugin pattern.
- Because SmolVLA's flow-matching expert runs several denoising steps, attention varies per step. Averaging over steps and layers (rollout-style) is a design choice with no validated recipe for SmolVLA.
- Present attention to non-experts with hedged wording, e.g. "regions the model attended to", and never as "why".

### Gaps
- I found no public, working SmolVLA attention-visualization repo. The HF blog author did not release code.
- I found no study that measures attention-rollout faithfulness specifically on SmolVLA or flow-matching action experts.

## 2. Gradient and perturbation saliency (Grad-CAM, integrated gradients, occlusion/masking) for policies

### Takeaway
Perturbation/masking saliency has the best faithfulness evidence for VLAs (ISS on pi0.5, with code). It is offline-only, though: about 100 masked forward passes, roughly 5 s per timestep on a GPU versus 0.08 s for one inference. Gradient methods (Grad-CAM/IG) have been adapted to robot policies (Octo, older deep policies), but I found no rigorous faithfulness study of them on VLAs. Flow-matching/diffusion action heads complicate gradient attribution.

### Cited Findings
- **ISS (Interventional Significance Score)** estimates the causal influence of visual regions on actions by Monte-Carlo random masking (default N=100 masks, keep-prob 0.3). It is unbiased-estimable. Cost O(⌈T/s⌉·N·C_π). At N=100, about 5.18 s per explained timestep (0.19 Hz) versus 0.079 s per normal inference. The authors say it is too slow for real-time use and suited to offline analysis. Companion metric **NMR (Nuisance Mass Ratio)**, the fraction of attribution on task-irrelevant regions, correlates with task success at r = −0.77. Code: [github.com/robot-future/vla-explain](https://github.com/robot-future/vla-explain). Tested only on pi0.5 — [arXiv 2605.00321](https://arxiv.org/html/2605.00321v2)
- Input-attribution methods built for classifiers (including Deep Taylor Decomposition) must be modified for robot policy networks. Adapted versions showed position inputs mattering more for local manipulation and velocity for global motion — [arXiv 2310.19432](https://arxiv.org/pdf/2310.19432)
- A modified Grad-CAM was used to inspect Octo's focus areas when explaining generalization failures in industrial simulation (journal article, abstract-level only) — [Beyond performance (BIR journal)](https://journal.hep.com.cn/bir/EN/1223295907161035662)
- SADP argues post-hoc explanations "can be decoupled from the real decision process". It proposes diffusion policies that expose their execution stage via subgoal-completion predictions (interpretable by design) — [arXiv 2605.16871](https://arxiv.org/pdf/2605.16871)
- Diffusion policies often memorize training action sequences, which affects how saliency should be interpreted — [arXiv 2505.05787](https://arxiv.org/html/2505.05787v1)
- Saliency-R1 (VLM, not robot) evaluates attention-based saliency with deletion/insertion tests. It is a usable method reference for faithfulness metrics — [arXiv 2604.04500](https://arxiv.org/pdf/2604.04500)

### Inferences
- Laptop budget for SmolVLA (450M). Suppose one SmolVLA chunk inference takes about 0.1-0.5 s on a laptop GPU or Apple silicon (unverified estimate). Then a 100-mask ISS/occlusion map costs about 10-50 s per frame. That is fine as an "explain this moment" button after an episode, not live. Reducing N (e.g., 16-32 coarse masks) or using patch-grid occlusion trades faithfulness for speed.
- Gradient methods (IG, Grad-CAM on the SigLIP vision encoder) need one backward pass, or about 20-50 for IG, through a flow-matching sampler. You must pick a scalar target, e.g. the norm of the first action in the chunk or the gripper action, and differentiate through several denoising steps. That is feasible but not validated in the literature.
- The ISS code is written for pi0.5 (openpi). Porting it to SmolVLA in LeRobot requires only a masking wrapper around `select_action`, since the method is model-agnostic black-box masking.

### Gaps
- I found no paper applying IG or Grad-CAM to SmolVLA or pi0, and no head-to-head faithfulness benchmark of Grad-CAM vs IG vs occlusion vs attention rollout on a VLA.
- I did not verify which VLA models the Octo Grad-CAM paper's code supports, or whether that code is public.

## 3. Built-in reasoning as explanation (ECoT, MolmoAct, pi0.5 subtask text, GR00T System 2)

### Takeaway
Reasoning-producing VLAs give the most user-friendly explanations (text plans, subtask labels, 2D trajectory traces). They do so at a large token or latency cost, and they require a model trained to emit them. SmolVLA emits none of these natively. pi0.5-style subtask text and MolmoAct-style traces are the most digestible formats for non-experts. Reasoning text is not guaranteed to be faithful to the action.

### Cited Findings
- **ECoT** (Embodied Chain-of-Thought): the VLA generates plan, subtask, movement and grounded features (e.g., object bounding boxes, gripper position) before acting — [arXiv 2407.08693](https://arxiv.org/pdf/2407.08693)
- ECoT cost: tokens per step rise from 7 (OpenVLA) to about 350 (ECoT), which significantly lowers control frequency. ECoT reportedly runs at about 3-4 Hz on an RTX 4090 without compilation (secondary). **Fast ECoT** caches and reuses high-level reasoning across steps, parallelizes reasoning modules and decouples them asynchronously, for up to 7.5× lower latency with comparable or better success and no retraining — [Fast ECoT arXiv 2506.07639](https://arxiv.org/html/2506.07639v2). **ECoT-Lite** uses reasoning dropout so the model can skip reasoning at inference — [arXiv 2505.08243](https://arxiv.org/pdf/2505.08243)
- **MolmoAct** (Ai2): reasons in three stages. First depth-perception tokens (from a VQVAE; secondary sources say about 100 tokens for a quantized depth map), then a 2D visual trace (secondary: a 1-5-point end-effector polyline on the image), then actions. Each stage can be decoded and visualized (depth map, trajectory overlay). Users can steer it by editing the trace, which the paper finds more reliable than ambiguous language commands. The "75% success, +33% vs language steering" figures are from a secondary summary and unverified. Code and weights at [github.com/allenai/molmoact](https://github.com/allenai/molmoact) — [arXiv 2508.07917](https://arxiv.org/abs/2508.07917); [Ai2 blog](https://allenai.org/blog/molmoact)
- **MolmoAct2-Think** (May 2026) autoregressively predicts depth tokens only for scene regions that change between timesteps (adaptive depth reasoning), reducing reasoning cost — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- **pi0.5**: at each inference step it first predicts a semantic subtask in text (e.g., "pick up the cutting board"), then the low-level action chunk conditioned on it — [pi0.5 paper PDF](https://physicalintelligence.company/download/pi05.pdf); [arXiv 2504.16054](https://arxiv.org/html/2504.16054v1). Secondary blog claims: the high-level loop runs at about 1 Hz while the 50-action chunks decode via 10 flow steps — [Slow Token, Fast Action](https://atomsfrontier.substack.com/p/slow-token-fast-action)
- **GR00T N1.7** (secondary): a VLM reasoner plus a diffusion transformer. Reportedly it predicts a semantic subtask label, then motor commands conditioned on it. The source gave no rates — [arXiv 2512.06951 (secondary)](https://arxiv.org/html/2512.06951v2). A 2026 attribution/activation-patching study examines language grounding in pi0.5 and GR00T N1.7 — [arXiv 2610.10178](https://arxiv.org/pdf/2610.10178)
- Fast-ThinkAct uses latent (non-text) planning and reports up to 89.3% latency reduction versus ThinkAct-7B. That is a different baseline, not comparable to ECoT figures — [arXiv 2601.09708](https://arxiv.org/pdf/2601.09708v2)

### Inferences
- For a SmolVLA desktop setup, the cheapest "reasoning" explanation is a separate small VLM or LLM planner that emits the subtask text and passes it to SmolVLA as the instruction. This is a hierarchical pi0.5-style split done externally. It runs at about 1 Hz or on subtask boundaries, so explanation cost is amortized.
- GR00T N1 (original) System 2 / System 1 split: from memory, GR00T N1 (arXiv 2503.14734) has System 2 = Eagle VLM at about 10 Hz and System 1 = diffusion transformer at about 120 Hz, with System 2 outputting latent embeddings, not human-readable text. This was not verified in this session, so it is listed here and as a gap.
- Faithfulness caveat: reasoning text can diverge from what the action head does. The finding that pi0.5 ignores "do not" prompts 96.7% of the time ([arXiv 2603.19233](https://arxiv.org/html/2603.19233)) shows the language side and the action side can be decoupled.

### Gaps
- I did not verify official GR00T N1/N1.7 System 2 and System 1 frequencies or whether System 2 emits readable text.
- I found no SmolVLA variant trained with ECoT-style or subtask-text outputs.
- I found no measured faithfulness of ECoT or subtask text against actual actions.

## 4. Mechanistic interpretability, probing, steering and SAEs on VLAs

### Takeaway
This area moved fast in 2025-2026, and it now includes SmolVLA directly. Linear probes and SAEs work, and SAE features can be causally steered. The Action Atlas / action-atlas code covers SmolVLA. For users, the most practical spin-off is SAE-based failure or OOD detection and description. Training SAEs requires collecting rollouts, but SAE inference is cheap.

### Cited Findings
- **Häon, Stocking, Chuang, Tomlin, "Mechanistic Interpretability for Steering VLAs" (CoRL 2025).** Projects FFN activations onto the token-embedding basis to find sparse semantic directions (e.g., speed, direction) causally linked to actions. Uses them for inference-time steering with no fine-tuning or reward. Tested on pi0 and OpenVLA in LIBERO sim and on a real UR5. Project page [vla-mech-interp.github.io](https://vla-mech-interp.github.io/). No code link was on the abstract page — [arXiv 2509.00328](https://arxiv.org/abs/2509.00328); [PMLR](https://proceedings.mlr.press/v305/haon25a.html)
- **"Not All Features Are Created Equal" (Grant et al., ICLR 2026)** covers 6 models, including **SmolVLA (450M)**, pi0.5, OpenVLA-OFT, X-VLA, GR00T N1.5 and ACT, across 394k+ episodes. Linear probes on late layers decode prompt category at >99% even when behavior ignores language. On SmolVLA, action-expert activations decode robot state about 4.5× better than VLM activations (0.58 vs 0.13 oracle ratio). Over 520 SAEs were trained, yielding 79-82+ manipulation concepts. Mean-pooled SAEs broke pi0.5 (81%→3%) and OFT, but SmolVLA was "essentially unaffected". The temporal-contrastive SAE variant hurt all models. Code: [github.com/CWRU-AISM/action-atlas](https://github.com/CWRU-AISM/action-atlas). Interactive explorer: action-atlas.com. Hardware used: 8×A100-80GB, RTX 5090 and 2×RTX 4090 (full GPU-hour figures not read) — [arXiv 2603.19233](https://arxiv.org/html/2603.19233)
- **Swann, McGranahan, Buurmeijer, Kennedy, Schwager (2026)** train SAEs on VLA hidden activations and find motion-primitive and semantic features. Some features generalize across episodes. They propose a metric separating general features from memorization, show that amplifying general features induces matching behavior, and show steering can reach behaviors that prompting cannot. Tested on LIBERO and real DROID hardware. Project and tool "Dr. VLA" at [drvla.github.io](https://drvla.github.io) — [arXiv 2603.19183](https://arxiv.org/abs/2603.19183)
- **Buurmeijer et al. (2026)**, "Observing and Controlling Features in VLA Models" — [arXiv 2603.05487](https://arxiv.org/html/2603.05487) (not opened)
- **Event-Grounded SAEs (NeurIPS 2026)** anchor SAE features to behavioral events. Strongest causal effects were on OpenVLA, and the method transfers to pi0.5's continuous chunks. The authors caution that SAEs are a sparse but imperfect intervention basis — [arXiv 2605.17204](https://arxiv.org/pdf/2605.17204)
- **MIND (Ahmed, Nag, Akash, Begum, 2026)** trains an SAE on a visuomotor policy and links features to position, motion and surroundings. It learns feature dynamics leading to failure and flags deviations at runtime, describing the problem via the top-contributing features. Models and code were not stated in the abstract — [arXiv 2611.10400](https://arxiv.org/pdf/2611.10400)
- **RoboIRS (2026)**: inference-time internal representation steering for generalist policies — [arXiv 2610.04681](https://arxiv.org/pdf/2610.04681). **Robotic Steering (Mitra et al., 2025)** identifies and fine-tunes task-specific attention heads from few-shot demos (secondary, via search summary). **VLA-Trace** is a diagnostic framework tracing representations through VLA adaptation — [arXiv 2605.30117](https://arxiv.org/html/2605.30117)
- physical-AI-attention-mapper also includes an SAE trainer and OOD detector for LeRobot ACT — [GitHub](https://github.com/villekuosmanen/physical-AI-attention-mapper)

### Inferences
- SmolVLA is a good fit for SAE work on a laptop. It is small, and mean-pooled SAEs reportedly do not hurt it, so a cheap pooled SAE per layer is viable. Collecting activations from a few hundred MuJoCo rollouts plus training a small SAE is plausibly a few GPU-hours. That figure is unverified.
- The most user-facing use is runtime monitoring: "the 'grasp-approach' feature dropped while the 'retreat' feature fired, so the arm aborted". This needs human labels for features, e.g. via the Gradio labeling UI in the attention-mapper repo.

### Gaps
- I did not read the action-atlas repo to confirm it runs out of the box with current LeRobot SmolVLA checkpoints.
- I found no GPU-hour or laptop cost figures for SAE training on SmolVLA.
- I could not confirm Dr. VLA's supported models.

## 5. Visual explanations for users (trajectory overlays, target highlighting, chunk previews, failure explanations)

### Takeaway
Previewing the action chunk before execution is the cheapest high-value user explanation for a desktop arm. SmolVLA already outputs a chunk (about 50 steps). Running forward kinematics in MuJoCo and drawing the end-effector path on the camera image costs milliseconds. The research literature supports previews and gating for safety and trust but has little user-study evidence. Separate VLMs (e.g., AHA) can produce natural-language failure explanations after the fact.

### Cited Findings
- Transparency via "an outline of the action trajectory before execution" is one route to trust. Trajectories misaligned with human expectations erode trust. The paper itself focuses on language-based transparency — [Wulff et al., IJCNN 2025 (Hamburg)](https://www.inf.uni-hamburg.de/research/projects/trail/publications/pdfs/2025-04-wulff-ijcnn.pdf)
- **FUTURE-VLA** generates action chunks plus visual previews of their consequences and uses the previews for real-time execution gating — [arXiv 2602.15882](https://arxiv.org/pdf/2602.15882)
- **Action-Sketcher** produces a visual sketch the user can review and modify before acting, "a verifiable contract" between reasoning and control — [arXiv 2601.01618](https://arxiv.org/html/2601.01618)
- **ForeAct** steers a VLA with efficient visual foresight planning — [arXiv 2602.12322](https://arxiv.org/html/2602.12322v1)
- A community ComfyUI "VLA Trajectory Preview" node plots each action dimension over the chunk horizon. It notes this previews predictions, not executed motion — [comfy.icu](https://comfy.icu/node/VLATrajectoryPreview)
- MolmoAct's decoded 2D trace overlays the planned end-effector path on the image and is user-editable — [arXiv 2508.07917](https://arxiv.org/abs/2508.07917)
- **AHA** (ICLR 2025) is an open VLM fine-tuned on FailGen procedurally generated failures. It detects failures and explains them in free-form language, generalizes to real datasets, and its explanations improve reward generation, planning and subtask verification — [arXiv 2410.00371](https://arxiv.org/abs/2410.00371). **FailSafe** covers failure reasoning and recovery for VLAs and describes REFLECT (LLM over hierarchical robot summaries, Robo-Fail dataset) — [arXiv 2510.01642](https://arxiv.org/pdf/2510.01642)
- Patents describe pre-execution AR/overlay displays of planned robot actions with user intervention — [USPTO 10099382](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/10099382); [USPTO 12226920](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12226920)

### Inferences
- Concrete cheap stack for SO-101 + SmolVLA + MuJoCo:
  - (a) Chunk preview: forward kinematics of the predicted joint chunk to an end-effector polyline projected on the camera image, plus a translucent "ghost arm" in MuJoCo. Cost is about free. An optional "confirm before execute" gate fits here.
  - (b) Target highlight: an occlusion/ISS map at low N, or attention, thresholded into a blob over the likely target object. Run it offline or on demand.
  - (c) Failure narration: after an episode, send keyframes, the chunk preview and an SAE/OOD flag to a small VLM (AHA-style) for a one-paragraph explanation.
- Multiple sampled chunks from the flow-matching head (different noise seeds) can be overlaid to show uncertainty. Spread means "unsure". This is an inference, not from a cited paper.

### Gaps
- I found no controlled user study measuring how VLA chunk-preview overlays affect non-expert understanding or trust.
- I did not check whether AHA weights run on a laptop.

## 6. Which have code that works with LeRobot / SmolVLA?

### Takeaway
No turnkey SmolVLA explanation tool was confirmed. The closest options are action-atlas (SmolVLA in its model set; LeRobot compatibility unverified), physical-AI-attention-mapper (LeRobot, ACT only; SmolVLA planned), and vla-explain (ISS, pi0.5, model-agnostic masking so portable). MolmoAct has full code but is a different model. Chunk-preview overlays you build yourself from SmolVLA's output.

### Cited Findings
- physical-AI-attention-mapper: LeRobot-native, ACT only, SmolVLA/pi0 "at some point" — [GitHub](https://github.com/villekuosmanen/physical-AI-attention-mapper)
- action-atlas: SAEs, probes and injection over 6 VLAs including SmolVLA — [GitHub](https://github.com/CWRU-AISM/action-atlas); [arXiv 2603.19233](https://arxiv.org/html/2603.19233)
- vla-explain (ISS/NMR): pi0.5. Masking is black-box, so it is portable — [GitHub](https://github.com/robot-future/vla-explain)
- Dr. VLA: SAE collection, training and steering tool. Models not confirmed — [drvla.github.io](https://drvla.github.io)
- SmolVLA attention blog: no code — [HF blog](https://huggingface.co/blog/Beegbrain/smolvla-attention)
- Häon et al. steering: project page only, pi0/OpenVLA — [vla-mech-interp.github.io](https://vla-mech-interp.github.io/)
- MolmoAct full release — [GitHub](https://github.com/allenai/molmoact)

### Inferences
- Summary table, cost on a laptop running SmolVLA:

| Method | Extra compute per explanation | Live? | Faithfulness evidence | SmolVLA code |
|---|---|---|---|---|
| Action-chunk preview overlay | ~0 (FK + draw) | Yes | Exact (it is the plan) | DIY, trivial |
| Attention maps / rollout | ~0 (hooks) | Yes | Weak to moderate (ATT r≈0.5-0.64) | DIY hooks, adapt ACT mapper |
| Grad-CAM / IG | 1 to ~50 backward passes | Borderline / no | Unverified for VLAs | DIY |
| Occlusion / ISS masking | ~N forward passes (N=100 → ~5 s on GPU for pi0.5) | No (offline) | Best measured (r≈0.64-0.78) | vla-explain, port needed |
| SAE features / OOD flags | Small after training. Training needs rollouts | Yes (inference) | Causal steering shown | action-atlas (SmolVLA listed) |
| Subtask text / ECoT | Hundreds of tokens per step, or an external planner at ~1 Hz | Partly | Not guaranteed | None native to SmolVLA |
| VLM failure narration (AHA-style) | One VLM call per episode | Post-hoc | Not measured vs policy internals | Separate model |

### Gaps
- No repo was confirmed to run against the current LeRobot SmolVLA policy class without modification.
- No laptop latency figures were found for any of these methods on SmolVLA specifically.
