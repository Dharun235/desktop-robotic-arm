# Compressing small VLAs (SmolVLA 450M, pi0/pi0.5) for on-device inference on a Mac M2 16GB or a Raspberry Pi 5

Research notes as of 2026-12-05. Every claim has a source. Results come from different models, GPUs and benchmarks, so they are not directly comparable. Some numbers below came from search summaries or abstract pages rather than full paper tables; those are marked "(abstract/summary)".

## 1. Post-training quantization (PTQ) for VLAs: which methods work and which parts are sensitive

### Takeaway
4-bit weight-only (W4A16) or W8 on the VLM backbone is close to lossless on LIBERO. The action head / flow-matching expert and the projector are the most sensitive parts, so most papers leave them in 16-bit. Two caveats matter for a small robot. First, a fair 180k-episode closed-loop benchmark (LoopQ) found plain RTN/AWQ/GPTQ match or beat VLA-specific PTQ methods. Second, 4-bit quantization often makes batch-1 inference *slower* unless the runtime has good low-bit kernels. Quantization reliably saves memory; it does not reliably save time.

### Cited Findings
- **QVLA (ICLR 2026, arXiv 2602.03782).** Channel-wise mixed precision: each output channel gets {0, 2, 4, 8, 16} bits, where 0 bits prunes the channel. A channel's sensitivity is measured by how much the *final action output* changes when that channel alone is quantized. Activations use a uniform 8 bits. — [HF Papers: QVLA](https://huggingface.co/papers/2602.03782)
  - Sensitivity ranking: the projector and action head are the most sensitive and stay BF16 in the main experiments. The language module is more fragile than the vision encoder, which is the most robust. Channels inside one layer also vary widely. — [QVLA](https://huggingface.co/papers/2602.03782)
  - OpenVLA-OFT on LIBERO:
    - W4A4: 96.0% vs 97.1% FP (−1.1 points); 4.5 GB vs 15.4 GB; 1.49× speedup.
    - W4A16: 96.7%.
    - Baselines at W4A4: SmoothQuant lost 23.7 points and OmniQuant lost 3.2 points.
    - Hardware: RTX 4090. — [QVLA](https://huggingface.co/papers/2602.03782)
  - OpenVLA on LIBERO, W4A4: 76.0% vs 76.5%; 4.3 GB; 1.47× speedup. — [QVLA](https://huggingface.co/papers/2602.03782)
  - pi0 on a real bimanual robot at W8A16: 1.28× speedup, performance "close to original", deployed on an RTX 4070. — [QVLA](https://huggingface.co/papers/2602.03782)
- **QuantVLA (CVPR 2026, arXiv 2602.20309).** Training-free PTQ. The authors call it the first PTQ method to quantize a DiT (diffusion-transformer) action head. It has three parts: a selective quantization layout, attention temperature matching, and output-head balancing (a per-layer residual calibration).
  - Their explanation of why the DiT head is fragile: quantization-induced scale drift changes the effective softmax temperature and the energy in the residual stream.
  - Reported results: ~70% relative memory saving on the quantized components and 1.22× end-to-end speedup (v2).
  - Code: AIoT-MLSys-Lab/QuantVLA.
  - (abstract/summary) — [arXiv 2602.20309](https://arxiv.org/abs/2602.20309v2); [CVPR page](https://openaccess.thecvf.com/content/CVPR2026/html/Zhang_QuantVLA_Scale-Calibrated_Post-Training_Quantization_for_Vision-Language-Action_Models_CVPR_2026_paper.html)
  - GR00T Pick-and-Can at W4A8: FP16 31/50, SmoothQuant 16/50, QuantVLA 27/50. — [CVPR supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_QuantVLA_Scale-Calibrated_Post-Training_CVPR_2026_supplemental.pdf) (summary)
  - pi0.5 on LIBERO: a QuantVLA row averages 97.6% vs 97.0% for a SmoothQuant variant. I could not confirm which bit setting that row is. — [CVPR supplement](https://openaccess.thecvf.com/content/CVPR2026/supplemental/Zhang_QuantVLA_Scale-Calibrated_Post-Training_CVPR_2026_supplemental.pdf) (summary)
- **LoopQ (arXiv 2611.05093).** A fair closed-loop PTQ benchmark: checkpoint, layers and engine are held fixed, and only the quantization method and kernels change.
  - Scope: RTN, AWQ, GPTQ, ActQuant and QuantVLA on four VLAs (including pi0.5 and OpenVLA-OFT); >180,000 LIBERO / LIBERO-plus episodes; H100, L4 and Jetson AGX Thor. — [arXiv 2611.05093](https://arxiv.org/abs/2611.05093)
  - Accuracy at 4 bits: RTN, AWQ and GPTQ match or exceed ActQuant and QuantVLA. Plain RTN matches the calibrated methods, and plain AWQ matches the success rate QVLA reports for itself. — [LoopQ](https://arxiv.org/abs/2611.05093)
  - Hidden losses: configurations with no significant LIBERO loss still lose 1.5–4.3 points under LIBERO-plus perturbations. — [LoopQ](https://arxiv.org/abs/2611.05093)
  - Speed:
    - At batch 1 on H100, no quantized pi0.5 or OpenVLA-OFT configuration is faster than 16-bit; with library kernels they are 1.06–1.58× *slower*.
    - L4 with int8 kernels gains 4–14%.
    - Thor is slower in every 4-bit configuration.
    - The choice of inference engine alone changes latency by 2.1×. — [LoopQ](https://arxiv.org/abs/2611.05093)
  - Memory: about 2–3× saved for genuinely low-bit models. — [LoopQ](https://arxiv.org/abs/2611.05093)
  - Action expert: in pi0.5 it is 13% of the parameters but 63% of GPU time, and it is kept in 16 bits. The quantized backbone is compute-bound; the action expert is memory-bound. — [LoopQ](https://arxiv.org/abs/2611.05093)
- **VLAQuantBench (arXiv 2609.25376).** Its abstract says that choosing a precision for VLA PTQ has to account for how layer scope, numerical format and calibration interact. The follow-up "Quantize by Doing" (arXiv 2610.38661) cites it for showing that the effect of quantizing one group of layers depends on which other groups are also quantized. I only saw the abstract; full results not retrieved. — [arXiv 2609.25376](https://arxiv.org/pdf/2609.25376); [arXiv 2610.38661](https://arxiv.org/pdf/2610.38661)
- **SQAP-VLA (arXiv 2509.09090).** Training-free W4A4 quantization co-designed with token pruning. The authors say naively combining existing pruning with quantization degrades performance badly. Code: github.com/ecdine/SQAP-VLA.
  - Reported ~1.93× end-to-end speedup over FP16. The LLM backbone speedup is 2.56×, split into 2.09× from W4A4 and 1.21× from pruning.
  - Peak memory 14.3 → 7.6 GB.
  - Up to +4.5% average success (abstract).
  - Note: the speedup and memory figures came from secondary summaries, not checked against the paper. — [arXiv 2509.09090](https://arxiv.org/html/2509.09090v1)
- **Other VLA PTQ work found but not read:**
  - CHASE-VLA: chunk-aware scale estimation for diffusion VLAs. — [Moonlight review](https://www.themoonlight.io/en/review/chase-vla-post-training-quantization-framework-for-vision-language-action-models-with-chunk-aware-scale-estimation)
  - Ω-QVLA: pushes to uniform W4A4. — [arXiv 2605.28803](https://arxiv.org/html/2605.28803)
  - Quantization-conditioned RL to recover low-bit failures. — [roboticscenter.ai](https://www.roboticscenter.ai/research/papers/recovering-low-bit-failures-in-vision-language-action-policies-via-quantization-conditione-2610)
- **SmolVLA-specific evidence.**
  - ONNX INT4 on an Arm CPU (Arm Learning Path):
    - TorchAO quantizes eligible constant Linear weights. Supported MatMul/Gemm ops become `com.microsoft::MatMulNBits`. Dynamic or unsupported matmuls stay float, so it is "weight-only quantization, not an entirely INT4 graph".
    - Latency on a Radxa Orion O6 with ONNX Runtime CPU (median): FP32 3.33 s → INT4 2.06 s (1.61×).
    - Output error: normalized-action MAE 0.153 over 7 channels × 50 steps. No closed-loop success was reported. — [Arm Learning Path: quantize-and-run-int4](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/)
  - ONNX study (arXiv 2609.14146), smolvla_libero on an RTX 2060 6 GB, LIBERO with seed 42, 100 episodes per suite:
    - PyTorch+AMP: Spatial 70%, Object 88%, p99 1181 ms.
    - ONNX "FP16"/"INT8": p99 601 / 532 ms, but Spatial fell to 41% / 40% (Object 89%).
    - A graph audit showed the "FP16" and "INT8" artifacts were *byte-identical FP32 graphs*, so the speedup was not from quantization.
    - The Spatial drop tracked the language-token width: widths 16/24/32 gave 41/75/71% Spatial.
    - Width-24 ONNX reached baseline-comparable Spatial success at about half the latency.
    - TensorRT did not finish within 6 GB. — [arXiv 2609.14146](https://arxiv.org/abs/2609.14146)
  - vla.cpp: its SmolVLA case study links positional-index precision to wrong gripper commands and lost task success. The authors argue fixed-input numerical checks must accompany rollouts. — [arXiv 2606.08094](https://arxiv.org/abs/2606.08094)

### Inferences
- For SmolVLA (~350M VLM + ~100M expert), a safe first step is weight-only INT8 or INT4 (group size 32–64) on the SmolVLM2 text layers, and possibly the vision encoder. Keep these in FP16/BF16: the action expert, the projector/connector, the state and action projections, layer norms, and embeddings. This matches the sensitivity rankings in QVLA and LoopQ. I have not seen this tested on SmolVLA itself.
- Activation quantization (W4A4/W8A8, SmoothQuant) has no evidence of helping on Apple Silicon or ARM CPU at batch 1. The published gains need CUDA low-bit kernels, and SmoothQuant was the worst method at W4A4 in QVLA.
- SmolVLA's flow expert runs 10 times per chunk and is memory-bound (by analogy with pi0.5 in LoopQ). Quantizing its weights could help bandwidth-limited devices such as the Pi 5, but it is the riskiest part for accuracy. Test it last, and only with closed-loop evaluation.
- FP8/NVFP4 are not relevant on an M2 or a Pi 5: there is no hardware FP8 matmul. MLX's mxfp8/nvfp4 modes exist (see section 5), but I found no evidence of speedups on M2.

### Gaps
- No paper found that reports PTQ closed-loop results for SmolVLA specifically, on any benchmark.
- VLAQuantBench full tables not retrieved.
- No found numbers for GPTQ/AWQ on SmolVLM2 (the VLM alone) with robot tasks.
- No layer-norm-specific sensitivity result for VLAs. The general LLM practice of keeping norms in FP is assumed, not verified for VLAs.

## 2. Quantization-aware training, distillation and structural pruning / layer skipping

### Takeaway
QAT with distillation (as in BitVLA) can push the vision encoder to ternary weights. Layer skipping and early exit (DeeR-VLA, MoLe-VLA, EfficientVLA) give 2–6× LLM compute cuts with small success loss, but all were shown on larger VLAs and GPUs. SmolVLA already bakes in layer skipping: it uses half the VLM layers, so a 450M model actually runs about 16 LLM layers. Distillation into a much smaller student (e.g., 158M) is a credible route.

### Cited Findings
- **BitVLA (arXiv 2506.07530).** The first 1-bit (ternary, 1.58-bit) VLA.
  - Method ("distillation-aware training"): the vision encoder is initialized from full precision and then trained to 1.58-bit with the FP encoder as teacher. The loss is the task loss plus γ × layer-wise hidden-state MSE alignment. Only the vision encoder is trainable; the LLM and connector are frozen. The authors say this is data-efficient, needing only billions of tokens. — [arXiv 2506.07530](https://arxiv.org/html/2506.07530v1)
  - Results: comparable to OpenVLA-OFT with 4-bit PTQ on LIBERO, using 29.8% of the memory. — [HF Papers: BitVLA](https://huggingface.co/papers/2506.07530)
  - On edge hardware: vla.cpp's ternary kernel speeds up BitVLA 4.0–4.6× over a CUDA-core baseline on RTX 3060 / AGX Orin, and BitVLA completed 200/200 LIBERO-Object episodes on an 8 GB Jetson Orin Nano. — [arXiv 2606.08094](https://arxiv.org/abs/2606.08094)
- **SmolVLA built-in compression (arXiv 2506.01844):**
  - Uses the first N = L/2 VLM layers (16 LLM layers).
  - Global image only, with pixel-shuffle down to 64 visual tokens per frame; 512×512 input.
  - Action expert hidden size is 0.75× the VLM's, about 100M of 450M parameters.
  - 10 flow steps; chunk n = 50. — [SmolVLA paper](https://arxiv.org/html/2506.01844v1)
  - Layer ablation (LIBERO average, trained from scratch): N=8 → 75.0, 16 → 78.5, 24 → 79.5, 32 → 80.3. Skipping every second layer → 75.5. Using a 256M VLM → 75.8. — [SmolVLA paper](https://arxiv.org/html/2506.01844v1)
  - Expert-width ablation: ×1.0 → 82.3, ×0.75 → 77.5, ×0.5 → 80.3, ×0.25 → 73.8. The table is non-monotonic. — [SmolVLA paper](https://arxiv.org/html/2506.01844v1)
- **EfficientVLA (arXiv 2506.10100).** Training-free: prunes language-module layers, selects a compact and diverse set of visual tokens, and caches features across diffusion steps in the action head. On CogACT: 1.93× speedup, FLOPs cut to 28.9%, −0.6% success on SIMPLER (abstract). — [arXiv 2506.10100](https://arxiv.org/abs/2506.10100)
  - A competitor paper reports EfficientVLA losing notable success in some scenarios, because pruning removes action-relevant information from hidden states. — [SpecPrune-VLA](https://arxiv.org/pdf/2509.05614)
- **DeeR-VLA (NeurIPS 2024).** Dynamic early exit. On CALVIN: LLM compute cut 5.2–6.5× and LLM GPU memory cut 2–6× without losing performance. — [arXiv 2411.02359](https://arxiv.org/abs/2411.02359)
- **MoLe-VLA (arXiv 2503.20384).** A router picks which LLM layers to run, with self-knowledge distillation to recover lost information. Reported +8% mean success on 10 RLBench tasks while reducing compute (the exact compute figure was not retrieved). — [arXiv 2503.20384](https://arxiv.org/html/2503.20384v2)
- **DySL-VLA (arXiv 2602.22896).** Dynamic layer skipping. Reports 3.75× latency reduction vs RoboFlamingo, +2.1% average successful length over DeeR-VLA, and 85.7× fewer trainable parameters than DeeR-VLA (self-reported). — [arXiv 2602.22896](https://arxiv.org/html/2602.22896)
- **Distillation into small students:**
  - VLA-AD (arXiv 2605.16241): an OpenVLA-7B teacher yields a 158M student (44× compression) within 0.27% of the teacher on three LIBERO suites, running at 12.5 Hz on an RTX 4090 (3.28× faster). It also works with a pi0.5-4B teacher. — [arXiv 2605.16241](https://arxiv.org/abs/2605.16241)
  - Refined Policy Distillation (arXiv 2503.05833): distills a VLA into a small expert policy, then refines it with on-policy RL; the student can exceed its teacher. — [arXiv 2503.05833](https://arxiv.org/pdf/2503.05833v2)
  - FastOPD (arXiv 2610.02832): on-policy distillation into lightweight VLAs with few-step denoising (abstract only). — [arXiv 2610.02832](https://arxiv.org/pdf/2610.02832)
  - Depth reduction for pi-style flow VLAs (arXiv 2601.20262) (abstract only). — [arXiv 2601.20262](https://arxiv.org/pdf/2601.20262)

### Inferences
- For SmolVLA, more layer cutting is possible (N = 8 cost about 3.5 LIBERO points vs N = 16 in the from-scratch ablation). It would need fine-tuning, and SmolVLA is already small. The cheaper wins are likely in sections 3–4.
- For pi0 (3B) on a 16 GB M2, distilling into a SmolVLA-sized or ACT/diffusion-policy student on SO-101 task data is the most plausible way to get real-time control. This follows VLA-AD and Refined Policy Distillation; none of these sources tested it on that hardware.

### Gaps
- No QAT result for SmolVLA or for flow-matching experts found.
- MoLe-VLA compute numbers and EfficientVLA layer/token ratios not retrieved.
- No head-to-head of layer skipping on small (<1B) VLAs.

## 3. Visual token pruning and caching

### Takeaway
On OpenVLA-class models (256+ visual tokens per image), training-free token caching and pruning give 1.35–1.9× speedups with 0–3 point success loss on LIBERO. SmolVLA uses only 64 tokens per frame, so the headroom is much smaller. There is a field report that VLA-Cache-style prefix caching did not transfer to flow-matching VLAs.

### Cited Findings
- **VLA-Cache (arXiv 2502.02175).** Reuses tokens of static image patches across frames. Reports 1.63× speedup with a 0.3% drop vs OpenVLA on LIBERO (v2); v1 claimed >1.7×. — [arXiv 2502.02175v2](https://arxiv.org/html/2502.02175v2)
- **SP-VLA (arXiv 2506.12723).** Combines model scheduling with token pruning: 1.35× without accuracy loss, or up to 1.5× with ~3% drop. — [arXiv 2506.12723](https://arxiv.org/pdf/2506.12723)
- **SpecPrune-VLA (arXiv 2509.05614).** Versus OpenVLA-OFT: 1.46× on A800 and 1.57× on RTX 3090, with <0.7% success loss. — [arXiv 2509.05614](https://arxiv.org/pdf/2509.05614)
- **Cross-paper comparison from a competitor (treat with caution).** In Token Expand-Merge's LIBERO table, EfficientVLA averages 88.9% at ~70.6 ms and VLA-Cache 96.9% at ~101.7 ms. — [arXiv 2512.09927](https://arxiv.org/pdf/2512.09927)
- **Stage-aware pruning paper.** At a fixed 32-token budget, it reports SP-VLA at ~1.76–1.91× and EfficientVLA up to 1.93× (from search summary). — [arXiv 2610.05273](https://arxiv.org/pdf/2610.05273)
- **KV-Efficient VLA.** Up to 1.21× speedup and 36% KV-memory reduction. — [arXiv 2509.21354](https://arxiv.org/pdf/2509.21354)
- **Field report (independent notes, not peer reviewed).** Token-level prefix caching (similarity ≥0.92) on a flow-matching VLA was 1.4× faster but "unusable" (0/1 task). The author concluded that VLA-Cache prefix caching does not transfer to flow-matching VLAs. — [vla-lab GitHub notes](https://github.com/lz-googlefycy/vla-lab)
- **Related methods found, not read:**
  - Learned adaptive visual token caching (arXiv 2602.00686). — [alphaXiv](https://www.alphaxiv.org/zh/abs/2602.00686)
  - FlowPAC: flow-guided pruning plus action caching. — [arXiv 2611.28256](https://arxiv.org/pdf/2611.28256)

### Inferences
- For SmolVLA, the lowest-risk visual savings are fewer cameras and a lower input resolution, which the pixel-shuffle step makes partly redundant. Token-level pruning probably has small payoff given 64 tokens per frame. This is untested; the roofline study in section 4 shows cost scales roughly linearly with camera count.

### Gaps
- FastV and SparseVLM numbers on VLAs were not specifically retrieved; they are mostly used as baselines in the papers above.
- No token-pruning results found for SmolVLA or pi0 on real robots.

## 4. Action generation speedups (flow steps, one-step distillation, chunking, async/RTC, cameras)

### Takeaway
The action expert's cost scales linearly with denoising steps. One-step generation via self-distillation matched or beat the 10-step teacher for pi0.5 on LIBERO, but smaller models degrade more with naive one-step Euler. Async inference plus Real-Time Chunking (RTC, both in LeRobot) hides latency rather than reducing it. This is the most practical lever for SmolVLA on SO-101 hardware.

### Cited Findings
- **VLA-Perf roofline study (arXiv 2602.18397), pi0 in BF16:**
  - Jetson Thor: vision 6.06 / VLM 20.30 / action 26.20 ms; E2E 52.6 ms (19 Hz).
  - RTX 4090: E2E 31.1 ms. — [arXiv 2602.18397](https://arxiv.org/html/2602.18397)
  - Going from 10 to 50 steps raises action latency 5× and E2E ~2.15×. Action chunk size barely affects latency. — [arXiv 2602.18397](https://arxiv.org/html/2602.18397)
  - Cameras: 1/2/3 cameras gave 14.7 / 22.5 / 30.4 ms (RTX 4090, 10 steps; 224×224, 256 tokens per image). — [arXiv 2602.18397](https://arxiv.org/html/2602.18397)
  - The action expert is memory-bound; on Thor every component is memory-bound because of LPDDR bandwidth. — [arXiv 2602.18397](https://arxiv.org/html/2602.18397)
- **One-step generation:**
  - SnapFlow (arXiv 2604.05656), progressive self-distillation on pi0.5 (LIBERO): 1-step 98.75% vs 97.75% for the 10-step teacher vs 96.75% for naive 1-step. On the long-horizon suite: 60.0% vs 50.0% for naive. — [arXiv 2604.05656](https://arxiv.org/pdf/2604.05656)
  - Euler-integration study (arXiv 2610.30735): the largest VLAs (pi0.5, X-VLA, LAP) are roughly step-equivalent on short-horizon LIBERO; *smaller models degrade more* with one-step inference. — [arXiv 2610.30735](https://arxiv.org/pdf/2610.30735)
  - High-noise training schedule (arXiv 2606.05737): shifting flow-matching training toward high noise yields strong one-step VLA policies without distillation (pi0.5, LIBERO plus a real robot). — [arXiv 2606.05737](https://arxiv.org/html/2606.05737)
  - Mean-Flow one-step VLA (arXiv 2603.01469): reports speed gains over SmolVLA and Diffusion Policy in real-world tests. — [arXiv 2603.01469](https://arxiv.org/html/2603.01469v1)
- **EfficientVLA** caches intermediate features across diffusion steps (see section 2). — [arXiv 2506.10100](https://arxiv.org/abs/2506.10100)
- **SmolVLA async inference (SO-100, real robot):**
  - Success: sync 78.3% vs async 73.3%.
  - Completion time: 13.75 s vs 9.70 s (~30% faster).
  - Fixed-time test: 9 vs 19 cubes. — [SmolVLA paper](https://arxiv.org/html/2506.01844v1)
- **SmolVLA chunk-size ablation** (LIBERO, from scratch): n=1 → 50.0, 10 → 84.0, 30 → 78.5, 50 → 80.3, 100 → 74.5. — [SmolVLA paper](https://arxiv.org/html/2506.01844v1)
- **Real-Time Chunking (arXiv 2506.07339, NeurIPS 2025).**
  - Treats async chunking as inpainting: freeze the actions that will execute during inference and inpaint the rest. Inference-time only, no retraining. Robust to delays >300 ms. — [arXiv 2506.07339](https://arxiv.org/abs/2506.07339v2)
  - LeRobot support: RTC works for pi0, pi0.5 and SmolVLA. The docs recommend combining async inference (removes waiting) with RTC (smooths chunk transitions). Guidance weight 10.0 is suggested for 10-step flow; `inference_delay` is passed to `predict_action_chunk()` at runtime. — [LeRobot RTC docs](https://huggingface.co/docs/lerobot/en/rtc)
  - Caveat: RTC's gradient-based guidance adds compute; a training-time variant simulates the delay during training instead. — [LeRobot RTC docs](https://huggingface.co/docs/lerobot/en/rtc) and search summary citing a 2026 paper
- **Event-triggered async inference for VLAs.** — [arXiv 2609.22587](https://arxiv.org/pdf/2609.22587) (not read)

### Inferences
- For SmolVLA on M2/Pi 5, a plausible order of levers:
  1. Async inference + RTC, so robot motion never waits on the model.
  2. One camera, and test lower resolution.
  3. Fewer flow steps (10 → 5 → 3), evaluated closed-loop. SmolVLA is small, so it may degrade more than pi0.5 at 1 step.
  4. Cache the VLM prefix KV once per observation and reuse it across all denoising steps.
- On item 4: pi0/SmolVLA-style designs already compute the prefix once. vla.cpp explicitly "reuses observation-dependent computation across solver steps" ([arXiv 2606.08094](https://arxiv.org/abs/2606.08094)). Verify that your runtime does too.

### Gaps
- No published SmolVLA results for step reduction or one-step distillation.
- No measured SmolVLA per-component breakdown (vision / VLM / expert) on CPU or Apple hardware.

## 5. Tooling with commands: what runs on Apple Silicon (MPS/MLX), CPU, and Pi 5 (ARM)

### Takeaway
- **Mac:** MLX is the most promising path. The community SmolVLA port measured 1.85× over PyTorch-MPS at fp32 on an M5 Pro and exposes VLM 8-bit/4-bit options. `mlx.nn.quantize` supports affine 1–8-bit weights with a `class_predicate` to skip the action expert.
- **ARM CPU (including the Pi 5):** ONNX Runtime with MatMulNBits INT4, produced via TorchAO, is a documented SmolVLA path (1.61× on an Arm board). ExecuTorch+XNNPACK with torchao `Int8DynamicActivationIntxWeightConfig` is the PyTorch-native ARM option.
- **VLM-only experiments:** llama.cpp supports SmolVLM2 GGUF, but it does not run the action expert.
- **bitsandbytes:** reportedly gained MPS 4-bit/int8 support in 0.50.0, but it is irrelevant on a Pi.

### Cited Findings
- **MLX.**
  - Signature: `mlx.nn.quantize(model, group_size=None, bits=None, *, mode="affine", quantize_input=False, class_predicate=None)`.
  - `class_predicate(path, module)` returns True/False or a per-layer param dict; by default every Linear and Embedding is quantized. — [MLX nn.quantize docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html)
  - Activation quantization (`quantize_input`) only works for nvfp4/mxfp8 on Linear layers. — [MLX nn.quantize docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.nn.quantize.html)
  - Modes:
    - affine: group size 32/64/128 (default 64), bits 1, 2, 3, 4, 5, 6, 8 (default 4).
    - mxfp4: group 32, 4-bit.
    - mxfp8: group 32, 8-bit.
    - nvfp4: group 16, 4-bit. — [mlx.core.quantize docs](https://ml-explore.github.io/mlx/build/html/python/_autosummary/mlx.core.quantize.html)
  - mlx-smolvla (community, self-reported):
    - Speed: on an M5 Pro at fp32 with a 50-action chunk, median 110.75 ms in MLX vs 204.58 ms in PyTorch-MPS (1.85×). — [HF forum](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
    - Options: the PyPI page shows `predict --quantization vlm-8bit | vlm-4bit`; MLX >=0.32.0,<0.32.3; macOS 14+. — [PyPI mlx-smolvla](https://pypi.org/project/mlx-smolvla/)
    - Validation: strict CPU parity vs PyTorch; Metal is checked only statistically, against offline action MAE. Robot task completion is unvalidated. It serves LeRobot's async-inference gRPC protocol. — [HF forum](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
    - No published latency or accuracy for the 4/8-bit modes.
  - A second port, tokimoa/smolvla-mlx, also exists. — [HF tokimoa/smolvla-mlx](https://huggingface.co/tokimoa/smolvla-mlx)
- **ONNX Runtime on ARM (SmolVLA).**
  - Flow: export to FP32 ONNX and validate vs PyTorch → TorchAO INT4 → MatMulNBits → compare with `CPUExecutionProvider`.
  - Commands as published (scripts come from the Learning Path repo):
    - `python scripts/quantize_onnx_torchao.py --input work/onnx/fp32/model.onnx --output work/onnx/int4/smolvla-int4.onnx`
    - `python scripts/compare_onnx_outputs.py --fp32-model ... --int4-model ... --reference-dir work/onnx/fp32/reference`
  - Result: 3.33 s → 2.06 s on a Radxa Orion O6.
  - Prerequisites listed: Python 3.12, ≥50 GB of disk. — [Arm Learning Path overview](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/); [INT4 step](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/)
  - Pitfall: in arXiv 2609.14146, an ONNX artifact labelled INT8 was really FP32, and the export's language-token width changed task success. Audit the graph after export. — [arXiv 2609.14146](https://arxiv.org/abs/2609.14146)
- **torchao / ExecuTorch on ARM.**
  - `Int8DynamicActivationIntxWeightConfig`: int8 per-token dynamic activations with intx weights (1–8 bits), groupwise or channelwise.
  - Packing: `intx_packing_format="unpacked_to_int8"` (the default) is meant for ExecuTorch export; `"opaque_torchao_auto"` is optimized for CPU. — [torchao API](https://docs.pytorch.org/ao/stable/api_reference/generated/torchao.quantization.Int8DynamicActivationIntxWeightConfig.html)
  - The ExecuTorch XNNPACK backend accepts torchao `quantize_`. Because `quantize_` is not backend-aware, you must pick a CPU/XNNPACK-compatible config; the docs' example uses this config with `weight_dtype=torch.int4` and PerGroup granularity. — [ExecuTorch XNNPACK docs](https://docs.pytorch.org/executorch/1.0/_sources/backends-xnnpack.md.txt)
  - The torchao ARM kernels are experimental and need an ARM CPU, e.g. an Apple-silicon Mac. — [torchao inference docs](https://docs.pytorch.org/ao/0.16/_sources/workflows/inference.md.txt)
- **llama.cpp.**
  - SmolVLM2 is supported via `llama-mtmd-cli` / `llama-server` (PR #13050). Pre-quantized repos: ggml-org/SmolVLM2-2.2B-Instruct-GGUF, -500M-Video-Instruct-GGUF and -256M-Video-Instruct-GGUF.
  - Usage: `llama-mtmd-cli -hf ggml-org/SmolVLM2-500M-Video-Instruct-GGUF`, or locally `llama-mtmd-cli -m model.gguf --mmproj mmproj.gguf --image img.jpg`. — [llama.cpp multimodal docs](https://github.com/ggml-org/llama.cpp/blob/master/docs/multimodal.md); [HF SmolVLM2 GGUF](https://huggingface.co/ggml-org/SmolVLM2-2.2B-Instruct-GGUF)
- **vla.cpp.** A C++ runtime for 11 VLAs, including SmolVLA and BitVLA, with no PyTorch dependency. Profiled on NVIDIA, Apple and Intel; no Raspberry Pi results. — [arXiv 2606.08094](https://arxiv.org/abs/2606.08094); [GitHub VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp)
- **bitsandbytes.**
  - The 0.50.0 release notes (seen via a SourceForge mirror, dated 2026-07-25) say the MPS backend now runs all 4-bit and LLM.int8() configurations with Metal kernels. Confirm on the official GitHub release. — [SourceForge mirror](https://sourceforge.net/projects/bitsandbytes.mirror/files/0.50.0/)
  - A third-party `mps-bitsandbytes` package also exists. — [PyPI](https://pypi.org/project/mps-bitsandbytes/)
- **Other edge numbers.**
  - SmolVLA median latency 353–457 ms on a Jetson Orin Nano (via vla.cpp, per search summary). — [arXiv 2606.08094](https://arxiv.org/pdf/2606.08094)
  - LiteVLA (a different model) on a Raspberry Pi 4 CPU: ~11.1 s per query. — [arXiv 2511.05642](https://arxiv.org/pdf/2511.05642v1)

### Inferences
- **Untested MLX recipe for SmolVLA** (based on the documented `class_predicate` API, not run): quantize only the VLM text and vision Linear layers and skip the expert, e.g.
  `nn.quantize(model, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear) and "expert" not in p and "proj" not in p)`.
  Module path names depend on the port.
- **Pi 5:** the only SmolVLA ARM-CPU number is 2.06 s per chunk at INT4 on a Radxa Orion O6, a more powerful Arm board than the Pi 5's 4-core Cortex-A76. Expect the Pi 5 to be slower; this is not measured. With a 50-action chunk and async + RTC, that could still be usable for slow pick-and-place, but closed-loop success is unverified. Offloading inference from the Pi to the Mac over LeRobot async gRPC is likely more practical. VLA-Perf likewise found server-side inference usually beats on-device.
- **PyTorch MPS:** no evidence found of int4/int8 speedups for VLAs on MPS. MLX is the better-supported quantized path on a Mac.
- **CoreML tools:** no SmolVLA/pi0 CoreML conversion results found. OpenVINO NNCF only targets Intel hardware, so it is not relevant to the M2 or the Pi 5.

### Gaps
- No measured SmolVLA latency on an M2 (any precision) or on a Pi 5.
- No CoreML/ANE or ExecuTorch SmolVLA conversion reports found.
- The ONNX export command and which submodules the Arm path exports were not retrieved (they are on the Learning Path "convert-and-validate-onnx" page).
- llama.cpp covers the SmolVLM2 backbone only. SmolVLA's VLM is a truncated, fine-tuned SmolVLM2 with an action expert, so a stock GGUF cannot be used as the policy.

## 6. How to evaluate a compressed policy

### Takeaway
Use closed-loop success on fixed seeds with enough episodes, plus perturbation suites, latency (p50/p99) and peak memory. Action MSE/MAE and "no LIBERO drop" claims both hid real failures in the studies found. Also audit the exported artifact itself.

### Cited Findings
- LoopQ's protocol: hold checkpoint, layers and engine fixed and vary only the quant method and kernels. It used >180k episodes. Configurations with no significant LIBERO loss lost 1.5–4.3 points on paired LIBERO-plus perturbations. The engine alone changed latency 2.1×. — [arXiv 2611.05093](https://arxiv.org/abs/2611.05093)
- arXiv 2609.14146:
  - Setup: fixed seed 42, 100 episodes per suite plus a 300-episode paired rollout, Wilson intervals and a chi-squared test.
  - It recommends reporting latency, artifact inspection, interface constraints and closed-loop success together. Its own faster ONNX variant silently lost ~30 points on LIBERO-Spatial. — [arXiv 2609.14146](https://arxiv.org/abs/2609.14146)
- vla.cpp: fixed-input numerical checks should accompany rollouts. A positional-index precision bug changed gripper commands and task success in SmolVLA. — [arXiv 2606.08094](https://arxiv.org/abs/2606.08094)
- The Arm INT4 tutorial reports only action MAE (0.153), not success. mlx-smolvla validates via offline action MAE and states robot task completion is unvalidated. Both are examples of proxy-only validation. — [Arm](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/); [HF forum](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
- Speed claims need care: LoopQ found 4-bit slower at batch 1 on several devices, so measure on the target device and engine rather than relying on paper speedups. — [arXiv 2611.05093](https://arxiv.org/abs/2611.05093)

### Inferences
- A practical protocol for SO-101:
  1. LIBERO (or a sim task matching the SO-101 setup) with the same seeds and ≥100 episodes per configuration; report success with confidence intervals.
  2. A perturbation set (LIBERO-plus style: lighting, distractors, camera shift).
  3. On the target device, chunk latency p50/p99 per component (vision / VLM prefill / expert × steps) and peak RSS.
  4. Fixed-input parity checks vs FP32 on recorded SO-101 frames, including gripper channel error specifically.
  5. A real-robot A/B with a fixed trial count.

### Gaps
- No found study quantifying the correlation between action MSE and closed-loop success for compressed VLAs. The evidence is anecdotal: the cases above where proxies passed and success failed.
