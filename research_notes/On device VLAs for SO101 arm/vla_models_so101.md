# VLA models for low-cost SO-100/SO-101 arms (tabletop pick-and-place, consumer hardware)

Research date: 2026-12-05. Target: SO-101 (6-DoF, LeRobot), 1-3 RGB cameras, Mac M2 16GB (MPS/MLX), optional Raspberry Pi 5, no cloud GPU.
Method note: Firecrawl was rate-limited (shared quota), so the research used WebSearch and WebFetch. Some search summaries came from a search-model digest. Where the underlying page was not fetched directly, the finding is marked "(search digest)".

---

## Q1. Per-model facts: params, architecture (VLM + action head), license, SO-100/101 pretraining

### Takeaway
Only three model families have SO-100/101 data built into pretraining or a released SO-specific checkpoint. **SmolVLA** (450M, Apache-style HF release, pretrained on about 10M frames of community SO-100 data) is the only one small enough for a 16GB Mac without heroics. **MolmoAct2-SO100_101** (about 4B+ VLM plus flow expert, trained on 38k curated SO-100/101 episodes) is the strongest zero-shot SO-arm model reported, but it is far too heavy for an M2. **X-VLA (0.9B)**, **pi0/pi0.5**, **GR00T N1.6/N1.7 (3B)** and others are integrated with LeRobot, but they need your own SO-101 fine-tuning data.

### Cited Findings

**SmolVLA (Hugging Face, June 2025, older than 12 months)**
- About 450M params. The backbone is SmolVLM2 (SigLIP encoder + SmolLM2 decoder, from SmolVLM2-500M-Video-Instruct). The action expert is a flow-matching transformer of about 100M params that alternates cross-attention with causal self-attention. It uses features from only half of the VLM's layers (layer skipping) and 64 visual tokens per frame. — [HF blog](https://huggingface.co/blog/smolvla)
- Pretrained on 487 community LeRobot datasets, about 10M frames at 30 FPS, under 30k episodes, focused on the SO-100 arm. — [HF blog](https://huggingface.co/blog/smolvla)
- The authors claim it can "run on CPU, train on a single consumer GPU, or even a MacBook". — [HF blog](https://huggingface.co/blog/smolvla); press coverage: [TechCrunch](https://techcrunch.com/2025/06/04/hugging-face-says-its-new-robotics-model-is-so-efficient-it-can-run-on-a-macbook)
- The blog does not state a weights license. — [HF blog](https://huggingface.co/blog/smolvla) (gap: check the lerobot/smolvla_base card; LeRobot itself is Apache-2.0)

**pi0 / pi0.5 / pi0-FAST (Physical Intelligence; openpi + LeRobot ports)**
- pi0 is 2.7B params: SigLIP-So400m (0.4B) + Gemma-2B (2.0B) + a 0.3B action expert using flow matching. — [NVIDIA "How Fast Can I Run My VLA?" arXiv 2602.18397](https://arxiv.org/html/2602.18397). Another source calls it 3.3B. — [luxxxlucy blog](https://luxxxlucy.github.io/realtime-vla-mac/). The counts differ by whether embeddings are included.
- Many community pi0.5 SO-101 fine-tunes exist with base `lerobot/pi05_base` (for example Lego sorting, stacking rings, pick-place). Some note that LeRobot must be installed from GitHub main. — [Project-IRA card](https://huggingface.co/Project-IRA/TPSoSe2026_Pi05_LeRobot_SO101_Finetuning_V4_Lego), [pravsels/pi05-so101-stacking-rings](https://huggingface.co/pravsels/pi05-so101-stacking-rings) (search digest)
- No official pi SO-101 base checkpoint was found. MolmoAct2 authors trained their own "pi0-SO100/101" on their curated SO dataset as a baseline. — [MolmoAct2 paper arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- A community conversion of a pi0 SO-101 checkpoint to Apple's Core AI format exists. It reports action parity on Apple Silicon but says the model needs fine-tuning before it is useful. — [kevinqz/Pi0-SO101-CoreAI](https://huggingface.co/kevinqz/Pi0-SO101-CoreAI) (search digest)

**X-VLA (0.9B, Oct 2025)**
- 0.9B params. It uses a soft-prompted transformer with per-embodiment learnable soft prompts and was pretrained on 290K episodes (Droid, Robomind, Agibot; 7 platforms, 5 arm types). Tuning only about 9M params (1%) for a new embodiment approaches pi0. It reports 93% on LIBERO and 54% on Simpler-WidowX. — [arXiv 2510.10274](https://arxiv.org/html/2510.10274v1) (search digest)
- It is native in LeRobot (`policy.type=xvla`, `lerobot[xvla]`), and `lerobot/xvla-base` is the fine-tuning start point. The docs advise not freezing the VLM and using bf16 to avoid OOM. — [LeRobot X-VLA docs](https://huggingface.co/docs/lerobot/xvla)
- There is no official SO-101 checkpoint. Community SO-101 fine-tunes exist (fabono/xvla_so101_black, wsagi/X-VLA-PickOrange, sachinkum0009/so101_xvla_toothbrush) under Apache-2.0, with no reported success rates. — [fabono/xvla_so101_black](https://huggingface.co/fabono/xvla_so101_black), [wsagi/X-VLA-PickOrange](https://huggingface.co/wsagi/X-VLA-PickOrange) (search digest)
- X-VLA scored only 0.05 on Ai2's Cortex AI bimanual eval, versus 0.51 for MolmoAct2. — [Ai2 MolmoAct2 blog](https://allenai.org/blog/molmoact2)

**NVIDIA GR00T N1.5 / N1.6 / N1.7**
- N1.7 is about 3B params, BF16. It is a dual-system VLA: Cosmos-Reason2-2B (Qwen3-VL based) backbone, replacing Eagle, plus a 32-layer diffusion (DiT, flow-matching) action head. Code is Apache-2.0 and weights are under the NVIDIA Open Model License (commercial use allowed). An earlier non-commercial LICENSE file in the HF repo was reportedly replaced. — [Isaac-GR00T README](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/README.md), [NVIDIA forum license thread](https://forums.developer.nvidia.com/t/gr00t-n1-7-license-clarification-model-card-says-commercial-use-but-license-file-in-hf-repo-says-non-commercial/387959), [HF blog N1.7](https://huggingface.co/blog/nvidia/gr00t-n1-7) (search digest)
- N1.6 has SO-101 fine-tune + AGX Orin 64GB deployment guides from Seeed (fruit-from-plate grasping). NVIDIA's official "Sim-to-Real SO-101" course uses N1.6 and notes that post-training "requires several hours on GPU hardware". — [Seeed wiki N1.6](https://wiki.seeedstudio.com/fine_tune_gr00t_n1.6_for_lerobot_so_arm_and_deploy_on_agx_orin/), [NVIDIA course GR00T page](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/10-groot.html)
- Isaac Teleop/Capture docs describe collecting SO-101 sim and real demos in LeRobot format to train a GR00T N1.7 policy. Several steps were marked as in progress. — [IsaacCapture LeRobot/SO-101](https://nvidia.github.io/IsaacCapture/main/integrations/lerobot/index.html)
- GR00T pretraining is not SO-specific. Community SO-101 fine-tunes exist (for example tysyuvraj/groot-n16-so101-pickplace, wsagi/GR00T-N1.7-V2-PickOrange for the LeIsaac sim task). — [tysyuvraj card](https://huggingface.co/tysyuvraj/groot-n16-so101-pickplace), [wsagi card](https://huggingface.co/wsagi/GR00T-N1.7-V2-PickOrange) (search digest)

**MolmoAct2 / MolmoAct2-SO100_101 (Ai2, May 2026)**
- The backbone is Molmo2-ER (Molmo2 on Qwen3-4B + SigLIP2 ViT, further trained on about 3M embodied-reasoning examples). It has a DiT-style flow-matching action expert with the same depth as the VLM (36 layers), conditioned via a per-layer KV-cache bridge. Also released: the OpenFAST tokenizer (2048-token vocab) for discrete mode, and MolmoAct2-Think with depth tokens. — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1), [Ai2 blog](https://allenai.org/blog/molmoact2)
- The total param count is not stated. The VLM alone is about 4B, so total is likely 5B or more (inference, see Inferences).
- The SO100/101 dataset was curated from 1,222 public LeRobot datasets by 377 users: 38,059 episodes, 19.8M frames, about 184 h. Four-stage filtering included a TOPReward quality gate. — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- SO checkpoint: absolute joint-pose actions, 30-step chunks, 30 Hz, camera order randomized per episode. Trained for 100K updates at batch 64 on 32 H100s, about 1,150 GPU-hours. — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1)
- Inference uses `norm_tag="so100_so101_molmoact2"` with continuous or discrete action modes. — (search digest of [HF model card / mixpeek mirror](https://mixpeek.com/model/allenai/MolmoAct2-SO100_101))
- Ai2 says weights, code and full training data are released ("fully open"), but neither the blog nor the paper text names a license. LeRobot integration was added May 28, 2026. — [Ai2 blog](https://allenai.org/blog/molmoact2)
- Community derivatives: an NF4-quantized SO-101 variant (OpenRAL/rskill-molmoact2-so101-nf4) and ukcastle/MolmoAct2-SO101-10L-VTP. — [OpenRAL card](https://huggingface.co/OpenRAL/rskill-molmoact2-so101-nf4), [ukcastle card](https://huggingface.co/ukcastle/MolmoAct2-SO101-10L-VTP) (search digest; contents not verified)

**Galaxea G0 / G0 Plus / G0.5**
- G0 is a 3B dual-system model. G0Tiny_250M_base is listed for edge use. The license is disputed: Apache-2.0 for releases before 2026-01-04 per one source, CC BY-NC-SA 4.0 per a mirror. — [GalaxeaVLA README](https://raw.githubusercontent.com/OpenGalaxea/GalaxeaVLA/13a16a9049aee8f1d799b56fccc0c5832a75fc2f/README.md), [sourcepulse](https://www.sourcepulse.org/projects/31538735) (search digest)
- G0.5 is autoregressive, reportedly initialized from Qwen3.5-2B, with weights released 16 Jun 2026 under the G0.5 Community License (non-commercial) and gated access on HF. G0 Plus (3B, Jan 2026) has a non-commercial license. — [HF OpenGalaxea/G05](https://huggingface.co/OpenGalaxea/G05), [G0.5 PDF](https://opengalaxea.github.io/G05/Galaxea_G0_5.pdf) (search digest)
- SO-100/101 deployment guides are claimed by a third-party summary, not confirmed in the official README. — [sourcepulse](https://www.sourcepulse.org/projects/31538735)

**Evo-1 (Nov 2025)**
- 0.77B total params, built on an InternVL3-1B backbone truncated to 14 layers (search digest), with a cross-modulated diffusion transformer action head. It uses 2.3 GB GPU memory and runs at 16.4 Hz (highest among compared models). — [arXiv 2511.04555](https://arxiv.org/html/2511.04555v2), [Moonlight review](https://www.themoonlight.io/review/evo-1-lightweight-vision-language-action-model-with-preserved-semantic-alignment)
- Not pretrained on robot data at scale; the paper stresses no large robot pretraining (search digest). Its real-world tests used xArm6, not SO-100. A community SO100 conversion exists (kevinqz/EVO1-SO100-CoreAI), and its card says it does NOT certify real-world task success. — [kevinqz/EVO1-SO100-CoreAI](https://huggingface.co/kevinqz/EVO1-SO100-CoreAI)

**VLA-0 (NVIDIA, Oct 2025)**
- Qwen2.5-VL-3B with zero architecture change: actions are emitted as integer text tokens. Code and the LIBERO model are CC BY-NC 4.0. — [arXiv 2510.13054](https://arxiv.org/html/2510.13054v1), [vla0.github.io](https://vla0.github.io)

**VLA-Adapter (Sep 2025, AAAI 2026)**
- Qwen2.5-0.5B backbone with a bridge-attention policy head. The models are MIT-licensed on HF. LIBERO average is 97.3% (97.8 / 99.2 / 97.2 / 95.0). Throughput is 219.2 Hz for 8-step chunks versus 71.4 Hz for OpenVLA-OFT. Training VRAM is 24.7 GB at batch 8 (not inference VRAM). It trains in "8 hours on a single consumer-grade GPU". — [arXiv 2509.09372](https://arxiv.org/html/2509.09372v2), [HF VLA-Adapter/LIBERO-Goal (MIT)](https://huggingface.co/VLA-Adapter/LIBERO-Goal/blob/main/README.md)
- No SO-100/101 pretraining or checkpoint was found.

**NORA / NORA-1.5 (declare-lab)**
- NORA is 3B on Qwen-2.5-VL-3B with FAST tokens. NORA-1.5 adds a flow-matching action expert trained jointly with FAST cross-entropy. Checkpoints cover OXE pretrain, DPO-fractal, and LIBERO. The paper notes the flow expert may underperform in low-data settings. — [NORA arXiv 2504.19854](https://arxiv.org/html/2504.19854v1), [NORA-1.5 arXiv 2511.14659](https://arxiv.org/html/2511.14659v1), [HF declare-lab/nora-1.5](https://huggingface.co/declare-lab/nora-1.5)
- No NORA-small details or SO-101 results were found (see Gaps).

**MiniVLA / EdgeVLA / TinyVLA**
- MiniVLA (Stanford) uses a Qwen2.5-0.5B LLM with OpenVLA's vision encoder, about 1B total. It runs at 12.5 Hz versus 5 Hz for OpenVLA on an L40s. — [Stanford AI blog](https://ai.stanford.edu/blog/minivla)
- EdgeVLA uses Qwen2-0.5B. In its own A100 table, OpenVLA takes 20 ms / 16 GB and EVLA 5 ms / 4 GB. The abstract claims a 7x speedup, which doesn't exactly match the table. — [arXiv 2507.14049](https://arxiv.org/html/2507.14049v1)
- TinyVLA-H: +25.7% success versus OpenVLA, with 5.5x fewer params and 20x lower latency (A6000). — [arXiv 2409.12514](https://www.arxiv.org/pdf/2409.12514)

**OpenVLA / OpenVLA-OFT, RDT**
- OpenVLA is about 7B. Two independent sources measure it at about 16 GB inference memory and 5 Hz. — [EdgeVLA](https://arxiv.org/html/2507.14049v1), [MiniVLA blog](https://ai.stanford.edu/blog/minivla). OpenVLA-OFT runs at 71.4 Hz (8-step chunks) and needs 62 GB training VRAM, per VLA-Adapter's comparison. — [arXiv 2509.09372](https://arxiv.org/html/2509.09372v2)
- RDT: no data gathered this session (see Gaps).

### Inferences
- For an M2 16GB, only sub-1B models are practical in fp16/fp32: SmolVLA (0.45B), Evo-1 (0.77B), X-VLA (0.9B), VLA-Adapter (~0.5B LLM), MiniVLA/EdgeVLA (~0.5-1B). pi0/pi0.5 (~3B, ~5 GB in bf16) will load, but measured Mac rates are about 1 Hz unoptimized (see Q3). GR00T N1.7 (3B) and MolmoAct2 (5B+) are practical only with quantization and are slow.
- MolmoAct2's total is likely 5B+ (4B VLM + a 36-layer action expert). This is not stated by Ai2.

### Gaps
- Exact weights licenses: SmolVLA base (likely Apache-2.0 like LeRobot, not confirmed this session), MolmoAct2 (no license named), pi0/pi0.5 (openpi has its own terms, and the Gemma base carries Gemma terms; not verified this session).
- GR00T N1.5 specifics (Eagle 2.5 backbone, ~3B) were not fetched this session.
- RDT (RDT-1B, 1.2B diffusion transformer, MIT per its repo): not verified this session; no SO-101 evidence found.
- NORA-small: no source found.
- TinyVLA small-variant param counts: not found.
- Newer late-2026 small VLAs beyond those above: surfaced only incidentally (Wall-X used in an SO-101 benchmark; NanoVLA, LiteVLA-Edge). There was no time to profile them.

---

## Q2. Zero-shot vs fine-tuning, demo counts, reported real SO-101 success

### Takeaway
**MolmoAct2-SO100_101 is the only model with a credible zero-shot SO-100 result: 56.7% partial-credit average on 5 pick-place tasks with novel objects. In the same test, zero-shot SmolVLA scored 2.3%.** Everything else needs fine-tuning on your setup. Plan for about 50 episodes (LeRobot's SmolVLA guide: 25 was "not enough") up to 100 per task (used by the VLA-0 and SO-101 benchmark papers). Independent fine-tuned SO-101 numbers are modest: pi0.5 averaged 56%, SmolVLA 32.5% and ACT 34% on harder tasks.

### Cited Findings
- **MolmoAct2-SO100/101 zero-shot, real SO-100** (wrist cam + randomly placed third-person cam, 5 pick-place tasks with novel objects, 15 trials each). Partial credit: 0.25 reach, 0.5 pick, 1.0 place. Averages: MolmoAct2 56.7, pi0-SO100/101 45.3, SmolVLA 2.3. Per task (MolmoAct2 / pi0 / SmolVLA): fork-on-plate 70/30/3.3, stack blocks 20/6.7/5, tissues-in-basket 73.3/20/0, pen-on-notebook 86.7/80/3.3, block-in-box 33.3/90/0. — [arXiv 2605.02881](https://arxiv.org/html/2605.02881v1). These are author-run results with partial credit, not binary success.
- Caveat for an unseen SO-101: a community fine-tune reports the base checkpoint's joint calibration is offset, and that reusing the original normalization stats on a different SO-101 setup can produce bad outputs. Its advice is to regenerate the stats. — [ukcastle/MolmoAct2-SO101-10L-VTP](https://huggingface.co/ukcastle/MolmoAct2-SO101-10L-VTP) (search digest)
- **SmolVLA needs fine-tuning.** LeRobot docs: "SmolVLA is a base model, so fine-tuning on your own data is required". Recommended: about 50 episodes, for example 5 cube positions × 10 episodes. "We tried similar dataset with 25 episodes, and it was not enough." 20k steps take about 4 h on one A100. — [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)
- SmolVLA paper (author-reported, real SO-100): 78.3% average versus pi0 61.7% and ACT 48.3%. Without community pretraining it drops to 51.7%. It generalizes to SO-101 despite no SO-101 pretraining. — [HF blog](https://huggingface.co/blog/smolvla), [arXiv 2506.01844](https://arxiv.org/html/2506.01844v1) (search digest)
- **Independent SO-101 benchmark** (Hiroshima Univ., arXiv 2606.08881, June 2026). Setup: 100 teleop demos per task, 20 real episodes per model-task pair, all fine-tuned, no zero-shot. Averages: pi0.5 56.25%, Wall-X 51.25%, ACT 33.75%, SmolVLA 32.5%. Pen Transfer: SmolVLA 70, pi0.5 95. Color Sorting: 0-10% for all. Recovery rate: pi0.5 30.8%, SmolVLA 3.2%. — [arXiv 2606.08881](https://arxiv.org/html/2606.08881)
- **VLA-0 on SO-100:** 4 tasks (block reorientation, apple push, banana pick-place, cupcake pick-place), 100 demos each. It beats SmolVLA by 12.5 points on average. — [arXiv 2510.13054](https://arxiv.org/html/2510.13054v1), [vla0.github.io](https://vla0.github.io)
- **Evo-1, real xArm6 (not SO):** 78% average versus pi0 73%, OpenVLA-OFT 55%, SmolVLA 50%. — [arXiv 2511.04555](https://arxiv.org/html/2511.04555v2)
- **MolmoAct2 Franka zero-shot:** 87.1% versus pi0.5 45.2%. — [Ai2 blog](https://allenai.org/blog/molmoact2)
- An unverified HF paper-page comment claims SmolVLA 0/68 success in an unknown setup. It conflicts with the paper, so treat it as noise. — [HF papers 2506.01844](https://huggingface.co/papers/2506.01844) (search digest)
- Community SmolVLA/pi0 9-task SO-101 card: comparisons are offline accuracy, not closed-loop success. — [Harrysunshine/so101-smolvla-9task](https://huggingface.co/Harrysunshine/so101-smolvla-9task) (search digest)

### Inferences
- The SmolVLA authors' 78% versus the independent 32.5% gap suggests SmolVLA's reported numbers favor simple cube pick-place. Expect much lower on multi-object or precision tasks.
- For a language-commanded multi-object task, the zero-shot SmolVLA result (2.3%) shows community pretraining alone does not transfer to a new scene. Collect about 50-100 demos per task variant regardless of model.
- MolmoAct2-SO100_101 is the best "try before collecting data" option, but it needs a CUDA GPU in practice.

### Gaps
- No reported SO-101 real success numbers for X-VLA, GR00T N1.6/N1.7 (community cards only), Galaxea G0/G0.5, VLA-Adapter, NORA, MiniVLA, EdgeVLA or Evo-1.
- The ITU 2026 journal study (ACT vs Diffusion vs SmolVLA on SO-101, with intervention rates and inference cost) was found, but its PDF could not be parsed. — [ITU J. Vol7 Issue3 A32](https://www.itu.int/dms_pub/itu-s/opb/jnl/S-JNL-VOL7.ISSUE3-2026-A32-PDF-E.pdf)

---

## Q3. Measured latency and memory on consumer hardware

### Takeaway
**Apple Silicon measurements exist only for SmolVLA (M5 Pro) and pi0 (MacBook Air).** SmolVLA takes about 205 ms per 50-action chunk on PyTorch-MPS and about 111 ms on MLX (fp32, M5 Pro). That is fine with async chunked execution. pi0 runs at 0.81 Hz on PyTorch MPS, rising to 3.57 Hz after CoreML/ANE + async + 4-bit work. **No measured M2 numbers were found.** Measured Raspberry Pi results put a small VLA in the multi-second range (Pi 4: 11.1 s per query). Jetson AGX Orin runs pi0 at about 0.9 s per call.

### Cited Findings
**Apple Silicon**
- SmolVLA, M5 Pro, fp32, 50-action chunk: MLX 110.75 ms median versus PyTorch-MPS 204.58 ms (1.85x). Sustained robot task completion is "unvalidated". Native MLX LoRA training is a research preview. Post dated Sep 5, 2026. — [HF forum mlx-smolvla](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
- Another SmolVLA MLX port: 160 ms (313 actions/s) versus 263 ms for PyTorch MPS. The chip is not stated. — [tokimoa/smolvla-mlx](https://huggingface.co/tokimoa/smolvla-mlx) (search digest)
- An MLX SmolVLA project reports a hardware integration pass on a Hiwonder SO-101 (continuous two-chunk run), with no Hz given. — [mlx-smolvla PyPI](https://pypi.org/project/mlx-smolvla/) (search digest; the page failed to load directly)
- pi0 (3.3B) on a MacBook Air (chip/RAM not stated), April 2026:
  - PyTorch MPS: 1237 ms per cycle (0.81 Hz).
  - CoreML on ANE: 547 ms (1.83 Hz).
  - Token split + async: about 325 ms (3.08 Hz).
  - 4-bit palettization/quantization: 280 ms (3.57 Hz).
  - Estimated theoretical floor: 151 ms (~6.6 Hz).
  - [luxxxlucy blog](https://luxxxlucy.github.io/realtime-vla-mac/)
- A community SmolVLA MPS cross-embodiment checkpoint exists (Twu31/smolvla-cross-embodiment-mps), and a LeRobot GitHub issue about MPS system info. — [Twu31](https://huggingface.co/Twu31/smolvla-cross-embodiment-mps), [lerobot#2374](https://github.com/huggingface/lerobot/issues/2374) (search digest; contents not verified)

**NVIDIA consumer/edge GPUs**
- pi0 on RTX 4090: 102.3 ms / 24 GB card. Jetson Thor: 246 ms. **AGX Orin 64GB: 920.6 ms.** Intel B60 Pro: 306.5 ms. (measured, SJTU, Apr 2026) — [arXiv 2604.24447](https://arxiv.org/html/2604.24447)
- NVIDIA's measured pi0 Triton-optimized latency on RTX 4090: 20.0 ms (1 cam), 27.3 ms (2 cams), 36.8 ms (3 cams), with 10 flow steps and 63-step chunks. Its roofline-predicted pi0 memory is 5.1 GB. — [arXiv 2602.18397](https://arxiv.org/html/2602.18397). The gap from 102 ms shows how much depends on implementation.
- Evo-1: 2.3 GB GPU memory, 16.4 Hz (paper's GPU). — [Moonlight review](https://www.themoonlight.io/review/evo-1-lightweight-vision-language-action-model-with-preserved-semantic-alignment), [arXiv 2511.04555](https://arxiv.org/html/2511.04555v2)
- VLA-0: about 4 Hz on an RTX 5090 with plain PyTorch. — (search digest of [Moonlight review](https://www.themoonlight.io/review/vla-0-building-state-of-the-art-vlas-with-zero-modification))
- MolmoAct2: about 180 ms per action call (base) and 790 ms (Think) on one H100 (LIBERO). — [Ai2 blog](https://allenai.org/blog/molmoact2)
- GR00T N1.6 runs on AGX Orin 64GB for SO-101 fruit picking (no Hz stated). — [Seeed wiki](https://wiki.seeedstudio.com/fine_tune_gr00t_n1.6_for_lerobot_so_arm_and_deploy_on_agx_orin/)
- An unverified HF comment claims SmolVLA runs at 18 ms/step with 0.9 GB VRAM, hardware unknown. — [HF papers 2506.01844](https://huggingface.co/papers/2506.01844) (search digest)
- LiteVLA-Edge: 150.5 ms (~6.6 Hz) on Jetson AGX Orin. — (search digest, [arXiv 2603.03380](https://arxiv.org/html/2603.03380))

**Raspberry Pi**
- LiteVLA on a Raspberry Pi 4 (TurtleBot 4): 11.1 s per query, 0.09 Hz. Its authors note that multi-second Pi latency forces asynchronous, open-loop execution. — (search digest, [arXiv 2603.03380](https://arxiv.org/html/2603.03380))

**Async/RTC**
- SmolVLA async inference: 9.7 s versus 13.75 s task time, and 19 versus 9 cubes in a fixed window, at similar ~78% success. — [HF blog](https://huggingface.co/blog/smolvla)
- LeRobot supports RTC (`--inference.type=rtc`) "when inference is slow, e.g. on low-power hardware". — [LeRobot SmolVLA docs](https://huggingface.co/docs/lerobot/smolvla)

### Inferences
- On an M2 16GB (roughly half an M5 Pro's GPU throughput), SmolVLA via PyTorch-MPS likely takes about 300-500 ms per 50-step chunk. That is extrapolated, not measured. With async/RTC at 30 Hz execution, this is workable because one chunk covers about 1.7 s of motion.
- pi0/pi0.5 on M2 would likely run at or below 1 Hz unoptimized. That is usable only with long chunks + RTC, or the CoreML/ANE path.
- A Raspberry Pi 5 is unsuitable as the policy host for any VLA. Use it only as a robot/camera I/O client to a Mac policy server (LeRobot async inference splits client and server).

### Gaps
- No measured M2 (any RAM) VLA numbers.
- No measured RTX 3060/4060 or Jetson Orin Nano numbers for SmolVLA, X-VLA, GR00T or MolmoAct2. The SJTU paper's SmolVLA/GR00T latency figures are only in a figure.
- No Raspberry Pi 5 VLA measurements.
- Inference VRAM for VLA-Adapter is unverified (a blog cites 9.6 GB at batch 1).

---

## Q4. Sim-to-real with MuJoCo demos for SO-101; benchmarks and SO-101 sim environments

### Takeaway
LIBERO and SimplerEnv are the standard sim benchmarks (X-VLA 93% LIBERO, VLA-Adapter 97.3%, MolmoAct2 97.2-98.1%), but they use Franka/WidowX arms, not SO-101. **For SO-101-specific sim, the most documented path is NVIDIA Isaac Lab (LeIsaac / Isaac Teleop → LeRobot-format datasets → GR00T).** LeRobot's MuJoCo `gym_hil` uses a Franka Panda, not SO-101. Direct sim-to-real transfer of SO-101 policies has been reported to fail without domain randomization or real fine-tuning.

### Cited Findings
- `gym_hil` (LeRobot) is MuJoCo, Gymnasium-compatible, and uses a **Franka Panda** with tasks such as PandaPickCubeGamepad-v0 and PandaPickCubeKeyboard-v0. It is used for HIL-SERL in sim and for recording LeRobotDataset demos. — [LeRobot HIL-SERL sim docs](https://huggingface.co/docs/lerobot/hilserl_sim), [LeRobot IL sim docs](https://huggingface.co/docs/lerobot/il_sim)
- NVIDIA "Train an SO-101 Robot From Sim-to-Real With NVIDIA Isaac" course covers vial pick-place into a rack. It includes calibration, domain randomization, sim teleop, data collection, Cosmos augmentation, actuator-gap estimation, and real tests. — [NVIDIA course](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/)
- Isaac Teleop/Capture records SO-101 demos with an XR controller or the SO-101 leader in both sim and real, saving LeRobot-format data. Several steps were in progress. — [IsaacCapture](https://nvidia.github.io/IsaacCapture/main/integrations/lerobot/index.html)
- HIL-SERL SO-101 sim-to-real (Isaac Sim): direct transfer failed (visual gap, camera mounting). Fine-tuning the sim checkpoint on hardware gave successful picks after about 4 h. Training from scratch on real hardware with tight workspace bounds worked in about 40 min. — [trunc8 project](https://trunc8.github.io/projects/hil-serl-lerobot)
- Community SO-101 sim checkpoints exist: pi0.5 block stacking in sim (drwahl/pi05_so101_block_stack_sim), a SmolVLA "Sim2RealX" pick-place trained on 100 episodes, and LeIsaac SO-101 PickOrange fine-tunes of GR00T N1.6/N1.7 and X-VLA. — [drwahl](https://huggingface.co/drwahl/pi05_so101_block_stack_sim), [Cache-SCA smolVLA Sim2RealX](https://huggingface.co/Cache-SCA/smolVLA_Ours_Sim2RealX_PickandPlace_100epi_50ep), [wsagi GR00T-N1.6-PickOrange](https://huggingface.co/wsagi/GR00T-N1.6-PickOrange) (search digest; success not verified)
- LIBERO/Simpler numbers: X-VLA 93% LIBERO, 54% Simpler-WidowX ([arXiv 2510.10274](https://arxiv.org/html/2510.10274v1)); VLA-Adapter 97.3% LIBERO ([arXiv 2509.09372](https://arxiv.org/html/2509.09372v2)); MolmoAct2 97.2% / 98.1% (Think) LIBERO ([Ai2 blog](https://allenai.org/blog/molmoact2)). SJTU measured a pi0 baseline at only 62.6% LIBERO in its own harness ([arXiv 2604.24447](https://arxiv.org/html/2604.24447)). LIBERO scores are harness-sensitive.

### Inferences
- A MuJoCo SO-101 demo pipeline is feasible (MuJoCo Menagerie has SO-ARM100/101 MJCF models; not verified this session), but there is no turnkey LeRobot SO-101 MuJoCo pick-place env. Expect to write a scripted IK demo generator and add domain randomization. Plan on co-training with about 20-50 real demos, since reports show zero-shot sim→real fails.
- Isaac Lab needs an NVIDIA GPU, which rules it out on the Mac. MuJoCo (with MJX/CPU) runs natively on Apple Silicon.

### Gaps
- No search results confirmed ManiSkill SO-100 env status or MuJoCo Menagerie SO-101 details. The searches did not surface them.
- No quantitative SO-101 sim-to-real success rates for VLA policies trained on MuJoCo data were found.

---

## Q5. RL for VLAs/policies on cheap arms

### Takeaway
**HIL-SERL in LeRobot is the only RL path with real SO-101 reports, and the only one plausibly runnable on consumer hardware.** It trains a small SAC policy (not a VLA) with human interventions, and works in about 40 min to 4 h on real hardware, though it has rough edges. VLA RL fine-tuning frameworks (RLinf-VLA, SimpleVLA-RL) target OpenVLA/OFT in LIBERO/ManiSkill on multi-GPU servers. pi0.6 RECAP has no official code release; only community reimplementations exist.

### Cited Findings
- HIL-SERL (Luo et al., 2024) is vision-based real-world RL with human interventions. It reports roughly 2x the success of imitation baselines. — [arXiv 2410.21845](https://arxiv.org/html/2410.21845v2)
- LeRobot HIL-SERL: install the `hilserl` extra and use a gamepad/keyboard or leader arm for interventions. It runs distributed SAC (GPU learner + robot actor processes). — [LeRobot hilserl docs mirror](https://huggingface.co/datasets/FAVL/cdataset/blob/main/docs/source/hilserl.mdx), [mintlify mirror](https://www.mintlify.com/huggingface/lerobot/policies/hilserl)
- SO-101 reports (hackathon blogs, early 2026, informal):
  - Real from-scratch pick in about 40 min; sim-pretrained then real fine-tune in about 4 h. — [trunc8](https://trunc8.github.io/projects/hil-serl-lerobot)
  - The action space is end-effector Cartesian, so kinematics need handling. Training was frequently interrupted by camera/robot issues. — [Indraneel Patil blog 2026](https://indraneelpatil.github.io/blog/2026/hil-serl)
- RLinf-VLA (RSS 2026): supports OpenVLA and OpenVLA-OFT with PPO/GRPO in ManiSkill and LIBERO, and offers collocated, disaggregated, and hybrid GPU modes. The simulator competes for GPU memory with training. — [arXiv 2510.06710](https://arxiv.org/html/2510.06710v2)
- SimpleVLA-RL: built on veRL with GRPO. With OpenVLA-OFT it achieves SOTA on LIBERO and beats pi0 on RoboTwin 1.0/2.0. — [arXiv 2509.09674](https://arxiv.org/html/2509.09674v1)
- NORA-1.5 uses world-model and action-based preference rewards (DPO) for post-training. — [arXiv 2511.14659](https://arxiv.org/html/2511.14659v1)
- pi*0.6 / RECAP (RSS 2026): advantage-conditioned policies trained via offline RL plus deployment data and corrections. It roughly doubles throughput and halves failure rate on hard tasks. — [arXiv 2511.14759](https://arxiv.org/abs/2511.14759), [PI blog](https://pi.website/blog/pistar06)
- The official openpi repo has an open issue (#857) asking for RECAP code; it then had only supervised training. Community alternatives: the qrafty-ai/pi-openpi fork (claims RECAP, Jan 2026, self-reported) and exla-ai/openpie-0.6 (self-described open PyTorch pi0.6 + RECAP). — [openpi #857](https://github.com/Physical-Intelligence/openpi/issues/857), [qrafty-ai/pi-openpi](https://github.com/qrafty-ai/pi-openpi), [openpie-0.6](https://huggingface.co/exla-ai/openpie-0.6)

### Inferences
- On a Mac M2 16GB, HIL-SERL's small SAC learner is plausible on MPS/CPU, but this is unverified. The docs assume a CUDA learner. VLA-scale RL (PPO/GRPO over 0.5-7B models with parallel sims) is not feasible on this hardware.
- A practical cheap-arm recipe: (1) fine-tune SmolVLA (or X-VLA) on 50-100 demos; (2) improve with DAgger-style intervention data or RECAP-style advantage-conditioned relabeling, which is offline and supervised-cost; (3) use HIL-SERL for narrow single-skill policies.

### Gaps
- No reports of RL fine-tuning of SmolVLA/X-VLA/pi0 on a real SO-101.
- RLinf/SimpleVLA-RL minimum GPU requirements and SO-101 support were not stated in the sources found.
- No verified HIL-SERL run on Apple Silicon.
