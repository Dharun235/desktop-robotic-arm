# Quantized, Compressed and Edge-Optimized VLA Checkpoints and Runtimes for Consumer Hardware (Mac M2 16GB / Raspberry Pi 5 / SO-101)

Research date: 2026-12-05. Every number below is tagged with the hardware it was measured on. "Chunk" means one policy query that returns an action chunk (SmolVLA/pi0 default is 50 actions). Most numbers are self-reported by authors or maintainers. Only LoopQ (2611.05093) is an independent re-evaluation.

## Key Question 1: Ready runtimes and ports, with measured numbers

### Takeaway
There are now several runtimes you can use today. For a Mac, the main options are mlx-smolvla (SmolVLA, MLX), the tokimoa MLX ports (pi0, GR00T N1.7, SmolVLA), vla.cpp (GGUF/llama.cpp, Metal, 11 VLAs), and CoreML/ANE pi0 experiments. For CPU and Raspberry Pi class Arm boards, the options are vla.simd, ONNX Runtime INT4 (Arm learning path), ExecuTorch INT8 (Arm learning path) and OpenVINO INT8 (Intel, pi0.5). For Jetson, TensorRT is the mature path. Published Apple Silicon numbers are all from M4/M5 chips, not M2. Published Raspberry Pi 5 numbers exist only from vla.simd, and they show SmolVLA is far from real time on a Pi 5 (about 8.2 s per chunk).

### Cited Findings

**mlx-smolvla (PyPI / GitHub, MLX on Apple Silicon)**
- An MLX-native runtime for SmolVLA checkpoint inference. It also serves the LeRobot async-inference gRPC protocol and has preview LoRA fine-tuning. It needs no Torch or Transformers at runtime. The documented workflow is to fine-tune with `lerobot[training,smolvla]==0.6.1` and then load the checkpoint with `SmolVLAMLX.from_pretrained(".../pretrained_model")` — [GitHub daniiarabdiev/mlx-smolvla](https://github.com/daniiarabdiev/mlx-smolvla); [PyPI](https://pypi.org/project/mlx-smolvla/)
- Measured on Apple M5 Pro, fp32, 50-action chunk: median 110.75 ms in MLX vs 204.58 ms in PyTorch-MPS (1.85x). These numbers come from a single machine — [HF forum Show and Tell](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
- Compatibility scan of Hub checkpoints: of 86 candidate repos, 72 have `type == smolvla` configs and 68 pass the mlx-smolvla config parser. One strong mismatch was found (`jackvial/so101_smolvla_pickplaceorangecube_e100`). The thread mentions a normalizer-layout edge case for "step-6" processor files, which a fixed lookup resolves as identity instead of mean_std — [HF forum thread](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
- The thread reports no memory figure, no quantized (int4/int8) mode, and no M1/M2 numbers. It mentions only fp32 — [HF forum thread](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)

**Other MLX ports (community, self-reported)**
- tokimoa/pi0-mlx (pi0 3.3B, bf16): 522 ms per 50-step action chunk in MLX vs 660 ms in PyTorch MPS and 2,395 ms on PyTorch CPU. Peak memory is 8.0 GB. Parity cosine is 0.99993 in bf16 and 1.00000 in fp32. The Mac chip is **not stated**. A "Quantized MLX" file (7.83 GB) is listed with no benchmark. Fine-tuned LeRobot weights of the same architecture work by swapping `model.safetensors`. It needs the gated PaliGemma tokenizer — [HF tokimoa/pi0-mlx](https://huggingface.co/tokimoa/pi0-mlx)
- tokimoa/groot-n1.7-mlx (3.14B): about 420 ms per chunk, 10.4 GB peak, cosine 1.000000 vs PyTorch. It is under the NVIDIA research/eval-only license — [HF tokimoa/groot-n1.7-mlx](https://huggingface.co/tokimoa/groot-n1.7-mlx) (summarized via search, not opened directly)
- tokimoa/smolvla-mlx also exists. No numbers were found — [HF tokimoa/smolvla-mlx](https://huggingface.co/tokimoa/smolvla-mlx)
- A "LeRobot-mlx" project (RobotFlow-Labs) turned up in search, but only through a mirror URL. It is unverified — [search result](https://1clonegithubbyxjn.1934672944.workers.dev/RobotFlow-Labs/LeRobot-mlx)
- No MLX port of OpenVLA was found.

**CoreML / Apple Neural Engine**
- "A VLA on (MacBook) Air" ports pi0 (3.3B) to CoreML/Objective-C. It splits stages across the ANE, GPU and CPU, and the code is public. Cycle time drops from about 1237 ms with PyTorch-MPS (0.81 Hz) to 547 ms with CoreML on the ANE in fp16 (1.83 Hz). Token-parallel plus async scheduling gives about 325 ms (3.08 Hz). Adding 4-bit k-means palettization for vision and prefix, 4-bit linear on the GPU half, and 8-bit per-channel for the action expert gives 280 ms (3.57 Hz). The author estimates a theoretical floor of about 151 ms (6.6 Hz). The MacBook Air chip/RAM, the memory use and LeRobot compatibility are **not stated** — [luxxxlucy blog](https://luxxxlucy.github.io/realtime-vla-mac/)
- Community "CoreAI" conversions of pi0 / pi0.5 exist, including an SO101-specific one (kevinqz/Pi0-SO101-CoreAI, Pi05-Base-CoreAI). They are not endorsed by Apple, and no benchmarks were found — [HF kevinqz/Pi0-SO101-CoreAI](https://huggingface.co/kevinqz/Pi0-SO101-CoreAI); [HF kevinqz/Pi0-CoreAI](https://huggingface.co/kevinqz/Pi0-CoreAI)

**vla.cpp (GGUF / llama.cpp-based C++ runtime)**
- Each model is a single self-contained GGUF file, and inference needs no Python or PyTorch. It ships `vla-cli` and `vla-server` (ZeroMQ). Backends are CPU (x86-64 and ARM), CUDA (including Jetson), ROCm, SYCL, Metal, OpenVINO and Hexagon. Prebuilt macOS arm64 Metal and Linux aarch64 builds are available. The license is Apache-2.0. Supported models are SmolVLA, pi0, pi0.5, GR00T N1.5/1.6/1.7, Evo-1, VLA-Adapter, OpenVLA-OFT, VLA-JEPA and TurboVLA, plus BitVLA on CPU/CUDA. Quantization options are Q8_0/Q4_0 and "FoldQuant" W8A8/W4A4. Ready-made GGUFs are on HF under `vrfai`. A LeRobot fork client, `lerobot-vla-cpp`, handles preprocessing — [GitHub VinRobotics/vla.cpp](https://github.com/VinRobotics/vla.cpp)
- Paper measurements, LIBERO-Object, request P90 latency, Apple **M4** on Metal: SmolVLA 330.6 ms at 1380 MiB RSS (96% success, matching the 96.0 reference). pi0 1123.5 ms / 5530 MiB. pi0.5 1198.2 ms / 5987 MiB. GR00T-N1.5 423.2 ms / 6841 MiB. GR00T-N1.7 385.0 ms / 7442 MiB. OpenVLA-OFT 1719.9 ms / 15457 MiB — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- Same table, RTX 3060: SmolVLA 98.9 ms. Intel Arc iGPU via OpenVINO: SmolVLA 391.6 ms, pi0.5 568.1 ms, GR00T-N1.6 167.3 ms — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- Jetson device study (client time per executed action; successes out of 200). SmolVLA: 28.16 ms (RTX 3060), 65.41 ms (AGX Orin), 141.81 ms (Orin Nano, 2031 MiB RSS, 176/200). GR00T N1.6/N1.7 run out of memory on Orin Nano — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- Server latency vs PyTorch on RTX 3090: SmolVLA 55.8 ms vs 65.9 ms with torch.compile (1.18x). pi0 shows 1.02x. BitVLA shows 1.84x — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- GGUF quantization of GR00T-N1.7 on RTX 3060 buys little speed. BF16 is 6292 MB, 1.00x, 196/200. Q8_0 is 5537 MB, 1.077x, 197/200. Q4_0 is 5135 MB, 1.081x, 190/200. Q4_0 with the vision tower packed is 4556 MB, 1.144x, 195/200. Embeddings, head, norms and the action expert stay in float — [arXiv 2606.08094](https://arxiv.org/html/2606.08094); [GitHub vla.cpp](https://github.com/VinRobotics/vla.cpp)
- The paper reports no Raspberry Pi numbers. It does not say whether LeRobot checkpoints convert directly, although the README documents safetensors-to-GGUF conversion — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- A related project, "Embodied.cpp", is also a portable runtime for heterogeneous robots. It was not examined — [arXiv 2607.02501](https://arxiv.org/pdf/2607.02501)

**vla.simd (SIMD CPU engine; the only source with Raspberry Pi 5 VLA numbers)**
- A CPU engine with NEON/AVX2 micro-kernels and Apple Accelerate. It shows about a 1.4x median speedup over torch.compile across 28 policy/CPU pairs (range 0.83–3.37x) while preserving fp32 fidelity. Max action difference is ≤8.8e-5 — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274); project page https://vla-simd.github.io/
- Action-supply rate at 30 Hz control, fp32, chunk H=50. SmolVLA (450M) gives 73 actions/s on an Apple M4, 42 on an i9-14900HX, 38 on a Ryzen 5 5500, and **6.1 on a Raspberry Pi 5 (median query latency 8.19 s)**. SmolVLA crosses the 30 actions/s threshold on desktop CPUs but not on the Pi 5. The derived M4 SmolVLA chunk time is about 0.68 s (50/73) — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- Other Pi 5 numbers (fp32 nominal, then after a 90 s soak in fp32/int8). ACT (34M, H=100): 0.92 s/query, 109 actions/s, 89.9 / 242 actions/s after the soak. Octo-Small: 0.51 s, but its 4-action window fails the budget. TurboVLA (0.2B): 1.28 s. Their own IMPACT (ACT plus T5-small language, 60M): 1.21 s, 33.5 actions/s in fp32 and 81.2 in int8 after the soak. IMPACT is the only language-conditioned policy meeting 30 actions/s on a Pi 5 — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- W8A8 speedup is uneven. SmolVLA gets 0.71x on the M4 (int8 is slower) and 1.14x on the i9. ACT gets 2.68x on the Pi 5 and IMPACT 2.39x — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- Real-robot result: SmolVLA served by vla.simd on a UR10e reached 60% (12/20) both from an M4 (1177 ms round trip) and from a Ryzen 5 5500 (2343 ms). Transport and serialization add about 0.5–1.0 s over engine latency. IMPACT was run on an **SO-101** through LeRobot's async interface, with servers on the M4, Pi 5 and i5. int8 IMPACT scored 85/95/50% vs fp32 90/85/60% on three tasks (20 trials each) — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)

**SmolVLA ONNX Runtime + INT4 (Arm Learning Path)**
- The path exports SmolVLA to FP32 ONNX, validates it with ONNX Runtime CPUExecutionProvider on Arm Linux (KleidiAI kernels where supported), and then applies TorchAO weight-only INT4 (MatMulNBits). The graph is "not an entirely INT4 graph" — [Arm Learning Path, INT4 step](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/); [path overview](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/)
- Measured on a **Radxa Orion O6** (not a Pi 5): median 3.33 s in FP32 vs 2.06 s in INT4 (1.61x). Normalized output MAE is 0.153. Model size, checkpoint and step count are not stated — [Arm Learning Path](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/)
- A community SmolVLA ONNX export exists, split into nine graphs to fit an 8 GB Jetson Orin Nano — [HF eetmie/smolvla-base-onnx](https://huggingface.co/eetmie/smolvla-base-onnx) (via search summary)

**SmolVLA ExecuTorch + INT8 (Arm Learning Path)**
- ExecuTorch with XNNPACK. TorchAO dynamic per-channel INT8 is applied to `vision_encoder` and `denoise_step`, while `prefix_forward` stays in FP32. Measured on an **NVIDIA DGX Spark CPU** (10x Cortex-X925 plus 10x A725): FP32 is 1443 ms, 1612 MB PTE, MAE 0.00098. INT8 is 721 ms (2.0x), 1023 MB, MAE 0.0108, cosine 0.99938, SQNR 28.9 dB. No Mac or Pi numbers — [Arm Learning Path ExecuTorch](https://learn.arm.com/learning-paths/laptops-and-desktops/smolvla-executorch-conversion/4-quantize-compare/)

**OpenVINO pi0.5 INT8 (Intel Open Edge Platform)**
- Official recipe: `lerobot/pi05_base` (LeRobot format), then ONNX (patching `sample_noise()` to zeros and `sample_time()` to the Beta mean), then OpenVINO IR (optional FP16), then NNCF INT8_ASYM weight compression, then `benchmark_app -d CPU -hint latency`. Versions are openvino 2025.4.0 and nncf 2.19.0. The validation target is MSE <1e-3 vs PyTorch. **The page publishes no latency or memory numbers** — [Intel Open Edge Platform docs](https://docs.openedgeplatform.intel.com/2025.2/edge-ai-suites/robotics-ai-suite/embodied/openvino_optimization.html)
- Intel also has a "Pi0.5 with Real-Time Chunking" OpenVINO sample pipeline — [Intel Robotics AI Suite](https://developer.robotics.intel.com/dev/development-stack/software_references/humanoid/sample_pipelines/pi05_with_rtc/)
- No OpenVINO pi0 (non-0.5) recipe was found on the page.

**TensorRT / Jetson (GR00T)**
- GR00T N1.6 INT8 (PTQ+QAT, covering ViT, LLM and DiT) on a **Jetson AGX Orin**, p50: PyTorch eager 306.5 ms, torch.compile 176.6 ms, TensorRT BF16 115.6 ms, TensorRT INT8 81.3 ms (12.3 FPS, 38 W). On the Bridge benchmark, overall success is 61.07% in FP16 and 61.07% in INT8 — [HF vrfai/GR00T-N1.6-bridge-INT8-Edge](https://huggingface.co/vrfai/GR00T-N1.6-bridge-INT8-Edge)
- GR00T N1.7 on **Jetson Thor**: about 126 ms end-to-end in PyTorch eager and about 105 ms (9.5 Hz) with torch.compile — [Jetson AI Lab](https://www.jetson-ai-lab.com/tutorials/groot_n17_on_thor/) (via search summary)
- A full-weight GR00T N1.7 TensorRT guide for AGX Orin on JetPack 7.2 covers seven TRT engines. The older Orin flow accelerated only the DiT — [Seeed wiki](https://wiki.seeedstudio.com/deploy_full_weight_gr00t_n1.7_tensorrt_jetpack7.2_agx_orin/)
- A Torch-TensorRT tutorial covers GR00T N1.5-3B and says its performance is roughly on par with ONNX-TensorRT. It gives no Orin numbers — [pytorch/TensorRT PR 3887](https://github.com/pytorch/TensorRT/pull/3887/files)
- Seeed has an SO-ARM sim2real VLA chapter (SO-101 relevant) — [Seeed wiki ch.18](https://wiki.seeedstudio.com/robotics/soarm_sim2real_vla_chapter_18/)

**Roofline reference (predicted, not measured)**
- VLA-Perf predicts pi0 end-to-end at 31 ms on an RTX 4090 and 52.6 ms on a Jetson Thor. Validated against real Triton pi0 on an RTX 4090, it reached 73–83% fidelity (real 20–37 ms for 1–3 cameras, 10 flow steps). There is no Apple, CPU or Pi data — [arXiv 2602.18397](https://arxiv.org/html/2602.18397)

### Inferences
- For an **M2 16GB Mac**, the most practical routes are mlx-smolvla (SmolVLA, LeRobot checkpoints, async gRPC) and vla.cpp's Metal build (SmolVLA about 1.4 GB RSS). pi0/pi0.5/GR00T on Metal or MLX need about 5.5–10.4 GB RSS, which fits in 16 GB but leaves little headroom. A base M2 has lower memory bandwidth and fewer GPU cores than the M4/M5 used in every published number. Expect SmolVLA chunk latency somewhat above the M4 figures: about 330 ms in vla.cpp P90 and about 680 ms in the vla.simd CPU path. With 50-action chunks at 30 Hz (about 1.67 s of motion), that is still comfortably real-time with async inference. These are extrapolations, not measurements.
- For a **Raspberry Pi 5**, SmolVLA at about 8.2 s per chunk (vla.simd, the best published CPU engine) cannot keep a 30 Hz SO-101 fed. Practical options are to (a) run the Pi as the robot client and offload inference to the Mac over LeRobot async gRPC, or (b) use a much smaller ACT-style language-conditioned policy such as IMPACT, which runs at about 1.2 s/query with 81 actions/s in int8 on a Pi 5.
- On GPUs and Apple Silicon, weight-only quantization mostly cuts memory, not latency (vla.cpp GGUF Q4: ≤1.14x; vla.simd W8A8 SmolVLA on M4: 0.71x). Real speedups come from runtime and kernel work: MLX (1.85x vs MPS), CoreML/ANE scheduling (4.4x vs MPS for pi0), and TensorRT on Jetson (3.8x).

### Gaps
- No published SmolVLA, pi0 or GR00T numbers on an **M1/M2** Mac (all are M4/M5 or an unstated chip). The tokimoa pi0-mlx and luxxxlucy MacBook Air chips are unspecified.
- No published ONNX Runtime or ExecuTorch SmolVLA numbers on a **Raspberry Pi 5** specifically (the Arm paths used a Radxa Orion O6 and a DGX Spark CPU).
- No **Hailo** (Hailo-8/8L/10H on the Pi 5 AI Kit/HAT) VLA port or benchmark was found. vla.cpp lists Qualcomm Hexagon but not Hailo.
- The Intel OpenVINO pi0.5 INT8 page gives a recipe but no measured latency, memory or accuracy.
- No NVIDIA "TensorRT-LLM VLA" product page with numbers was found. Jetson numbers come from community/HF cards and the Jetson AI Lab.
- mlx-smolvla memory use and quantized modes were not reported.

## Key Question 2: Published quantized / low-bit VLA models and papers with released weights

### Takeaway
BitVLA is the strongest released low-bit VLA. It is ternary/1.58-bit, uses 1.4 GB, scores 96.0% LIBERO average vs 97.1% for FP OpenVLA-OFT, and has public weights. However, it is built on OpenVLA-OFT-style models, not SmolVLA or pi0, and needs custom kernels for its speed. Most other "quantized VLA" papers (QuantVLA, QVLA, HoloQ-VLA) release *simulated* (fake-quant) checkpoints that do not run faster. LoopQ's independent re-evaluation found that plain 4-bit RTN/AWQ/GPTQ matches the VLA-specific methods on LIBERO, cuts pi0.5 peak memory about 2.3x, and gives no speedup on H100/Thor.

### Cited Findings

**BitVLA (1-bit / ternary)**
- 3.0B params. Ternary (1.58-bit) LLM, and its "Quantize-then-Distill" step compresses the SigLIP-L vision encoder to W1.58-A8. Memory is 1.4 GB vs 15.4 GB for OpenVLA-OFT FP (11.0x), 7.7 GB for OFT INT8 and 4.7 GB for OFT INT4 — [arXiv 2506.07530v2](https://arxiv.org/html/2506.07530v2); [arXiv abs](https://arxiv.org/abs/2506.07530)
- LIBERO average: BitVLA 96.0 (Spatial 96.6 / Object 99.0 / Goal 95.4 / Long 92.8). OpenVLA-OFT scores 97.1 in FP, 96.7 in INT8 PTQ and 96.9 in INT4 PTQ — [arXiv 2506.07530v2](https://arxiv.org/html/2506.07530v2)
- Latency on an A100 is 73 ms vs 321 ms for OpenVLA-OFT (4.4x). It uses BitBLAS ternary x INT8 kernels. The paper says it fits a 4 GB RTX 3050 Ti laptop GPU. CPU execution is not addressed — [arXiv 2506.07530v2](https://arxiv.org/html/2506.07530v2); [OpenReview PDF](https://openreview.net/pdf/57cabddab8edea6102a0dca50f5032ae73f1d5c0.pdf)
- Weights: `lxsy/bitvla-bf16`, plus `hongyuw/bitvla-bitsiglipL-224px-bf16` and `hongyuw/bitvla-siglipL-224px-bf16`. Code is at ustcwhy/BitVLA (CoRL 2026 Spotlight) — [GitHub ustcwhy/BitVLA](https://github.com/ustcwhy/BitVLA)
- In vla.cpp, BitVLA ternary packing shrinks the file from 5.6 GiB to 1.34 GiB. Client time per action is 37.85 ms on an RTX 3060, 101 ms on an AGX Orin and 356 ms on an Orin Nano (2199 MiB RSS), all at 200/200 LIBERO-Object successes. vla.cpp supports BitVLA on CPU and CUDA only (Metal is planned) — [arXiv 2606.08094](https://arxiv.org/html/2606.08094); [GitHub vla.cpp](https://github.com/VinRobotics/vla.cpp)

**QuantVLA (W4A8 PTQ, scale-calibrated)**
- The authors claim it exceeds FP success on LIBERO, with about 70% relative memory savings on the quantized components and a 1.22x end-to-end speedup — [HF paper 2602.20309](https://huggingface.co/papers/2602.20309); [arXiv 2602.20309v3](https://arxiv.org/html/2602.20309v3)
- LoopQ found QuantVLA code released for GR00T only, with the 1.22x appearing only in the repo. The checkpoint is simulated quantization: about 1.9x *slower* and about 1.7x more memory than FP. GR00T N1.5 LIBERO is 93.0 in FP vs 92.8 with QuantVLA, but on LIBERO-plus QuantVLA loses 4.2 points while generic W4 methods stay within 0.6 — [LoopQ arXiv 2611.05093](https://arxiv.org/html/2611.05093)

**QVLA (action-sensitivity per-channel mixed bits)**
- It reports 92.5% for AWQ (QVLA's comparison) on OpenVLA-OFT. LoopQ says QVLA's checkpoints are simulated, its released code needed fixes for OpenVLA-OFT, and its proxy differs from the paper's — [LoopQ arXiv 2611.05093](https://arxiv.org/html/2611.05093)

**LoopQ independent evaluation (pi0.5, GR00T N1.5, UniVLA, OpenVLA-OFT)**
- pi0.5 LIBERO: FP16 96.5. RTN Q8 96.7, RTN Q4 96.9, AWQ W4 97.0, GPTQ W4 97.1. ActQuant 3 bpw 94.5. RTN Q3_K 95.7. On LIBERO-plus (FP16 86.6), RTN/AWQ/GPTQ stay within ±1.1, while 3-bit loses about 5 points — [arXiv 2611.05093](https://arxiv.org/html/2611.05093)
- pi0.5 at 4 bits: file shrinks from 6.71 GB to 2.40–2.70 GB, and peak memory from 7.04 GiB to about 3.0–3.5 GiB. On H100 no quantized pi0.5 config is faster (1.06–1.37x slower with library kernels). On Jetson AGX Thor every W4 config is 1.13–1.93x slower than F16. The only speedups were int8 on an L4 (+4–14%). The authors attribute this to the action expert staying in 16-bit — [arXiv 2611.05093](https://arxiv.org/html/2611.05093)
- OpenVLA-OFT on H100: memory drops from 15.6 to 5.4–6.5 GiB, while latency is 1.32–1.58x slower — [arXiv 2611.05093](https://arxiv.org/html/2611.05093)
- HoloQ-VLA (W4A4) published checkpoints are FP16, with no INT4 kernel — [arXiv 2611.05093](https://arxiv.org/html/2611.05093); [HoloQ-VLA arXiv 2605.28803](https://arxiv.org/pdf/2605.28803)
- Other 2025–2026 VLA quantization papers found but not examined: Mix-QVLA ([2606.19565](https://arxiv.org/pdf/2606.19565)), EaqVLA ([2505.21567](https://arxiv.org/pdf/2505.21567)), Quantize by Doing ([2610.38661](https://arxiv.org/pdf/2610.38661)) and Sub-4-bit Action-Guided Quantization ([HF 2605.24011](https://huggingface.co/papers/2605.24011.md)). SQIL reports 4-bit weights near full-precision LIBERO success with about 2.5x speedup on edge GPUs — [arXiv 2505.15304](https://www.arxiv.org/pdf/2505.15304) (via search summary)

**OpenVLA 4-bit / 8-bit (bitsandbytes)**
- On 8 BridgeData V2 tasks (80 rollouts), 4-bit matched bf16 success while cutting GPU memory by more than half. 8-bit was *slower* than bf16 on most GPUs (about 1.2 Hz on an A5000), which hurt success. 4-bit reached about 3 Hz on an A5000 — [OpenVLA arXiv 2406.09246](https://arxiv.org/pdf/2406.09246) (exact Table 2 GB/success values not retrieved)
- OpenVLA-OFT PTQ memory per BitVLA's table: INT8 7.7 GB, INT4 4.7 GB — [arXiv 2506.07530v2](https://arxiv.org/html/2506.07530v2)

**Token/layer-pruning and early-exit methods**
- EfficientVLA (training-free) on CogACT: 1.93x speedup and FLOPs cut to 28.9%, with a 0.6% success drop on SIMPLER — [arXiv 2506.10100](https://arxiv.org/html/2506.10100v1). A third-party table lists it at 88.9% LIBERO average and 1.52x — [arXiv 2602.22896](https://arxiv.org/html/2602.22896) (via search summary)
- MoLe-VLA (layer skipping, needs retraining): in a few-shot LIBERO comparison, pi0-MoLe scores 79.7% vs 77.7% for full pi0 — [arXiv 2602.22896](https://arxiv.org/html/2602.22896) (via search summary)
- DeeR-VLA (early exit, trains backbone plus multiple heads) is evaluated on CALVIN, not LIBERO — [EfficientVLA paper](https://arxiv.org/html/2506.10100v1) / survey [arXiv 2510.17111](https://arxiv.org/html/2510.17111v2)
- TinyVLA is a small-architecture approach and is not a compression of pretrained VLAs. No speedup numbers were retrieved — [arXiv 2506.10100](https://arxiv.org/html/2506.10100v1)
- TurboVLA (0.2B) claims "32 Hz on an RTX 4090 with <1 GB VRAM" and 97.7% LIBERO average. It takes 1.28 s/query on a Pi 5 in vla.simd — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274) (citing TurboVLA arXiv 2607.27205)
- LiteVLA is a 4-bit VLA on a Raspberry Pi 4 at about 11.1 s per query (not SmolVLA, not a Pi 5) — [arXiv 2511.05642](https://arxiv.org/pdf/2511.05642v1) (via search summary)

### Inferences
- For an SO-101 on a Mac or Pi, low-bit VLA papers mainly help by **shrinking memory** so pi0.5/GR00T-class models fit in 16 GB unified memory, at about 3 GiB peak for 4-bit pi0.5. They do not give a meaningful speedup on Apple GPUs or the Pi CPU. BitVLA's 1.4 GB footprint is attractive, but it is a LIBERO-trained OpenVLA-OFT-family model without a Metal/MLX kernel, so it is not a drop-in for SO-101.
- Treat claims of "lossless" low-bit VLAs on LIBERO cautiously. LoopQ shows LIBERO saturates, and perturbation suites (LIBERO-plus) reveal drops of up to about 4–5 points.

### Gaps
- **SQAP-VLA**: no paper or weights were found under that name.
- MoLe-VLA, DeeR-VLA and TinyVLA: no released-weight status or LIBERO speedups were confirmed from primary sources.
- OpenVLA exact memory/success values for int8/int4 (paper Table 2) were not retrieved.
- No published low-bit **SmolVLA** checkpoint with LIBERO success numbers. The Arm paths report only output MAE/cosine, not task success.

## Key Question 3: Measured numbers for SmolVLA, pi0 and GR00T on Apple Silicon, CPU-only x86 and Raspberry Pi 5

### Takeaway
SmolVLA per chunk: about 110 ms in MLX on an M5 Pro, 205 ms in PyTorch-MPS on an M5 Pro, about 330 ms P90 in vla.cpp Metal on an M4 (1.4 GB RSS), and about 0.68 s with the vla.simd CPU engine on an M4. On x86 CPUs it takes about 1.2–1.3 s with vla.simd and 7–9.4 s with stock PyTorch. On a Raspberry Pi 5 it takes about 8.2 s with vla.simd. pi0 on Apple takes about 0.5–1.1 s (5.5–8 GB); GR00T N1.7 takes about 0.39–0.42 s (7.4–10.4 GB).

### Cited Findings

**Apple Silicon**
| Model | Hardware | Runtime / precision | Latency | Memory | Source |
|-|-|-|-|-|-|
| SmolVLA | M5 Pro | mlx-smolvla, fp32, 50-action chunk | 110.75 ms median (PyTorch-MPS 204.58 ms) | n/r | [HF forum](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927) |
| SmolVLA | M4 | vla.cpp Metal | 330.6 ms P90 request | 1380 MiB RSS | [arXiv 2606.08094](https://arxiv.org/html/2606.08094) |
| SmolVLA | M4 (CPU, 8 threads, Accelerate) | vla.simd fp32 | 73 actions/s at H=50 → about 0.68 s/chunk (derived) | n/r | [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274) |
| SmolVLA | M4 | vla.simd, LeRobot async to UR10e | 1177 ms round trip (incl. transport), 60% SR | n/r | [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274) |
| pi0 | unstated Mac | tokimoa pi0-mlx bf16 | 522 ms/chunk (MPS 660, CPU 2395) | 8.0 GB peak | [HF](https://huggingface.co/tokimoa/pi0-mlx) |
| pi0 | MacBook Air (chip unstated) | CoreML ANE+GPU+CPU, 4/8-bit palettized | 280 ms cycle (MPS baseline 1237 ms) | n/r | [blog](https://luxxxlucy.github.io/realtime-vla-mac/) |
| pi0 | M4 | vla.cpp Metal | 1123.5 ms P90 | 5530 MiB | [arXiv 2606.08094](https://arxiv.org/html/2606.08094) |
| pi0.5 | M4 | vla.cpp Metal | 1198.2 ms P90 | 5987 MiB | [arXiv 2606.08094](https://arxiv.org/html/2606.08094) |
| GR00T N1.5 / N1.6 / N1.7 | M4 | vla.cpp Metal | 423 / 390 / 385 ms P90 | 6841 / 7144 / 7442 MiB | [arXiv 2606.08094](https://arxiv.org/html/2606.08094) |
| GR00T N1.7 | unstated Mac | tokimoa groot-n1.7-mlx | about 420 ms/chunk | 10.4 GB peak | [HF](https://huggingface.co/tokimoa/groot-n1.7-mlx) |

**CPU-only x86**
- SmolVLA with vla.simd fp32 gives 42 actions/s on an i9-14900HX (about 1.19 s/chunk derived) and 38 actions/s on a Ryzen 5 5500 (about 1.32 s/chunk). With LeRobot async to a UR10e, the Ryzen round trip is 2343 ms at 60% SR — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- Stock LeRobot PyTorch SmolVLA on CPU had a warm median generation of 7.112 s, too slow to replenish chunks even with async execution. The CPU model was not confirmed in the snippet — [krmayn/robotics-ai-comparison](https://github.com/krmayn/robotics-ai-comparison/blob/main/experiments/005-inference-latency/README.md) (via search summary)
- Single-thread PyTorch fp32 SmolVLA takes about 9.4 s/chunk — jakhon37/smolvla-latency (via search summary; the repo returned 404 when fetched, so this is unverified)
- pi0 on CPU takes 2,395 ms/chunk in PyTorch CPU on an unstated Mac CPU — [HF tokimoa/pi0-mlx](https://huggingface.co/tokimoa/pi0-mlx)
- Intel Arc iGPU (OpenVINO backend in vla.cpp): SmolVLA 391.6 ms, pi0 779.6 ms, pi0.5 568.1 ms, GR00T N1.6 167.3 ms (P90) — [arXiv 2606.08094](https://arxiv.org/html/2606.08094)
- Arm server-class CPUs: SmolVLA ONNX takes 3.33 s FP32 / 2.06 s INT4 on a Radxa Orion O6 — [Arm](https://learn.arm.com/learning-paths/cross-platform/smolvla-onnx-conversion/quantize-and-run-int4-onnx/). ExecuTorch takes 1443 ms FP32 / 721 ms INT8 on a DGX Spark CPU — [Arm](https://learn.arm.com/learning-paths/laptops-and-desktops/smolvla-executorch-conversion/4-quantize-compare/)

**Raspberry Pi 5**
- SmolVLA with vla.simd fp32 on a Pi 5 (4x Cortex-A76, passively cooled): median query 8.19 s, giving 6.1 actions/s and failing the 30 Hz budget. Int8 SmolVLA on the Pi 5 was not measured — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- Pi 5 numbers for comparable small policies: ACT 0.92 s/query; TurboVLA 1.28 s; IMPACT 1.21 s, rising to 81.2 actions/s with int8 after the thermal soak — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- No pi0 or GR00T runs on a Pi 5 were found. A blog cites LeRobot docs saying SmolVLA needs about 2 GB at inference and argues against VLA inference on a Pi (no CUDA) — [ay-robots blog](https://www.ay-robots.com/blog/en/raspberry-pi-as-a-robot-host)

### Inferences
- An M2 16GB can run SmolVLA comfortably (1.4–2 GB). pi0/pi0.5 at 5.5–8 GB and GR00T at 7–10 GB are feasible but tight next to macOS and a LeRobot process. If memory pressure matters, 4-bit quantization (pi0.5 peaks at about 3–3.5 GiB per LoopQ) is the reason to quantize.
- The Pi 5 is about 12x slower than an M4 on SmolVLA with the same engine (6.1 vs 73 actions/s).

### Gaps
- No M2-specific measurements for any VLA.
- No pi0/GR00T CPU-only x86 numbers from a controlled benchmark.
- No Pi 5 numbers for SmolVLA under ONNX Runtime, ExecuTorch, vla.cpp or int8.

## Key Question 4: Which work today with LeRobot-format SmolVLA/pi0 checkpoints without retraining?

### Takeaway
Without retraining, these consume LeRobot SmolVLA/pi0 checkpoints: mlx-smolvla (SmolVLA, 68/72 Hub configs parse, and it speaks the LeRobot async protocol), tokimoa pi0-mlx (swap in fine-tuned `model.safetensors`), Intel OpenVINO pi0.5 (starts from `lerobot/pi05_base`), the Arm ONNX/ExecuTorch SmolVLA paths (export from the PyTorch policy), and vla.cpp (conversion to GGUF plus a `lerobot-vla-cpp` client, though direct LeRobot conversion is not explicitly documented). vla.simd ran SmolVLA through LeRobot's async interface. BitVLA, QuantVLA, QVLA and the GR00T INT8 checkpoint are separate models that need their own fine-tuning for SO-101.

### Cited Findings
- mlx-smolvla loads a LeRobot `lerobot-train` output (`checkpoints/last/pretrained_model`) or a Hub repo directly. It serves LeRobot async-inference gRPC (tested on loopback only). 68 of 72 SmolVLA Hub configs parsed, and one SO-101 checkpoint showed a strong mismatch — [GitHub](https://github.com/daniiarabdiev/mlx-smolvla); [HF forum](https://discuss.huggingface.co/t/mlx-smolvla-smolvla-checkpoint-execution-and-validation-on-apple-silicon/179927)
- tokimoa pi0-mlx: fine-tuned LeRobot weights with the same architecture work by replacing `model.safetensors`. The base is lerobot/pi0 (or pi0_old, as the card is inconsistent) — [HF](https://huggingface.co/tokimoa/pi0-mlx)
- Intel OpenVINO pi0.5 INT8 is built from `lerobot/pi05_base` inside the LeRobot source tree, which needs a source patch to remove random sampling for export — [Intel docs](https://docs.openedgeplatform.intel.com/2025.2/edge-ai-suites/robotics-ai-suite/embodied/openvino_optimization.html)
- vla.cpp: safetensors-to-GGUF conversion, prebuilt GGUFs (vrfai), and a LeRobot fork client `lerobot-vla-cpp` for SmolVLA, pi0, pi0.5 and GR00T preprocessing — [GitHub vla.cpp](https://github.com/VinRobotics/vla.cpp)
- vla.simd benchmarked SmolVLA checkpoints fine-tuned on 30 Hz SO-101 data and served SmolVLA via LeRobot's async interface — [arXiv 2609.24274](https://arxiv.org/pdf/2609.24274)
- Generic RTN/AWQ/GPTQ 4-bit PTQ needs no retraining and matched FP on pi0.5 LIBERO (LoopQ). No ready tool for LeRobot-format pi0.5 PTQ on Mac was identified — [arXiv 2611.05093](https://arxiv.org/html/2611.05093)
- CoreML pi0 conversions include an SO101-specific one (kevinqz/Pi0-SO101-CoreAI), but its provenance and LeRobot compatibility are undocumented — [HF](https://huggingface.co/kevinqz/Pi0-SO101-CoreAI)

### Inferences
- The lowest-friction path for an SO-101 with a Mac M2 is to fine-tune SmolVLA in LeRobot on a GPU (or rented pod), run it on the Mac with mlx-smolvla (or vla.cpp Metal), and connect the SO-101 through LeRobot async inference. If a Pi 5 is the robot host, it should act only as the async client.
- QAT/PTQ+QAT checkpoints (GR00T INT8 Edge, BitVLA) need re-fine-tuning on SO-101 data, so they are not "without retraining" options for an existing LeRobot SmolVLA policy.

### Gaps
- Whether vla.cpp's converter accepts LeRobot SmolVLA/pi0 safetensors with the new processor/normalizer files unchanged was not verified from primary docs (docs/MODELS.md was not read).
- How mlx-smolvla handles the normalizer edge case for "step-6" LeRobot processor files is only partly documented in the forum thread.
