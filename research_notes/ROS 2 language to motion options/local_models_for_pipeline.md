# Local models for a modular language -> pick-and-place pipeline (Mac M2 16GB, optional Raspberry Pi 5)

Research date: 2026-12-05. Note on method: Firecrawl search hit its rate limit partway through, so the later queries used WebSearch summaries. Numbers marked "(estimate)" or "(hardware unstated)" are weaker evidence. Very few sources measured exactly an M2 16GB running these exact models. Where no such number exists, a proxy is given and labelled.

## (a) Small LLMs for instruction parsing / task planning with tool calling on Apple Silicon

### Takeaway
On an M2, llama.cpp decodes a 7B Q4_0 model at about 22 tok/s, so 1.7B-4B models in Q4 are comfortably interactive. Qwen3-4B has the best verified BFCL score among the requested small models (63.4% BFCL v3, FC mode), well ahead of Llama 3.2 3B (45.9%). Phi-4-mini's official-harness BFCL score is low (28-31%), and a third-party claim of "low-to-mid 80s" contradicts it. Use grammar or JSON-schema constrained decoding with any model below 8B.

### Cited Findings
- llama.cpp official Apple Silicon table, LLaMA 7B, base M2 (100 GB/s), Metal:
  - 8-core GPU: Q8_0 PP 147.27 t/s, TG 12.18 t/s; Q4_0 PP 145.91 t/s, TG 21.7 t/s.
  - 10-core GPU: F16 PP 201.34, TG 6.72; Q8_0 PP 181.4, TG 12.21; Q4_0 PP 179.57, TG 21.91 t/s.
  - M2 Pro 19-core GPU: Q4_0 TG 38.86 t/s. — [llama.cpp discussion #4167](https://github.com/ggml-org/llama.cpp/discussions/4167)
- oMLX community benchmark, Qwen2.5-3B-Instruct (text-only), M2 10-core GPU, 24 GB, 1k context: 12.4 tok/s decode, 346.6 tok/s prompt, TTFT 2954 ms, 6.1 GB peak memory. At 4k context: 12.2 tok/s, 6.3 GB. This looks like an unquantized or 8-bit run, since it is slower than the llama.cpp 7B Q4 number above. — [oMLX benchmark](https://omlx.ai/benchmarks/njwmvwmd) (via search summary)
- oMLX reports 25.1 tok/s decode for Qwen3.5-4B on an M2 16 GB at 1k context. — [oMLX community benchmarks](https://omlx.ai/benchmarks/1plgk8a6) (via search summary; the exact page for this row was not verified)
- Qwen3-4B Q4_K_M on M2: 52 tok/s, labelled by the site as an estimate, not a measured run; 8 GB minimum RAM. — [LLMCheck](https://llmcheck.net/models/qwen-3-4b-on-m2/) (estimate)
- Llama 3.2 3B measured at 55.0 tok/s on an M3 Pro 18 GB with Ollama 0.12.3. This is a different chip. — [LocalAIMaster benchmarks](https://localaimaster.com/benchmarks)
- A single source says that as of mid-2026, Ollama's MLX engine only activates on Macs with 32 GB or more. A 16 GB M2 would then use the llama.cpp Metal path. — [Medium article](https://medium.com/@borislavbankov/the-engine-beneath-ollama-was-wrong-for-your-mac-that-just-changed-0ff28116ac7f) (unverified single source)
- BFCL v3 overall accuracy from the official BFCL result CSV (2025-06-14):
  - Qwen3-4B (FC): 63.39%
  - Qwen3-1.7B (FC): 54.7%
  - Llama-3.2-3B-Instruct (FC): 45.86%
  - Phi-4-mini-instruct (Prompt): 31.27%
  - Phi-4-mini-instruct (FC): 28.16%
  - Llama-3.2-1B-Instruct (FC): 21.95%
  - Source: [benchmarklist BFCL-v3](https://benchmarklist.com/benchmarks/bfcl_v3/), citing [BFCL-Result CSV](https://raw.githubusercontent.com/HuanzhiMao/BFCL-Result/main/2025-06-14/score/data_overall.csv)
- BFCL V4 live leaderboard: Qwen3-1.7B (FC) is ranked 71 with 28.41 overall. V4 overall includes agentic and multi-turn tasks, which drag small models down; its non-live single-turn AST scores are about 83-92. — [Gorilla BFCL V4 leaderboard](https://gorilla.cs.berkeley.edu/leaderboard.html)
- Third-party view: the smallest reliable local tool-callers are about 4B (Phi-4-mini, Qwen3-4B-Instruct-2507, Gemma 4 E4B), "always paired with grammar-constrained decoding". It rates Qwen3 at 1.7B and below as unreliable. It cites tau2-Telecom scores of 27% for Qwen3-4B-2507 and 32% for 14B (ToolMind, arXiv 2511.15718). It claims Phi-4-mini scores "BFCL v4 low-to-mid 80s (ertas third party)". — [d-central.tech](https://d-central.tech/local-llm-agent-capability/). That Phi-4-mini claim is **contradicted by** the official BFCL v3 rows above (28-31%).
- Approximate Q4 footprints: Qwen3-1.7B about 1.1 GB, Qwen3-4B about 2.6 GB, Llama 3.2 3B about 2 GB, Phi-4-mini about 3 GB, Gemma 3 4B 2.6 GB (int4 QAT). Context lengths: 32K for Qwen3, 128K for the others. — [digitalapplied.com](https://www.digitalapplied.com/blog/small-language-models-on-device-agents-2026-guide) (secondary)

### Inferences
- Decode speed is roughly bandwidth / model size. M2 Q4_0 7B (~3.8 GB) gives about 22 tok/s, so a 4B Q4 (~2.5 GB) should give about 30-35 tok/s and a 1.7B Q4 about 60+ tok/s under llama.cpp. This fits the oMLX 25 tok/s measurement for a 4B model. A 100-token JSON tool call would then take about 3-4 s on a 4B model, including prompt processing.
- Recommended planner on an M2 16GB: Qwen3-4B (Instruct-2507, non-thinking mode) through Ollama or llama.cpp, with JSON-schema or GBNF constrained output. This leaves more than 10 GB for vision models.
- For a fixed pick-and-place schema (pick(object, location), place(...)), single-turn function calling is the relevant BFCL sub-score. Small models do much better on it than on V4 overall.

### Gaps
- No measured M2 16GB tok/s found for Qwen3 0.6B/1.7B/8B, Gemma 3, Phi-4-mini, or SmolLM3 specifically.
- No BFCL rows found for SmolLM3 or Gemma 3 (1B/4B).
- MLX-LM vs llama.cpp speed on a base M2 for these sizes is not directly measured in the sources found.

## (b) Small VLMs and open-vocabulary detectors for grounding ("the red cup left of the plate")

### Takeaway
Very few independent Mac-M2 latency numbers exist for VLM grounding. Moondream 2 (2B) supports detect and point natively. It takes 8-20 s per frame on a Pi 5 and about 0.5 s on a Jetson AGX Orin. Florence-2-base (230M) and Core ML ports of YOLOE are the lightweight options. Grounding DINO and OWLv2 are slow on CPU: base models take seconds per image.

### Cited Findings
- Moondream lineup: Moondream 3.1 is a 9B MoE with 2B active. Moondream 2 is 2B dense, and a 0.5B checkpoint also exists. Capabilities: query, caption, detect, point, segment. Vendor latencies for a single direct-answer query: Jetson AGX Orin (Moondream 2) 514 ms (4.6 req/s); Jetson AGX Thor 246 ms; NVIDIA L4 317 ms; H100 59 ms. No Mac numbers are published there. — [moondream.ai](https://moondream.ai/) (vendor)
- Moondream 2B on a Raspberry Pi 5: "8-20 seconds to analyse a single frame". The guide author says the model "already pushes the Pi 5 to its limits". — [Core Electronics forum guide](https://forum.core-electronics.com.au/t/guide-by-jaryd-getting-started-with-moondream-on-the-pi-5-human-like-computer-vision/23286)
- Florence-2-base: 230M params, MIT license. Roboflow lists 652 ms latency for 128 tokens (198 tok/s) on unstated hardware. A community guide says it is usable on Apple Silicon CPU or MPS but gives no timings. — [Roboflow Florence-2 docs](https://docs.roboflow.com/models/supported-models/florence-2), [HF forum2 guide](https://huggingface.co/datasets/John6666/forum2/blob/main/mac_arm_object_analysis_1.md) (via search summary)
- A Core ML conversion of Florence-2-base exists for Mac and iOS. — [HF mlboydaisuke/Florence-2-base-CoreML](https://huggingface.co/mlboydaisuke/Florence-2-base-CoreML)
- A Core ML conversion of YOLOE-S (THU-MIG) exists for iPhone, iPad and Mac. It lists no speed numbers. YOLOE is AGPL-3.0. — [HF mlboydaisuke/YOLOE-S-CoreML](https://huggingface.co/mlboydaisuke/YOLOE-S-CoreML)
- MLX conversions of Qwen2.5-VL-3B-Instruct exist (3-bit and 8-bit, converted with mlx-vlm 0.1.11). No M2 timing was found. — [mlx-community Qwen2.5-VL-3B-Instruct-3bit](https://huggingface.co/mlx-community/Qwen2.5-VL-3B-Instruct-3bit)
- Grounding DINO base (~232M params): about 5-10 s per image on CPU, per a robotics paper. The authors call this acceptable for periodic detection but not for real time. — [arXiv 2611.20558](https://arxiv.org/pdf/2611.20558) (via search summary)
- OWLv2 large-patch14-ensemble: 541.2 ms on an NVIDIA L4, batch size 1, two prompts. — [Roboflow OWLv2 docs](https://docs.roboflow.com/models/supported-models/owlv2). A forum report puts OWLv2 base at about 0.4 s per tile on unstated CPU or GPU hardware. — [HF forum](https://discuss.huggingface.co/t/owlv2-significantly-slower-than-owlvit/73223) (hardware unstated)

### Inferences
- Practical Mac stack: a fast closed-vocabulary or open-vocabulary detector (YOLOE or YOLO-World via Core ML/MPS, or Florence-2 `<OPEN_VOCABULARY_DETECTION>`) generates candidate boxes. Spatial relations ("left of the plate") are then resolved either geometrically, by the LLM over box coordinates, or by a VLM (Moondream point/detect, Qwen2.5-VL-3B) only when ambiguous. Moondream 2 on an M2 GPU should be well under the Pi's 8-20 s. Orin (~514 ms) is a rough peer, but this is unmeasured.
- Grounding DINO tiny is likely slower than 1 s per image on M2 CPU. MPS may help, but no measurements were found.

### Gaps
- No independent M2 latency found for Moondream 2/3, Florence-2, PaliGemma 2, Qwen2.5-VL 3B/7B, Molmo 7B or MolmoE, or SmolVLM2.
- No RefCOCO or pointing accuracy numbers were collected in this pass.
- No YOLO-World or YOLOE Core ML ms numbers on a Mac were found.

## (c) Segmentation (SAM2 tiny, EfficientSAM, MobileSAM, FastSAM)

### Takeaway
Box-prompted MobileSAM takes about 12 ms on a GPU (8 ms encoder + 4 ms decoder). "Segment everything" mode is far slower, and Ultralytics' CPU numbers for SAM2-t and MobileSAM are about 23-24 s per image. FastSAM (106 ms) and MobileSAMv2 (173 ms) are fastest for whole-image segmentation in the survey. Use box-prompt mode from the detector, not segment-everything.

### Cited Findings
- MobileSAM: about 12 ms per image on a single GPU (8 ms encoder, 4 ms decoder), 9.66M params vs SAM's 641M, about 38x faster than SAM (456 ms). Ultralytics CPU table: SAM2-t 38.9M params, 23430 ms/img; MobileSAM 10.1M params, 23802 ms/img. The CPU type is unstated in the snippet, and these timings are likely for full-image mode. — [Ultralytics MobileSAM docs](https://docs.ultralytics.com/models/mobile-sam)
- Efficient-SAM survey, segment-everything latency at a 32x32 grid: SAMfast-H 848 ms, SAM2-B+ 1610 ms, MobileSAM 1313 ms, EfficientSAM-Ti 1833 ms, EfficientSAM-S 2290 ms. Alternative sampling: FastSAM 106 ms, MobileSAMv2 173 ms. EfficientViT-SAM-L0 is nearly 50x faster than SAM-H on CPU. The hardware for each column is in the paper but not in the snippet. — [arXiv 2410.04960 survey](https://arxiv.org/html/2410.04960v6)
- MobileSAM2 (July 2026) reports 5M-23M-param variants for SAM2-style use. — [arXiv 2607.12297](https://arxiv.org/html/2607.12297v1)

### Inferences
- On an M2, box-prompted MobileSAM or EfficientViT-SAM via MPS or ONNX should be interactive (sub-second). This is unmeasured. Per pick you need one mask, not segment-everything.

### Gaps
- No M2 or MPS measurements found for any SAM variant. The survey's hardware column was not extracted.

## (d) Depth / 3D (monocular depth vs depth camera)

### Takeaway
Depth Anything V2 Small has an official Apple Core ML package at about 25-34 ms on Apple Neural Engine devices. It outputs relative depth unless you use the metric-indoor checkpoint. Depth Pro gives sharp metric depth at 0.3 s on a V100, which means seconds on an M2. No source reports metric accuracy at a 20-60 cm tabletop range.

### Cited Findings
- Apple Core ML Depth Anything V2 Small (F16): 31.10 ms on iPhone 12 Pro Max and 33.90 ms on iPhone 15 Pro Max (Neural Engine); 26.21 ms on iPhone 16 Pro. — [HF apple/coreml-depth-anything-v2-small](https://huggingface.co/apple/coreml-depth-anything-v2-small), [Apple Core ML Models](https://developer.apple.com/machine-learning/models/). A secondary page cites 24.58 ms on an M3 Max. — [PromptLayer](https://www.promptlayer.com/models/coreml-depth-anything-v2-small/) (secondary)
- Depth Anything V2 Small INT8 via ExecuTorch/XNNPACK on a phone CPU (vivo X300): p50 727.73 ms (baseline 1336.61 ms). — [Arm AI Portal](https://developer.arm.com/ai/models/hugging-face/Arm/depth-anything-v2-small-int8-xnnpack-executorch-vivo-x300/depth-anything-v2-small-int8-pte). This is a CPU-only proxy relevant to the Pi 5.
- DAv2 metric models are fine-tuned on synthetic Hypersim (indoor, max_depth=20 m) and Virtual KITTI 2 (outdoor). The Small variant has 24.8M params. — [HF Depth-Anything-V2-Metric-Indoor-Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf/blob/main/README.md?code=true), [DAv2 paper](https://www.arxiv.org/pdf/2406.09414)
- Depth Pro: 2.25 MP metric depth in 0.3 s on a V100 GPU, without needing camera intrinsics. It outranks DAv2 and Metric3D in Apple's zero-shot comparison. — [arXiv 2410.02073](https://arxiv.org/html/2410.02073v1), [Apple ML research](https://machinelearning.apple.com/research/depth-pro)

### Inferences
- The indoor metric model is trained to a 20 m range, so absolute error at 20-60 cm is likely a large fraction of the distance. For grasping, either calibrate scale per scene (e.g., with a known table plane or fiducial) or use a cheap depth camera. A relative-depth map plus a calibrated table plane is a common workaround for top-down picking.

### Gaps
- No measured metric-depth accuracy at 20-60 cm for DAv2 or Depth Pro was found.
- No M2 latency for Depth Pro was found.
- Cheap depth camera options (RealSense D405, OAK-D Lite, Orbbec) and their near-range accuracy were not researched in this pass.

## (e) Grasp pose prediction that runs on CPU/MPS

### Takeaway
Lightweight planar grasp CNNs run in about 20 ms on a GPU and are small enough for CPU or MPS. GR-ConvNet reaches about 97% on Cornell and 93.5% real-world success. GG-CNN reaches 73% on Cornell and 83% real-world success on unseen objects, and supports 50 Hz closed loop. Both take depth (GR-ConvNet can also use RGB or RGB-D).

### Cited Findings
- GG-CNN: 19 ms pipeline on a GPU system, closed loop at up to 50 Hz, 83% grasp success on unseen objects, 81% in dynamic clutter. — [Morrison et al., arXiv 1804.05172](https://arxiv.org/html/1804.05172)
- GR-ConvNet (Cornell, image-wise / object-wise): RGB-D 97.7% / 96.6% at 20 ms; RGB-only 96.6% / 95.5% at 19 ms; depth-only 93.2% / 94.3% at 19 ms. 93.5% real-world success on unseen objects. In the same table, GG-CNN scores 73.0% / 69.0% at 19 ms. — [Kumra et al., arXiv 1909.04810](https://arxiv.org/pdf/1909.04810)

### Inferences
- For a desktop arm with mostly top-down picks, GR-ConvNet on the masked object crop is a CPU-feasible choice. The simpler alternative is mask-PCA (gripper axis along the minor axis of the segmentation mask, depth from the camera) and needs no learned model.

### Gaps
- No CPU or MPS latency found for Contact-GraspNet or GraspNet-1Billion baselines. These are 6-DoF point-cloud models and generally assume CUDA; this is not verified here.

## (f) Success checking (VLM yes/no)

### Takeaway
No benchmark was found that measures small-VLM yes/no task-success accuracy for tabletop pick-and-place. The candidates are the same VLMs as in (b): Moondream query, Qwen2.5-VL-3B, SmolVLM2.

### Cited Findings
- Moondream supports free-form "query" alongside detect and point, at 514 ms per query on a Jetson AGX Orin (vendor). — [moondream.ai](https://moondream.ai/)

### Inferences
- A cheaper and more reliable check is to re-run the detector and confirm the object's box is inside the target region, or that the gripper width or force indicates a held object. Use the VLM only as a fallback.

### Gaps
- No accuracy data for small-VLM success detection. No M2 latency for Qwen2.5-VL-3B or SmolVLM2.

## Raspberry Pi 5 (and Hailo-8L) feasibility

### Takeaway
A Pi 5 handles closed-set YOLO detection well, at about 67 ms per image on CPU and over 100 FPS for small models on a Hailo HAT. VLMs are borderline: Moondream 2B takes 8-20 s per frame. Hailo-8L accelerates CNN detectors and segmenters, not transformer VLMs or LLMs. The Hailo-10H (AI HAT+ 2) is the GenAI-oriented part. Use the Pi as the camera/detector node and the M2 for planner, VLM and depth.

### Cited Findings
- YOLO26n on Pi 5 CPU with NCNN: 67.03 ms per image (Arm's runtime 36.60 ms). With Hailo-8 on the AI HAT+: 21.7 ms at 0.455 mAP50-95. — [Ultralytics blog](https://www.ultralytics.com/blog/raspberry-pi-object-detection)
- YOLOv8n on Pi 5 + Hailo-8L AI Kit: 136.7 FPS. — [Seeed wiki](https://wiki.seeedstudio.com/tutorial_of_ai_kit_with_raspberrypi5_about_yolov8n_object_detection/)
- Pi 5 (8 GB) HAT benchmark, July 2026, NPU FPS on YOLOv8l: Hailo-8L 15.0, Hailo-8 19.6, Hailo-10H 40.0, DEEPX DX-M1M 50.1. End-to-end video pipeline FPS: YOLO26n 14.7 on Hailo-8L; YOLOv8l 8.7 on Hailo-8L. — [Sixfab benchmark](https://sixfab.com/blog/raspberry-pi-5-ai-hat-benchmark-deepx-vs-hailo/)
- Moondream 2B on Pi 5: 8-20 s per frame. — [Core Electronics](https://forum.core-electronics.com.au/t/guide-by-jaryd-getting-started-with-moondream-on-the-pi-5-human-like-computer-vision/23286)
- DAv2-Small INT8 on a phone-class Arm CPU: about 728 ms. This is a Pi 5 proxy, not measured on a Pi. — [Arm AI Portal](https://developer.arm.com/ai/models/hugging-face/Arm/depth-anything-v2-small-int8-xnnpack-executorch-vivo-x300/depth-anything-v2-small-int8-pte)

### Inferences
- A suggested fully offline split: the Pi 5 (+ Hailo) runs camera capture and a fast detector. The M2 runs the Qwen3-4B planner (llama.cpp), Florence-2/YOLOE plus Moondream for grounding, MobileSAM box-prompt, DAv2-Small Core ML or a depth camera, and GR-ConvNet or mask-PCA for grasps.

### Gaps
- No measured Pi 5 numbers were found for YOLO-World or YOLOE open-vocabulary detection, small LLM tok/s, or SAM variants. Hailo-8L support for open-vocabulary models (text encoder) is unverified.
