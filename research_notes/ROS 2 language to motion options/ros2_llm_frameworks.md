# ROS 2 frameworks for language to robot action (LLM / VLM / VLA), with fit for an SO-101 desktop arm

Context: ROS 2 Jazzy in Docker on a Mac M2 16GB, plus a Raspberry Pi 5, local models preferred (Ollama, llama.cpp, MLX). Research date 2026-12-05. GitHub star counts and last-push dates were pulled live from the GitHub API that day (format: stars / last push / license). "Abandoned" means no push for more than about 12 months.

## 1. LLM agent frameworks for ROS 2 (architecture, local models, manipulation, activity, license)

### Takeaway
The active, Jazzy-ready options are RAI (RobotecAI), ROSA (NASA JPL), ros-mcp-server (robotmcp), ros2ai, llama_ros and EmbodiedAgents (Automatika). Nearly all of them use the same pattern: an LLM calls tools that wrap ROS 2 topics, services and actions. None of them generates behavior trees in open source. RAI and EmbodiedAgents are the only ones with real manipulation (MoveIt) examples. EmbodiedAgents is the only one with a published SO-101 demo, and it runs in simulation. The early "ChatGPT + ROS" projects are abandoned: ROS-LLM (Auromix), ros2_llm_if and ROSGPT.

### Cited Findings
**RAI (RobotecAI)**: 627 / 2026-12-01 / Apache-2.0. Actively maintained.
- Describes itself as a "vendor agnostic agentic framework for Physical AI robotics" built on ROS 2 tools. It has multi-agent support, ASR/TTS, `rai_sim`, `rai_bench` (benchmarks), `rai_perception` (open-set detection) and `rai whoami` (builds an embodiment description from docs and URDFs). Its badges say Ubuntu 24.04, Python 3.12 and ROS 2 Jazzy. Paper: arXiv 2505.07532. There was a ROSCon 2024 talk. — [RAI README](https://github.com/RobotecAI/rai)
- Demos: language-driven manipulation on a Franka Panda using Grounded SAM 2; a Husarion ROSbot XL; an orchard tractor; and an on-board agentic mobile manipulator (RB-KAIROS). — [RAI README](https://github.com/RobotecAI/rai); [agentic-mobile-manipulator](https://github.com/RobotecAI/agentic-mobile-manipulator) (53 / 2026-12-04)
- Manipulation architecture: the demo runs O3DE sim + MoveIt + a `robotic_manipulation` node. That node exposes one service, `/manipulator_move_to` (`rai_interfaces/srv/ManipulatorMoveTo`), which moves to a pose through two safe intermediate poses and sets gripper state before and after the move. The LLM calls this as a tool, using camera context plus Grounded SAM 2 detections. — [rai-manipulation-demo](https://github.com/RobotecAI/rai-manipulation-demo) (8 / 2026-11-06)
- Local models: supported vendors are Ollama (native endpoint, or OpenAI-compatible mode), OpenAI and AWS Bedrock. The docs recommend GPT-4o as the best performer and do not name a recommended local model. — [RAI vendors docs](https://robotecai.github.io/rai/setup/vendors/)
- RAI is a main focus project of the ROS Embodied AI Community Group. — [RAI README](https://github.com/RobotecAI/rai)

**ROSA (NASA JPL)**: 1703 / 2026-11-18 / Apache-2.0. Active.
- A LangChain-based agent for ROS 1 Noetic and ROS 2 Humble, Iron and Jazzy. Install with `pip install jpl-rosa`; usage is `ROSA(ros_version=..., llm=...)`. Its main purpose is inspection, diagnosis and operation through natural language ("list topics with publishers but no subscribers"). Demos are TurtleSim (drawing a star), NeBula-Spot in the JPL Mars Yard, and an Isaac Sim extension marked "coming soon". Custom tools and prompts are added by subclassing. Paper: arXiv 2410.06472. — [ROSA README](https://github.com/nasa-jpl/rosa)
- The LLM is passed in as any LangChain chat model; configuration is on the wiki "Model Configuration" page. — [ROSA README](https://github.com/nasa-jpl/rosa)

**ros-mcp-server (robotmcp)**: 1552 / 2026-12-05 / Apache-2.0. Very active. (`lpigeon/ros-mcp-server` now redirects here.)
- Exposes ROS 1 and ROS 2 over MCP through `rosbridge`, so the robot code does not change. Tools cover pub/sub, services, actions, parameters, and discovery of topic and service types, including custom types. It works with any MCP client: Claude Code, Codex CLI, Gemini CLI, Claude Desktop, ChatGPT, Cursor. — [README](https://github.com/robotmcp/ros-mcp-server)
- Manipulation example: "Wilson" runs a Gemini-driven "grab a Coke from the fridge" task on ROS 2 + Nav2 + MoveIt. There is also a Unitree Go2 in Isaac Sim, and an industrial end-effector diagnosis demo. — [README](https://github.com/robotmcp/ros-mcp-server)
- I found no official Ollama or SO-101 setup. A glama.ai listing shows a fork using Ollama (`qwen3`) for a Nav2 AMR. — [glama listing](https://glama.ai/mcp/servers/h21w9374ds)
- Other ROS 2 MCP servers: wise-vision/ros2_mcp (100 / 2026-11-25 / MPL-2.0) and LCAS/ros2_mcp (10 / 2025-12-12 / Apache-2.0). — GitHub API ([wise-vision](https://github.com/wise-vision/ros2_mcp), [LCAS](https://github.com/LCAS/ros2_mcp))

**ros2ai (Tomoya Fujita)**: 352 / 2026-11-26 / Apache-2.0. Active; released through ros2-gbp.
- An extension to the `ros2` CLI (`ros2 ai ...`) that uses the OpenAI Python API against any OpenAI-compatible endpoint (OpenAI, Anthropic, Ollama). It executes ROS 2 CLI commands through tool calls, with `--dry-run`, `-y` (skip confirmation) and `--trace`. For Ollama, it warns that the default 4096-token context breaks tool calling and says to set `OLLAMA_CONTEXT_LENGTH=16384` or more. A Docker image runs against Ollama on the host via `--net=host`. — [ros2ai README](https://github.com/fujitatomoya/ros2ai)

**llama_ros (Miguel González)**: 268 / 2026-11-28 / MIT. Active.
- Runs llama.cpp (GGUF LLMs and VLMs) in-process as ROS 2 nodes. CI covers Humble, Iron, Jazzy, Kilted and Lyrical. `colcon build` without CUDA flags gives a CPU-only build. It has a `ros2 llama launch/prompt` CLI, LangChain integration (chat, RAG, VLM, tools, agents), and embeddings and reranking. Related packages: whisper_ros (96 / 2026-11-28) and chatbot_ros (21 / 2026-11-28). — [llama_ros README](https://github.com/mgonzs13/llama_ros); GitHub API

**EmbodiedAgents (Automatika Robotics, part of the EMOS stack)**: 83 / 2026-12-05 / MIT. Active.
- An agent is a "recipe" (one Python file) that wires components together through ROS 2 topics and events. Components include LLM, VLM, SemanticRouter, Vision (2D detection lifted to 3D using depth), Speech, Memory, Cortex (a planner where each action in the recipe becomes a tool), a MoveIt component (collision-free pick and place via MoveIt 2), and a VLA component that runs LeRobot-served policies (GR00T, π0.5, SmolVLA, ACT). — [EmbodiedAgents README](https://github.com/automatika-robotics/embodied-agents)
- Local models: built-in offline models via llama.cpp, ONNX Runtime and sherpa-onnx (`enable_local_model=True`, `device_local_model="cpu"`), plus clients for Ollama, OpenAI-compatible servers (vLLM, SGLang, llama.cpp), RoboML and the LeRobot policy server. The quick start uses Ollama `qwen2.5vl`. — [README](https://github.com/automatika-robotics/embodied-agents)
- SO-101 demo: an SO-101 picks oranges in Isaac Sim with a GR00T N1.7 policy, and a VLM watching the camera stops the policy when it judges the task done. — [README](https://github.com/automatika-robotics/embodied-agents)

**Abandoned / stale**
- ROS-LLM (Auromix): 835 stars, last push **2023-07-10**. Uses OpenAI GPT-4 and ChatGPT through function interfaces, with an AWS or Whisper ASR option; the demo is TurtleSim. **Abandoned.** — [ROS-LLM](https://github.com/Auromix/ROS-LLM)
- ros-ai/ros2_llm_if: 68 stars, last push 2023-12-29, no license. **Abandoned.** — [repo](https://github.com/ros-ai/ros2_llm_if)
- ROSGPT (aniskoubaa): 449 stars, last push 2025-04-24, no license. **Stale.** — [repo](https://github.com/aniskoubaa/rosgpt)
- NVIDIA ros2_nanollm: 198 stars, last push 2024-08-16. Jetson-only NanoLLM container on Humble. **Stale; not usable on a Mac or Pi.** — [repo](https://github.com/NVIDIA-AI-IOT/ros2_nanollm)
- hello-robot/stretch_ai is **archived** (251 stars). — GitHub API ([repo](https://github.com/hello-robot/stretch_ai))

**MoveIt + LLM**
- PickNik MoveIt Pro 9.4.0 dropped its experimental "LLM-powered Behavior Tree Builder" in favor of integration with coding agents (Claude Code, Codex; beta). It also added Gemini Robotics-ER 1.6 for visual reasoning inside behavior trees. — [PickNik 9.4.0 notes, via search summary](https://docs.picknik.ai/release-notes/2026/06/24/9.4.0/)
- An academic example: a 2025 Politecnico di Torino thesis drives a ROS 2 + MoveIt 2 arm from natural language with an LLM. — [thesis PDF](https://webthesis.biblio.polito.it/36429/1/tesi.pdf)

### Inferences
- For "type a task, arm moves" on an SO-101, the least-effort path is a MoveIt-backed SO-101 bringup plus a small set of high-level ROS services (`move_to_pose`, `gripper`, `detect(object)`), driven by RAI or ros-mcp-server. RAI's `/manipulator_move_to` service is a ready-made template for this. Exposing raw topics to an LLM is unreliable for manipulation.
- Local tool-calling models on 16GB (for example Qwen-class 7–8B through Ollama) are probably workable, provided the context is raised as ros2ai advises. RAI's docs implicitly concede that local models perform worse than GPT-4o.
- ros-mcp-server's default clients are cloud MCP hosts. Running it fully local needs an MCP-capable local client wired to Ollama, which is extra work.
- ROSA leans toward introspection; it needs custom manipulation tools to be useful for pick and place.

### Gaps
- I could not find a "MoveIt GPT" project as a named repo.
- I did not verify ROSA's exact local-model instructions (they are on its wiki). Since it is LangChain-based, ChatOllama should work, but that is an inference.
- I found no Nav2 + LLM reference project from the Nav2 maintainers. The only Nav2 example found is inside the ros-mcp-server "Wilson" demo.
- I did not look for current issues around RAI on macOS / arm64 Docker.

## 2. VLA in ROS 2 (LeRobot wrappers, OpenVLA/pi0, GR00T)

### Takeaway
There is no official Hugging Face or NVIDIA ROS 2 package for VLAs. LeRobot ↔ ROS 2 bridging is done by community packages: ycheng517/lerobot-ros is the most-starred and is Jazzy-tested with an SO-101 sim, alongside sacovo/lerobot_ros and fiveages-sim/lerobot_ros2. There are also small VLA runtimes (rsasaki0109/vla_ros2) and the EmbodiedAgents VLA component. MoveIt Pro 10 (commercial) now runs VLA policies with collision-checked execution. GR00T has no ROS 2 bridge.

### Cited Findings
- **ycheng517/lerobot-ros** (221 / 2026-08-13 / Apache-2.0): a generic LeRobot `Robot` plugin for any ros2_control arm. It supports joint position (joint_trajectory_controller or position controllers), end-effector velocity through MoveIt Servo, and gripper control. Only tested on Jazzy, with Python 3.12 venv/conda. The quick start uses a simulated SO-101 in Gazebo with MoveIt (sim from Pavankv92/lerobot_ws). — [README](https://github.com/ycheng517/lerobot-ros)
- **Neoxra/lerobot-ros-moveit** (7 / 2025-11-02): an SO-101 C++ ros2_control hardware interface for Feetech STS3215 servos (100 Hz) plus a MoveIt 2 config, built on ycheng517's work. Small and stale-ish. — [README](https://github.com/Neoxra/lerobot-ros-moveit)
- **sacovo/lerobot_ros** (9 / 2026-08-14 / MIT): ROS 2 nodes to record LeRobot datasets and run LeRobot policies over arbitrary ROS topics, configured in TOML (output clamping and rounding for grippers). Has an SO-101 launch; uses uv with `--system-site-packages` on Jazzy. — [README](https://github.com/sacovo/lerobot_ros)
- **fiveages-sim/lerobot_ros2** (28 / 2026-12-04 / Apache-2.0): LeRobot robot and camera plugins for ROS 2 Jazzy plus Isaac Sim task orchestration. It targets FiveAges humanoids and dexterous hands, pins LeRobot 0.5.1, and its docs are in Chinese. — [README](https://github.com/fiveages-sim/lerobot_ros2)
- **astroyat/lerobot-ros** (36 / 2026-11-09): a ROS 2 bridge for the LeKiwi mobile base, arm and LiDAR, with a Raspberry Pi 5 on Ubuntu 24.04 + Jazzy as the robot computer. Navigation-focused. — [README](https://github.com/astroyat/lerobot-ros)
- Other repos: SeeedJP/lerobot_ros2_so101 (15 / 2025-09-09 / MIT); AgRoboticsResearch/Lerobot_ros2 (52 / 2025-09-04, Humble, stale). — GitHub search
- **rsasaki0109/vla_ros2** (12 / 2026-10-20): a ROS 2 runtime that turns camera + instruction + state into typed `VLAAction`/`VLAActionChunk` messages on `/vla/action`. Its demos are real SmolVLA (`lerobot/smolvla_base`) inference on an SO-100 kinematic stand-in and on Gazebo `joint_trajectory_controller` (with synthetic camera views). It has dropped its remote-GPU HTTP path. Early stage. — [README](https://github.com/rsasaki0109/vla_ros2)
- Other one-person VLA/ROS 2 repos found, all with 0–1 stars: OpenVLA_ROS2, smolVLA_ros2_controller, VLAFrame-ROS2. **Not production-grade.** — GitHub search
- **NVIDIA Isaac GR00T** (8444 / 2026-11-17 / Apache-2.0): N1.7 offers direct `Gr00tPolicy` use or a socket server/client split. It needs a GPU with 16 GB+ VRAM, and the base VLM backbone is gated. No ROS 2 bridge was found. — [Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T); [search summary of README](https://raw.githubusercontent.com/NVIDIA/Isaac-GR00T/main/README.md)
- **MoveIt Pro 10.0** (2026-09-01, Jazzy only): `ExecutePolicy` runs VLA or diffusion policies as collision-checked motion, blending action chunks into the trajectory. It records demonstrations and converts them to LeRobot format. A `train-model` skill fine-tunes pi0.5 or SmolVLA on RunPod. It also ships an MCP server for coding agents. — [MoveIt Pro 10.0 release notes](https://docs.picknik.ai/release-notes/2026/09/01/10.0.0/)

### Inferences
- For an SO-101, running LeRobot natively and only bridging to ROS when needed is probably simpler than a full ROS VLA stack. If ROS is required, ycheng517/lerobot-ros is the best-documented Jazzy option.
- GR00T inference cannot run on an M2 16GB per NVIDIA's stated GPU requirement, so it would need a remote GPU. SmolVLA is the realistic local VLA.

### Gaps
- I found no maintained OpenVLA or pi0 ROS 2 node with meaningful adoption.
- I did not confirm whether LeRobot upstream has added an official ROS 2 robot type by December 2026.

## 3. Open-vocabulary perception and grasping in ROS 2 (CPU / Apple Silicon)

### Takeaway
Packaged open-vocabulary detection nodes for ROS 2 are thin. The two most practical routes are Isaac ROS Grounding DINO, which is NVIDIA/TensorRT-only, and RAI's `rai_perception`, which packages Grounded SAM 2 (Grounding DINO + SAM 2) as RAI tools. yolo_ros (1170 stars, active) is the mature general detector node. Most other GroundingDINO, OWL, YOLO-World, SAM2, AnyGrasp and GraspNet ROS 2 wrappers are tiny one-person repos.

### Cited Findings
- **Isaac ROS Grounding DINO**: ships as the Jazzy Debian `ros-jazzy-isaac-ros-grounding-dino`. It needs ONNX→TensorRT conversion and NVIDIA's EULA, and has no SAM stage. — [Isaac ROS docs](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_object_detection/isaac_ros_grounding_dino/index.html); repo [isaac_ros_object_detection](https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_object_detection) (207 / 2026-11-18)
- **RAI Grounded SAM 2**: RobotecAI publishes a fork, `rai-gsam2`, on PyPI. RAI's manipulation demo uses Grounded SAM 2. — [PyPI rai-gsam2](https://pypi.org/project/rai-gsam2/); [RAI README](https://github.com/RobotecAI/rai)
- Upstream Grounded-SAM-2 is a plain Python pipeline (Grounding DINO / 1.5, Florence-2, SAM 2), not a ROS package. — [IDEA-Research/Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2). The original GroundingDINO repo was last pushed 2024-08-12. — [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- **yolo_ros** (1170 / 2026-11-22 / MIT): Ultralytics YOLOv8–v12 for ROS 2. — [repo](https://github.com/mgonzs13/yolo_ros). I did not verify whether it supports YOLO-World or YOLOE prompts.
- NVIDIA ROS2-NanoOWL: last push 2024-03-08, TensorRT/Jetson. **Stale.** — [repo](https://github.com/NVIDIA-AI-IOT/ROS2-NanoOWL)
- Small community repos: yolo_world_ros2 (GAI-313, 2 stars, 2025-05); Yolo-World-ROS2-Node (0 stars); coder-glitche/VLM-for-Robotic-arm (4 stars, Grounding DINO + SAM2 3D localization, 2026-01); anygrasp_ros (CollaborativeRoboticsLab, 9 / 2026-09-15); contact_graspnet_ros2 (9 stars, self-described as work in progress). — GitHub search
- EmbodiedAgents' Vision component lifts 2D detections to metric 3D boxes using depth, feeds them into the MoveIt planning scene, and can run on local ONNX models on CPU. — [EmbodiedAgents README](https://github.com/automatika-robotics/embodied-agents)
- MoveIt Pro 10.0 includes SAM2/SAM3 segmentation behaviors (`SAM3Detect`, `GetMasks2DFromExemplar`, `GetMasks2DFromPointQuery`). It removed CLIPSeg and the L2G grasp behavior. — [MoveIt Pro 10.0 notes](https://docs.picknik.ai/release-notes/2026/09/01/10.0.0/)

### Inferences
- In Linux Docker on a Mac there is no Metal/MPS GPU, so PyTorch Grounding DINO or SAM2 inside the container runs on CPU and will be slow (seconds per frame). A practical design is to run perception natively on macOS (PyTorch MPS or MLX) and publish results into ROS via a bridge or HTTP. This is an inference; I did not benchmark it.
- AnyGrasp needs a licensed SDK and CUDA, so it is unlikely to fit this setup. For a parallel-jaw SO-101 doing tabletop picks, top-down grasps from detections plus depth are the pragmatic choice.

### Gaps
- I found no benchmarks of Grounding DINO, OWLv2 or SAM2 ROS nodes on Apple Silicon or the Raspberry Pi 5.
- I did not verify a dedicated OWLv2 ROS 2 node.

## 4. Commercial and semi-commercial stacks with language features (and what is free)

### Takeaway
MoveIt Pro is now the most AI-heavy commercial ROS 2 stack: VLA execution, a LeRobot-format data pipeline, SAM2/SAM3, Gemini-ER and an MCP server. Reportedly it has a free runtime license for robots with a BOM under $100k, but it is Linux-only for now (macOS "coming soon"). Intrinsic Flowstate is gated, with no self-serve access, although Intrinsic open-sourced "Intrinsic Core" ROS-compatible capabilities under Apache 2.0 in 2026. Viam has an agent/MCP route but no built-in natural-language arm control.

### Cited Findings
- MoveIt Pro: 10.0 requires Jazzy. The desktop app runs on Linux only; macOS and Windows are "coming soon". It runs on Jetson with JetPack 7.2. Licensing goes through the `moveit-pro-license` CLI with TPM or MAC fingerprinting. — [10.0 release notes](https://docs.picknik.ai/release-notes/2026/09/01/10.0.0/)
- MoveIt Pro pricing: a free runtime license for "standard robots" with a BOM under $100K; a "Team Ultimate" tier at $24,000/year. The source may be a beta pricing page, so this needs confirming. — [PickNik pricing (beta site)](https://beta01.picknik.ai/pricing); [picknik.ai/pricing](https://picknik.ai/pricing)
- MoveIt Pro 9.4 removed the experimental LLM Behavior Tree Builder in favor of coding-agent integration, and added Gemini Robotics-ER 1.6 in behavior trees. — [9.4.0 notes](https://docs.picknik.ai/release-notes/2026/06/24/9.4.0/)
- PickNik's open example workspace: moveit_pro_example_ws (17 / 2026-12-04 / BSD-3). — [repo](https://github.com/PickNikRobotics/moveit_pro_example_ws)
- Intrinsic Flowstate: gated or trusted-tester access, no public pricing (per aggregators). Top-30 submissions in the 2026 AI for Industry Challenge unlock Flowstate and the Intrinsic Vision Model. — [rfp.wiki (aggregator)](https://www.rfp.wiki/vendors/intrinsic). Intrinsic open-sourced foundational infrastructure in September 2026, and Intrinsic joined Google in February 2026. — [SiliconANGLE](https://siliconangle.com/2026/09/22/googles-robotics-unit-intrinsic-open-sources-its-foundational-infrastructure-for-intelligent-robots/); [TechCrunch](https://techcrunch.com/2026/02/25/alphabet-owned-robotics-software-company-intrinsic-joins-google)
- Viam: has docs for driving a machine from an AI agent through a cloud-hosted MCP server plus CLI/SDK. Arm commands are joint moves and StopAll. — [Viam docs](https://docs.viam.com/build-apps/use-viam-from-an-agent/); [Viam CLI](https://docs.viam.com/cli/drive-a-machine/)

### Inferences
- For a hobby SO-101, MoveIt Pro's free tier may be technically eligible. But it is Linux-only, it fingerprints hardware for licensing, and its value is in an NVIDIA-GPU workflow, so it is a poor fit for a Mac + Pi setup. Open-source MoveIt 2 + RAI or EmbodiedAgents fits better.

### Gaps
- I did not confirm on PickNik's main site that the free license is current.
- Viam pricing and Intrinsic Core's contents are unverified.

## 5. Language-commanded pick and place demos on SO-100/101 or similar cheap arms

### Takeaway
The SO-101 is well covered for ROS 2 *control* by ros-physical-ai/ros2_so_arm (MoveIt, ros2_control, Gazebo, MuJoCo, real hardware). Language-driven SO-101 demos exist, but mostly outside ROS or in simulation: EmbodiedAgents with GR00T in Isaac Sim, VELMA (Ollama + MCP in MuJoCo or lerobot), robot_MCP (SO-100 over MCP, no ROS), and vla_ros2 (SmolVLA in Gazebo). I found no documented real-hardware SO-101 + ROS 2 + LLM pick-and-place demo with significant adoption.

### Cited Findings
- **ros-physical-ai/ros2_so_arm** (106 / 2026-10-09 / BSD-3; formerly JafarAbdi/ros2_so_arm100): description, drivers and MoveIt config for SO-ARM100 and SO-ARM101, built on `feetech_ros2_driver` (48 / 2026-09-21). One launch file covers `hardware_type:=mock_components|real|gazebo|mujoco`, and the real port defaults to `/dev/LeRobotFollower`. — [README](https://github.com/ros-physical-ai/ros2_so_arm); [feetech_ros2_driver](https://github.com/ros-physical-ai/feetech_ros2_driver)
- Pavankv92/lerobot_ws (174 / 2025-07-09): ROS 2 package for the SO-ARM101 (Gazebo + MoveIt), used by lerobot-ros. — [repo](https://github.com/Pavankv92/lerobot_ws)
- Ar-Ray-code/so101_rpi_ros2 (1 / 2025-10-25): SO-101 ROS 2 environment for a Raspberry Pi. — [repo](https://github.com/Ar-Ray-code/so101_rpi_ros2)
- **VELMA** (Yunsmn, 2 / 2026-10-01): an SO-101 in MuJoCo, or a real arm via lerobot. An Ollama model (example: `gemma3:4b`) drives the arm through MCP tool calls, e.g. "pick up the red cube and place it in the container". It does not use ROS. — [glama listing](https://glama.ai/mcp/servers/Yunsmn/VELMA); [repo](https://github.com/Yunsmn/VELMA)
- **IliaLarchenko/robot_MCP** (89 / 2025-08-12 / Apache-2.0): a simple MCP server for SO-ARM100 control, without ROS. Stale since August 2025. — [repo](https://github.com/IliaLarchenko/robot_MCP)
- EmbodiedAgents: SO-101 + GR00T N1.7 in Isaac Sim, with a VLM-based stop condition. — [README](https://github.com/automatika-robotics/embodied-agents)
- vla_ros2: SmolVLA driving an SO-100-style arm in Gazebo through ROS 2. — [README](https://github.com/rsasaki0109/vla_ros2)
- An ASEE 2026 paper describes a low-cost arm commanded in natural language ("pick up the blue block"). — [ASEE paper](https://nemo.asee.org/public/conferences/374/papers/51339/download)
- The SO-ARM100 hardware repo is very active (8328 / 2026-11-20). — [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100)

### Inferences
- A realistic minimal stack for this setup:
  1. ros2_so_arm (MoveIt + feetech driver) running in Jazzy Docker. The arm's USB connection likely belongs on the Pi 5, because USB passthrough into Docker on macOS is awkward; this is an inference.
  2. A perception node producing 3D object poses from a camera.
  3. A few service wrappers (pick(object), place(location)).
  4. An agent layer (RAI with Ollama, EmbodiedAgents with a local or Ollama model, or ros-mcp-server with an MCP client) pointed at Ollama on the macOS host via `host.docker.internal`.
- The SO-101's 5-DoF + gripper kinematics limits which pose goals MoveIt can reach. Position-only or top-down grasp goals are advisable; this is general MoveIt knowledge and was not verified against an SO-101-specific source.

### Gaps
- I did not find ROSCon 2025 or 2026 talk recordings about SO-101 with LLMs.
- I could not verify real-hardware success rates for any of the SO-101 language demos.
- I could not read the VLArm (gconsigli, 2 stars) project details.
