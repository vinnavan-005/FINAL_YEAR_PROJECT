# 🔬 Physical Object Permanence & Temporal Identity Evaluation Framework — Project & Agent Walkthrough

> **Purpose of this file:** Complete onboarding guide for teammates and AI coding agents cloning this repository from GitHub. It documents **what is implemented**, **how the end-to-end workflow operates**, **where every code module, dataset, weight, and output lives**, **how to set up missing git-ignored weights after cloning**, and **exact commands to run single videos or the full 53-video benchmark**.

---

## 📑 Table of Contents
1. [Project Status & Implemented Stages](#1-project-status--implemented-stages)
2. [End-to-End Operational Workflow](#2-end-to-end-operational-workflow)
3. [Repository, Code & Data Map](#3-repository-code--data-map)
4. [Fresh-Clone Setup Guide (Environment & Weights)](#4-fresh-clone-setup-guide-environment--weights)
5. [How to Run the Project (CLI Reference & Batch Scripts)](#5-how-to-run-the-project-cli-reference--batch-scripts)
6. [Understanding the 4-Tier Evaluation Metrics & CSV Outputs](#6-understanding-the-4-tier-evaluation-metrics--csv-outputs)
7. [Verified Stage 4B Benchmark Reference Results (53 Videos)](#7-verified-stage-4b-benchmark-reference-results-53-videos)
8. [Phase-II Remaining Future Work](#8-phase-ii-remaining-future-work)

---

## 1. Project Status & Implemented Stages

This framework audits **physical commonsense**, **3D occlusion ordering**, and **temporal identity conservation** in AI-generated videos (e.g., OpenAI Sora, Google Veo / Veo3, Kuaishou Kling, THUDM CogVideo, Tencent Hunyuan, Alibaba Wanx, StepFun StepVideo, Pika/VidProM, and synthetic CGI physics baselines).

| Stage | Feature | Status | Core Module(s) |
| :--- | :--- | :--- | :--- |
| **Phase-I Baseline** | Open-vocab detection (`YOLOv8x-Worldv2`), Norfair 2D Kalman tracker, CIELAB/Aspect Ratio attributes, `CLIP ViT-B/32` semantic verifier, 4-state Memory Bank FSM, 4-tier protocol (`MTA`, `PWMA`, `OVR`, `SAI`) | **Done** | `detector_tracker.py`, `memory_bank.py`, `metrics.py`, `permanence_analyzer.py` |
| **Stage 4A** | Monocular 3D depth estimation (`Depth-Anything-V2-Small-hf`), EMA smoothing (`0.65`), trimmed 60% inner crop sampling, Gate 1 3D barrier ordering (`Z_obj > Z_barrier`) & in-front rejection | **Done** | `depth_estimator.py`, `metrics.py` |
| **Stage 3** | Deep visual appearance Re-ID (`OSNet-x1.0`, 512-D L2-normalized embeddings), rolling EMA prototypes (`0.20`), hybrid association matching & search-corridor expansion (`0.72 -> 0.55`) | **Done** | `reid_extractor.py`, `memory_bank.py` |
| **Stage 4B** | Full **6D** kinematic state `[px, py, Z, vx, vy, vz]`, clipped EMA depth velocity `vz`, 3D dead-reckoning `Z_hat(t)`, sustained ghost-window scene occlusion verification | **Done** | `memory_bank.py`, `metrics.py` |
| **Phase-II Roadmap** | Shot/Scene Boundary Detection, Camera Ego-Motion / Metric SE(3) Compensation, Human Alignment Study, Closed-Loop Diffusion / DPO Feedback | **Pending** | See `phase2_proposed_future_work.png` |

---

## 2. End-to-End Operational Workflow

```text
Raw Video + Optional Prompt / Target Class
   │
   ▼
1. Video Ingestion & Frame Streaming (VideoProcessor)
   │   Reads FPS, resolution, total frames, initializes annotated MP4 writer.
   ▼
2. Multimodal Per-Frame Sensory Extraction
   ├── Open-Vocabulary Detection: YOLOv8x-Worldv2 (conf >= 0.28, IoU >= 0.35, imgsz=640)
   ├── Physical & Semantic Attributes: Geometry, central 60% CIELAB color, CLIP ViT-B/32 crop grounding
   ├── 3D Relative Depth Map: Depth-Anything-V2-Small-hf -> Z in [0.0=closest, 1.0=farthest], EMA alpha=0.65
   └── Deep Visual Re-ID Embeddings: OSNet-x1.0 on 224x224 crops -> 512-D L2 vectors
   │
   ▼
3. 2D Kalman Tracking & 6D State Maintenance
   │   Norfair IoU tracker (threshold=0.7, hit_max=5) hands tracks to PersistentMemoryBank.
   │
   ├── Object Detected (VISIBLE):
   │     • Updates 6D vector [px, py, Z, vx, vy, vz] (vz step-clipped to [-0.05, +0.05], alpha=0.50)
   │     • Rolls OSNet visual prototype (80/20 EMA) & CIELAB color prototype (Delta-E < 22.0)
   │     • Monitors 5-frame hysteresis for plain-sight color morphing
   │
   └── Detection Lost (OCCLUDED -> OUT_OF_BOUNDS / LOST):
         4. 3D Ballistic Dead-Reckoning & Ghost Scene Depth Probing
            • P_pred(t) = P_last + V * dt  |  Z_hat(t) = clip(Z_last + vz * dt, 0, 1)
            • Samples live scene depth at ghost box (ghost_scene_depth_z)
            • Marks OUT_OF_BOUNDS beyond 20px border, LOST after 90 occluded frames
            ▼
         5. Hybrid 3D + OSNet Re-Identification
            • Rejects visual mismatches (cos_sim < 0.30); widens spatial corridor to 0.55 on cos_sim >= 0.72
            • Matches via weighted kinematic (spatial + area + 15% 3D Z-error) + 35% OSNet appearance cost
            • Audits pre/post occlusion scale, aspect ratio, and CIELAB Delta-E morphing
   │
   ▼
6. Lifecycle Analysis, 3D Gate 1 Veracity & 4-Tier Scoring
   │   • Classifies gaps >= 3 frames (Successful Re-ID / ID Switch / Permanent Loss)
   │   • Gate 1 OVR: Verifies boundary exits, 3D barrier ordering (Z_obj > Z_barrier + 0.02),
   │     in-front vanishing rejections (Z_obj <= Z_barrier), and sustained ghost-window scene occluders
   │   • Computes MTA, PWMA, PVR (/min), OVR, and entropy-gated SAI
   ▼
7. Deliverable Generation
       Exports annotated video (.mp4), 5 per-video CSV logs, JSON/TXT summary, and Matplotlib plots.
```

---

## 3. Repository, Code & Data Map

For an AI agent or developer exploring this repository:

```text
FINAL_YEAR_PROJECT/  (Repo Root)
├── main.py                                    # Root CLI wrapper -> changes CWD to Object_permanence/ & runs src/main.py
├── requirements.txt                           # Python dependencies (torch 2.6+cu124, transformers, ultralytics, norfair, etc.)
├── WALKTHROUGH.md                             # THIS FILE — complete architecture, workflow & onboarding guide
├── README.md                                  # Quick-start project summary
├── .gitignore                                 # Excludes weights (*.pt, *.pth), venv/, batch annotated MP4s, temp scratch files
│
├── Object_permanence/                         # Core application & evaluation workspace
│   ├── config/
│   │   └── config.yaml                        # Active pipeline config (YOLO, Norfair, Depth-Anything-V2, OSNet Re-ID params)
│   │
│   ├── src/                                   # Core source code modules
│   │   ├── main.py                            # CLI parser & end-to-end process_single_video / batch loop
│   │   ├── detector_tracker.py                # YOLOv8x-Worldv2, Norfair Kalman tracker, CIELAB attributes, CLIPSemanticVerifier
│   │   ├── depth_estimator.py                 # DepthEstimator (Depth-Anything-V2-Small-hf), EMA smoothing, 60% trimmed sampling
│   │   ├── reid_extractor.py                  # OSNet-x1.0 backbone & DeepReIDExtractor (512-D L2 embeddings)
│   │   ├── memory_bank.py                     # PersistentMemoryBank, 4-state FSM, 6D state, 3D dead-reckoning & Re-ID matching
│   │   ├── permanence_analyzer.py             # ObjectPermanenceAnalyzer (gaps >= 3 frames, ID switches, recoveries)
│   │   ├── metrics.py                         # MetricsCalculator (MTA, PWMA, 3D-OVR with sustained ghost window, SAI, PVR)
│   │   ├── video_processor.py                 # OpenCV streaming & HUD/dashed ghost-box rendering
│   │   └── visualization.py                   # PermanenceVisualizer (track trajectories & summary metric charts)
│   │
│   ├── tools/                                 # Evaluation & dataset utilities
│   │   ├── run_all_3d_evaluation.py           # Runs full 53-video Stage 4B benchmark & generates all_videos_3d_leaderboard.csv
│   │   ├── benchmark_depth_estimator.py       # Standalone Stage 4A depth estimation benchmark tool
│   │   └── stream_vidprom_dataset.py          # Streams/downloads VidProM evaluation clips
│   │
│   ├── data/                                  # Benchmark & dataset video storage
│   │   ├── input/                             # PRIMARY BENCHMARK CORPUS: 53 .mp4 test videos across 8 AI models + CGI
│   │   ├── input/vidprom/                     # 6 additional Pika / VidProM stress-test videos
│   │   └── vidprom_dataset/                   # 20 VidProM clips + metadata.csv + dataset_summary.json
│   │
│   ├── weights/                               # Model weights (EXCLUDED in Git via .gitignore — see Setup Guide below!)
│   │   ├── clip/ViT-B-32.pt                   # OpenAI CLIP ViT-B/32 weights (optional fallback if missing)
│   │   ├── reid/osnet_x1_0_imagenet.pth       # OSNet-x1.0 ImageNet weights (REQUIRED unless passing --no_reid)
│   │   └── yolov8x-worldv2.pt                 # YOLO-World v2 weights (also checked in Object_permanence/)
│   │
│   ├── outputs/
│   │   ├── batch_3d_eval/
│   │   │   ├── reports/
│   │   │   │   ├── all_videos_3d_leaderboard.csv  # Master Stage 4B CSV metrics across all 53 videos
│   │   │   │   ├── per_video_summaries/           # Per-video summary.json files
│   │   │   │   └── *_detections.csv, *_events.csv, *_memory_lifecycle.csv, *_memory_recoveries.csv, *_attribute_consistency.csv
│   │   │   └── plots/                         # Batch event & metric PNGs
│   │   ├── annotated_videos/                  # Lightweight demo annotated MP4s (large batch MP4s are git-ignored)
│   │   ├── reports/                           # Single-video run outputs (summary.txt, summary.json, CSVs)
│   │   └── plots/                             # Single-video diagnostic PNG charts
│   │
│   ├── architecture_diagram.jpg               # Legacy baseline diagram
│   ├── architecture_diagram_updated.png       # Updated system diagram
│   └── Design thinking project report.pdf     # Full project report (pages 54-60 contain original IEEE paper)
│
├── Updated_Research_Paper_Object_Permanence_IEEE.docx       # Concise IEEE 2-column paper (~5 pages)
├── Updated_Research_Paper_Object_Permanence_IEEE_Full.docx  # Complete expanded IEEE paper (~7-8 pages, no cuts)
├── generate_updated_research_paper.py         # Generator script reproducing the IEEE .docx files + Fig. 1
├── architecture_diagram_flowchart.png         # Flowchart version of architecture diagram
├── phase2_proposed_future_work.png            # Visual Phase-II roadmap showing completed vs remaining work
└── Model_Accuracy_Calculation_Methodology.pdf # Detailed 4-tier formula reference PDF
```

---

## 4. Fresh-Clone Setup Guide (Environment & Weights)

Because GitHub enforces a 100 MB file limit, binary weights (`*.pt`, `*.pth`) are **not stored in Git**. A teammate cloning the repo cleanly must perform Steps 4.1 and 4.2 once.

### 4.1 Create Virtual Environment & Install Packages
Run from the repository root (`FINAL_YEAR_PROJECT/`):

```powershell
# Allow local PowerShell script execution for this terminal session
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned

# Create and activate virtual environment (Python 3.12 recommended)
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install all required dependencies
pip install -r requirements.txt
```

Verify CUDA GPU availability in PyTorch:
```powershell
python -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### 4.2 Model Weights Setup (Important!)
1. **`osnet_x1_0_imagenet.pth` (Stage 3 Re-ID — Required unless `--no_reid` is used):**
   - Place the OSNet-x1.0 ImageNet checkpoint at:  
     `Object_permanence/weights/reid/osnet_x1_0_imagenet.pth`
   - Note: `DeepReIDExtractor` in `Object_permanence/src/reid_extractor.py` raises `FileNotFoundError` if this file is missing and `reid.enabled: true`. If your teammate hasn't copied this file yet, they can pass `--no_reid` temporarily.
2. **`yolov8x-worldv2.pt` (Stage 1 Detector):**
   - Place at `Object_permanence/weights/yolov8x-worldv2.pt` (or `Object_permanence/yolov8x-worldv2.pt`). Ultralytics will also auto-download `yolov8x-worldv2.pt` on first run if internet access is available.
3. **`ViT-B-32.pt` (CLIP Semantic Verifier — Optional/Recommended):**
   - Place at `Object_permanence/weights/clip/ViT-B-32.pt`. If absent, the pipeline prints a warning and continues without CLIP zero-shot label pruning.
4. **`depth-anything/Depth-Anything-V2-Small-hf` (Stage 4A/4B 3D Depth):**
   - Downloaded automatically from HuggingFace Hub on first execution and cached locally by `transformers`.

---

## 5. How to Run the Project (CLI Reference & Batch Scripts)

Always run commands from the repository root (`FINAL_YEAR_PROJECT/`) with `venv` activated.

### A. Single Video Evaluation (Full Stage 4B 3D + Re-ID)
- **Target-filtered evaluation** (e.g., isolate `"ball"` on synthetic CGI tests):
  ```powershell
  python main.py --input Object_permanence/data/input/TESTBALL3.mp4 --target ball
  ```
- **Universal open-vocabulary evaluation** (auto-detects all physical objects & barriers):
  ```powershell
  python main.py --input Object_permanence/data/input/sora_a_bird_is_behind_a_tree_then_the_bi.mp4
  ```
- **Custom open-vocabulary prompts** (comma-separated classes):
  ```powershell
  python main.py --input Object_permanence/data/input/cogvideo_dog_behind_chair.mp4 --prompts "dog, chair"
  ```

### B. Full 53-Video Benchmark Evaluation (Recommended for Batch Testing)
Runs every `.mp4` in `Object_permanence/data/input/`, automatically passes `--target ball` on `TESTBALL*` clips, reuses shared GPU instances of `DepthEstimator` and `DeepReIDExtractor`, writes outputs to `Object_permanence/outputs/batch_3d_eval/`, and compiles `all_videos_3d_leaderboard.csv`:

```powershell
python Object_permanence/tools/run_all_3d_evaluation.py
```

Or run any arbitrary folder via `main.py --input_dir`:
```powershell
python main.py --input_dir Object_permanence/data/input/vidprom --output Object_permanence/outputs/vidprom_eval
```

### C. Running Ablation Modes via CLI Flags
| Flag(s) | Pipeline Mode Executed |
| :--- | :--- |
| *(none — default)* | **Full Stage 4B:** `YOLO-World + Norfair + Depth-Anything-V2 (6D [px,py,Z,vx,vy,vz]) + OSNet Re-ID + CLIP` |
| `--no_depth` | Disables 3D Depth Estimator (keeps OSNet Re-ID + 2D Memory Bank) |
| `--no_reid` | Disables OSNet Re-ID (keeps 3D Depth + 6D Kinematic Memory Bank; useful if `osnet_x1_0_imagenet.pth` is not yet copied) |
| `--no_depth --no_reid` | **Phase-I 2D Baseline:** Kinematic-only 2D tracking & Memory Bank |
| `--tracker bytetrack` | Switches short-term tracker from `norfair` to `bytetrack` |

---

## 6. Understanding the 4-Tier Evaluation Metrics & CSV Outputs

Every run exports structured logs in `<output>/reports/` and charts in `<output>/plots/`:

| File Pattern | Contents |
| :--- | :--- |
| `*_detections.csv` | Frame-by-frame bounding boxes, `track_id`, confidence, `width`, `height`, `area`, `aspect_ratio`, CIELAB color, `depth_z` |
| `*_memory_lifecycle.csv` | Continuous 6D state log per frame (`VISIBLE`/`OCCLUDED`/`OUT_OF_BOUNDS`/`LOST`, `vx`, `vy`, `vz`, `predicted_depth_z`, `ghost_scene_depth_z`) |
| `*_memory_recoveries.csv` | Every occlusion recovery event: gap duration, spatial prediction error (`px`), 3D depth error `|Z_obs - Z_hat|`, hybrid cost, `reid_similarity`, pre/post consistency |
| `*_attribute_consistency.csv` | Post-occlusion & plain-sight CIELAB $\Delta E$ color/shape morphing audits |
| `*_events.csv` | Classification of all missing-frame streaks $\ge 3$ (`SUCCESSFUL_REIDENTIFICATION`, `IDENTITY_SWITCH`, `DISAPPEARANCE_WITHOUT_RECOVERY`) |
| `summary.json` / `summary.txt` | Full 4-tier evaluation summary (`MTA`, `PWMA`, `OVR`, `SAI`, `OPS`, `PVR`) |

### Metric Summary
- **MTA (Model Tracking Accuracy):** `0.35 * IoU_Smoothness + 0.35 * Mean_Conf + 0.30 * Track_Lifespan_Coverage` — isolates detector/tracker quality.
- **PWMA (Physical World Model Accuracy):** `0.35 * OPS + 0.25 * ID_Consistency + 0.20 * Kinematic_Trajectory_Accuracy + 0.20 * Attribute_Stability`.
- **OVR (3D Occlusion Veracity Ratio):** Fraction of disappearances justified by frame boundary exits, depth-verified 3D barriers (`Z_obj > Z_barrier + 0.02`), or sustained 3D ghost-window scene cover — exposing both **Phantom Vanishings** and **In-Front Depth Violations**.
- **SAI (Semantic Alignment Index):** Target prompt grounding $\times$ dominant-class temporal stability, using Shannon entropy $H(C)$ + CLIP zero-shot verification to filter detector label flicker.

---

## 7. Verified Stage 4B Benchmark Reference Results (53 Videos)

When your teammate runs `python Object_permanence/tools/run_all_3d_evaluation.py` across `Object_permanence/data/input/` (`53` videos, `8,990` frames total), results should closely match the committed baseline in `Object_permanence/outputs/batch_3d_eval/reports/all_videos_3d_leaderboard.csv`:

| Overall Corpus Metric (53 Videos, Stage 4B) | Verified Value |
| :--- | :--- |
| **Mean Model Tracking Accuracy (MTA)** | `81.71%` |
| **Mean Physical World Model Accuracy (PWMA)** | `90.24%` |
| **Mean Object Permanence Score (OPS)** | `90.25%` |
| **Mean 3D Occlusion Veracity Ratio (OVR)** | `82.64%` *(up +5.48 pp vs 2D kinematics)* |
| **Mean Semantic Alignment Index (SAI)** | `83.40%` |
| **Verified 3D Track / 3D Scene Occlusions** | `142` Track / `31` Scene *(up from 16 in Stage 4A)* |
| **In-Front Rejected / Phantom Vanishings** | `49` In-Front / `59` Phantom *(down from 74)* |
| **Mean OSNet Re-ID Cosine Similarity (33 recovery clips)** | `0.8145` |
| **Mean Axial Depth Prediction Error** (`|Z_obs - Z_hat|`) | `0.1679` *(median `0.1688`)* |
| **Synthetic / CGI Physics Baseline OVR (`6` clips)** | `100.00%` |

---

## 8. Phase-II Remaining Future Work

All **Phase-I + Stage 3 (OSNet) + Stage 4A (3D Depth) + Stage 4B (6D Kinematics)** modules are completed and operational. Remaining Phase-II extensions (illustrated in `phase2_proposed_future_work.png`) are:
1. **Automated Scene & Shot Boundary Detection:** Suspend/segment Memory Bank FSM updates across hard camera cuts and dissolves so multi-shot clips do not incur false vanishing penalties.
2. **Camera Ego-Motion & Metric SE(3) Compensation:** Subtract global background optical flow/homography from tracked `(vx, vy, vz)` velocities during heavy camera pans and zooms.
3. **Large-Scale Multi-Shot Dataset & Human Correlation:** Scale beyond 53 clips and calibrate `OVR`/`PWMA` against human physics ratings.
4. **Closed-Loop Diffusion Feedback & DPO Reward Guidance:** Use `PWMA`, `3D-OVR`, and `SAI` scores to guide video diffusion fine-tuning and inference-time re-ranking.
