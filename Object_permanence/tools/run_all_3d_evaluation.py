"""
Batch 3D Depth-Aware Evaluation Runner
Runs ALL videos in Object_permanence/data/input/ through the upgraded
3D Depth-Aware Object Permanence pipeline (YOLO-World + Norfair + Memory Bank + Depth-Anything-V2),
preserves per-video summary reports, and compiles a master CSV leaderboard.
"""

import os
import sys
import glob
import json
import time
import shutil
import pandas as pd

# Ensure Object_permanence root is working directory & importable
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.main import load_config, process_single_video
from src.depth_estimator import DepthEstimator
from src.reid_extractor import DeepReIDExtractor


def run_all_videos_3d(
    input_dir: str = "data/input",
    output_dir: str = "outputs/batch_3d_eval",
    config_path: str = "config/config.yaml",
):
    video_files = sorted(
        glob.glob(os.path.join(input_dir, "*.mp4"))
        + glob.glob(os.path.join(input_dir, "*.avi"))
        + glob.glob(os.path.join(input_dir, "*.mov"))
    )

    if not video_files:
        print(f"[ERROR] No videos found in '{input_dir}'.")
        return

    config = load_config(config_path)
    config.setdefault("depth", {})["enabled"] = True

    depth_cfg = config["depth"]
    depth_estimator = DepthEstimator(
        model_name=depth_cfg.get("model_name", "depth-anything/Depth-Anything-V2-Small-hf"),
        device=config.get("model", {}).get("device", "0"),
        temporal_smoothing=depth_cfg.get("temporal_smoothing", True),
        ema_alpha=float(depth_cfg.get("ema_alpha", 0.65)),
        interior_ratio=float(depth_cfg.get("interior_ratio", 0.60)),
    )

    reid_cfg = config.get("reid", {})
    reid_extractor = None
    if reid_cfg.get("enabled", True):
        reid_extractor = DeepReIDExtractor(
            weights_path=reid_cfg.get("weights_path", "weights/reid/osnet_x1_0_imagenet.pth"),
            device=config.get("model", {}).get("device", "0"),
        )

    reports_dir = os.path.join(output_dir, "reports")
    per_video_dir = os.path.join(reports_dir, "per_video_summaries")
    os.makedirs(per_video_dir, exist_ok=True)

    print(f"\n[INFO] Starting 3D Depth-Aware evaluation on {len(video_files)} videos...")
    leaderboard = []
    t_start = time.time()

    for idx, vpath in enumerate(video_files, 1):
        vname = os.path.basename(vpath)
        stem = os.path.splitext(vname)[0]
        target = "ball" if stem.lower().startswith("testball") else None

        print(f"\n[{idx}/{len(video_files)}] Evaluating: {vname} (target={target or 'Universal Open-World'})")
        t0 = time.time()
        try:
            ok = process_single_video(
                vpath,
                output_dir,
                config,
                target_class=target,
                depth_estimator=depth_estimator,
                reid_extractor=reid_extractor,
            )
            if ok:
                json_src = os.path.join(reports_dir, "summary.json")
                txt_src = os.path.join(reports_dir, "summary.txt")
                if os.path.exists(json_src):
                    shutil.copy2(json_src, os.path.join(per_video_dir, f"{stem}_summary.json"))
                    with open(json_src, "r", encoding="utf-8") as f:
                        rep = json.load(f)
                    m = rep.get("metrics", {})
                    mta = rep.get("model_tracking_accuracy_metrics", {})
                    ovr = rep.get("occlusion_veracity_metrics", {})
                    mb = rep.get("memory_bank_metrics", {})
                    leaderboard.append({
                        "video": vname,
                        "frames": rep.get("total_frames", 0),
                        "det_consistency_pct": m.get("detection_consistency_pct", 0.0),
                        "ops_pct": m.get("object_permanence_score_pct", 0.0),
                        "mta_pct": mta.get("model_tracking_accuracy_pct", 0.0),
                        "pwma_pct": m.get("physical_world_model_accuracy_pct", 0.0),
                        "ovr_pct": ovr.get("occlusion_veracity_ratio_pct", 100.0),
                        "verified_3d_track": ovr.get("verified_3d_track_occlusions", 0),
                        "verified_3d_scene": ovr.get("verified_3d_scene_occlusions", 0),
                        "in_front_rejected": ovr.get("rejected_in_front_false_positives", 0),
                        "phantom_vanishings": ovr.get("phantom_disappearances", 0),
                        "mean_reid_sim": mb.get("mean_reid_similarity"),
                        "mean_depth_err_z": mb.get("mean_depth_prediction_error_z"),
                        "sai_pct": m.get("semantic_alignment_index_pct", 100.0),
                        "pvr_per_min": m.get("physical_violation_rate_per_min", 0.0),
                        "elapsed_sec": round(time.time() - t0, 2),
                    })
                if os.path.exists(txt_src):
                    shutil.copy2(txt_src, os.path.join(per_video_dir, f"{stem}_summary.txt"))
        except Exception as e:
            print(f"[ERROR] Failed on {vname}: {e}")

    if leaderboard:
        csv_path = os.path.join(reports_dir, "all_videos_3d_leaderboard.csv")
        pd.DataFrame(leaderboard).to_csv(csv_path, index=False)
        print(f"\n[DONE] Evaluated {len(leaderboard)}/{len(video_files)} videos in {time.time() - t_start:.1f}s")
        print(f"[DONE] Master 3D Leaderboard saved to: {csv_path}")


if __name__ == "__main__":
    run_all_videos_3d()
