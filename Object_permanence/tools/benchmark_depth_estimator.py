"""
Benchmark Depth Estimator Tool
Scans all input videos in Object_permanence/data/input/, runs Depth Anything V2,
measures GPU inference speed (FPS / Latency), verifies depth stability, and
outputs sample side-by-side RGB vs. Depth heatmap visualizations.
"""

import os
import sys
import time
import glob
import cv2
import torch
import numpy as np
from tqdm import tqdm

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
from depth_estimator import DepthEstimator


def benchmark_all_input_videos(
    input_dir: str = "Object_permanence/data/input",
    output_dir: str = "outputs/depth_visualizations",
    max_frames_per_video: int = 60,
    save_sample_images: bool = True,
):
    print("\n" + "=" * 70)
    print(" 3D DEPTH ESTIMATOR (DEPTH ANYTHING V2) PERFORMANCE BENCHMARK")
    print("=" * 70)

    # Find all mp4 files
    video_paths = sorted(glob.glob(os.path.join(input_dir, "*.mp4")))
    if not video_paths:
        print(f"[ERROR] No .mp4 videos found in: {input_dir}")
        return

    print(f"[INFO] Found {len(video_paths)} videos in '{input_dir}'")
    print(f"[INFO] Benchmark mode: Evaluating up to {max_frames_per_video} frames per video")
    os.makedirs(output_dir, exist_ok=True)

    # Initialize DepthEstimator
    t_load_start = time.time()
    estimator = DepthEstimator()
    t_load = time.time() - t_load_start
    print(f"[INFO] Model initialized on {estimator.device} in {t_load:.2f} seconds.\n")

    results = []

    for idx, vpath in enumerate(video_paths, 1):
        vname = os.path.basename(vpath)
        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            print(f"[{idx}/{len(video_paths)}] Skipping unreadable: {vname}")
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps_in = cap.get(cv2.CAP_PROP_FPS)

        frames_to_test = min(total_frames, max_frames_per_video)
        estimator.reset()

        latencies = []
        depth_mins = []
        depth_maxs = []
        depth_means = []

        sample_saved = False

        for f_idx in range(frames_to_test):
            ret, frame = cap.read()
            if not ret:
                break

            # Measure inference time
            t0 = time.perf_counter()
            dmap = estimator.estimate_depth_map(frame)
            t_infer = (time.perf_counter() - t0) * 1000.0  # ms
            latencies.append(t_infer)

            depth_mins.append(float(dmap.min()))
            depth_maxs.append(float(dmap.max()))
            depth_means.append(float(dmap.mean()))

            # Save sample side-by-side comparison on frame 15
            if save_sample_images and not sample_saved and f_idx >= min(15, frames_to_test - 1):
                heatmap = estimator.colorize_depth(dmap)
                # Stack RGB and Depth side-by-side
                side_by_side = np.hstack([frame, heatmap])
                
                # Add text overlay
                cv2.putText(side_by_side, f"{vname} | Frame {f_idx}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
                cv2.putText(side_by_side, "Original RGB", (20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.putText(side_by_side, "Depth Map (Inferno: Yellow=Far, Dark=Near)", (w + 20, h - 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

                out_img_path = os.path.join(output_dir, f"{os.path.splitext(vname)[0]}_depth.jpg")
                cv2.imwrite(out_img_path, side_by_side)
                sample_saved = True

        cap.release()

        if latencies:
            avg_lat = float(np.mean(latencies))
            fps_eval = 1000.0 / avg_lat if avg_lat > 0 else 0.0
            min_lat = float(np.min(latencies))
            max_lat = float(np.max(latencies))
            avg_d = float(np.mean(depth_means))

            results.append({
                "video": vname,
                "res": f"{w}x{h}",
                "tested_frames": len(latencies),
                "avg_ms": avg_lat,
                "fps": fps_eval,
                "mean_depth": avg_d,
            })

            print(f"[{idx:02d}/{len(video_paths)}] {vname[:35]:<35} | {w}x{h:<9} | {avg_lat:5.1f} ms ({fps_eval:4.1f} FPS) | Mean Depth: {avg_d:.3f}")

    # Final summary table
    print("\n" + "=" * 80)
    print(" DEPTH ANYTHING V2 BENCHMARK SUMMARY (RTX GPU)")
    print("=" * 80)
    print(f"{'Video Name':<38} {'Resolution':<12} {'Frames':<8} {'Latency':<10} {'Speed (FPS)':<10}")
    print("-" * 80)

    for r in results:
        print(f"{r['video'][:36]:<38} {r['res']:<12} {r['tested_frames']:<8} {r['avg_ms']:5.1f} ms   {r['fps']:5.1f} FPS")

    all_lat = [r['avg_ms'] for r in results]
    all_fps = [r['fps'] for r in results]

    print("-" * 80)
    print(f"Total Videos Processed:    {len(results)}")
    print(f"Overall Average Latency:   {np.mean(all_lat):.2f} ms / frame")
    print(f"Overall Average Speed:     {np.mean(all_fps):.2f} FPS")
    if torch.cuda.is_available():
        mem_alloc = torch.cuda.memory_allocated() / (1024**2)
        mem_res = torch.cuda.memory_reserved() / (1024**2)
        print(f"GPU VRAM Allocated:        {mem_alloc:.1f} MB (Reserved: {mem_res:.1f} MB)")
    print(f"Side-by-side Visuals:      {output_dir}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    benchmark_all_input_videos()
