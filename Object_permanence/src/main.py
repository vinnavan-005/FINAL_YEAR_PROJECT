import os
import sys
import argparse
import yaml
import glob
import pandas as pd
from tqdm import tqdm

# Ensure src modules are resolvable
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.video_processor import VideoProcessor
from src.detector_tracker import ObjectDetectorTracker
from src.permanence_analyzer import ObjectPermanenceAnalyzer
from src.metrics import MetricsCalculator
from src.visualization import PermanenceVisualizer
from src.memory_bank import PersistentMemoryBank
from src.depth_estimator import DepthEstimator
from src.reid_extractor import DeepReIDExtractor

def load_config(config_path: str) -> dict:
    if not os.path.exists(config_path):
        print(f"[WARNING] Config file '{config_path}' not found. Using default settings.")
        return {}
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def process_single_video(
    video_path: str,
    output_base_dir: str,
    config: dict,
    target_class: str = None,
    prompts: list = None,
    depth_estimator: DepthEstimator = None,
    reid_extractor: DeepReIDExtractor = None,
):
    print(f"\n==================================================")
    print(f" PROCESSING VIDEO: {video_path}")
    print(f"==================================================")

    # Resolve output subdirectories
    video_basename = os.path.splitext(os.path.basename(video_path))[0]
    annotated_video_dir = os.path.join(output_base_dir, "annotated_videos")
    reports_dir = os.path.join(output_base_dir, "reports")
    plots_dir = os.path.join(output_base_dir, "plots")
    
    os.makedirs(annotated_video_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    # 1. Video Processing & Metadata
    try:
        vp = VideoProcessor(video_path)
    except Exception as e:
        print(f"[ERROR] Failed to initialize video processor: {e}")
        return False

    v_info = vp.get_info()
    print(f"[INFO] Resolution: {v_info['width']}x{v_info['height']} | FPS: {v_info['fps']} | Total Frames: {v_info['total_frames']}")

    # 2. Object Detector & Tracker Setup
    model_cfg = config.get("model", {})
    tracker_cfg = config.get("tracker", {})
    weights = model_cfg.get("yolo_weights", "weights/custom_ball_yolov8n.pt")
    tracker_type = tracker_cfg.get("type", "norfair")
    tracker_config = model_cfg.get("tracker_config", "bytetrack.yaml")
    conf_thresh = model_cfg.get("conf_threshold", 0.15)
    iou_thresh = model_cfg.get("iou_threshold", 0.35)
    img_size = model_cfg.get("img_size", 640)
    device = model_cfg.get("device", "0")
    # Universal Zero-Code Open-World Pipeline: Works on ANY video automatically
    weights = model_cfg.get("yolo_weights", "weights/yolov8x-worldv2.pt")
    
    if prompts:
        custom_prompts = prompts
        print(f"[INFO] Using explicit target prompts: {custom_prompts}")
    elif target_class:
        custom_prompts = [target_class]
        print(f"[INFO] Using explicit target class: {custom_prompts}")
    else:
        custom_prompts = model_cfg.get("custom_prompts", None)
        print(f"[INFO] Universal Open-World Mode Active: Model automatically discovers and tracks physical entities.")

    detector_tracker = ObjectDetectorTracker(
        weights=weights,
        tracker_type=tracker_type,
        tracker_config=tracker_config,
        conf_threshold=conf_thresh,
        iou_threshold=iou_thresh,
        img_size=img_size,
        device=device,
        target_class=target_class,
        custom_prompts=custom_prompts,
        norfair_distance_function=tracker_cfg.get("distance_function", "iou"),
        norfair_distance_threshold=tracker_cfg.get("distance_threshold", 0.7),
        norfair_hit_counter_max=tracker_cfg.get("hit_counter_max", 15),
        norfair_initialization_delay=tracker_cfg.get("initialization_delay", 1),
        norfair_past_detections_length=tracker_cfg.get("past_detections_length", 5)
    )

    # 50% Milestone + Stage 3 Re-ID + Stage 4B 3D Kinematics: Initialize Persistent Memory Bank
    mem_cfg = config.get("memory_bank", {})
    reid_cfg = config.get("reid", {})
    depth_cfg = config.get("depth", {})
    mem_enabled = mem_cfg.get("enabled", True)
    render_ghost_boxes = mem_cfg.get("render_ghost_boxes", True)
    memory_bank = None
    if mem_enabled:
        memory_bank = PersistentMemoryBank(
            frame_width=v_info['width'],
            frame_height=v_info['height'],
            max_reappearance_gap=mem_cfg.get("max_reappearance_gap", 90),
            spatial_proximity_thresh=mem_cfg.get("spatial_proximity_thresh", 0.35),
            size_similarity_thresh=mem_cfg.get("size_similarity_thresh", 0.60),
            reid_min_similarity=float(reid_cfg.get("min_similarity", 0.30)),
            reid_strong_match_thresh=float(reid_cfg.get("strong_match_thresh", 0.72)),
            reid_appearance_weight=float(reid_cfg.get("appearance_weight", 0.35)),
            kinematic_3d_enabled=bool(depth_cfg.get("enabled", True) and depth_cfg.get("kinematic_3d", True)),
            kinematic_3d_weight=float(depth_cfg.get("kinematic_3d_weight", 0.15)),
            depth_vel_alpha=float(depth_cfg.get("depth_vel_ema_alpha", 0.50)),
        )
        print(f"[INFO] Persistent Memory Bank ACTIVE (3D Kinematics={'ON' if memory_bank.kinematic_3d_enabled else 'OFF'}).")

    # Stage 3: Deep Visual Feature Re-ID (OSNet-x1.0)
    reid_enabled = reid_cfg.get("enabled", True)
    active_reid_extractor = None
    if reid_enabled and mem_enabled:
        if reid_extractor is not None:
            active_reid_extractor = reid_extractor
        else:
            try:
                active_reid_extractor = DeepReIDExtractor(
                    weights_path=reid_cfg.get("weights_path", "weights/reid/osnet_x1_0_imagenet.pth"),
                    device=device,
                )
            except Exception as e:
                print(f"[WARNING] OSNet Re-ID failed to initialize ({e}). Proceeding with kinematic Re-ID.")
                active_reid_extractor = None
    if active_reid_extractor is not None:
        print(f"[INFO] Stage 3 Deep Visual Re-ID ACTIVE (OSNet-x1.0 512-D embeddings, weight={reid_cfg.get('appearance_weight', 0.35)}).")
    else:
        print("[INFO] Stage 3 Deep Visual Re-ID DISABLED (Running kinematic + scale cost only).")

    # 3D Depth-Aware Occlusion Module (Phase 2)
    depth_cfg = config.get("depth", {})
    depth_enabled = depth_cfg.get("enabled", True)
    depth_margin = float(depth_cfg.get("margin", 0.02))
    active_depth_estimator = None
    if depth_enabled:
        if depth_estimator is not None:
            active_depth_estimator = depth_estimator
            active_depth_estimator.reset()
        else:
            try:
                active_depth_estimator = DepthEstimator(
                    model_name=depth_cfg.get("model_name", "depth-anything/Depth-Anything-V2-Small-hf"),
                    device=device,
                    temporal_smoothing=depth_cfg.get("temporal_smoothing", True),
                    ema_alpha=float(depth_cfg.get("ema_alpha", 0.65)),
                    interior_ratio=float(depth_cfg.get("interior_ratio", 0.60)),
                )
            except Exception as e:
                print(f"[WARNING] 3D Depth Estimator failed to initialize ({e}). Falling back to 2D baseline.")
                active_depth_estimator = None
    if active_depth_estimator is not None:
        print(f"[INFO] 3D Depth-Aware Occlusion ACTIVE (margin={depth_margin}, interior_ratio={active_depth_estimator.interior_ratio}).")
    else:
        print("[INFO] 3D Depth-Aware Occlusion DISABLED (Running 2D Baseline).")

    output_video_path = os.path.join(annotated_video_dir, f"{video_basename}_annotated.mp4")
    vp.setup_writer(output_video_path)

    print(f"[INFO] Executing YOLO + {tracker_type.capitalize()} Tracker + Memory Bank on frames...")
    
    # 3. Frame-by-Frame Detection, Memory State Updating & Rendering
    persistent_detections_history = []
    last_print_frame = 0
    prev_recovery_count = 0

    for frame_idx, frame in tqdm(vp.read_frames(), total=v_info['total_frames'], desc="Processing"):
        # Track objects with Norfair / active tracker
        raw_detections = detector_tracker.process_frame(frame, frame_idx)

        # Estimate 3D relative depth map Z(x,y) if enabled
        depth_map = active_depth_estimator.estimate_depth_map(frame) if active_depth_estimator is not None else None
        
        ghost_predictions = []
        if memory_bank is not None:
            # Memory Bank: track reconciliation, kinematic update, dead-reckoning extrapolation, 3D depth probing
            frame_detections, ghost_predictions = memory_bank.update(
                frame_idx,
                raw_detections,
                depth_map=depth_map,
                depth_estimator=active_depth_estimator,
                frame=frame,
                reid_extractor=active_reid_extractor,
            )
            persistent_detections_history.extend(frame_detections)

            # Check if a new recovery or plain-sight attribute audit occurred
            if len(memory_bank.attribute_audits) > prev_recovery_count:
                latest_audit = memory_bank.attribute_audits[-1]
                prev_recovery_count = len(memory_bank.attribute_audits)
                morph_str = "MORPHED! (AI Inconsistency)" if not latest_audit['color_preserved'] else "PRESERVED"
                gap = latest_audit.get('occlusion_gap_frames', 0)
                event_name = f"re-identified after {gap} frames of occlusion" if gap > 0 else "verified in plain sight"
                print(f"\n[ATTRIBUTE AUDIT @ Frame {frame_idx:03d}] ID {latest_audit['master_track_id']} ({latest_audit['class_name']}) {event_name}:")
                print(f"   Scale: {latest_audit['pre_size']} -> {latest_audit['post_size']} (Consistency: {latest_audit['size_consistency_pct']}%)")
                print(f"   Shape: {latest_audit['pre_shape']} -> {latest_audit['post_shape']} (Consistency: {latest_audit['shape_consistency_pct']}%)")
                print(f"   Color: {latest_audit['pre_color']} -> {latest_audit['post_color']} [{morph_str}]")
                print(f"   Overall Attribute Score: {latest_audit['overall_attribute_score_pct']}%\n")
        else:
            frame_detections = raw_detections

        # Print periodic attribute snapshot to console
        if frame_idx == 1 or (frame_idx - last_print_frame >= 30 and frame_detections):
            last_print_frame = frame_idx
            rows = []
            for d in frame_detections:
                z_str = f" | Z: {d['depth_z']:.2f}" if d.get('depth_z') is not None else ""
                rows.append(
                    f"   [ID {d.get('track_id', '?')}] {d.get('class_name', 'obj'):<6} "
                    f"Conf: {d.get('confidence', 0)*100:>4.1f}% | "
                    f"Size: {d.get('width', 0):>3.0f}x{d.get('height', 0):<3.0f} ({d.get('area', 0):>6.0f}px) | "
                    f"AR: {d.get('aspect_ratio', 1.0):>4.2f} ({d.get('shape_type', 'N/A'):<17}) | "
                    f"Color: {d.get('color', 'N/A'):<7} | "
                    f"Pos: ({d.get('center_x', 0):>4.0f}, {d.get('center_y', 0):>4.0f}){z_str}"
                )
            if rows:
                print(f"\n--- [Frame {frame_idx:03d}/{v_info['total_frames']}] Active Entity Attributes ---")
                for r in rows:
                    print(r)
                print("-" * 80)

        # Render annotated frame with active detections and dead-reckoned ghost boxes
        draw_ghosts = ghost_predictions if render_ghost_boxes else None
        annotated_frame = vp.draw_annotations(frame, frame_idx, frame_detections, ghost_predictions=draw_ghosts)
        vp.write_frame(annotated_frame)

    vp.close()
    
    # 4. Save Detections History CSV
    detections_csv = os.path.join(reports_dir, f"{video_basename}_detections.csv")
    if memory_bank is not None and persistent_detections_history:
        detections_df = pd.DataFrame(persistent_detections_history)
        detections_df.to_csv(detections_csv, index=False)
        print(f"[INFO] Persistent detections history saved to: {detections_csv} ({len(detections_df)} records)")
    else:
        detections_df = detector_tracker.get_dataframe()
        detector_tracker.save_to_csv(detections_csv)

    # 4b. Export Memory Bank Lifecycle & Recoveries CSVs
    memory_metrics = None
    attribute_audits_csv = None
    lifecycle_df = None
    if memory_bank is not None:
        lifecycle_csv = os.path.join(reports_dir, f"{video_basename}_memory_lifecycle.csv")
        recoveries_csv = os.path.join(reports_dir, f"{video_basename}_memory_recoveries.csv")
        
        lifecycle_df = memory_bank.get_lifecycle_dataframe()
        recoveries_df = memory_bank.get_recoveries_dataframe()
        attribute_audits_df = memory_bank.get_attribute_audits_dataframe()
        
        lifecycle_df.to_csv(lifecycle_csv, index=False)
        recoveries_df.to_csv(recoveries_csv, index=False)
        print(f"[INFO] Memory Bank lifecycle log saved to: {lifecycle_csv} ({len(lifecycle_df)} records)")
        print(f"[INFO] Memory Bank recoveries log saved to: {recoveries_csv} ({len(recoveries_df)} recoveries)")
        
        if not attribute_audits_df.empty:
            attribute_audits_csv = os.path.join(reports_dir, f"{video_basename}_attribute_consistency.csv")
            attribute_audits_df.to_csv(attribute_audits_csv, index=False)
            print(f"[INFO] Attribute consistency audit saved to: {attribute_audits_csv} ({len(attribute_audits_df)} events)")
            
        memory_metrics = memory_bank.compute_50_percent_metrics()

    # 5. Permanence & Identity Switch Analysis
    analysis_cfg = config.get("analysis", {})
    analyzer = ObjectPermanenceAnalyzer(
        min_missing_frames=analysis_cfg.get("min_missing_frames", 3),
        max_reappearance_gap=analysis_cfg.get("max_reappearance_gap", 90),
        spatial_proximity_thresh=analysis_cfg.get("spatial_proximity_thresh", 0.35),
        size_similarity_thresh=analysis_cfg.get("size_similarity_thresh", 0.60),
        frame_width=v_info['width'],
        frame_height=v_info['height']
    )

    events_df, events_list = analyzer.analyze_permanence(detections_df)
    events_csv = os.path.join(reports_dir, f"{video_basename}_events.csv")
    analyzer.save_events_to_csv(events_df, events_csv)

    # 6. Research Metrics Calculation
    metrics_calc = MetricsCalculator(v_info)
    summary_report = metrics_calc.compute_metrics(
        detections_df,
        events_df,
        memory_metrics=memory_metrics,
        lifecycle_df=lifecycle_df,
        depth_margin=depth_margin,
    )
    metrics_calc.save_reports(summary_report, reports_dir)

    # 7. Plots Generation
    visualizer = PermanenceVisualizer(plots_dir)
    p1 = visualizer.plot_track_trajectories(detections_df, events_df)
    p2 = visualizer.plot_metrics_summary(summary_report)
    p3 = visualizer.plot_event_breakdown(summary_report)

    # 8. Console Completion Summary
    m = summary_report['metrics']
    print(f"\n========================================")
    print(f" OBJECT PERMANENCE ANALYSIS COMPLETE")
    print(f"========================================")
    print(f"Input Video:              {video_path}")
    print(f"Annotated Video Output:   {output_video_path}")
    print(f"Detection History CSV:    {detections_csv}")
    print(f"Permanence Events CSV:    {events_csv}")
    if memory_metrics:
        print(f"Memory Lifecycle CSV:     {lifecycle_csv}")
        print(f"Memory Recoveries CSV:    {recoveries_csv}")
    print(f"\nObject Permanence & Tracking Metrics:")
    print(f"  Detection Consistency:  {m['detection_consistency_pct']:.2f}%")
    print(f"  Identity Consistency:   {m['identity_consistency_pct']:.2f}%")
    print(f"  Object Permanence Score: {m['object_permanence_score_pct']:.2f}%")
    if memory_metrics:
        print(f"\nPersistent Memory Bank Metrics:")
        print(f"  Occlusion Episodes:     {memory_metrics['total_occlusion_episodes']}")
        print(f"  Memory Recoveries:      {memory_metrics['successful_memory_recoveries']}")
        print(f"  Memory Recovery Rate:   {memory_metrics['memory_recovery_rate_pct']:.2f}%")
        print(f"  Mean Dead-Reckon Error: {memory_metrics['mean_trajectory_prediction_error_px']:.2f} px")
        print(f"  Max Occlusion Survived: {memory_metrics['max_occlusion_gap_survived_frames']} frames")
        print(f"  Mean Attribute Stability: {memory_metrics.get('mean_attribute_stability_pct', 100.0):.2f}%")
        if memory_metrics.get("osnet_reid_enabled"):
            sim_val = memory_metrics.get("mean_reid_similarity")
            sim_str = f"{sim_val:.4f}" if sim_val is not None else "N/A"
            print(f"  OSNet Re-ID Similarity: {sim_str}")
        if memory_metrics.get("kinematic_3d_enabled"):
            dz_val = memory_metrics.get("mean_depth_prediction_error_z")
            dz_str = f"{dz_val:.4f}" if dz_val is not None else "N/A"
            print(f"  Mean 3D Depth Error (Z): {dz_str}")

    mta = summary_report.get('model_tracking_accuracy_metrics', {})
    if mta:
        print(f"\nModel Detection & Tracking Accuracy (Evaluator Performance):")
        print(f"  Model Tracking Accuracy (MTA): {mta.get('model_tracking_accuracy_pct', 0.0):.2f}%")
        print(f"  Bounding Box IoU Smoothness:   {mta.get('bbox_iou_smoothness_pct', 0.0):.2f}%")
        print(f"  Mean Spatial Jitter:           {mta.get('bbox_spatial_jitter_px', 0.0):.2f} px/frame")
        print(f"  Mean Detection Confidence:     {mta.get('mean_detection_confidence_pct', 0.0):.2f}% (±{mta.get('confidence_std_dev_pct', 0.0):.2f}%)")
        print(f"  Track Lifespan Coverage:       {mta.get('track_lifespan_coverage_pct', 0.0):.2f}%")
        print(f"  Track Fragmentations:          {mta.get('track_fragmentations', 0)}")
        print(f"  Model Performance Grade:       {mta.get('model_performance_grade', 'N/A')}")

    ovr = summary_report.get('occlusion_veracity_metrics', {})
    if ovr:
        print(f"\nOcclusion Veracity & 3D Depth Diagnostics (OVR):")
        print(f"  Occlusion Veracity Ratio (OVR): {ovr.get('occlusion_veracity_ratio_pct', 100.0):.2f}%")
        print(f"  Verified True Occlusions:       {ovr.get('verified_true_occlusions', 0)}")
        print(f"  Phantom Vanishing Glitches:     {ovr.get('phantom_disappearances', 0)}")
        if ovr.get('depth_3d_enabled', False):
            print(f"  3D Track Occlusions Verified:   {ovr.get('verified_3d_track_occlusions', 0)}")
            print(f"  3D Scene Occlusions Verified:   {ovr.get('verified_3d_scene_occlusions', 0)}")
            print(f"  In-Front False Pos Rejected:    {ovr.get('rejected_in_front_false_positives', 0)}")

    print(f"\nPhysical World Model Accuracy & Violation Evaluation (AI Video Quality):")
    print(f"  Physical World Model Accuracy (PWMA): {m.get('physical_world_model_accuracy_pct', 0.0):.2f}%")
    print(f"  Physical Violation Rate:              {m.get('physical_violation_rate_per_min', 0.0):.2f} violations/min")
    print(f"  Kinematic Trajectory Accuracy:        {m.get('kinematic_trajectory_accuracy_pct', 100.0):.2f}%")
    print(f"  Physical Commonsense Verdict:         {m.get('physical_commonsense_verdict', 'N/A')}")

    if memory_bank is not None:
        summaries = memory_bank.get_entity_attribute_summaries()
        if summaries:
            print("\n" + "=" * 105)
            print("                       OBJECT PHYSICAL ATTRIBUTE STABILITY & CONTINUITY REPORT")
            print("=" * 105)
            print(f"{'ID':<4} | {'Class':<6} | {'Vis':<4} | {'Occ':<3} | {'Initial Size -> Final Size':<26} | {'Shape (AR)':<20} | {'Color Shift':<18} | {'Status'}")
            print("-" * 105)
            for s in summaries:
                col_shift = f"{s['initial_color']} -> {s['final_color']}"
                print(f"{s['id']:<4} | {s['class_name']:<6} | {s['frames_visible']:<4} | {s['occlusions']:<3} | {s['base_size']:<11} -> {s['final_size']:<11} | {s['base_shape']:<8} -> {s['final_shape']:<8} | {col_shift:<18} | {s['status']}")
            print("=" * 105)

    print(f"\nReports Directory:       {reports_dir}")
    print(f"Plots Directory:         {plots_dir}")
    print(f"========================================\n")
    return True

def main():
    parser = argparse.ArgumentParser(description="Object Permanence in AI-Generated Videos - 50% Persistent Memory Bank Framework")
    parser.add_argument("--input", type=str, default=None, help="Path to single input video (.mp4, .avi, .mov)")
    parser.add_argument("--input_dir", type=str, default=None, help="Path to directory containing input videos for batch processing")
    parser.add_argument("--output", type=str, default="outputs", help="Output base directory (default: outputs/)")
    parser.add_argument("--target", type=str, default=None, help="Optional target class filter (e.g. 'car', 'person', 'bottle')")
    parser.add_argument("--prompts", type=str, default=None, help="Comma-separated open-vocabulary text prompts for YOLO-World (e.g. 'ball, box')")
    parser.add_argument("--config", type=str, default="config/config.yaml", help="Path to YAML configuration file")
    parser.add_argument("--tracker", type=str, default=None, choices=["norfair", "bytetrack"], help="Tracking engine ('norfair' or 'bytetrack')")
    parser.add_argument("--no_depth", action="store_true", help="Disable 3D Depth-Aware Occlusion (run Phase-1 2D baseline)")
    parser.add_argument("--no_reid", action="store_true", help="Disable Stage 3 OSNet Deep Visual Re-ID (run kinematic cost only)")

    args = parser.parse_args()

    # Load configuration
    config = load_config(args.config)
    if args.tracker:
        config.setdefault("tracker", {})["type"] = args.tracker
    if args.no_depth:
        config.setdefault("depth", {})["enabled"] = False
    if args.no_reid:
        config.setdefault("reid", {})["enabled"] = False

    # Pre-initialize shared DepthEstimator & DeepReIDExtractor once across batch runs if enabled
    shared_depth_estimator = None
    shared_reid_extractor = None
    depth_cfg = config.get("depth", {})
    reid_cfg = config.get("reid", {})
    if depth_cfg.get("enabled", True) and args.input_dir:
        try:
            shared_depth_estimator = DepthEstimator(
                model_name=depth_cfg.get("model_name", "depth-anything/Depth-Anything-V2-Small-hf"),
                device=config.get("model", {}).get("device", "0"),
                temporal_smoothing=depth_cfg.get("temporal_smoothing", True),
                ema_alpha=float(depth_cfg.get("ema_alpha", 0.65)),
                interior_ratio=float(depth_cfg.get("interior_ratio", 0.60)),
            )
        except Exception as e:
            print(f"[WARNING] Could not pre-initialize DepthEstimator ({e}).")

    if reid_cfg.get("enabled", True) and args.input_dir:
        try:
            shared_reid_extractor = DeepReIDExtractor(
                weights_path=reid_cfg.get("weights_path", "weights/reid/osnet_x1_0_imagenet.pth"),
                device=config.get("model", {}).get("device", "0"),
            )
        except Exception as e:
            print(f"[WARNING] Could not pre-initialize DeepReIDExtractor ({e}).")

    parsed_prompts = [p.strip() for p in args.prompts.split(",")] if args.prompts else None

    if not args.input and not args.input_dir:
        # Default fallback to demo video if available or instruct user
        default_demo = os.path.join("data", "input", "demo_occlusion.mp4")
        if os.path.exists(default_demo):
            args.input = default_demo
        else:
            print("[ERROR] Please specify an input video via '--input <path>' or input directory via '--input_dir <dir>'.")
            print("Tip: Run 'python tools/create_demo_video.py' to generate a synthetic test video automatically.")
            sys.exit(1)

    if args.input_dir:
        if not os.path.exists(args.input_dir):
            print(f"[ERROR] Specified input directory '{args.input_dir}' does not exist.")
            sys.exit(1)
        video_files = glob.glob(os.path.join(args.input_dir, "*.mp4")) + \
                      glob.glob(os.path.join(args.input_dir, "*.avi")) + \
                      glob.glob(os.path.join(args.input_dir, "*.mov"))
        if not video_files:
            print(f"[ERROR] No video files found in directory '{args.input_dir}'.")
            sys.exit(1)
        print(f"[INFO] Found {len(video_files)} video(s) in '{args.input_dir}' for batch processing.")
        for v_path in video_files:
            process_single_video(
                v_path,
                args.output,
                config,
                target_class=args.target,
                prompts=parsed_prompts,
                depth_estimator=shared_depth_estimator,
                reid_extractor=shared_reid_extractor,
            )
    else:
        if not os.path.exists(args.input):
            print(f"[ERROR] Input video '{args.input}' not found.")
            sys.exit(1)
        process_single_video(args.input, args.output, config, target_class=args.target, prompts=parsed_prompts)

if __name__ == "__main__":
    main()
