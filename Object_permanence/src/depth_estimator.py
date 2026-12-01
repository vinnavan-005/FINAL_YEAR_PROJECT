"""
Depth Estimator Module (Depth Anything V2)
Provides 3D spatial depth estimation, trimmed interior centroid depth sampling,
temporal depth smoothing (EMA), and 3D relative occlusion verification.
"""

import numpy as np
import cv2
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    """
    Monocular Depth Estimator for 3D Physical Occlusion Verification.
    Utilizes Depth-Anything-V2 to extract dense relative depth maps Z(x, y)
    normalized such that 0.0 = closest (foreground) and 1.0 = farthest (background).
    """

    def __init__(
        self,
        model_name: str = "depth-anything/Depth-Anything-V2-Small-hf",
        device: str = None,
        temporal_smoothing: bool = True,
        ema_alpha: float = 0.65,
        interior_ratio: float = 0.60,
        local_files_only: bool = True,
    ):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        elif str(device).isdigit():
            self.device = f"cuda:{device}" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)

        self.model_name = model_name
        self.temporal_smoothing = temporal_smoothing
        self.ema_alpha = ema_alpha
        self.interior_ratio = interior_ratio
        self.prev_depth = None

        print(f"[INFO] Initializing Depth Estimator: {model_name} on {self.device}...")
        try:
            self.processor = AutoImageProcessor.from_pretrained(
                model_name, local_files_only=local_files_only
            )
            self.model = AutoModelForDepthEstimation.from_pretrained(
                model_name, local_files_only=local_files_only
            ).to(self.device)
            self.model.eval()
            print("[INFO] Depth Estimator initialized successfully.")
        except Exception as e:
            print(f"[WARN] Failed to load offline: {e}. Retrying without local_files_only restriction...")
            self.processor = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModelForDepthEstimation.from_pretrained(model_name).to(self.device)
            self.model.eval()

    def reset(self):
        """Reset temporal history (e.g. between different video sequences)."""
        self.prev_depth = None

    def estimate_depth_map(self, frame: np.ndarray) -> np.ndarray:
        """
        Estimates a dense normalized relative depth map for a given video frame.

        Args:
            frame: (H, W, 3) BGR or RGB image.

        Returns:
            depth_norm: (H, W) float32 array in [0.0, 1.0], where
                        0.0 is closest to camera (foreground) and
                        1.0 is farthest from camera (background).
        """
        orig_h, orig_w = frame.shape[:2]

        # Convert to RGB PIL Image
        if frame.ndim == 3 and frame.shape[2] == 3:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            rgb_frame = frame
        pil_img = Image.fromarray(rgb_frame)

        inputs = self.processor(images=pil_img, return_tensors="pt").to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            pred_disp = outputs.predicted_depth

            # Interpolate to original frame dimensions
            disp_resized = torch.nn.functional.interpolate(
                pred_disp.unsqueeze(1),
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            ).squeeze(1).squeeze(0)

            disp_arr = disp_resized.cpu().numpy().astype(np.float32)

        # Depth-Anything-V2 outputs disparity: higher value = closer to camera.
        # Normalize disparity to [0, 1]
        disp_min = float(np.min(disp_arr))
        disp_max = float(np.max(disp_arr))
        disp_range = disp_max - disp_min

        if disp_range > 1e-6:
            disp_norm = (disp_arr - disp_min) / disp_range
        else:
            disp_norm = np.zeros_like(disp_arr)

        # Invert normalized disparity to obtain normalized relative depth:
        # Z = 0.0 (closest/foreground), Z = 1.0 (farthest/background)
        raw_depth = 1.0 - disp_norm

        # Apply Temporal Exponential Moving Average (EMA) to eliminate depth flicker
        if self.temporal_smoothing and self.prev_depth is not None:
            if self.prev_depth.shape == raw_depth.shape:
                depth_norm = self.ema_alpha * raw_depth + (1.0 - self.ema_alpha) * self.prev_depth
            else:
                depth_norm = raw_depth
        else:
            depth_norm = raw_depth

        self.prev_depth = depth_norm.copy()
        return depth_norm

    def get_box_depth(
        self, depth_map: np.ndarray, bbox: list, interior_ratio: float = 0.6
    ) -> dict:
        """
        Samples depth within the trimmed interior core of a bounding box
        to prevent boundary bleeding at obstacle edges.

        Args:
            depth_map: (H, W) float32 normalized depth map.
            bbox: [x1, y1, x2, y2] bounding box coordinates.
            interior_ratio: Fraction of central width and height to sample (default 0.6 = 60%).

        Returns:
            dict containing median_depth, mean_depth, std_depth, q25, q75, and valid_pixels.
        """
        h_img, w_img = depth_map.shape[:2]
        x1, y1, x2, y2 = bbox

        # Ensure valid box bounds
        x1 = max(0, min(w_img - 1, int(round(x1))))
        y1 = max(0, min(h_img - 1, int(round(y1))))
        x2 = max(x1 + 1, min(w_img, int(round(x2))))
        y2 = max(y1 + 1, min(h_img, int(round(y2))))

        box_w = x2 - x1
        box_h = y2 - y1

        # Centroid interior trimming
        pad_x = int(round(box_w * (1.0 - interior_ratio) / 2.0))
        pad_y = int(round(box_h * (1.0 - interior_ratio) / 2.0))

        sub_x1 = min(w_img - 1, x1 + pad_x)
        sub_y1 = min(h_img - 1, y1 + pad_y)
        sub_x2 = max(sub_x1 + 1, x2 - pad_x)
        sub_y2 = max(sub_y1 + 1, y2 - pad_y)

        patch = depth_map[sub_y1:sub_y2, sub_x1:sub_x2]

        if patch.size == 0:
            return {
                "median_depth": 0.5,
                "mean_depth": 0.5,
                "std_depth": 0.0,
                "q25": 0.5,
                "q75": 0.5,
                "valid_pixels": 0,
            }

        med_d = float(np.median(patch))
        mean_d = float(np.mean(patch))
        std_d = float(np.std(patch))
        q25 = float(np.percentile(patch, 25))
        q75 = float(np.percentile(patch, 75))

        return {
            "median_depth": med_d,
            "mean_depth": mean_d,
            "std_depth": std_d,
            "q25": q25,
            "q75": q75,
            "valid_pixels": int(patch.size),
        }

    def verify_3d_occlusion(
        self,
        depth_map: np.ndarray,
        obj_bbox: list,
        barrier_bbox: list,
        margin: float = 0.02,
        interior_ratio: float = 0.6,
    ) -> dict:
        """
        Formally verifies 3D spatial depth ordering between an object and a barrier.
        Condition: Z_obj > Z_barrier + margin (Object is deeper in the scene than the obstacle).

        Args:
            depth_map: (H, W) float32 normalized depth map.
            obj_bbox: [x1, y1, x2, y2] bounding box of the disappearing entity.
            barrier_bbox: [x1, y1, x2, y2] bounding box of the putative obstacle.
            margin: Tolerance gap in [0, 1] scale (default 0.02 = 2% scene depth).
            interior_ratio: Trimming ratio for centroid sampling.

        Returns:
            dict with {is_behind, obj_depth, barrier_depth, depth_diff, margin, verdict}.
        """
        obj_stats = self.get_box_depth(depth_map, obj_bbox, interior_ratio=interior_ratio)
        barr_stats = self.get_box_depth(depth_map, barrier_bbox, interior_ratio=interior_ratio)

        z_obj = obj_stats["median_depth"]
        z_barr = barr_stats["median_depth"]
        depth_diff = z_obj - z_barr

        # Physical condition: Object is farther from camera than barrier
        is_behind = bool(depth_diff > margin)

        if is_behind:
            verdict = "VALID_3D_OCCLUSION (Object is behind barrier)"
        else:
            verdict = "IN_FRONT_OF_BARRIER (Object is closer than or level with barrier)"

        return {
            "is_behind": is_behind,
            "obj_depth": round(z_obj, 4),
            "barrier_depth": round(z_barr, 4),
            "depth_diff": round(depth_diff, 4),
            "margin": margin,
            "verdict": verdict,
            "obj_std": round(obj_stats["std_depth"], 4),
            "barrier_std": round(barr_stats["std_depth"], 4),
        }

    def colorize_depth(self, depth_map: np.ndarray) -> np.ndarray:
        """
        Converts a normalized depth map into a colored heatmap (BGR) for visualization.
        """
        # Map [0, 1] to [0, 255] uint8
        depth_u8 = np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
        # Apply Inferno colormap (dark/black = close, bright/yellow = far)
        heatmap = cv2.applyColorMap(depth_u8, cv2.COLORMAP_INFERNO)
        return heatmap
