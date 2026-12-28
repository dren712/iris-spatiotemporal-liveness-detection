"""Lightweight ONNX Runtime + Pillow/NumPy biometric verification & liveness pipeline.

Drop-in replacement for the PyTorch/OpenCV runtime on the `serverless-onnx` branch.
Models are still defined & trained in PyTorch (`app/models/liveness_model.py`) and
exported via `scripts/export_onnx.py` to:
  - models/face_embedder.onnx      ([B, 3, 224, 224] -> [B, 576])
  - models/mobilenetv3_lstm.onnx   ([1, 16, 3, 224, 224] -> [1, 2])
"""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

from app.config import (
    DEFAULT_FACE_MATCH_THRESHOLD,
    DEFAULT_LIVENESS_THRESHOLD,
    IMAGE_SIZE,
    MODELS_DIR,
    SEQUENCE_LENGTH,
)

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


@dataclass
class VerificationResult:
    face_detected: bool
    iris_extracted: bool
    identity_match: bool
    face_match_score: float
    is_live: bool
    liveness_score: float
    liveness_label: str  # "Real" | "Replay"
    rejection_reason: Optional[str]
    checkpoint_loaded: bool
    temporal_motion: float
    sharpness: float
    non_rigid_motion: float = 0.0
    screen_replay_score: float = 0.0


def _preprocess_rgb(img_rgb: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
    """Resize RGB uint8 HxWx3 to [3, H, W] float32 normalized with ImageNet stats."""
    pil = Image.fromarray(img_rgb).resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    chw = np.transpose(arr, (2, 0, 1))
    return (chw - MEAN) / STD


def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
    return (0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]).astype(np.float32)


def _laplacian_var(gray: np.ndarray) -> float:
    """Pure NumPy 4-neighbor discrete Laplacian variance (sharpness)."""
    c = gray[1:-1, 1:-1]
    lap = gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * c
    return float(np.var(lap))


def _phase_shift(prev_patch: np.ndarray, curr_patch: np.ndarray) -> Tuple[float, float]:
    """FFT phase correlation returning estimated (dx, dy) rigid translation."""
    f1 = np.fft.fft2(prev_patch - np.mean(prev_patch))
    f2 = np.fft.fft2(curr_patch - np.mean(curr_patch))
    cross = f1 * np.conj(f2)
    denom = np.abs(cross) + 1e-8
    corr = np.fft.ifft2(cross / denom).real
    h, w = corr.shape
    py, px = np.unravel_index(np.argmax(corr), corr.shape)
    dy = float(py if py < h // 2 else py - h)
    dx = float(px if px < w // 2 else px - w)
    return dx, dy


def _saturation_mean(rgb: np.ndarray) -> float:
    """Mean HSV saturation scaled to 0-255 matching OpenCV convention."""
    f = rgb.astype(np.float32) / 255.0
    mx = np.max(f, axis=2)
    mn = np.min(f, axis=2)
    sat = np.where(mx > 1e-6, (mx - mn) / (mx + 1e-6), 0.0) * 255.0
    return float(np.mean(sat))


class BiometricAIPipeline:
    """ONNX Runtime inference pipeline for face embedding + 16-frame iris liveness."""

    def __init__(self):
        emb_path = MODELS_DIR / "face_embedder.onnx"
        live_path = MODELS_DIR / "mobilenetv3_lstm.onnx"
        if not emb_path.exists() or not live_path.exists():
            raise FileNotFoundError(
                f"Missing ONNX models in {MODELS_DIR}. Run `python scripts/export_onnx.py` first."
            )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        self.embed_sess = ort.InferenceSession(str(emb_path), opts, providers=["CPUExecutionProvider"])
        self.live_sess = ort.InferenceSession(str(live_path), opts, providers=["CPUExecutionProvider"])
        self.checkpoint_loaded = (MODELS_DIR / "final_mobilenetv3_lstm.pt").exists()

    def detect_face_and_iris(self, frame_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Centered face & eye-band ROI (OpenCV-free serverless mode)."""
        h, w = frame_rgb.shape[:2]
        y1, y2 = int(h * 0.15), int(h * 0.85)
        x1, x2 = int(w * 0.15), int(w * 0.85)
        face_crop = frame_rgb[y1:y2, x1:x2]
        iris_roi = frame_rgb[int(h * 0.25) : int(h * 0.50), x1:x2]
        return (face_crop if face_crop.size else frame_rgb), (iris_roi if iris_roi.size else frame_rgb)

    def extract_face_embedding(self, frame_rgb: np.ndarray) -> Tuple[bool, List[float]]:
        """Compute L2-normalized 576-d MobileNetV3-Small embedding via ONNX Runtime."""
        face_crop, _ = self.detect_face_and_iris(frame_rgb)
        tensor = _preprocess_rgb(face_crop)[None, ...]  # [1, 3, 224, 224]
        emb = self.embed_sess.run(None, {"image": tensor})[0][0]
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        return True, emb.astype(float).tolist()

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        raw = float(np.dot(a, b) / denom)
        return max(0.0, min(1.0, (raw + 1.0) / 2.0))

    @staticmethod
    def sample_16_frames(frames_rgb: List[np.ndarray]) -> List[np.ndarray]:
        if not frames_rgb:
            raise ValueError("At least one frame is required")
        n = len(frames_rgb)
        if n == SEQUENCE_LENGTH:
            return frames_rgb
        indices = np.linspace(0, n - 1, SEQUENCE_LENGTH).astype(np.int64)
        return [frames_rgb[int(idx)] for idx in indices]

    def _compute_spatiotemporal_signals(self, frames_rgb: List[np.ndarray]) -> dict:
        resized = [
            np.asarray(Image.fromarray(f).resize((224, 224), Image.Resampling.BILINEAR), dtype=np.uint8)
            for f in frames_rgb
        ]
        grays = [_rgb_to_gray(r) for r in resized]

        diffs = [float(np.mean(np.abs(grays[i + 1] - grays[i]))) for i in range(len(grays) - 1)]
        temporal_motion = float(np.mean(diffs)) if diffs else 0.0

        non_rigid_diffs = []
        eye_band_diffs = []
        for i in range(len(grays) - 1):
            c_prev = grays[i][42:182, 42:182]
            c_curr = grays[i + 1][42:182, 42:182]
            dx, dy = _phase_shift(c_prev, c_curr)
            if abs(dx) <= 20.0 and abs(dy) <= 20.0:
                aligned = np.roll(np.roll(c_curr, int(round(dy)), axis=0), int(round(dx)), axis=1)
            else:
                aligned = c_curr
            non_rigid_diffs.append(float(np.mean(np.abs(aligned[22:118, 22:118] - c_prev[22:118, 22:118]))))
            eye_band_diffs.append(float(np.mean(np.abs(aligned[24:64, 24:116] - c_prev[24:64, 24:116]))))

        non_rigid_motion = float(np.mean(non_rigid_diffs)) if non_rigid_diffs else 0.0
        eye_motion = float(np.mean(eye_band_diffs)) if eye_band_diffs else 0.0

        sharpness = float(np.mean([_laplacian_var(g) for g in grays[::4]]))

        sample_idx = [0, len(resized) // 2, len(resized) - 1]
        glare_ratios = []
        screen_scores = []
        for idx in sample_idx:
            r = resized[idx]
            g = grays[idx]
            glare245 = float(np.mean(g > 245))
            glare_ratios.append(glare245)

            center_mean = float(np.mean(g[45:180, 45:180]))
            border_mean = float(
                np.mean(np.concatenate([g[:35, :].ravel(), g[-35:, :].ravel(), g[:, :35].ravel(), g[:, -35:].ravel()]))
            )
            glow_contrast = max(0.0, center_mean - border_mean)
            dark_bezel = float(np.mean(g < 35))
            p99_p50 = float(np.percentile(g, 99) - np.percentile(g, 50))
            sat_mean = _saturation_mean(r)

            gx = np.abs(g[:, 2:] - g[:, :-2])
            col_pk = float(np.max(np.mean(gx, axis=0)) / (np.mean(gx) + 1e-5))

            cues = 0.0
            if glare245 > 0.05:
                cues += min(0.45, glare245 * 4.0)
            if glow_contrast > 28.0:
                cues += min(0.35, (glow_contrast - 28.0) / 50.0)
            if p99_p50 > 70.0:
                cues += min(0.30, (p99_p50 - 70.0) / 60.0)
            if dark_bezel > 0.03 and col_pk > 4.0:
                cues += 0.25
            if sat_mean > 58.0 and glow_contrast > 22.0:
                cues += 0.20
            screen_scores.append(min(1.0, cues))

        return {
            "temporal_motion": temporal_motion,
            "non_rigid_motion": non_rigid_motion,
            "eye_motion": eye_motion,
            "sharpness": sharpness,
            "glare_ratio": float(np.mean(glare_ratios)),
            "screen_replay_score": float(np.mean(screen_scores)),
        }

    def verify(
        self,
        frames_rgb: List[np.ndarray],
        registered_embedding_json: Optional[str],
        face_threshold: float = DEFAULT_FACE_MATCH_THRESHOLD,
        liveness_threshold: float = DEFAULT_LIVENESS_THRESHOLD,
        allow_uncalibrated_demo: bool = True,
    ) -> VerificationResult:
        sampled = self.sample_16_frames(frames_rgb)
        mid_frame = sampled[len(sampled) // 2]
        face_crop, iris_roi = self.detect_face_and_iris(mid_frame)
        face_detected = face_crop is not None
        iris_extracted = iris_roi is not None

        if registered_embedding_json:
            reg_emb = json.loads(registered_embedding_json)
            _, live_emb = self.extract_face_embedding(mid_frame)
            face_match_score = self.cosine_similarity(reg_emb, live_emb)
            identity_match = face_match_score >= face_threshold
        else:
            face_match_score = 0.0
            identity_match = False

        seq = np.stack([_preprocess_rgb(f) for f in sampled], axis=0)[None, ...]  # [1, 16, 3, 224, 224]
        logits = self.live_sess.run(None, {"sequence": seq})[0][0]
        exp_l = np.exp(logits - np.max(logits))
        probs = exp_l / np.sum(exp_l)
        model_real_prob = float(probs[0])

        sig = self._compute_spatiotemporal_signals(sampled)
        temporal_motion = sig["temporal_motion"]
        non_rigid_motion = sig["non_rigid_motion"]
        eye_motion = sig["eye_motion"]
        sharpness = sig["sharpness"]
        glare_ratio = sig["glare_ratio"]
        screen_replay_score = sig["screen_replay_score"]

        if self.checkpoint_loaded:
            liveness_score = model_real_prob
        else:
            non_rigid_score = 1.0 - math.exp(-non_rigid_motion / 1.8)
            eye_score = 1.0 - math.exp(-eye_motion / 1.6)
            sharp_score = min(1.0, sharpness / 120.0)
            base_real = 0.45 * non_rigid_score + 0.30 * eye_score + 0.25 * sharp_score
            rigid_only_penalty = 0.0
            if temporal_motion > 0.6 and (
                (non_rigid_motion < 0.75 * temporal_motion and non_rigid_motion < 1.3)
                or (temporal_motion > 1.2 and non_rigid_motion < 0.58 * temporal_motion)
            ):
                rigid_only_penalty = 0.32
            heuristic_real = max(0.0, min(1.0, base_real - 0.70 * screen_replay_score - rigid_only_penalty))
            liveness_score = 0.20 * model_real_prob + 0.80 * heuristic_real

        is_live = liveness_score >= liveness_threshold
        liveness_label = "Real" if is_live else "Replay"

        rejection_reason = None
        if not face_detected and allow_uncalibrated_demo is False:
            rejection_reason = "No Face Detected"
        elif not is_live:
            if screen_replay_score >= 0.35 or glare_ratio > 0.08:
                rejection_reason = "Screen Replay"
            elif temporal_motion < 0.45 or non_rigid_motion < 0.50:
                rejection_reason = "Photo"
            else:
                rejection_reason = "Video"
        elif not identity_match:
            rejection_reason = "Identity Mismatch"

        return VerificationResult(
            face_detected=face_detected,
            iris_extracted=iris_extracted,
            identity_match=identity_match,
            face_match_score=round(face_match_score, 4),
            is_live=is_live,
            liveness_score=round(liveness_score, 4),
            liveness_label=liveness_label,
            rejection_reason=rejection_reason,
            checkpoint_loaded=self.checkpoint_loaded,
            temporal_motion=round(temporal_motion, 3),
            sharpness=round(sharpness, 2),
            non_rigid_motion=round(non_rigid_motion, 3),
            screen_replay_score=round(screen_replay_score, 3),
        )


_pipeline_instance: Optional[BiometricAIPipeline] = None


def get_ai_pipeline() -> BiometricAIPipeline:
    global _pipeline_instance
    if _pipeline_instance is None:
        _pipeline_instance = BiometricAIPipeline()
    return _pipeline_instance
