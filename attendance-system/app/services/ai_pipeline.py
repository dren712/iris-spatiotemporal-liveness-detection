"""Face detection, identity verification, and MobileNetV3-Small + LSTM iris liveness pipeline."""
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import torch

from app.config import (
    DEFAULT_FACE_MATCH_THRESHOLD,
    DEFAULT_LIVENESS_THRESHOLD,
    IMAGE_SIZE,
    LIVENESS_CHECKPOINT_PATH,
    SEQUENCE_LENGTH,
)
from app.models.liveness_model import FramePreprocessor, MobileNetV3LSTM


@dataclass
class VerificationResult:
    face_detected: bool
    iris_extracted: bool
    identity_match: bool
    face_match_score: float
    is_live: bool
    liveness_score: float
    liveness_label: str  # "Real" | "Replay"
    rejection_reason: Optional[str]  # None | "Photo" | "Screen Replay" | "Video" | "Identity Mismatch" | "No Face Detected"
    checkpoint_loaded: bool
    temporal_motion: float
    sharpness: float
    non_rigid_motion: float = 0.0
    screen_replay_score: float = 0.0


class BiometricAIPipeline:
    """Singleton-style AI pipeline for face verification + 16-frame iris liveness."""

    def __init__(self):
        self.device = torch.device("cpu")
        self.preprocessor = FramePreprocessor(image_size=IMAGE_SIZE)
        self.face_cascade = None
        self.eye_cascade = None
        if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            self.eye_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_eye.xml"
            )

        # Load MobileNetV3-Small + LSTM
        self.model = MobileNetV3LSTM(
            pretrained=True,
            lstm_hidden_size=256,
            lstm_num_layers=1,
            bidirectional=False,
            dropout=0.3,
            num_classes=2,
            freeze_backbone=True,
        )
        self.checkpoint_loaded = False
        self._load_checkpoint_if_available(LIVENESS_CHECKPOINT_PATH)
        self.model.to(self.device)
        self.model.eval()

    def _load_checkpoint_if_available(self, ckpt_path: Path):
        if ckpt_path.exists() and ckpt_path.is_file():
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            if isinstance(payload, dict) and "state_dict" in payload:
                state = payload["state_dict"]
            elif isinstance(payload, dict) and "model_state_dict" in payload:
                state = payload["model_state_dict"]
            else:
                state = payload
            self.model.load_state_dict(state, strict=True)
            self.checkpoint_loaded = True

    def detect_face_and_iris(self, frame_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Detect primary face crop and upper-face iris ROI."""
        h_img, w_img = frame_bgr.shape[:2]
        if self.face_cascade is None or self.face_cascade.empty():
            # Fallback to centered face/eye-band ROI when OpenCV objdetect is unavailable
            y1, y2 = int(h_img * 0.15), int(h_img * 0.85)
            x1, x2 = int(w_img * 0.15), int(w_img * 0.85)
            face_crop = frame_bgr[y1:y2, x1:x2]
            iris_roi = frame_bgr[int(h_img * 0.25) : int(h_img * 0.50), x1:x2]
            return (face_crop if face_crop.size else frame_bgr), (iris_roi if iris_roi.size else frame_bgr)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(
            gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60)
        )
        if len(faces) == 0:
            return None, None

        # Largest detected face
        x, y, w, h = max(faces, key=lambda b: b[2] * b[3])
        pad_x = int(w * 0.1)
        pad_y = int(h * 0.1)
        x1 = max(0, x - pad_x)
        y1 = max(0, y - pad_y)
        x2 = min(w_img, x + w + pad_x)
        y2 = min(h_img, y + h + pad_y)
        face_crop = frame_bgr[y1:y2, x1:x2]

        # Try eye/iris detection inside upper half of face
        eyes = []
        if self.eye_cascade is not None and not self.eye_cascade.empty():
            face_gray = gray[y : y + int(h * 0.65), x : x + w]
            eyes = self.eye_cascade.detectMultiScale(face_gray, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
        if len(eyes) > 0:
            ex, ey, ew, eh = max(eyes, key=lambda b: b[2] * b[3])
            iris_roi = frame_bgr[y + ey : y + ey + eh, x + ex : x + ex + ew]
        else:
            # Fallback to eye-band ROI
            iris_roi = frame_bgr[y + int(h * 0.2) : y + int(h * 0.55), x + int(w * 0.12) : x + int(w * 0.88)]

        if iris_roi.size == 0:
            iris_roi = face_crop
        return face_crop, iris_roi

    def extract_face_embedding(self, image_bgr: np.ndarray) -> Tuple[bool, List[float]]:
        """Compute L2-normalized 576-d MobileNetV3-Small embedding of the detected face."""
        face_crop, _ = self.detect_face_and_iris(image_bgr)
        face_detected = face_crop is not None
        target = face_crop if face_detected else image_bgr

        tensor = self.preprocessor(target).unsqueeze(0).to(self.device)
        with torch.no_grad():
            emb = self.model.forward_features(tensor).squeeze(0).cpu().numpy()
        norm = float(np.linalg.norm(emb))
        if norm > 0:
            emb = emb / norm
        return face_detected, emb.astype(float).tolist()

    @staticmethod
    def cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
        a = np.asarray(vec_a, dtype=np.float32)
        b = np.asarray(vec_b, dtype=np.float32)
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        if denom == 0.0:
            return 0.0
        # Map cosine [-1, 1] -> [0, 1]
        raw = float(np.dot(a, b) / denom)
        return max(0.0, min(1.0, (raw + 1.0) / 2.0))

    @staticmethod
    def sample_16_frames(frames_bgr: List[np.ndarray]) -> List[np.ndarray]:
        """Uniformly sample or repeat to exactly 16 chronologically ordered frames."""
        if not frames_bgr:
            raise ValueError("At least one frame is required")
        n = len(frames_bgr)
        if n == SEQUENCE_LENGTH:
            return frames_bgr
        indices = np.linspace(0, n - 1, SEQUENCE_LENGTH).astype(np.int64)
        return [frames_bgr[int(idx)] for idx in indices]

    def _compute_spatiotemporal_signals(self, frames: List[np.ndarray]) -> dict:
        """Compute global motion, shift-compensated non-rigid facial motion, and screen-replay cues."""
        resized = [cv2.resize(f, (224, 224)) for f in frames]
        grays = [cv2.cvtColor(r, cv2.COLOR_BGR2GRAY) for r in resized]

        # 1. Raw global inter-frame motion
        diffs = [
            float(np.mean(np.abs(grays[i + 1].astype(np.float32) - grays[i].astype(np.float32))))
            for i in range(len(grays) - 1)
        ]
        temporal_motion = float(np.mean(diffs)) if diffs else 0.0

        # 2. Shift-compensated interior motion (cancels rigid hand shake of a phone/printed photo)
        # Focus on the center 140x140 face/eye region [42:182, 42:182]
        non_rigid_diffs = []
        eye_band_diffs = []
        for i in range(len(grays) - 1):
            c_prev = grays[i][42:182, 42:182].astype(np.float32)
            c_curr = grays[i + 1][42:182, 42:182].astype(np.float32)
            shift, _ = cv2.phaseCorrelate(c_prev, c_curr)
            dx, dy = float(shift[0]), float(shift[1])
            # Clamp unreasonable phase shifts to avoid wrapping artifacts
            if abs(dx) <= 20.0 and abs(dy) <= 20.0:
                m = np.float32([[1, 0, -dx], [0, 1, -dy]])
                aligned = cv2.warpAffine(c_curr, m, (140, 140), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            else:
                aligned = c_curr
            # Measure interior region [22:118, 22:118] excluding border warp edges
            interior_diff = float(np.mean(np.abs(aligned[22:118, 22:118] - c_prev[22:118, 22:118])))
            eye_diff = float(np.mean(np.abs(aligned[24:64, 24:116] - c_prev[24:64, 24:116])))
            non_rigid_diffs.append(interior_diff)
            eye_band_diffs.append(eye_diff)

        non_rigid_motion = float(np.mean(non_rigid_diffs)) if non_rigid_diffs else 0.0
        eye_motion = float(np.mean(eye_band_diffs)) if eye_band_diffs else 0.0

        # 3. Sharpness & Screen Replay / Phone Display Artifacts
        lap_vars = [float(cv2.Laplacian(g, cv2.CV_64F).var()) for g in grays[::4]]
        sharpness = float(np.mean(lap_vars)) if lap_vars else 0.0

        sample_idx = [0, len(resized) // 2, len(resized) - 1]
        glare_ratios = []
        screen_scores = []
        for idx in sample_idx:
            r = resized[idx]
            g = grays[idx]
            glare245 = float(np.mean(g > 245))
            glare_ratios.append(glare245)

            center_mean = float(np.mean(g[45:180, 45:180]))
            border_mean = float(np.mean(np.concatenate([
                g[:35, :].ravel(), g[-35:, :].ravel(), g[:, :35].ravel(), g[:, -35:].ravel()
            ])))
            glow_contrast = max(0.0, center_mean - border_mean)
            dark_bezel = float(np.mean(g < 35))
            p99_p50 = float(np.percentile(g, 99) - np.percentile(g, 50))
            hsv = cv2.cvtColor(r, cv2.COLOR_BGR2HSV)
            sat_mean = float(np.mean(hsv[:, :, 1]))

            gx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
            col_pk = float(np.max(np.mean(gx, axis=0)) / (np.mean(gx) + 1e-5))

            # Combine independent screen cues into a [0, 1] screen-replay score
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
        frames_bgr: List[np.ndarray],
        registered_embedding_json: Optional[str],
        face_threshold: float = DEFAULT_FACE_MATCH_THRESHOLD,
        liveness_threshold: float = DEFAULT_LIVENESS_THRESHOLD,
        allow_uncalibrated_demo: bool = True,
    ) -> VerificationResult:
        """Run face verification + 16-frame MobileNetV3-Small + LSTM iris liveness."""
        sampled = self.sample_16_frames(frames_bgr)
        mid_frame = sampled[len(sampled) // 2]
        face_crop, iris_roi = self.detect_face_and_iris(mid_frame)
        face_detected = face_crop is not None
        iris_extracted = iris_roi is not None

        # 1. Identity verification
        if registered_embedding_json:
            reg_emb = json.loads(registered_embedding_json)
            _, live_emb = self.extract_face_embedding(mid_frame)
            face_match_score = self.cosine_similarity(reg_emb, live_emb)
            identity_match = face_match_score >= face_threshold
        else:
            # No stored template yet — cannot verify against registered face
            face_match_score = 0.0
            identity_match = False

        # 2. Iris Liveness Detection via MobileNetV3-Small + LSTM
        seq_tensors = torch.stack([self.preprocessor(f) for f in sampled], dim=0).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(seq_tensors)
            probs = torch.softmax(logits, dim=-1).squeeze(0).cpu().numpy()
            model_real_prob = float(probs[0])  # Class 0 = Real, Class 1 = Replay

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
            # Since private trained weights are not distributed in the public repo,
            # evaluate non-rigid facial/eye motion (after canceling rigid hand shake)
            # and penalize screen-replay artifacts (glowing bezel, specular peaks, grid edges).
            non_rigid_score = 1.0 - math.exp(-non_rigid_motion / 1.8)
            eye_score = 1.0 - math.exp(-eye_motion / 1.6)
            sharp_score = min(1.0, sharpness / 120.0)
            base_real = 0.45 * non_rigid_score + 0.30 * eye_score + 0.25 * sharp_score
            # Strong penalty for screen-replay indicators & rigid-only planar motion
            rigid_only_penalty = 0.0
            if temporal_motion > 0.6 and (
                (non_rigid_motion < 0.75 * temporal_motion and non_rigid_motion < 1.3)
                or (temporal_motion > 1.2 and non_rigid_motion < 0.58 * temporal_motion)
            ):
                rigid_only_penalty = 0.32
            heuristic_real = max(
                0.0,
                min(1.0, base_real - 0.70 * screen_replay_score - rigid_only_penalty),
            )
            liveness_score = 0.20 * model_real_prob + 0.80 * heuristic_real

        is_live = liveness_score >= liveness_threshold
        liveness_label = "Real" if is_live else "Replay"

        # 3. Determine rejection reason if not both matched and live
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
