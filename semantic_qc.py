"""Local vision-language + pose semantic QC for YouTube channel screening and clip QC.

Provides two detectors powered by locally cached weights (no external API calls):
1. AI illustration / non-photorealistic avatar detection (SigLIP full-frame + face ROI).
2. Hand-holding-object detection for `object_interaction` (YOLO11n-pose wrist localization
   + SigLIP hand-ROI / person-frame contrast + optional YOLO11n COCO handheld-object overlap).

Weights default to `<package>/models/` (overridable via `YT_DISCOVER_MODELS_DIR`):
- `siglip-base-patch16-384/`
- `yolo11n-pose.pt`
- `yolo11n.pt` (optional handheld-object proximity boost)
"""

from __future__ import annotations

import math
import os
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional, Protocol, Sequence

import cv2
import numpy as np

from . import PACKAGE_DIR

DEFAULT_MODELS_DIR = Path(
    os.environ.get("YT_DISCOVER_MODELS_DIR", "").strip() or (PACKAGE_DIR / "models")
)
DEFAULT_SIGLIP_DIR = "siglip-base-patch16-384"
DEFAULT_SIGLIP_REPO = "google/siglip-base-patch16-384"
DEFAULT_POSE_WEIGHTS = "yolo11n-pose.pt"
DEFAULT_OBJ_WEIGHTS = "yolo11n.pt"

# COCO classes plausibly held/manipulated in human hands (excludes furniture/worn clothes/vehicles).
HANDHELD_COCO_CLASSES: frozenset[str] = frozenset(
    {
        "bottle",
        "wine glass",
        "cup",
        "fork",
        "knife",
        "spoon",
        "bowl",
        "banana",
        "apple",
        "sandwich",
        "orange",
        "broccoli",
        "carrot",
        "hot dog",
        "pizza",
        "donut",
        "cake",
        "cell phone",
        "remote",
        "keyboard",
        "mouse",
        "book",
        "vase",
        "scissors",
        "teddy bear",
        "hair drier",
        "toothbrush",
        "sports ball",
        "baseball bat",
        "baseball glove",
        "tennis racket",
        "umbrella",
        "frisbee",
        "kite",
        "suitcase",
        "handbag",
    }
)

# SigLIP prompt ensembles (symmetric mean-vs-mean cosine margin; calibrated on 186 real channels & 51 clips).
REAL_PHOTO_PROMPTS: tuple[str, ...] = (
    "a real live-action YouTube video filmed with a camera",
    "a real candid photograph of an actual human being",
    "authentic camera footage with real people in a real room, kitchen, or studio",
    "real human skin texture, natural lens bokeh, and real camera lighting",
)
AI_ILLUSTRATION_PROMPTS: tuple[str, ...] = (
    "an AI-generated digital illustration or stylized artwork",
    "a 2D anime, manga, or cartoon drawing of a person",
    "a 3D rendered CGI cartoon, Pixar-style avatar, or VTuber character",
    "a digital painting or semi-realistic AI art portrait with smooth airbrushed skin",
    "a flat vector graphic illustration or comic book panel",
)

REAL_FACE_PROMPTS: tuple[str, ...] = (
    "a real photograph of a human face with natural skin and camera lighting",
    "a real video frame close-up of a real person's face",
)
AI_FACE_PROMPTS: tuple[str, ...] = (
    "an illustrated anime or cartoon character face drawing",
    "an AI-generated digital art portrait or stylized synthetic face",
    "a 3D rendered CGI cartoon avatar face or VTuber model",
    "a painted or sketched portrait illustration of a face",
)

HAND_HOLDING_PROMPTS: tuple[str, ...] = (
    "a close-up of a hand gripping and holding a physical object or item",
    "fingers holding a tool, knife, bowl, bottle, food, phone, camera, box, gadget, or firearm",
    "hands holding or playing a musical instrument such as a guitar, bass, violin, ukulele, saxophone, flute, or keyboard",
    "a human hand actively picking up, carrying, operating, or manipulating an object or airsoft gun",
)
HAND_EMPTY_PROMPTS: tuple[str, ...] = (
    "an empty open bare hand gesturing in the air while talking with nothing in it",
    "empty bare hands clasped together or resting on a table holding nothing",
    "a bare hand hovering near a table, desk, mug, or bowl without holding any object",
    "an empty hand and wrist next to clothing or a microphone stand holding nothing",
)

PERSON_HOLDING_PROMPTS: tuple[str, ...] = (
    "a person holding a physical object, food, tool, bottle, phone, camera, product, or item in their hands",
    "a person actively manipulating, cooking with, unboxing, showing, repairing, or demonstrating an object with their hands",
    "a musician holding or playing a guitar, bass, saxophone, violin, ukulele, flute, drumstick, or musical instrument",
    "a person holding, aiming, assembling, or reviewing a firearm, rifle, pistol, airsoft gun, or tactical gear",
)
PERSON_EMPTY_PROMPTS: tuple[str, ...] = (
    "a person talking to the camera with empty hands holding nothing",
    "people sitting and talking in a conversation with empty gesturing hands",
    "a speaker resting empty hands on their lap or table while talking",
    "a talking head portrait where the person is not holding or playing any object",
)


@dataclass(frozen=True)
class SemanticThresholds:
    # AI illustration / non-photorealistic avatar calibration (symmetric mean-mean SigLIP cosine margin)
    # Benchmarked on 186 real discovery.db channels: all 13/13 labeled AI/2D channels + VTuber/PPT caught,
    # 0 false positives on real human approved/pending channels.
    ai_margin_center: float = -0.025
    ai_margin_scale: float = 60.0
    ai_face_margin_center: float = -0.015
    ai_frame_prob_thresh: float = 0.50
    ai_face_prob_thresh: float = 0.62
    ai_segment_ratio_fail: float = 0.50
    ai_thumb_ratio_fail: float = 0.50
    ai_thumb_ratio_borderline: float = 0.28

    # Hand-holding-object localization & scoring thresholds (symmetric max-max across multi-domain niches)
    # Benchmarked on 16 cooking/tech/podcast clips + musical-instrument channels:
    # 7/7 real cooking/tech (+0.015..+0.077) & 4/5 guitar/sax (+0.007..+0.009) > +0.005,
    # 9/9 empty-handed podcasts & empty hands (-0.054..+0.001) < +0.005.
    pose_conf_thresh: float = 0.35
    wrist_kp_conf_thresh: float = 0.35
    hand_crop_min_px: int = 48
    hand_crop_scale_forearm: float = 0.78
    hand_crop_scale_shoulder: float = 0.48
    hand_crop_fallback_frame_ratio: float = 0.22
    hand_margin_center: float = 0.012
    hand_margin_scale: float = 55.0
    person_margin_center: float = 0.002
    person_margin_scale: float = 45.0
    hold_combined_margin_center: float = 0.005
    hold_combined_margin_scale: float = 55.0
    coco_near_wrist_conf: float = 0.35
    coco_wrist_pad_ratio: float = 0.16
    coco_hand_confirm_prob: float = 0.48
    coco_margin_boost: float = 0.008

    # Combined holding score thresholds (segment & thumb_screen)
    frame_hold_score_thresh: float = 0.50
    obj_segment_hold_ratio_pass: float = 0.40
    obj_thumb_hold_ratio_pass: float = 0.45
    obj_thumb_hold_ratio_borderline: float = 0.22

    # Weighting when both wrist crops and full/person frame are available
    hand_crop_weight: float = 0.40
    person_frame_weight: float = 0.60
    no_hand_person_scale: float = 0.70
    no_hand_margin_penalty: float = 0.015


@dataclass
class HandRegion:
    side: str  # "left" or "right"
    wrist_xy: tuple[float, float]
    crop_box: tuple[int, int, int, int]  # (x0, y0, x1, y1)
    wrist_conf: float
    hold_prob: float = 0.0
    coco_objects: list[str] = field(default_factory=list)


@dataclass
class FrameSemanticResult:
    ai_frame_prob: float = 0.0
    ai_face_prob: float = 0.0
    ai_suspected: bool = False
    hands_visible: bool = False
    hand_count: int = 0
    hand_hold_prob: float = 0.0
    person_hold_prob: float = 0.0
    combined_hold_score: float = 0.0
    holding_object: bool = False
    coco_held_labels: list[str] = field(default_factory=list)
    hand_regions: list[HandRegion] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "ai_frame_prob": round(self.ai_frame_prob, 3),
            "ai_face_prob": round(self.ai_face_prob, 3),
            "ai_suspected": self.ai_suspected,
            "hands_visible": self.hands_visible,
            "hand_count": self.hand_count,
            "hand_hold_prob": round(self.hand_hold_prob, 3),
            "person_hold_prob": round(self.person_hold_prob, 3),
            "combined_hold_score": round(self.combined_hold_score, 3),
            "holding_object": self.holding_object,
            "coco_held_labels": list(self.coco_held_labels),
        }


@dataclass
class AggregateSemanticResult:
    sample_count: int = 0
    ai_frame_prob_mean: float = 0.0
    ai_frame_prob_max: float = 0.0
    ai_face_prob_max: float = 0.0
    ai_suspected_ratio: float = 0.0
    ai_illustration_suspected: bool = False

    hands_visible_ratio: float = 0.0
    hand_hold_prob_mean: float = 0.0
    person_hold_prob_mean: float = 0.0
    combined_hold_score_mean: float = 0.0
    holding_object_ratio: float = 0.0
    holding_object_ok: bool = True
    no_hand_object_suspected: bool = False
    coco_held_labels: list[str] = field(default_factory=list)
    per_frame: list[FrameSemanticResult] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "sample_count": self.sample_count,
            "ai_frame_prob_mean": round(self.ai_frame_prob_mean, 3),
            "ai_frame_prob_max": round(self.ai_frame_prob_max, 3),
            "ai_face_prob_max": round(self.ai_face_prob_max, 3),
            "ai_suspected_ratio": round(self.ai_suspected_ratio, 3),
            "ai_illustration_suspected": self.ai_illustration_suspected,
            "hands_visible_ratio": round(self.hands_visible_ratio, 3),
            "hand_hold_prob_mean": round(self.hand_hold_prob_mean, 3),
            "person_hold_prob_mean": round(self.person_hold_prob_mean, 3),
            "combined_hold_score_mean": round(self.combined_hold_score_mean, 3),
            "holding_object_ratio": round(self.holding_object_ratio, 3),
            "holding_object_ok": self.holding_object_ok,
            "no_hand_object_suspected": self.no_hand_object_suspected,
            "coco_held_labels": list(self.coco_held_labels),
        }


class SemanticAnalyzer(Protocol):
    def analyze_frames(
        self,
        frames: Sequence[np.ndarray],
        *,
        face_boxes_per_frame: Optional[Sequence[Sequence[tuple[float, float, float, float]]]] = None,
        check_ai: bool = True,
        check_hand_object: bool = False,
        thresholds: SemanticThresholds = SemanticThresholds(),
    ) -> list[FrameSemanticResult]: ...


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _top_k_mean(values: Sequence[float], k: int = 2) -> float:
    if not values:
        return 0.0
    srt = sorted(values, reverse=True)
    take = srt[: max(1, min(k, len(srt)))]
    return float(sum(take) / len(take))


def _crop_bgr(frame: np.ndarray, box: tuple[int, int, int, int]) -> Optional[np.ndarray]:
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = max(0, box[0]), max(0, box[1]), min(w, box[2]), min(h, box[3])
    if x1 - x0 < 16 or y1 - y0 < 16:
        return None
    return frame[y0:y1, x0:x1]


def _expand_face_box(
    box: tuple[float, float, float, float],
    shape_hw: tuple[int, int],
    pad_ratio: float = 0.28,
) -> tuple[int, int, int, int]:
    h, w = shape_hw
    x, y, bw, bh = box
    px = bw * pad_ratio
    py = bh * pad_ratio
    return (
        max(0, int(round(x - px))),
        max(0, int(round(y - py))),
        min(w, int(round(x + bw + px))),
        min(h, int(round(y + bh + py))),
    )


def _hand_crop_from_keypoints(
    shape_hw: tuple[int, int],
    kps_xy: np.ndarray,
    kps_conf: np.ndarray,
    *,
    side: str,
    wrist_idx: int,
    elbow_idx: int,
    shoulder_idx: int,
    other_shoulder_idx: int,
    thresholds: SemanticThresholds,
) -> Optional[HandRegion]:
    h, w = shape_hw
    wc = float(kps_conf[wrist_idx])
    if wc < thresholds.wrist_kp_conf_thresh:
        return None
    wx, wy = float(kps_xy[wrist_idx, 0]), float(kps_xy[wrist_idx, 1])
    if not (0 <= wx <= w and 0 <= wy <= h):
        return None

    # Ignore wrists dropped far below frame edge (noise)
    if wy >= h * 0.99:
        return None

    half_size = float(min(w, h)) * thresholds.hand_crop_fallback_frame_ratio * 0.5
    cx, cy = wx, wy

    # Estimate scale from forearm or shoulder span, and shift box slightly past wrist toward fingers.
    if float(kps_conf[elbow_idx]) >= 0.30:
        ex, ey = float(kps_xy[elbow_idx, 0]), float(kps_xy[elbow_idx, 1])
        dx, dy = wx - ex, wy - ey
        forearm = math.hypot(dx, dy)
        if forearm >= 12.0:
            half_size = max(half_size * 0.65, forearm * thresholds.hand_crop_scale_forearm * 0.5)
            cx = wx + 0.24 * dx
            cy = wy + 0.24 * dy
    elif float(kps_conf[shoulder_idx]) >= 0.30 and float(kps_conf[other_shoulder_idx]) >= 0.30:
        sw = math.hypot(
            float(kps_xy[shoulder_idx, 0] - kps_xy[other_shoulder_idx, 0]),
            float(kps_xy[shoulder_idx, 1] - kps_xy[other_shoulder_idx, 1]),
        )
        if sw >= 20.0:
            half_size = max(half_size * 0.65, sw * thresholds.hand_crop_scale_shoulder * 0.5)

    half_size = max(thresholds.hand_crop_min_px * 0.5, min(half_size, min(w, h) * 0.42))
    x0 = max(0, int(round(cx - half_size)))
    y0 = max(0, int(round(cy - half_size)))
    x1 = min(w, int(round(cx + half_size)))
    y1 = min(h, int(round(cy + half_size)))
    if x1 - x0 < 24 or y1 - y0 < 24:
        return None
    return HandRegion(
        side=side,
        wrist_xy=(wx, wy),
        crop_box=(x0, y0, x1, y1),
        wrist_conf=wc,
    )


def _wrist_overlaps_obj_box(
    wrist_xy: tuple[float, float],
    hand_box: tuple[int, int, int, int],
    obj_box: tuple[float, float, float, float],
    pad_ratio: float = 0.22,
) -> bool:
    wx, wy = wrist_xy
    ox0, oy0, ox1, oy1 = obj_box
    ow, oh = ox1 - ox0, oy1 - oy0
    diag = math.hypot(ow, oh)
    pad = max(8.0, diag * pad_ratio)
    # Wrist inside padded object box OR significant intersection with hand crop
    if (ox0 - pad) <= wx <= (ox1 + pad) and (oy0 - pad) <= wy <= (oy1 + pad):
        return True
    hx0, hy0, hx1, hy1 = hand_box
    ix0, iy0 = max(hx0, ox0), max(hy0, oy0)
    ix1, iy1 = min(hx1, ox1), min(hy1, oy1)
    if ix1 > ix0 and iy1 > iy0:
        inter = (ix1 - ix0) * (iy1 - iy0)
        harea = max(1.0, float((hx1 - hx0) * (hy1 - hy0)))
        oarea = max(1.0, float(ow * oh))
        if inter / min(harea, oarea) >= 0.20:
            return True
    return False


def aggregate_semantic_results(
    frame_results: Sequence[FrameSemanticResult],
    *,
    target_kind: str = "",
    is_thumb_screen: bool = False,
    thresholds: SemanticThresholds = SemanticThresholds(),
) -> AggregateSemanticResult:
    """Aggregate per-frame semantic results into segment/channel verdicts."""
    n = len(frame_results)
    if n == 0:
        return AggregateSemanticResult()

    ai_frame_probs = [r.ai_frame_prob for r in frame_results]
    ai_face_probs = [r.ai_face_prob for r in frame_results if r.ai_face_prob > 0.0]
    ai_suspected_ratio = sum(1 for r in frame_results if r.ai_suspected) / float(n)
    ai_ratio_gate = thresholds.ai_thumb_ratio_fail if is_thumb_screen else thresholds.ai_segment_ratio_fail
    ai_flagged = ai_suspected_ratio >= ai_ratio_gate

    hands_vis_ratio = sum(1 for r in frame_results if r.hands_visible) / float(n)
    hand_probs = [r.hand_hold_prob for r in frame_results if r.hands_visible]
    person_probs = [r.person_hold_prob for r in frame_results]
    combined_scores = [r.combined_hold_score for r in frame_results]
    holding_ratio = sum(1 for r in frame_results if r.holding_object) / float(n)

    labels_seen: list[str] = []
    for r in frame_results:
        for lbl in r.coco_held_labels:
            if lbl not in labels_seen:
                labels_seen.append(lbl)

    if target_kind == "object_interaction":
        pass_gate = thresholds.obj_thumb_hold_ratio_pass if is_thumb_screen else thresholds.obj_segment_hold_ratio_pass
        holding_ok = holding_ratio >= pass_gate
        no_hand_obj = not holding_ok
    else:
        holding_ok = True
        no_hand_obj = False

    return AggregateSemanticResult(
        sample_count=n,
        ai_frame_prob_mean=float(sum(ai_frame_probs) / n),
        ai_frame_prob_max=float(max(ai_frame_probs)),
        ai_face_prob_max=float(max(ai_face_probs)) if ai_face_probs else 0.0,
        ai_suspected_ratio=ai_suspected_ratio,
        ai_illustration_suspected=ai_flagged,
        hands_visible_ratio=hands_vis_ratio,
        hand_hold_prob_mean=float(sum(hand_probs) / len(hand_probs)) if hand_probs else 0.0,
        person_hold_prob_mean=float(sum(person_probs) / n),
        combined_hold_score_mean=float(sum(combined_scores) / n),
        holding_object_ratio=holding_ratio,
        holding_object_ok=holding_ok,
        no_hand_object_suspected=no_hand_obj,
        coco_held_labels=labels_seen[:8],
        per_frame=list(frame_results),
    )


def semantic_models_available(models_dir: Path = DEFAULT_MODELS_DIR) -> bool:
    """Return True if local SigLIP weights directory exists and is ready for offline load."""
    siglip_dir = Path(models_dir) / DEFAULT_SIGLIP_DIR
    return (
        (siglip_dir / "config.json").is_file()
        and (siglip_dir / "model.safetensors").is_file()
        and (siglip_dir / "spiece.model").is_file()
    )


class LocalSemanticAnalyzer:
    """Thread-safe local SigLIP + YOLO11n-Pose (+ optional YOLO11n COCO) analyzer.

    Models are lazily loaded on first inference and cached in memory.
    Uses Apple Silicon MPS (fp16) when available, falling back to CUDA or CPU.
    """

    def __init__(
        self,
        models_dir: Path = DEFAULT_MODELS_DIR,
        *,
        device: str = "",
        use_coco_boost: bool = True,
        batch_size: int = 16,
    ) -> None:
        self.models_dir = Path(models_dir)
        self._requested_device = device
        self.use_coco_boost = use_coco_boost
        self.batch_size = max(1, int(batch_size))
        self._lock = threading.Lock()
        self._loaded = False

        self._device = "cpu"
        self._dtype: Any = None
        self._siglip_model: Any = None
        self._siglip_processor: Any = None
        self._pose_model: Any = None
        self._obj_model: Any = None
        self._logit_scale: float = 1.0
        self._logit_bias: float = 0.0
        self._text_feats: dict[str, Any] = {}

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            import torch
            from transformers import AutoModel, AutoProcessor

            if self._requested_device:
                dev = self._requested_device
            elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                dev = "mps"
            elif torch.cuda.is_available():
                dev = "cuda"
            else:
                dev = "cpu"
            self._device = dev
            self._dtype = torch.float16 if dev in ("mps", "cuda") else torch.float32

            siglip_path = self.models_dir / DEFAULT_SIGLIP_DIR
            local_ok = (siglip_path / "config.json").is_file() and (siglip_path / "model.safetensors").is_file()
            src = str(siglip_path) if local_ok else DEFAULT_SIGLIP_REPO

            self._siglip_processor = AutoProcessor.from_pretrained(src, local_files_only=local_ok)
            self._siglip_model = AutoModel.from_pretrained(
                src,
                dtype=self._dtype,
                local_files_only=local_ok,
            ).to(dev)
            self._siglip_model.eval()

            with torch.no_grad():
                ls = getattr(self._siglip_model, "logit_scale", None)
                lb = getattr(self._siglip_model, "logit_bias", None)
                self._logit_scale = float(ls.exp().item()) if ls is not None else 10.0
                self._logit_bias = float(lb.item()) if lb is not None else 0.0

                prompt_banks = {
                    "real_photo": REAL_PHOTO_PROMPTS,
                    "ai_illus": AI_ILLUSTRATION_PROMPTS,
                    "real_face": REAL_FACE_PROMPTS,
                    "ai_face": AI_FACE_PROMPTS,
                    "hand_hold": HAND_HOLDING_PROMPTS,
                    "hand_empty": HAND_EMPTY_PROMPTS,
                    "person_hold": PERSON_HOLDING_PROMPTS,
                    "person_empty": PERSON_EMPTY_PROMPTS,
                }
                for key, prompts in prompt_banks.items():
                    toks = self._siglip_processor(
                        text=list(prompts),
                        padding="max_length",
                        truncation=True,
                        return_tensors="pt",
                    )
                    toks = {k: v.to(dev) for k, v in toks.items()}
                    out = self._siglip_model.get_text_features(**toks)
                    feats = out.pooler_output if hasattr(out, "pooler_output") else out
                    feats = feats.float()
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                    self._text_feats[key] = feats.to(dev)

            # Optional YOLO11n-pose & YOLO11n object detectors for hand-object localization
            pose_path = self.models_dir / DEFAULT_POSE_WEIGHTS
            if pose_path.is_file():
                from ultralytics import YOLO

                self._pose_model = YOLO(str(pose_path))

            obj_path = self.models_dir / DEFAULT_OBJ_WEIGHTS
            if self.use_coco_boost and obj_path.is_file():
                from ultralytics import YOLO

                self._obj_model = YOLO(str(obj_path))

            self._loaded = True

    def _encode_images(self, bgr_images: Sequence[np.ndarray]) -> Any:
        import torch
        from PIL import Image

        if not bgr_images:
            return None
        pil_list = [Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)) for im in bgr_images]
        chunks: list[Any] = []
        with torch.no_grad():
            for st in range(0, len(pil_list), self.batch_size):
                batch = pil_list[st : st + self.batch_size]
                inputs = self._siglip_processor(images=batch, return_tensors="pt")
                pv = inputs["pixel_values"].to(self._device, dtype=self._dtype)
                out = self._siglip_model.get_image_features(pixel_values=pv)
                feats = out.pooler_output if hasattr(out, "pooler_output") else out
                feats = feats.float()
                feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-8)
                chunks.append(feats)
        return torch.cat(chunks, dim=0) if len(chunks) > 1 else chunks[0]

    def _symmetric_margins(
        self,
        img_feats: Any,
        pos_key: str,
        neg_key: str,
        *,
        mode: str = "mean",
    ) -> list[float]:
        """Compute unbiased symmetric cosine margin (`mean-mean` or `max-max`)."""
        pos_sim = img_feats @ self._text_feats[pos_key].T
        neg_sim = img_feats @ self._text_feats[neg_key].T
        if mode == "max":
            return (pos_sim.max(dim=1).values - neg_sim.max(dim=1).values).cpu().numpy().tolist()
        return (pos_sim.mean(dim=1) - neg_sim.mean(dim=1)).cpu().numpy().tolist()

    def _margin_to_prob(self, margin: float, *, center: float, scale: float) -> float:
        return _sigmoid(scale * (margin - center))

    def _detect_hands_for_frame(
        self,
        frame: np.ndarray,
        thresholds: SemanticThresholds,
    ) -> list[HandRegion]:
        if self._pose_model is None:
            return []
        res_list = self._pose_model.predict(
            source=frame,
            conf=thresholds.pose_conf_thresh,
            verbose=False,
            device=self._device if self._device != "mps" else "cpu",
        )
        if not res_list:
            return []
        res = res_list[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            return []
        xy_all = res.keypoints.xy.cpu().numpy()
        cf_all = res.keypoints.conf.cpu().numpy() if res.keypoints.conf is not None else np.ones(xy_all.shape[:2])
        boxes_xyxy = res.boxes.xyxy.cpu().numpy() if res.boxes is not None and len(res.boxes) > 0 else None

        # Pick the primary foreground person (largest box area)
        best_p = 0
        if boxes_xyxy is not None and len(boxes_xyxy) > 0:
            areas = [(float(b[2] - b[0]) * float(b[3] - b[1])) for b in boxes_xyxy]
            best_p = int(np.argmax(areas))

        kps_xy = xy_all[best_p]
        kps_cf = cf_all[best_p]
        h, w = frame.shape[:2]
        regions: list[HandRegion] = []
        # COCO keypoints: 5=L_shoulder, 6=R_shoulder, 7=L_elbow, 8=R_elbow, 9=L_wrist, 10=R_wrist
        for side, wi, ei, si, osi in (
            ("left", 9, 7, 5, 6),
            ("right", 10, 8, 6, 5),
        ):
            reg = _hand_crop_from_keypoints(
                (h, w),
                kps_xy,
                kps_cf,
                side=side,
                wrist_idx=wi,
                elbow_idx=ei,
                shoulder_idx=si,
                other_shoulder_idx=osi,
                thresholds=thresholds,
            )
            if reg is not None:
                regions.append(reg)
        return regions

    def _detect_handheld_objects_for_frame(
        self,
        frame: np.ndarray,
        hand_regions: Sequence[HandRegion],
        thresholds: SemanticThresholds,
    ) -> list[str]:
        if self._obj_model is None or not hand_regions:
            return []
        res_list = self._obj_model.predict(
            source=frame,
            conf=thresholds.coco_near_wrist_conf,
            verbose=False,
            device=self._device if self._device != "mps" else "cpu",
        )
        if not res_list:
            return []
        res = res_list[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []
        names = res.names or {}
        xyxy = res.boxes.xyxy.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy()
        matched: list[str] = []
        for box, cid in zip(xyxy, clss):
            label = str(names.get(int(cid), ""))
            if label not in HANDHELD_COCO_CLASSES:
                continue
            ob = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            for reg in hand_regions:
                if _wrist_overlaps_obj_box(reg.wrist_xy, reg.crop_box, ob, pad_ratio=thresholds.coco_wrist_pad_ratio):
                    if label not in reg.coco_objects:
                        reg.coco_objects.append(label)
                    if label not in matched:
                        matched.append(label)
        return matched

    def analyze_frames(
        self,
        frames: Sequence[np.ndarray],
        *,
        face_boxes_per_frame: Optional[Sequence[Sequence[tuple[float, float, float, float]]]] = None,
        check_ai: bool = True,
        check_hand_object: bool = False,
        thresholds: SemanticThresholds = SemanticThresholds(),
    ) -> list[FrameSemanticResult]:
        if not frames:
            return []
        self._ensure_loaded()
        n = len(frames)
        results = [FrameSemanticResult() for _ in range(n)]

        with self._lock:
            # 1) Full-frame embeddings (reused for both AI illustration and person-level holding score!)
            full_feats = self._encode_images(frames)

            if check_ai and full_feats is not None:
                ai_margins = self._symmetric_margins(full_feats, "ai_illus", "real_photo")
                for i, m in enumerate(ai_margins):
                    results[i].ai_frame_prob = self._margin_to_prob(
                        m,
                        center=thresholds.ai_margin_center,
                        scale=thresholds.ai_margin_scale,
                    )

                # Also score cropped foreground faces (catches avatar heads overlaid on real backgrounds)
                face_crops: list[np.ndarray] = []
                face_owner: list[int] = []
                if face_boxes_per_frame is not None:
                    for i, fboxes in enumerate(face_boxes_per_frame):
                        if i >= n:
                            break
                        for fb in fboxes[:2]:
                            box = _expand_face_box(fb, frames[i].shape[:2])
                            crop = _crop_bgr(frames[i], box)
                            if crop is not None:
                                face_crops.append(crop)
                                face_owner.append(i)
                if face_crops:
                    face_feats = self._encode_images(face_crops)
                    face_margins = self._symmetric_margins(face_feats, "ai_face", "real_face")
                    for owner, fm in zip(face_owner, face_margins):
                        fp = self._margin_to_prob(
                            fm,
                            center=thresholds.ai_face_margin_center,
                            scale=thresholds.ai_margin_scale,
                        )
                        if fp > results[owner].ai_face_prob:
                            results[owner].ai_face_prob = fp

                for r in results:
                    r.ai_suspected = (
                        r.ai_frame_prob >= thresholds.ai_frame_prob_thresh
                        or r.ai_face_prob >= thresholds.ai_face_prob_thresh
                    )

            if check_hand_object and full_feats is not None:
                # Use symmetric max-max for multi-domain holding niches (cooking OR tech OR instruments OR firearms)
                person_margins = self._symmetric_margins(full_feats, "person_hold", "person_empty", mode="max")
                hand_crops: list[np.ndarray] = []
                hand_owner: list[tuple[int, HandRegion]] = []
                best_hand_margin: list[Optional[float]] = [None] * n

                for i, frame in enumerate(frames):
                    results[i].person_hold_prob = self._margin_to_prob(
                        person_margins[i],
                        center=thresholds.person_margin_center,
                        scale=thresholds.person_margin_scale,
                    )
                    regions = self._detect_hands_for_frame(frame, thresholds)
                    results[i].hand_regions = regions
                    results[i].hand_count = len(regions)
                    results[i].hands_visible = len(regions) > 0
                    if regions:
                        coco_hits = self._detect_handheld_objects_for_frame(frame, regions, thresholds)
                        results[i].coco_held_labels = coco_hits
                        for reg in regions:
                            crop = _crop_bgr(frame, reg.crop_box)
                            if crop is not None:
                                hand_crops.append(crop)
                                hand_owner.append((i, reg))

                if hand_crops:
                    hand_margins = self._symmetric_margins(
                        self._encode_images(hand_crops),
                        "hand_hold",
                        "hand_empty",
                        mode="max",
                    )
                    for (idx, reg), hm in zip(hand_owner, hand_margins):
                        hp = self._margin_to_prob(
                            hm,
                            center=thresholds.hand_margin_center,
                            scale=thresholds.hand_margin_scale,
                        )
                        reg.hold_prob = hp
                        if best_hand_margin[idx] is None or hm > float(best_hand_margin[idx]):
                            best_hand_margin[idx] = hm
                            results[idx].hand_hold_prob = hp

                for i, r in enumerate(results):
                    pm = person_margins[i]
                    hm = best_hand_margin[i]
                    if r.hands_visible and hm is not None:
                        raw_comb = thresholds.person_frame_weight * pm + thresholds.hand_crop_weight * hm
                        # Only trust COCO wrist proximity if the hand crop itself doesn't look empty (prevents tabletop mug FPs)
                        if r.coco_held_labels and r.hand_hold_prob >= thresholds.coco_hand_confirm_prob:
                            raw_comb += thresholds.coco_margin_boost
                    else:
                        raw_comb = pm * thresholds.no_hand_person_scale - thresholds.no_hand_margin_penalty
                    r.combined_hold_score = self._margin_to_prob(
                        raw_comb,
                        center=thresholds.hold_combined_margin_center,
                        scale=thresholds.hold_combined_margin_scale,
                    )
                    r.holding_object = r.combined_hold_score >= thresholds.frame_hold_score_thresh

        return results


_DEFAULT_ANALYZER_LOCK = threading.Lock()
_DEFAULT_ANALYZER: Optional[LocalSemanticAnalyzer] = None


def get_default_semantic_analyzer(models_dir: Path = DEFAULT_MODELS_DIR) -> LocalSemanticAnalyzer:
    """Return a process-wide cached LocalSemanticAnalyzer instance."""
    global _DEFAULT_ANALYZER
    with _DEFAULT_ANALYZER_LOCK:
        if _DEFAULT_ANALYZER is None or _DEFAULT_ANALYZER.models_dir != Path(models_dir):
            _DEFAULT_ANALYZER = LocalSemanticAnalyzer(models_dir=models_dir)
        return _DEFAULT_ANALYZER
