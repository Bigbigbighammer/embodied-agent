import torch
import numpy as np
import clip
from PIL import Image
from src.common.schemas import Detection
from src.common.logger import setup_logger

logger = setup_logger("matcher")


class CLIPMatcher:
    def __init__(self, model_name: str = "ViT-B/32", device: str = None):
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        self.model, self.preprocess = clip.load(model_name, device=self.device)
        self.model.eval()
        logger.info(f"CLIP matcher loaded: {model_name} on {self.device}")

    def match(self, instruction: str, image: np.ndarray, detections: list[Detection]) -> Detection | None:
        """Match instruction to detections using CLIP similarity.

        Returns the Detection with highest CLIP score, or None if no detections.
        All detections get their clip_score updated.
        """
        if not detections:
            return None

        # Compute CLIP scores for all detections
        scores = self._compute_clip_scores(instruction, image, detections)

        # Update scores on detection objects
        for det, score in zip(detections, scores):
            det.clip_score = score

        # Prefer center detections when scores are close (within 0.05)
        best_idx = int(np.argmax(scores))
        best_score = scores[best_idx]
        for i, (det, score) in enumerate(zip(detections, scores)):
            if det.screen_position == "center" and score >= best_score - 0.05:
                best_idx = i
                break

        return detections[best_idx]

    def _compute_clip_scores(self, instruction: str, image: np.ndarray, detections: list[Detection]) -> list[float]:
        """Compute CLIP text-image similarity for each detection crop."""
        # Tokenize instruction
        text_tokens = clip.tokenize([instruction]).to(self.device)

        scores = []
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det.bbox]
            # Clamp to image bounds
            h, w = image.shape[:2]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            if x2 <= x1 or y2 <= y1:
                scores.append(0.0)
                continue

            # Crop and preprocess
            crop = image[y1:y2, x1:x2]
            pil_image = Image.fromarray(crop)
            image_input = self.preprocess(pil_image).unsqueeze(0).to(self.device)

            # Compute similarity
            with torch.no_grad():
                image_features = self.model.encode_image(image_input)
                text_features = self.model.encode_text(text_tokens)

                # Cosine similarity
                image_features = image_features / image_features.norm(dim=-1, keepdim=True)
                text_features = text_features / text_features.norm(dim=-1, keepdim=True)
                similarity = (image_features @ text_features.T).squeeze().item()

            scores.append(max(0.0, similarity))

        return scores
