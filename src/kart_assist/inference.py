"""Load a trained steering checkpoint and predict from screenshots, one frame at a time."""

from collections import deque
from pathlib import Path

from PIL import Image
import torch

from kart_assist.labels import CLASSES, Prediction
from kart_assist.model import SteeringCNN, resolve_device
from kart_assist.preprocessing import FramePreprocessor


class SteeringPredictor:
    """A trained steering checkpoint, ready to predict from screenshots."""
    def __init__(self, checkpoint_path: Path, device: str = "auto") -> None:
        self.device = resolve_device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format.")
        if checkpoint.get("classes") != [label.value for label in CLASSES]:
            raise ValueError("Checkpoint class mapping does not match this project.")

        self.metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
        self.preprocess = FramePreprocessor(checkpoint["image_width"], checkpoint["image_height"])
        self.frames = int(self.metadata.get("config", {}).get("frame_stack", 1))
        self.history = deque(maxlen=self.frames)
        self.has_hop = bool(self.metadata.get("config", {}).get("predict_hop", False))
        self.model = SteeringCNN(self.frames, hop=self.has_hop).to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    def reset(self) -> None:
        """Forget earlier frames (call at the start of a new race)."""
        self.history.clear()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        """Predict from this frame and, for stacked models, the frames given before it.

        Stacked models expect one call per sampled frame (every 0.1 s, as recorded).
        """
        self.history.append(self.preprocess(image))
        frames = list(self.history)
        frames = [frames[0]] * (self.frames - len(frames)) + frames   # pad at the start
        tensor = torch.cat(frames).unsqueeze(0).to(self.device)
        steering, hop = self.model.forward_all(tensor)
        probabilities = steering.softmax(dim=1).squeeze(0)
        confidence, index = probabilities.max(dim=0)
        class_probabilities = tuple(probabilities.cpu().tolist())
        if hop is None:
            return Prediction(CLASSES[index.item()], confidence.item(), probabilities=class_probabilities)
        hop_probability = torch.sigmoid(hop).item()
        return Prediction(CLASSES[index.item()], confidence.item(), hop_probability > 0.5,
                          hop_probability, class_probabilities)
