from pathlib import Path

from PIL import Image
import torch

from kart_assist.labels import CLASSES, Prediction
from kart_assist.model import SteeringCNN, resolve_device
from kart_assist.preprocessing import FramePreprocessor


class SteeringPredictor:
    def __init__(self, checkpoint_path: Path, device: str = "auto") -> None:
        self.device = resolve_device(device)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if checkpoint.get("format_version") != 1:
            raise ValueError("Unsupported checkpoint format.")
        if checkpoint.get("classes") != [label.value for label in CLASSES]:
            raise ValueError("Checkpoint class mapping does not match this project.")

        self.metadata = {key: value for key, value in checkpoint.items() if key != "model_state_dict"}
        self.preprocess = FramePreprocessor(checkpoint["image_width"], checkpoint["image_height"])
        self.model = SteeringCNN().to(self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.eval()

    @torch.inference_mode()
    def predict(self, image: Image.Image) -> Prediction:
        tensor = self.preprocess(image).unsqueeze(0).to(self.device)
        probabilities = self.model(tensor).softmax(dim=1).squeeze(0)
        confidence, index = probabilities.max(dim=0)
        return Prediction(CLASSES[index.item()], confidence.item())
