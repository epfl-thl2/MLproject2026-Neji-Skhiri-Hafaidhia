from PIL import Image
from torch.utils.data import Dataset

from kart_assist.labels import CLASS_TO_INDEX
from kart_assist.manifest import FrameSample
from kart_assist.preprocessing import FramePreprocessor


class SteeringDataset(Dataset):
    """A PyTorch dataset of screenshot/action pairs."""

    def __init__(self, samples: list[FrameSample], preprocess: FramePreprocessor) -> None:
        self.samples = samples
        self.preprocess = preprocess

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        sample = self.samples[index]
        with Image.open(sample.image_path) as image:
            tensor = self.preprocess(image)
        return tensor, CLASS_TO_INDEX[sample.steering]
