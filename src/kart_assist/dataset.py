"""PyTorch dataset of recorded screenshots and steering labels, with optional frame stacking."""

from collections import Counter, defaultdict

from PIL import Image
import torch
from torch.utils.data import Dataset

from kart_assist.labels import CLASS_TO_INDEX
from kart_assist.manifest import FrameSample
from kart_assist.preprocessing import FramePreprocessor


def frame_histories(samples: list[FrameSample], frames: int) -> list[list]:
    """For each sample, the image paths of `frames` consecutive screenshots, oldest first.

    Earlier screenshots come from the same session, one sampled frame apart.
    Where they do not exist (start of a race, a gap), the oldest available one
    is repeated, which is also what the predictor does when it starts.
    """
    if frames == 1:
        return [[sample.image_path] for sample in samples]
    by_session = defaultdict(dict)
    for sample in samples:
        by_session[sample.session_id][sample.frame_index] = sample.image_path
    strides = {}
    for session, paths in by_session.items():
        indices = sorted(paths)
        steps = Counter(b - a for a, b in zip(indices, indices[1:]))
        strides[session] = steps.most_common(1)[0][0] if steps else 1
    histories = []
    for sample in samples:
        paths, stride = by_session[sample.session_id], strides[sample.session_id]
        history = [sample.image_path]
        for back in range(1, frames):
            earlier = paths.get(sample.frame_index - back * stride)
            if earlier is None:   # stop at the first missing frame: never skip across a gap
                history += [history[-1]] * (frames - len(history))
                break
            history.append(earlier)
        histories.append(history[::-1])
    return histories


class SteeringDataset(Dataset):
    """A PyTorch dataset of screenshot/action pairs (optionally stacked screenshots)."""

    def __init__(self, samples: list[FrameSample], preprocess: FramePreprocessor, frames: int = 1) -> None:
        self.samples = samples
        self.preprocess = preprocess
        self.histories = frame_histories(samples, frames)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        tensors = []
        for path in self.histories[index]:
            with Image.open(path) as image:
                tensors.append(self.preprocess(image))
        sample = self.samples[index]
        hop = -1.0 if sample.hop is None else float(sample.hop)   # -1 = unknown
        return torch.cat(tensors), CLASS_TO_INDEX[sample.steering], hop
