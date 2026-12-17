"""Perch v2 embeddings: the ONNX embedder and species prototypes.

Perch v2 is Google's bird-vocalisation classifier. Its 1536-dim clip embedding is used in two
ways here: as the teacher for distilling the CNN (notebook 17), and averaged per species into
prototypes for nearest-prototype scoring (notebook 23 and the final submissions).
"""

import os
from pathlib import Path

import numpy as np

from birdclef.audio import WINDOW_SAMPLES

PERCH_DIM = 1536
HF_REPO = "justinchuby/Perch-onnx"
ONNX_FILENAME = "perch_v2.onnx"


def download_perch_onnx(directory: str | os.PathLike) -> Path:
    """Download perch_v2.onnx (about 409 MB) into directory unless it is already there.

    Returns the path of the file.
    """
    path = Path(directory) / ONNX_FILENAME
    if not path.exists():
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(repo_id=HF_REPO, filename=ONNX_FILENAME, local_dir=directory))
    return path


class PerchEmbedder:
    """Embeds 5 s clips of 32 kHz audio with an onnxruntime session of the Perch v2 export."""

    def __init__(self, session):
        self.session = session
        self.input_name = session.get_inputs()[0].name
        # The export has several outputs. The clip embedding is the first 2-D one: (batch, dim).
        probe = np.zeros((1, WINDOW_SAMPLES), dtype=np.float32)
        outputs = session.run(None, {self.input_name: probe})
        two_d = [i for i, out in enumerate(outputs) if out.ndim == 2]
        if not two_d:
            raise ValueError("The model has no 2-D output; is this the Perch v2 ONNX export?")
        self.output_index = two_d[0]
        self.output_name = session.get_outputs()[self.output_index].name
        self.dim = int(outputs[self.output_index].shape[-1])

    @classmethod
    def from_onnx(
        cls, path: str | os.PathLike, providers=("CPUExecutionProvider",)
    ) -> "PerchEmbedder":
        """Load the ONNX model with onnxruntime, using the given execution providers."""
        import onnxruntime as ort

        return cls(ort.InferenceSession(str(path), providers=list(providers)))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """Embedding of the first 5 s of audio (zero-padded if shorter), shape (dim,)."""
        clip = np.asarray(audio, dtype=np.float32)[:WINDOW_SAMPLES]
        clip = np.pad(clip, (0, WINDOW_SAMPLES - len(clip)))
        return self.session.run([self.output_name], {self.input_name: clip[None, :]})[0][0]


def l2_normalize(v: np.ndarray) -> np.ndarray:
    """v scaled to unit length; a zero vector is returned unchanged."""
    norm = np.linalg.norm(v)
    return v / norm if norm > 0 else v


def load_embeddings(directory: str | os.PathLike, dim: int = PERCH_DIM) -> list[np.ndarray]:
    """Every (dim,)-shaped array saved as .npy in directory, in file-name order.

    Files that cannot be read, or hold an array of another shape, are skipped.
    """
    embeddings = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".npy"):
            continue
        try:
            emb = np.load(os.path.join(directory, name))
        except (OSError, ValueError, EOFError):
            continue
        if emb.shape == (dim,):
            embeddings.append(emb)
    return embeddings


def prototype(embeddings: list[np.ndarray]) -> np.ndarray:
    """A species prototype: the mean of its embeddings, scaled to unit length.

    Window embeddings are normalised too, so the dot product with a prototype is the cosine
    similarity.
    """
    return l2_normalize(np.stack(embeddings).mean(axis=0))
