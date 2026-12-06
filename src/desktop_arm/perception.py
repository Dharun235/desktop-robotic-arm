"""Stage 2 (perception): find named objects in RGB images with YOLOE (open vocabulary).

Entry point `find`: is the object the user named present? A closed loop over prompts:

1. the user's own words ("toy lion"),
2. then YOLOE-vocabulary labels: `Detector.shortlist` takes the SHORTLIST names of YOLOE's
   4585-name vocabulary closest to the words (YOLOE's own text encoder), the language model
   (`language.TaskReader.rank`) orders them using the whole sentence, and
3. each prompt is tried on every view; a hit is cut out and checked by `Verifier`
   (SigLIP2 image-text match against the user's words) before it counts,
4. until a hit passes the check or the prompts run out, reporting each try.

`Detection2D` keeps the user's words as label and records the prompt that matched.
Depth, world geometry and unnamed obstacles are stage 3 (`localize`).

Measured on wrist-camera survey frames of scanned toys and dishes (YOLOE-26m, 960 px):
descriptive phrases work, bare nouns often do not ("toy lion" found the lion in 3 of 3
views, "lion" in 0, "tiger" 3), and being in the vocabulary does not make a word work.
The gripper must be hidden first: its orange fins were taken for an "orange android".

Check, measured on 24 cut-outs x 12 phrases (36 true pairs) from the same views: SigLIP2
base-384 at MIN_MATCH accepted 29/36 true and 16/252 false pairs in 68 ms per cut-out, and
rejected all 3 wrong objects the loop had picked without it (scores <= 0.024). Small
chat VLMs were near chance: SmolVLM-256M/500M and LFM2.5-VL-450M accepted 7-8/36 true pairs
at P(yes) 0.5, at 170-200 ms per phrase.
"""

from collections.abc import Callable
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from desktop_arm.sim import RESOURCES

MODELS = RESOURCES / "models"  # weights and the text encoder are downloaded here on first use
WEIGHTS = "yoloe-26m-seg.pt"  # AGPL-3.0 (Ultralytics)
VOCABULARY = "yoloe-26m-seg-pf.pt"  # prompt-free model; only its class names are used
MIN_SCORE = 0.1  # long-tail text prompts score low; COCO-style 0.25 dropped true matches
HIDDEN_GREY = 128  # hidden pixels (the gripper) are painted this grey before detection
SHORTLIST = 30  # vocabulary names given to the language model: 30 took 0.23 s, 300 took 1.3 s
NEAR_SIMILARITY = 0.8  # encoder cosine; below it names were unrelated ("mario" -> "mr" 0.75)
SURE_RANK = 0.5  # language-model confidence that keeps a label the encoder ranked lower
MAX_TRIES = 6  # prompts tried before giving up and asking the user
# A second object whose best check reaches this fraction of the best object's is a look-alike
# (ask which). Measured: "brown saucer" on two saucers 0.89 / 0.95 = 0.94; "orange saucer" on
# an orange figure vs the saucer 0.46 / 0.92 = 0.50.
LOOK_ALIKE = 0.6
CHECK_MODEL = "google/siglip2-base-patch16-384"  # Apache-2.0, 375M parameters
CHECK_TEXT = "a photo of a {}, a small toy seen from above."  # beat plain "a photo of a {}"
MIN_MATCH = 0.03  # SigLIP2 sigmoid score; the 3 wrong picks scored <= 0.024, see above
CROP_MARGIN = 0.15  # cut-out margin, fraction of the object's larger side, plus 8 px


@dataclass(frozen=True, eq=False)
class Detection2D:
    """One named object: the user's words, its pixels (N, 2) row, col, score, prompt matched."""

    label: str
    pixels: np.ndarray
    score: float
    prompt: str  # text YOLOE matched; differs from label when a vocabulary label found it


@dataclass(frozen=True, eq=False)
class Found:
    """Result of `find`: the detection, which view it is in, and every prompt tried."""

    detection: Detection2D | None  # None: no prompt found an object that passed the check
    view: int  # index into the views given to `find`; -1 when not found
    match: float  # Verifier score of the accepted cut-out; 0 when not found
    tried: tuple[str, ...]


class Verifier:
    """SigLIP2 image-text check: does a cut-out of the image show the named object?"""

    def __init__(self, model: str = CHECK_MODEL, device: str | None = None):
        import torch
        from transformers import AutoModel, AutoProcessor  # heavy import, only when made

        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.processor = AutoProcessor.from_pretrained(model)
        self.model = AutoModel.from_pretrained(model).to(self.device).eval()
        self.texts: dict[str, object] = {}  # words -> unit text embedding

    def match(self, rgb: np.ndarray, pixels: np.ndarray, words: str) -> float:
        """Score in 0..1 that the object at `pixels` (N, 2 row, col) of `rgb` is `words`."""
        import torch

        rows, cols = pixels[:, 0], pixels[:, 1]
        pad = int(CROP_MARGIN * max(np.ptp(rows), np.ptp(cols))) + 8
        crop = rgb[max(rows.min() - pad, 0):rows.max() + pad + 1,
                   max(cols.min() - pad, 0):cols.max() + pad + 1]
        with torch.no_grad():
            if words not in self.texts:
                inputs = self.processor(text=[CHECK_TEXT.format(words)], padding="max_length",
                                        max_length=64, return_tensors="pt").to(self.device)
                self.texts[words] = _unit(self.model.get_text_features(**inputs))
            inputs = self.processor(images=[crop], return_tensors="pt").to(self.device)
            image = _unit(self.model.get_image_features(**inputs))
            logit = (image @ self.texts[words].T) * self.model.logit_scale.exp()
            return float(torch.sigmoid(logit + self.model.logit_bias)[0, 0])


class Detector:
    """YOLOE text-prompted segmentation; loads once, re-encodes prompts only when they change."""

    def __init__(self, weights: Path = MODELS / WEIGHTS, device: str | None = None):
        import torch
        from ultralytics import YOLOE  # heavy import, only when a detector is made

        MODELS.mkdir(parents=True, exist_ok=True)
        with chdir(MODELS):  # Ultralytics downloads into the working directory
            self.model = YOLOE(str(weights))
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.prompts: tuple[str, ...] = ()
        self.vocabulary: tuple[list[str], np.ndarray] | None = None  # loaded on first use

    def detect(self, rgb: np.ndarray, names: list[str], hidden: np.ndarray | None = None,
               label: str | None = None, every: bool = False) -> list[Detection2D]:
        """Best detection (mask) per name scoring at least MIN_SCORE, strongest first.

        `hidden` (bool, image shape) marks pixels to ignore, e.g. the robot's own gripper.
        `label` names every detection instead of its prompt (prompts standing for one object).
        `every` keeps all detections, not only the best per name (to spot look-alikes).
        """
        prompts = tuple(dict.fromkeys(names))
        if not prompts:
            return []
        if prompts != self.prompts:
            with chdir(MODELS):
                self.model.set_classes(list(prompts), self.model.get_text_pe(list(prompts)))
            self.prompts = prompts
        image = rgb.copy()
        if hidden is not None:
            image[hidden] = HIDDEN_GREY
        result = self.model.predict(np.ascontiguousarray(image[..., ::-1]), conf=MIN_SCORE,
                                    imgsz=max(image.shape[:2]), retina_masks=True,
                                    verbose=False, device=self.device)[0]
        if result.masks is None:
            return []
        scores = result.boxes.conf.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy().astype(int)
        masks = result.masks.data.cpu().numpy() > 0.5
        best: dict[str | int, Detection2D] = {}
        for index in np.argsort(-scores):
            prompt = prompts[classes[index]]
            name = label or prompt
            key = index if every else name
            if key not in best and masks[index].any():
                best[key] = Detection2D(name, np.argwhere(masks[index]),
                                         float(scores[index]), prompt)
        return list(best.values())

    def shortlist(self, words: str) -> list[tuple[str, float]]:
        """SHORTLIST vocabulary names closest to `words` with their encoder cosine, best first."""
        if self.vocabulary is None:
            self.vocabulary = _load_vocabulary(self.model)
        names, embeddings = self.vocabulary
        similarity = embeddings @ _embed(self.model, [words])[0]
        return [(names[i], float(similarity[i])) for i in np.argsort(-similarity)[:SHORTLIST]]


def candidates(words: str, shortlist: list[tuple[str, float]],
               ranked: list[tuple[str, float]]) -> list[str]:
    """Prompts to try, in order: `words`, then vocabulary labels in language-model order.

    A label is kept when the encoder found it close (NEAR_SIMILARITY) or the language model
    was sure of it (SURE_RANK); this drops "mr" for "mario" but keeps "figurine" for
    "little plumber figure". At most MAX_TRIES prompts.
    """
    close = {name for name, similarity in shortlist if similarity >= NEAR_SIMILARITY}
    labels = [name for name, confidence in ranked if name in close or confidence >= SURE_RANK]
    return list(dict.fromkeys([words, *labels]))[:MAX_TRIES]


def find(detector: Detector, verifier: Verifier, words: str, prompts: list[str],
         views: list[np.ndarray], hidden: list[np.ndarray | None] | None = None,
         on_try: Callable[[int, int, str, Detection2D | None, float], None] | None = None,
         ) -> Found:
    """Try each prompt on every view until a hit passes the `verifier` check for `words`.

    Hits are checked strongest first. `on_try(i, n, prompt, detection, match)` is called
    after each prompt for progress display: detection None = YOLOE saw nothing; otherwise
    the best-matching hit and its check score (accepted when match >= MIN_MATCH).
    """
    hidden = hidden or [None] * len(views)
    for i, prompt in enumerate(prompts):
        hits = [(d, k) for k, (rgb, mask) in enumerate(zip(views, hidden, strict=True))
                for d in detector.detect(rgb, [prompt], mask, label=words)]
        checked = [(verifier.match(views[k], d.pixels, words), d, k)
                   for d, k in sorted(hits, key=lambda hit: -hit[0].score)]
        best = max(checked, key=lambda c: c[0], default=None)
        if on_try is not None:
            on_try(i + 1, len(prompts), prompt, best[1] if best else None,
                   best[0] if best else 0.0)
        if best is not None and best[0] >= MIN_MATCH:
            return Found(best[1], best[2], best[0], tuple(prompts[:i + 1]))
    return Found(None, -1, 0.0, tuple(prompts))


def _unit(features) -> object:
    """L2-normalised features; accepts a tensor or a model output with pooler_output."""
    features = getattr(features, "pooler_output", features).float()
    return features / features.norm(dim=-1, keepdim=True)


def _embed(model, texts: list[str]) -> np.ndarray:
    """Unit text embeddings (N, 512) from YOLOE's own text encoder."""
    with chdir(MODELS):
        pe = model.model.get_text_pe(texts, without_reprta=True)[0].float().cpu().numpy()
    return pe / np.linalg.norm(pe, axis=-1, keepdims=True)


def _load_vocabulary(model) -> tuple[list[str], np.ndarray]:
    """YOLOE vocabulary names and their embeddings; built once (about 1 min) and cached."""
    names_file, embeddings_file = MODELS / "yoloe_vocab.txt", MODELS / "yoloe_vocab_embeddings.npy"
    if not names_file.exists():
        from ultralytics import YOLOE

        with chdir(MODELS):
            names = list(YOLOE(VOCABULARY).names.values())
        names_file.write_text("\n".join(names))
    names = names_file.read_text().splitlines()
    if not embeddings_file.exists():
        np.save(embeddings_file, _embed(model, names).astype(np.float16))
    return names, np.load(embeddings_file).astype(np.float32)
