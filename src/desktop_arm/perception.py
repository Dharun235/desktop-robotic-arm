"""Step 3 (find): find named objects in RGB images with YOLOE (open vocabulary).

Entry point `find`: is the object the user named present? A closed loop over prompts:

1. the user's own words ("toy lion"),
2. then YOLOE-vocabulary labels: `Detector.shortlist` takes the SHORTLIST names of YOLOE's
   4585-name vocabulary closest to the words (YOLOE's own text encoder), the language model
   (`language.TaskReader.rank`) orders them using the whole sentence, and
3. each prompt is tried on every view; a hit is cut out and checked by `Verifier`
   (SigLIP2 image-text match against the user's words) before it counts,
4. until a hit passes the check or the prompts run out, reporting each try.

`Detection2D` keeps the user's words as label and records the prompt that matched.
Depth, world geometry and unnamed obstacles are step 4 (`localize`, `heightmap`).

Measured on wrist-camera survey frames of scanned toys and dishes (YOLOE-26m, 960 px):
descriptive phrases work, bare nouns often do not ("toy lion" found the lion in 3 of 3
views, "lion" in 0, "tiger" 3), and being in the vocabulary does not make a word work.
The gripper must be hidden first: its orange fins were taken for an "orange android".

Check, measured on 24 cut-outs x 12 phrases (36 true pairs) from the same views: SigLIP2
base-384 at MIN_MATCH accepted 29/36 true and 16/252 false pairs in 68 ms per cut-out, and
rejected all 3 wrong objects the loop had picked without it (scores <= 0.024). Small
chat VLMs were near chance: SmolVLM-256M/500M and LFM2.5-VL-450M accepted 7-8/36 true pairs
at P(yes) 0.5, at 170-200 ms per phrase.

Click selection (the other way to name an object): `Segmenter` turns clicked points into a
mask (MobileSAM, point prompts; left click adds, right click removes) and `Verifier.names`
suggests what it is. Measured on the same survey views, clicking each object's centre: 14 of
17 object-view clicks measured within 10 mm (the misses were cut by the image edge or a
10-pixel figure) at 180 ms; SAM2.1-tiny gave the same masks at 310 ms. Names come from
SigLIP2 against YOLOE's vocabulary ("mountain lion", "bowl", "cartoon character"; the toy
bus read as "eraser"): only shown to the user, never used to decide anything. YOLOE's own
prompt-free labels were unusable ("sloth" for the lion, "juggle" for the plumber figure).
"""

import hashlib
from collections.abc import Callable
from contextlib import chdir
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from desktop_arm.paths import RESOURCES

MODELS = RESOURCES / "models"  # weights and the text encoder are downloaded here on first use
WEIGHTS = "yoloe-26m-seg.pt"  # AGPL-3.0 (Ultralytics)
VOCABULARY = "yoloe-26m-seg-pf.pt"  # prompt-free model; only its class names are used
MIN_SCORE = 0.1  # long-tail text prompts score low; COCO-style 0.25 dropped true matches
HIDDEN_GREY = 128  # hidden pixels (the gripper) are painted this grey before detection
SHORTLIST = 30  # vocabulary names given to the language model: 30 took 0.23 s, 300 took 1.3 s
NEAR_SIMILARITY = 0.8  # encoder cosine; below it names were unrelated ("mario" -> "mr" 0.75)
SURE_RANK = 0.5  # language-model confidence that keeps a label the encoder ranked lower
MAX_TRIES = 6  # prompts tried before giving up and asking the user
# One command asked YOLOE about the same (view, prompt) up to 3 times: finding, measuring,
# marking. Remembered raw hits cut 18 runs to 6 (2026-12-07); a survey makes new views.
CACHE = 64  # (view, prompt) results kept; cleared when full
# A second object whose best check reaches this fraction of the best object's is a look-alike
# (ask which). Measured: "brown saucer" on two saucers 0.89 / 0.95 = 0.94; "orange saucer" on
# an orange figure vs the saucer 0.46 / 0.92 = 0.50.
LOOK_ALIKE = 0.6
CHECK_MODEL = "google/siglip2-base-patch16-384"  # Apache-2.0, 375M parameters
CHECK_TEXT = "a photo of a {}, a small toy seen from above."  # beat plain "a photo of a {}"
MIN_MATCH = 0.03  # SigLIP2 sigmoid score; the 3 wrong picks scored <= 0.024, see above
CROP_MARGIN = 0.15  # cut-out margin, fraction of the object's larger side, plus 8 px
SEGMENTER = "mobile_sam.pt"  # Apache-2.0, 40 MB; Ultralytics downloads it on first use
NAMES = 3  # name suggestions shown for a clicked object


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
        self.vocabulary: object | None = None  # text embeddings for `names`, on first use

    def match(self, rgb: np.ndarray, pixels: np.ndarray, words: str) -> float:
        """Score in 0..1 that the object at `pixels` (N, 2 row, col) of `rgb` is `words`."""
        return float(self.scores([self.embed(rgb, pixels)], words)[0])

    def scores(self, embeddings: list, words: str) -> np.ndarray:
        """Scores in 0..1 that each image embedding (from `embed`) shows `words`.

        Cheap: one text encoding (cached per words) and a dot product per embedding.
        """
        import torch

        with torch.no_grad():
            if words not in self.texts:
                self.texts[words] = self._encode([words])
            logit = (torch.cat(embeddings) @ self.texts[words].T) * self.model.logit_scale.exp()
            return torch.sigmoid(logit + self.model.logit_bias)[:, 0].cpu().numpy()

    def embed(self, rgb: np.ndarray, pixels: np.ndarray) -> object:
        """Unit image embedding (1, D tensor) of the cut-out around `pixels` (N, 2 row, col)."""
        import torch

        rows, cols = pixels[:, 0], pixels[:, 1]
        pad = int(CROP_MARGIN * max(np.ptp(rows), np.ptp(cols))) + 8
        crop = rgb[max(rows.min() - pad, 0):rows.max() + pad + 1,
                   max(cols.min() - pad, 0):cols.max() + pad + 1]
        inputs = self.processor(images=[crop], return_tensors="pt").to(self.device)
        with torch.no_grad():
            return _unit(self.model.get_image_features(**inputs))

    def names(self, embedding: object, vocabulary: list[str]) -> list[str]:
        """NAMES likeliest of `vocabulary` (YOLOE's names) for an image embedding.

        The vocabulary's text embeddings are built once (25 s on an M2) and cached in MODELS.
        """
        import torch

        if self.vocabulary is None:
            cache = MODELS / "siglip2_vocab_embeddings.npy"
            texts = np.load(cache) if cache.exists() else None
            if texts is None or len(texts) != len(vocabulary):
                with torch.no_grad():
                    texts = torch.cat([self._encode(vocabulary[i:i + 256]).cpu() for i in
                                       range(0, len(vocabulary), 256)]).numpy()
                np.save(cache, texts.astype(np.float16))
            self.vocabulary = torch.from_numpy(texts.astype(np.float32))
        with torch.no_grad():
            scores = (embedding.cpu() @ self.vocabulary.T)[0]
        return [vocabulary[i] for i in torch.topk(scores, NAMES).indices.tolist()]

    def _encode(self, words: list[str]) -> object:
        """Unit text embeddings of CHECK_TEXT filled with each of `words`."""
        inputs = self.processor(text=[CHECK_TEXT.format(w) for w in words],
                                padding="max_length", max_length=64,
                                return_tensors="pt").to(self.device)
        return _unit(self.model.get_text_features(**inputs))


class Segmenter:
    """MobileSAM: the mask of whatever is under clicked points."""

    def __init__(self, weights: str = SEGMENTER, device: str | None = None):
        import torch
        from ultralytics import SAM  # heavy import, only when made

        MODELS.mkdir(parents=True, exist_ok=True)
        with chdir(MODELS):
            self.model = SAM(weights)
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

    def mask(self, rgb: np.ndarray, points: list[tuple[int, int, bool]],
             hidden: np.ndarray | None = None) -> np.ndarray:
        """Pixels (N, 2 row, col) of the object at `points` (row, col, keep).

        keep=False points mark parts to leave out. `hidden` pixels (the gripper) are painted
        grey first and never returned. Empty when nothing is found.
        """
        image = rgb.copy()
        if hidden is not None:
            image[hidden] = HIDDEN_GREY
        result = self.model(np.ascontiguousarray(image[..., ::-1]),
                            points=[[c, r] for r, c, _ in points],
                            labels=[int(keep) for _, _, keep in points],
                            verbose=False, device=self.device)[0]
        if result.masks is None:
            return np.zeros((0, 2), int)
        mask = result.masks.data.cpu().numpy()[0] > 0.5
        if hidden is not None:
            mask &= ~hidden
        return np.argwhere(mask)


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
        self.cache: dict[tuple[bytes, tuple[str, ...]], list] = {}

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
        best: dict[str | int, Detection2D] = {}
        for index, (prompt, pixels, score) in enumerate(self._hits(rgb, prompts, hidden)):
            name = label or prompt
            key = index if every else name
            if key not in best:
                best[key] = Detection2D(name, pixels, score, prompt)
        return list(best.values())

    def _hits(self, rgb: np.ndarray, prompts: tuple[str, ...], hidden: np.ndarray | None
              ) -> list[tuple[str, np.ndarray, float]]:
        """Every YOLOE hit (prompt, pixels, score), strongest first; remembered per image,
        hidden mask and prompts, so asking again about the same view costs nothing."""
        digest = hashlib.blake2b(rgb.tobytes(), digest_size=16)
        if hidden is not None:
            digest.update(np.packbits(hidden).tobytes())
        key = (digest.digest(), prompts)
        if key in self.cache:
            return self.cache[key]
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
        hits = []
        if result.masks is not None:
            scores = result.boxes.conf.cpu().numpy()
            classes = result.boxes.cls.cpu().numpy().astype(int)
            masks = result.masks.data.cpu().numpy() > 0.5
            hits = [(prompts[classes[i]], np.argwhere(masks[i]), float(scores[i]))
                    for i in np.argsort(-scores) if masks[i].any()]
        if len(self.cache) >= CACHE:
            self.cache.clear()
        self.cache[key] = hits
        return hits

    def shortlist(self, words: str) -> list[tuple[str, float]]:
        """SHORTLIST vocabulary names closest to `words` with their encoder cosine, best first."""
        names, embeddings = self._vocabulary()
        similarity = embeddings @ _embed(self.model, [words])[0]
        return [(names[i], float(similarity[i])) for i in np.argsort(-similarity)[:SHORTLIST]]

    def labels(self) -> list[str]:
        """YOLOE's vocabulary: the 4585 names of its prompt-free model."""
        return self._vocabulary()[0]

    def _vocabulary(self) -> tuple[list[str], np.ndarray]:
        """Vocabulary names and their unit text embeddings, loaded on first use."""
        if self.vocabulary is None:
            self.vocabulary = _load_vocabulary(self.model)
        return self.vocabulary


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
        # every hit, not only the strongest: "android figure" scored the plumber figure 0.90
        # (check 0.001) and the android 0.16 (check 0.118)
        hits = [(d, k) for k, (rgb, mask) in enumerate(zip(views, hidden, strict=True))
                for d in detector.detect(rgb, [prompt], mask, label=words, every=True)]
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
