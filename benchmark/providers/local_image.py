"""Open-weight image embedders for ``b-dinov2`` and ``b-siglip2`` (DESIGN.md §3.6, §4.6, §4.8, §5.3, §5.9).

One connector, :class:`LocalImageEmbedder`, behind the ``ImageEmbedder`` protocol: pipelines and the index build treat it
like the Cohere embedder (a model is a new connector, not an edit to a pipeline). What touches ``torch`` or
``transformers`` is confined to :func:`load_variant` and :class:`TorchBackend`; everything else runs without them, so the
default test run needs neither.

- **Preprocessing** (one shared function, :func:`square_input`, used at index build and at query time): greyscale to RGB,
  pad to a square on white, resize the square in Pillow to ``image_size`` with the processor's own resample filter. The
  Hugging Face processor is then called with ``do_resize=False`` and ``do_center_crop=False``, so it only rescales and
  normalises.
- **Features**: DINOv2 is ``last_hidden_state[:, 0]`` (the CLS token); SigLIP2 is the vision tower's ``pooler_output``,
  a 2D tensor (not the output object ``get_image_features`` returns). The fp16 output is copied to the CPU and cast to
  float32 before the client-side L2 normalisation.
- **Timing** (inside the connector, never around a caching decorator): ``ms_preprocess`` covers decoding, padding and the
  processor on the CPU; ``ms_embed`` starts after a synchronise of the device (``torch.cuda.synchronize()`` or
  ``torch.mps.synchronize()``) and covers the host-to-device copy, the forward pass and the device-to-host copy, ending
  after another synchronise. GPU seconds are ``ms_embed / 1000``.
- **Device** (DESIGN.md §4.6): ``cuda`` if available, otherwise ``mps``, detected once in :func:`load_variant`.
"""

from __future__ import annotations

import io
import os
import platform
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, cast

import numpy as np
from PIL import Image

from benchmark.common.cache import CacheScope, CallMeta
from benchmark.common.logging_setup import get_logger
from benchmark.common.models import CallRecord
from benchmark.common.protocols import ImageEmbedder
from benchmark.common.usage import GPU_SECONDS_FIELD
from benchmark.config import OPEN_WEIGHT_VARIANTS, ConfigError, OpenWeightVariant

logger = get_logger(__name__)

VARIANT_DINOV2 = "b-dinov2"
VARIANT_SIGLIP2 = "b-siglip2"

#: The white of the padding (DESIGN.md §3.6, §4.8: ``pad_rgb`` of the hashed ``preprocess`` object).
PAD_RGB: tuple[int, int, int] = (255, 255, 255)
PREPROCESS_MODE_PAD = "pad"
#: The ``local_embed`` calls of a variant make exactly one attempt: a local error is not retried (DESIGN.md §5.6).
LOCAL_ATTEMPTS = 1

#: Processor class per variant, loaded explicitly (never ``AutoProcessor``; DESIGN.md §3.6).
PROCESSOR_CLASS = {VARIANT_DINOV2: "BitImageProcessorPil", VARIANT_SIGLIP2: "SiglipImageProcessorPil"}
#: The feature each variant takes from the model output (recorded in the cache scope, so a change misses the cache).
FEATURE = {VARIANT_DINOV2: "last_hidden_state[:, 0]", VARIANT_SIGLIP2: "pooler_output"}
_FP16 = "fp16"
#: The two devices a variant runs on (DESIGN.md §4.6): the first CUDA device, or Apple's GPU through MPS.
DEVICE_CUDA = "cuda"
DEVICE_MPS = "mps"
DEVICES = (DEVICE_CUDA, DEVICE_MPS)
#: With this set to anything but ``0`` PyTorch runs operations MPS lacks on the CPU without saying so (DESIGN.md §4.6).
#: Probed 2026-12-16 with torch 2.15.0: it is read once at ``import torch`` and every value but ``0`` (the empty string
#: included) turns the fallback on.
MPS_FALLBACK_ENV = "PYTORCH_ENABLE_MPS_FALLBACK"
_COMMIT_SHA = re.compile(r"[0-9a-f]{40}")


class LocalEmbeddingError(RuntimeError):
    """A local model failed or returned something unusable (an exception while preprocessing or running it, a wrong
    shape, non-finite values); never retried, it aborts the run; the original exception is the ``__cause__``."""


# --- preprocessing (DESIGN.md §3.6) ---------------------------------------------------------------------------------


def pad_to_square(image: Image.Image) -> Image.Image:
    """``image`` centred on a white square whose side is its longer edge; greyscale (``L``) becomes RGB first.

    ``ValueError`` for any other mode than ``RGB`` and ``L``: prepared images are RGB, or greyscale when hard-linked
    (DESIGN.md §3.6), and a silent conversion of anything else would hide a data problem.
    """
    if image.mode == "L":
        image = image.convert("RGB")
    elif image.mode != "RGB":
        raise ValueError(f"cannot pad an image in mode {image.mode!r}: prepared images are RGB or L (DESIGN.md §3.6)")
    width, height = image.size
    side = max(width, height)
    if width == height:
        return image
    canvas = Image.new("RGB", (side, side), PAD_RGB)
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    return canvas


def square_input(image_bytes: bytes, *, size: int, resample: int) -> Image.Image:
    """Decode ``image_bytes``, pad to a square and resize it to ``size`` × ``size`` with ``resample`` (an int, DESIGN.md §4.8)."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as decoded:
            decoded.load()
            image = decoded.copy()
    except OSError as exc:  # includes PIL.UnidentifiedImageError
        raise ValueError(f"cannot decode the image ({len(image_bytes)} bytes): {exc}") from exc
    return pad_to_square(image).resize((size, size), resample)


def preprocess_settings(size: int, resample: int) -> dict[str, Any]:
    """The ``preprocess`` object of an open-weight index (DESIGN.md §4.8); ``resample`` is a plain integer."""
    return {"mode": PREPROCESS_MODE_PAD, "size": size, "pad_rgb": list(PAD_RGB), "resample": int(resample)}


# --- features (DESIGN.md §4.6) --------------------------------------------------------------------------------------


def extract_features(variant: str, outputs: Any) -> Any:
    """The 2D feature tensor of a model's output: the CLS token for ``b-dinov2``, ``pooler_output`` for ``b-siglip2``.

    ``ValueError`` for another variant; :class:`LocalEmbeddingError` when the feature is not 2D.
    """
    match variant:
        case "b-dinov2":
            feature = outputs.last_hidden_state[:, 0]
        case "b-siglip2":
            feature = outputs.pooler_output
        case _:
            raise ValueError(f"unknown open-weight variant {variant!r}; expected one of {OPEN_WEIGHT_VARIANTS}")
    if feature.ndim != 2:
        raise LocalEmbeddingError(f"{variant}: the feature must be a 2D tensor (images × dimension), got {feature.ndim}D")
    return feature


def to_float32(features: Any) -> np.ndarray:
    """Copy ``features`` to the CPU and cast it to a float32 array (DESIGN.md §4.6)."""
    return np.asarray(features.detach().cpu().float().numpy(), dtype=np.float32)


# --- the connector --------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedVariant:
    """What loading a variant's model resolved, and what the index hash and the run config record (DESIGN.md §4.8, §5.7).

    ``revision`` is the exact commit SHA, never null; ``resample`` the processor's filter as a plain int;
    ``dimension`` the feature length (the model's hidden size); ``device`` the one :func:`load_variant` detected
    (``cuda`` or ``mps``), which is in the index hash and the cache scope.
    """

    variant: str
    hf_model: str
    revision: str
    processor_class: str
    resample: int
    dimension: int
    image_size: int
    device: str

    def record(self) -> dict[str, Any]:
        """The ``resolved_models`` entry of ``run_config_{ts}.json`` (DESIGN.md §10.4).

        ``dimension`` is the vector length, which ``materialize`` needs without loading the index.
        """
        return {
            "hf_model": self.hf_model,
            "revision": self.revision,
            "processor_class": self.processor_class,
            "dimension": self.dimension,
            "device": self.device,
        }


class Backend(Protocol):
    """The three steps of the model side, so the connector's timing and checks run without a GPU."""

    def preprocess(self, images: Sequence[Image.Image]) -> Any:
        """Run the Hugging Face processor (rescale and normalise only) on padded, resized images; a batch tensor."""
        ...

    def synchronize(self) -> None:
        """``torch.cuda.synchronize()`` or ``torch.mps.synchronize()``, by the device."""
        ...

    def forward(self, pixel_values: Any) -> np.ndarray:
        """Host-to-device copy, forward pass, feature, device-to-host copy: a float32 array of shape (n, dimension)."""
        ...


class LocalImageEmbedder(ImageEmbedder):
    """Embeds images with an open-weight model, timing itself (DESIGN.md §4.6, §5.3).

    A batch is at most ``batch_size`` images (the index build's ``variants.<id>.batch_size``; queries use 1). Query and
    document embeddings are the same computation. :meth:`read_call` describes the most recent call as a
    :class:`CallMeta` with ``attempts = 1``, ``ms`` the synchronised embed interval, ``ms_preprocess`` the CPU part and
    ``usage = {"gpu_seconds": ms / 1000}``.
    """

    def __init__(
        self,
        resolved: ResolvedVariant,
        backend: Backend,
        *,
        batch_size: int,
        clock: Callable[[], int] = time.perf_counter_ns,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be at least 1, got {batch_size}")
        self._resolved, self._backend, self._batch_size, self._clock = resolved, backend, batch_size, clock
        self._meta: CallMeta | None = None
        self.id = resolved.hf_model

    @property
    def dim(self) -> int:
        return self._resolved.dimension

    @property
    def image_batch_limit(self) -> int:
        return self._batch_size

    def cache_scope(self) -> CacheScope:
        """The ``local_embed`` scope: namespace ``local_embed/<hf model>@<revision>`` (DESIGN.md §5.9)."""
        resolved = self._resolved
        return CacheScope(
            call_type="local_embed",
            provider="local",
            api_path=None,
            base_url=None,
            model_id=f"{resolved.hf_model}@{resolved.revision}",
            params={
                "dtype": _FP16,
                "device": resolved.device,
                "processor_class": resolved.processor_class,
                "feature": FEATURE[resolved.variant],
                "preprocess": preprocess_settings(resolved.image_size, resolved.resample),
            },
        )

    def read_call(self) -> CallMeta | None:
        """The metadata of the most recent call, ``None`` before the first and after a failed one."""
        return self._meta

    def embed_image_documents(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images)

    def embed_image_queries(self, images: Sequence[bytes]) -> list[list[float]]:
        return self._embed(images)

    def _embed(self, images: Sequence[bytes]) -> list[list[float]]:
        if len(images) > self._batch_size:
            raise ValueError(f"a batch holds at most {self._batch_size} images, got {len(images)}")
        if not images:
            return []
        self._meta = None
        resolved, clock = self._resolved, self._clock
        try:
            started = clock()
            squares = [square_input(data, size=resolved.image_size, resample=resolved.resample) for data in images]
            pixel_values = self._backend.preprocess(squares)
            preprocessed = clock()
            self._backend.synchronize()
            embed_started = clock()
            features = self._backend.forward(pixel_values)
            self._backend.synchronize()
            embed_finished = clock()
        except LocalEmbeddingError:
            raise
        except Exception as exc:  # GPU out-of-memory (CUDA or MPS), shape errors, a bad image: all abort the run (DESIGN.md §4.8, §5.6)
            raise LocalEmbeddingError(f"{resolved.variant} failed on a batch of {len(images)} images: {type(exc).__name__}: {exc}") from exc
        vectors = np.asarray(features, dtype=np.float32)
        if vectors.shape != (len(images), resolved.dimension):
            raise LocalEmbeddingError(
                f"{resolved.variant} returned an array of shape {vectors.shape}, expected {(len(images), resolved.dimension)}"
            )
        if not np.isfinite(vectors).all():
            raise LocalEmbeddingError(f"{resolved.variant} returned values that are not finite")
        ms_embed = (embed_finished - embed_started) / 1_000_000
        record = CallRecord(
            attempts=LOCAL_ATTEMPTS,
            failed_attempts=(),
            ms=ms_embed,
            ms_incl_retries=ms_embed,
            usage={GPU_SECONDS_FIELD: ms_embed / 1000},
            connection_reused=None,
            stale_reconnects=None,
            error_code=None,
            cache_status=None,
            ms_preprocess=(preprocessed - started) / 1_000_000,
        )
        self._meta = CallMeta(record, None)
        return cast(list[list[float]], vectors.tolist())


# --- the torch side (loaded only here) -----------------------------------------------------------------------------


class TorchBackend(Backend):
    """The :class:`Backend` over a loaded ``torch`` model; ``torch`` is passed in, so nothing here imports it."""

    def __init__(self, *, variant: str, torch: Any, processor: Any, model: Any, device: str) -> None:
        if variant not in OPEN_WEIGHT_VARIANTS:
            raise ValueError(f"unknown open-weight variant {variant!r}; expected one of {OPEN_WEIGHT_VARIANTS}")
        if device not in DEVICES:
            raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
        self._variant, self._torch, self._processor, self._model, self._device = variant, torch, processor, model, device

    def preprocess(self, images: Sequence[Image.Image]) -> Any:
        """The processor only rescales and normalises: the images are already the model's input size, uncropped."""
        batch = self._processor(images=list(images), do_resize=False, do_center_crop=False, return_tensors="pt")
        return batch["pixel_values"]

    def synchronize(self) -> None:
        match self._device:
            case "cuda":
                self._torch.cuda.synchronize()
            case "mps":
                self._torch.mps.synchronize()
            case _:
                raise ValueError(f"unknown device {self._device!r}; expected one of {DEVICES}")

    def forward(self, pixel_values: Any) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            outputs = self._model(pixel_values=pixel_values.to(self._device, dtype=torch.float16))
            return to_float32(extract_features(self._variant, outputs))


@dataclass(frozen=True)
class LoadedVariant:
    """A loaded variant: what it resolved, its config, the backend and the GPU description of the run config."""

    resolved: ResolvedVariant
    config: OpenWeightVariant
    backend: Backend
    gpu: Mapping[str, Any]

    def embedder(self, *, batch_size: int, clock: Callable[[], int] = time.perf_counter_ns) -> LocalImageEmbedder:
        """A connector over this model with batches of at most ``batch_size`` images."""
        return LocalImageEmbedder(self.resolved, self.backend, batch_size=batch_size, clock=clock)


#: Loads a variant's model: the one seam the index build and the run use, replaced by a fake in tests.
VariantLoader = Callable[[str, OpenWeightVariant, int], LoadedVariant]


def load_variant(variant: str, config: OpenWeightVariant, faiss_threads: int) -> LoadedVariant:
    """Load ``variant``'s processor and model on the GPU and resolve its revision (DESIGN.md §3.6, §4.6, §4.8).

    ``faiss_threads`` (``search.faiss_threads``, given by every caller) is the thread count torch is set to: torch otherwise
    sets the OpenMP count lazily in its first parallel CPU operation, and with one shared runtime on macOS that resets the
    count of FAISS (DESIGN.md §5.3; ``torch.set_num_threads`` before the first parallel operation keeps it; probed
    2026-12-16, docs/data-notes.md).

    The device is detected once: ``cuda`` if ``torch.cuda.is_available()``, otherwise ``mps`` if
    ``torch.backends.mps.is_available()``, otherwise ``ConfigError``. On ``mps`` the load is refused while
    ``PYTORCH_ENABLE_MPS_FALLBACK`` is set to anything but exactly ``0`` (unsupported operations would silently run on the CPU).

    ``ConfigError`` without a CUDA or MPS GPU, without the optional dependency group (``torch``, ``transformers``), or
    when the revision does not resolve to a commit SHA.

    A configured revision that is a 40-character commit SHA is used as it is (no hub request): the owner's pin, or the
    revision a resume read from ``resolved_models`` (DESIGN.md §4.8, §5.7). Any other value (null, a branch or a tag) is
    resolved once with ``HfApi.resolve_revision`` (``huggingface_hub`` is a dependency of the pinned
    ``transformers``) and every file of the load is fetched at that commit (DESIGN.md §4.8; ``model.config._commit_hash`` no longer exists in
    transformers 5.27.1, docs/data-notes.md).
    """
    if variant not in OPEN_WEIGHT_VARIANTS:
        raise ValueError(f"{variant!r} is not an open-weight variant; expected one of {OPEN_WEIGHT_VARIANTS}")
    try:
        import torch
        import transformers
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise ConfigError(
            f"variant {variant} needs the optional dependency group: run this command in the hatch environment `gpu` (`hatch run gpu:<script>`) ({exc})"
        ) from exc
    if faiss_threads < 1:
        raise ValueError(f"faiss_threads must be at least 1, got {faiss_threads}.")
    device = _detect_device(torch, variant)
    torch.set_num_threads(faiss_threads)
    match config.dtype:
        case "fp16":
            dtype = torch.float16
        case _:
            raise ConfigError(f"variants.{variant}.dtype {config.dtype!r} is not supported; expected 'fp16'")
    if config.revision is not None and _COMMIT_SHA.fullmatch(config.revision):
        revision = config.revision  # a commit SHA is already resolved: a resume loads the recorded one, never `main` again
    else:
        revision = HfApi().resolve_revision(config.hf_model, revision=config.revision).resolved
    if not _COMMIT_SHA.fullmatch(revision):
        raise ConfigError(f"{config.hf_model} revision {config.revision!r} did not resolve to a commit SHA (got {revision!r})")
    match variant:
        case "b-dinov2":
            processor_cls, model_cls = transformers.BitImageProcessorPil, transformers.AutoModel
        case "b-siglip2":
            processor_cls, model_cls = transformers.SiglipImageProcessorPil, transformers.SiglipVisionModel
        case _:
            raise ValueError(f"unknown open-weight variant {variant!r}")
    processor = processor_cls.from_pretrained(config.hf_model, revision=revision)
    model = model_cls.from_pretrained(config.hf_model, revision=revision, dtype=dtype).to(device).eval()
    resolved = ResolvedVariant(
        variant=variant,
        hf_model=config.hf_model,
        revision=revision,
        processor_class=PROCESSOR_CLASS[variant],
        resample=int(processor.resample),
        dimension=int(model.config.hidden_size),
        image_size=config.image_size,
        device=device,
    )
    backend = TorchBackend(variant=variant, torch=torch, processor=processor, model=model, device=device)
    logger.info(
        "loaded %s on %s: %s at %s, dimension %d, resample %d", variant, device, resolved.hf_model, revision, resolved.dimension, resolved.resample
    )
    return LoadedVariant(resolved, config, backend, describe_gpu(torch, transformers, config, device))


def _detect_device(torch: Any, variant: str) -> str:
    """``cuda`` if available, otherwise ``mps``, otherwise ``ConfigError`` (DESIGN.md §4.6); no setting, no CPU fallback."""
    if torch.cuda.is_available():
        return DEVICE_CUDA
    if torch.backends.mps.is_available():
        # Probed 2026-12-16 with torch 2.15.0: the variable is read once at ``import torch`` and every value but "0" turns
        # the CPU fallback on, so only unset and exactly "0" are safe.
        fallback = os.environ.get(MPS_FALLBACK_ENV)
        if fallback is not None and fallback != "0":
            raise ConfigError(
                f"variant {variant}: {MPS_FALLBACK_ENV}={fallback!r} turns on the CPU fallback (torch 2.15.0 takes every value but '0' as on), "
                "which would run unsupported operations on the CPU without saying so and make the GPU seconds wrong: unset it or set it to 0"
            )
        return DEVICE_MPS
    raise ConfigError(
        f"variant {variant} runs on a GPU, but neither torch.cuda.is_available() (CUDA) nor torch.backends.mps.is_available() (MPS) is True"
    )


def _driver_version() -> str:
    """The NVIDIA driver version, from ``nvidia-smi`` (``torch`` does not report it)."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"], check=True, capture_output=True, text=True
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ConfigError(f"cannot read the GPU driver version: `nvidia-smi` failed ({exc})") from exc
    return done.stdout.strip().splitlines()[0]


def _chip_name() -> str:
    """The Mac's chip, from ``sysctl -n machdep.cpu.brand_string`` (the GPU type on ``mps``, DESIGN.md §4.6)."""
    try:
        done = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], check=True, capture_output=True, text=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ConfigError(f"cannot read the chip name: `sysctl -n machdep.cpu.brand_string` failed ({exc})") from exc
    return done.stdout.strip()


def _macos_version() -> str:
    """The macOS version, which is the GPU driver version on ``mps`` (the driver ships with the system, DESIGN.md §4.6)."""
    version = platform.mac_ver()[0]
    if not version:
        raise ConfigError("cannot read the macOS version: platform.mac_ver() is empty (is this a Mac?)")
    return version


def describe_gpu(torch: Any, transformers: Any, config: OpenWeightVariant, device: str) -> dict[str, Any]:
    """Device, GPU type, driver, CUDA, torch and transformers versions and dtype, for ``run_config_{ts}.json`` (DESIGN.md §4.6).

    On ``mps`` the type is the chip name, the driver is the macOS version and ``cuda`` is null.
    """
    description: dict[str, Any] = {"device": device}
    match device:
        case "cuda":
            description |= {"type": torch.cuda.get_device_name(0), "driver": _driver_version(), "cuda": torch.version.cuda}
        case "mps":
            description |= {"type": _chip_name(), "driver": _macos_version(), "cuda": None}
        case _:
            raise ValueError(f"unknown device {device!r}; expected one of {DEVICES}")
    return description | {"torch": torch.__version__, "transformers": transformers.__version__, "dtype": config.dtype}
