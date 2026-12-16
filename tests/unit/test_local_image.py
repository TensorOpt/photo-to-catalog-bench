"""The open-weight image connector (DESIGN.md §3.6, §4.6, §4.8, §5.3, §9.4).

No GPU, no weights and no network: the model side is a fake :class:`Backend`, and ``torch`` and ``transformers`` are
fakes in ``sys.modules`` where :func:`load_variant` runs. The tests that need the real libraries are skipped when they
are not installed, the ones that need a GPU and weights when there is no CUDA device or no opt-in.
"""

from __future__ import annotations

import io
import json
import math
import os
import sys
import types
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from benchmark.common.cache import CacheMode, CachingImageEmbedder, DiskCache
from benchmark.common.determinism import canonical_json, thaw
from benchmark.config import ConfigError, OpenWeightVariant
from benchmark.providers import local_image
from benchmark.providers.local_image import (
    PAD_RGB,
    LocalEmbeddingError,
    LocalImageEmbedder,
    ResolvedVariant,
    TorchBackend,
    extract_features,
    load_variant,
    pad_to_square,
    preprocess_settings,
    square_input,
    to_float32,
)

ABS_TOL = 1e-6
SHA = "0123456789abcdef0123456789abcdef01234567"
DIM = 8


def png(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def wide_object() -> Image.Image:
    """A 4:1 image: red left edge, blue right edge, grey in between, so a crop would lose a colour."""
    image = Image.new("RGB", (400, 100), (128, 128, 128))
    for x in range(10):
        for y in range(100):
            image.putpixel((x, y), (255, 0, 0))
            image.putpixel((399 - x, y), (0, 0, 255))
    return image


def resolved(variant: str = "b-dinov2", *, size: int = 224, dimension: int = DIM, device: str = "cuda") -> ResolvedVariant:
    return ResolvedVariant(
        variant=variant,
        hf_model="facebook/dinov2-large" if variant == "b-dinov2" else "google/siglip2-so400m-patch14-384",
        revision=SHA,
        processor_class="BitImageProcessorPil" if variant == "b-dinov2" else "SiglipImageProcessorPil",
        resample=3 if variant == "b-dinov2" else 2,
        dimension=dimension,
        image_size=size,
        device=device,
    )


# --- pad to square (DESIGN.md §3.6) -----------------------------------------------------------------------------


def test_a_four_to_one_image_keeps_the_whole_object() -> None:
    padded = pad_to_square(wide_object())
    assert padded.size == (400, 400) and padded.mode == "RGB"
    assert padded.getpixel((0, 200)) == (255, 0, 0) and padded.getpixel((399, 200)) == (0, 0, 255)  # both edges survive
    assert padded.getpixel((200, 0)) == PAD_RGB and padded.getpixel((200, 399)) == PAD_RGB  # white above and below
    assert padded.getpixel((200, 150)) == (128, 128, 128) and padded.getpixel((200, 249)) == (128, 128, 128)
    assert padded.getpixel((200, 149)) == PAD_RGB and padded.getpixel((200, 250)) == PAD_RGB  # centred: 150 above, 150 below


def test_a_tall_image_is_padded_left_and_right() -> None:
    padded = pad_to_square(Image.new("RGB", (100, 300), (0, 255, 0)))
    assert padded.size == (300, 300)
    assert padded.getpixel((99, 150)) == PAD_RGB and padded.getpixel((100, 150)) == (0, 255, 0)
    assert padded.getpixel((199, 150)) == (0, 255, 0) and padded.getpixel((200, 150)) == PAD_RGB


def test_an_odd_margin_puts_the_extra_pixel_after_the_image() -> None:
    padded = pad_to_square(Image.new("RGB", (5, 2), (0, 0, 0)))
    assert padded.size == (5, 5)
    rows_with_object = [y for y in range(5) if padded.getpixel((2, y)) == (0, 0, 0)]
    assert rows_with_object == [1, 2]  # (5 - 2) // 2 = 1 white row above, 2 below


def test_a_square_image_is_unchanged() -> None:
    square = Image.new("RGB", (50, 50), (1, 2, 3))
    assert pad_to_square(square).tobytes() == square.tobytes()


def test_greyscale_becomes_rgb_before_padding() -> None:
    padded = pad_to_square(Image.new("L", (40, 10), 7))
    assert padded.mode == "RGB" and padded.getpixel((20, 20)) == (7, 7, 7) and padded.getpixel((20, 0)) == PAD_RGB


@pytest.mark.parametrize("mode", ["RGBA", "CMYK", "P", "1"])
def test_any_other_mode_is_refused(mode: str) -> None:
    with pytest.raises(ValueError, match="mode"):
        pad_to_square(Image.new(mode, (4, 4)))


def test_square_input_resizes_the_padded_square_with_the_given_filter() -> None:
    source = wide_object()
    for resample in (2, 3):  # bilinear (SigLIP2) and bicubic (DINOv2)
        got = square_input(png(source), size=224, resample=resample)
        expected = pad_to_square(source).resize((224, 224), resample)
        assert got.size == (224, 224) and got.mode == "RGB"
        assert got.tobytes() == expected.tobytes()
    assert square_input(png(source), size=224, resample=2).tobytes() != square_input(png(source), size=224, resample=3).tobytes()


def test_the_whole_object_reaches_the_model_input() -> None:
    got = square_input(png(wide_object()), size=224, resample=3)
    assert got.getpixel((0, 112))[0] > 200 and got.getpixel((223, 112))[2] > 200  # red left edge, blue right edge


def test_undecodable_bytes_are_an_error() -> None:
    with pytest.raises(ValueError, match="decode"):
        square_input(b"not an image", size=224, resample=3)


def test_preprocess_settings_hold_a_plain_integer_resample() -> None:
    settings = preprocess_settings(224, Image.Resampling.BICUBIC)
    assert settings == {"mode": "pad", "size": 224, "pad_rgb": [255, 255, 255], "resample": 3}
    assert type(settings["resample"]) is int
    assert json.loads(canonical_json(settings)) == settings


# --- features (DESIGN.md §4.6) ------------------------------------------------------------------------------------


class FakeTensor:
    """The slice of a torch tensor the connector uses, over a numpy array, with a log of the copies."""

    def __init__(self, data: np.ndarray, log: list[str] | None = None) -> None:
        self.data, self.log = data, log if log is not None else []

    @property
    def ndim(self) -> int:
        return int(self.data.ndim)

    def __getitem__(self, key: Any) -> FakeTensor:
        return FakeTensor(self.data[key], self.log)

    def detach(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        self.log.append("cpu")
        return self

    def float(self) -> FakeTensor:
        self.log.append("float")
        return FakeTensor(self.data.astype(np.float32), self.log)

    def numpy(self) -> np.ndarray:
        return self.data


def test_dinov2_takes_the_cls_token() -> None:
    hidden = np.arange(2 * 5 * 4, dtype=np.float32).reshape(2, 5, 4)
    features = extract_features("b-dinov2", SimpleNamespace(last_hidden_state=FakeTensor(hidden)))
    assert features.ndim == 2 and np.array_equal(features.data, hidden[:, 0])


def test_siglip2_takes_the_pooler_output_not_the_output_object() -> None:
    pooled = np.ones((3, 6), dtype=np.float32)
    outputs = SimpleNamespace(pooler_output=FakeTensor(pooled), last_hidden_state=FakeTensor(np.zeros((3, 9, 6))))
    features = extract_features("b-siglip2", outputs)
    assert features.ndim == 2 and features.data.shape == (3, 6)


def test_a_feature_that_is_not_2d_is_refused() -> None:
    with pytest.raises(LocalEmbeddingError, match="2D"):
        extract_features("b-siglip2", SimpleNamespace(pooler_output=FakeTensor(np.zeros((2, 3, 4)))))
    with pytest.raises(LocalEmbeddingError, match="2D"):
        extract_features("b-dinov2", SimpleNamespace(last_hidden_state=FakeTensor(np.zeros((2, 5)))))


def test_an_unknown_variant_is_refused() -> None:
    with pytest.raises(ValueError, match="b-nope"):
        extract_features("b-nope", SimpleNamespace())


def test_fp16_output_is_copied_to_the_cpu_then_cast_to_float32() -> None:
    log: list[str] = []
    half = FakeTensor(np.array([[0.5, 1.5], [2.0, -1.0]], dtype=np.float16), log)
    vectors = to_float32(half)
    assert log == ["cpu", "float"]  # copied first, then cast on the host
    assert vectors.dtype == np.float32 and vectors.shape == (2, 2)
    assert np.allclose(vectors, [[0.5, 1.5], [2.0, -1.0]], rtol=0.0, atol=ABS_TOL)


# --- the connector -----------------------------------------------------------------------------------------------


class FakeBackend:
    """Embeds by image content; logs its steps and the clock readings between them into ``events``."""

    def __init__(self, events: list[str], dimension: int = DIM) -> None:
        self.events, self.dimension = events, dimension
        self.sizes: list[tuple[int, int]] = []
        self.override: np.ndarray | None = None
        self.forward_error: Exception | None = None
        self.preprocess_error: Exception | None = None

    def preprocess(self, images: Sequence[Image.Image]) -> Any:
        self.events.append("preprocess")
        if self.preprocess_error is not None:
            raise self.preprocess_error
        self.sizes = [image.size for image in images]
        return [np.asarray(image, dtype=np.float32).mean() for image in images]

    def synchronize(self) -> None:
        self.events.append("synchronize")

    def forward(self, pixel_values: Any) -> np.ndarray:
        self.events.append("forward")
        if self.forward_error is not None:
            raise self.forward_error
        if self.override is not None:
            return self.override
        out = np.zeros((len(pixel_values), self.dimension), dtype=np.float32)
        for row, mean in enumerate(pixel_values):
            out[row] = np.linspace(1.0, 2.0, self.dimension) * (1.0 + float(mean) / 255.0)
        return out


def scripted_clock(events: list[str], readings_ms: Sequence[float]) -> Any:
    pending = [int(ms * 1_000_000) for ms in readings_ms]

    def clock() -> int:
        events.append("clock")
        return pending.pop(0)

    return clock


def make_embedder(
    events: list[str] | None = None,
    *,
    variant: str = "b-dinov2",
    batch_size: int = 4,
    readings_ms: Sequence[float] = (0.0, 3.0, 10.0, 25.0),
) -> tuple[LocalImageEmbedder, FakeBackend, list[str]]:
    events = events if events is not None else []
    backend = FakeBackend(events)
    spec = resolved(variant, size=224 if variant == "b-dinov2" else 384)
    embedder = LocalImageEmbedder(spec, backend, batch_size=batch_size, clock=scripted_clock(events, readings_ms))
    return embedder, backend, events


def image_bytes(colour: int, size: tuple[int, int] = (40, 10)) -> bytes:
    return png(Image.new("RGB", size, (colour, colour, colour)))


def test_the_embed_interval_sits_between_two_synchronisations() -> None:
    embedder, backend, events = make_embedder()
    embedder.embed_image_queries([image_bytes(10)])
    assert events == ["clock", "preprocess", "clock", "synchronize", "clock", "forward", "synchronize", "clock"]
    meta = embedder.read_call()
    assert meta is not None
    record = meta.record
    assert record.ms_preprocess is not None and math.isclose(record.ms_preprocess, 3.0, abs_tol=ABS_TOL)
    assert record.ms is not None and math.isclose(record.ms, 15.0, abs_tol=ABS_TOL)  # 25 - 10, not the CPU part
    assert backend.sizes == [(224, 224)]  # the processor receives the padded square at the model's input size


def test_the_call_record_of_a_local_embedding() -> None:
    embedder, _, _ = make_embedder()
    assert embedder.read_call() is None  # nothing has run yet
    embedder.embed_image_documents([image_bytes(10), image_bytes(20)])
    meta = embedder.read_call()
    assert meta is not None
    record = meta.record
    assert (record.attempts, record.failed_attempts, record.error_code) == (1, (), None)
    assert (record.connection_reused, record.stale_reconnects, record.cache_status) == (None, None, None)
    assert record.ms_incl_retries == record.ms
    assert record.usage is not None and list(record.usage) == ["gpu_seconds"]
    assert math.isclose(record.usage["gpu_seconds"], 0.015, abs_tol=ABS_TOL)  # ms / 1000, the batch interval


def test_vectors_align_to_the_images_and_have_the_model_dimension() -> None:
    embedder, _, _ = make_embedder()
    vectors = embedder.embed_image_queries([image_bytes(0), image_bytes(255), image_bytes(0)])
    assert len(vectors) == 3 and all(len(vector) == DIM for vector in vectors)
    assert vectors[0] == vectors[2] and vectors[0] != vectors[1]
    assert embedder.dim == DIM and embedder.image_batch_limit == 4 and embedder.id == "facebook/dinov2-large"


def test_queries_and_documents_are_the_same_computation() -> None:
    first, _, _ = make_embedder()
    second, _, _ = make_embedder()
    assert first.embed_image_queries([image_bytes(9)]) == second.embed_image_documents([image_bytes(9)])


def test_a_batch_over_the_limit_is_refused() -> None:
    embedder, _, _ = make_embedder(batch_size=2)
    with pytest.raises(ValueError, match="at most 2"):
        embedder.embed_image_documents([image_bytes(1)] * 3)


def test_siglip2_resizes_to_384() -> None:
    embedder, backend, _ = make_embedder(variant="b-siglip2")
    embedder.embed_image_queries([image_bytes(10)])
    assert backend.sizes == [(384, 384)]


@pytest.mark.parametrize(
    ("shape", "message"),
    [((1, DIM + 1), "shape"), ((2, DIM), "shape"), ((DIM,), "shape")],
)
def test_a_wrongly_shaped_output_is_a_local_error(shape: tuple[int, ...], message: str) -> None:
    embedder, backend, _ = make_embedder()
    backend.override = np.ones(shape, dtype=np.float32)
    with pytest.raises(LocalEmbeddingError, match=message):
        embedder.embed_image_queries([image_bytes(1)])


def test_a_non_finite_output_is_a_local_error() -> None:
    embedder, backend, _ = make_embedder()
    backend.override = np.full((1, DIM), np.nan, dtype=np.float32)
    with pytest.raises(LocalEmbeddingError, match="finite"):
        embedder.embed_image_queries([image_bytes(1)])


class FakeOutOfMemoryError(RuntimeError):
    """Stands in for ``torch.OutOfMemoryError``, a ``RuntimeError`` subclass."""


@pytest.mark.parametrize("error", [RuntimeError("CUDA error"), FakeOutOfMemoryError("CUDA out of memory"), ValueError("bad shape")])
def test_an_exception_of_the_model_is_wrapped_with_its_cause(error: Exception) -> None:
    embedder, backend, _ = make_embedder()
    backend.forward_error = error
    with pytest.raises(LocalEmbeddingError, match=type(error).__name__) as raised:
        embedder.embed_image_queries([image_bytes(1)])
    assert raised.value.__cause__ is error
    assert embedder.read_call() is None


def test_an_exception_of_the_processor_is_wrapped_with_its_cause() -> None:
    embedder, backend, _ = make_embedder()
    backend.preprocess_error = RuntimeError("processor broke")
    with pytest.raises(LocalEmbeddingError) as raised:
        embedder.embed_image_documents([image_bytes(1)])
    assert raised.value.__cause__ is backend.preprocess_error


def test_an_undecodable_image_is_a_local_error_with_the_decode_error_as_cause() -> None:
    embedder, _, _ = make_embedder()
    with pytest.raises(LocalEmbeddingError, match="decode") as raised:
        embedder.embed_image_queries([b"not an image"])
    assert isinstance(raised.value.__cause__, ValueError)


def test_a_local_error_of_the_backend_is_not_wrapped_twice() -> None:
    embedder, backend, _ = make_embedder()
    error = LocalEmbeddingError("2D")
    backend.forward_error = error
    with pytest.raises(LocalEmbeddingError) as raised:
        embedder.embed_image_queries([image_bytes(1)])
    assert raised.value is error


def test_a_failed_call_leaves_no_stale_metadata() -> None:
    embedder, backend, _ = make_embedder(readings_ms=(0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0))
    embedder.embed_image_queries([image_bytes(1)])
    backend.override = np.ones((1, DIM + 1), dtype=np.float32)
    with pytest.raises(LocalEmbeddingError):
        embedder.embed_image_queries([image_bytes(1)])
    assert embedder.read_call() is None


def test_the_cache_scope_holds_the_device_so_the_devices_never_share_an_entry() -> None:
    cuda = LocalImageEmbedder(resolved(), FakeBackend([]), batch_size=1).cache_scope()
    mps = LocalImageEmbedder(resolved(device="mps"), FakeBackend([]), batch_size=1).cache_scope()
    assert cuda.params["device"] == "cuda" and mps.params["device"] == "mps"
    assert cuda.request({"x": 1}) != mps.request({"x": 1})


def test_the_cache_scope_names_the_resolved_revision() -> None:
    embedder, _, _ = make_embedder()
    scope = embedder.cache_scope()
    assert scope.namespace == f"local_embed/facebook/dinov2-large@{SHA}"
    assert scope.proxy_layer is None and scope.api_path is None and scope.base_url is None
    assert thaw(scope.params["preprocess"]) == preprocess_settings(224, 3)
    assert scope.params["dtype"] == "fp16" and scope.params["processor_class"] == "BitImageProcessorPil"
    other = LocalImageEmbedder(
        ResolvedVariant("b-dinov2", "facebook/dinov2-large", "f" * 40, "BitImageProcessorPil", 3, DIM, 224, "cuda"),
        FakeBackend([]),
        batch_size=1,
    ).cache_scope()
    assert other.namespace != scope.namespace  # another revision never shares entries


def test_the_cache_decorator_serves_a_repeat_and_keeps_the_gpu_usage(tmp_path: Path) -> None:
    embedder, _, _ = make_embedder(readings_ms=(0.0, 3.0, 10.0, 25.0))
    cache = DiskCache(tmp_path / "cache.sqlite")
    try:
        caching = CachingImageEmbedder(
            embedder, cache, mode=CacheMode.READ_WRITE, scope=embedder.cache_scope(), read_call=embedder.read_call
        )
        first = caching.embed_image_queries([image_bytes(5)])
        report = caching.last_report()
        assert report.namespace.startswith("local_embed/") and report.n_items_sent == 1 and len(report.calls) == 1
        assert report.calls[0].record.usage == {"gpu_seconds": 0.015}
        second = caching.embed_image_queries([image_bytes(5)])  # no clock readings left: the model must not run
        hit = caching.last_report()
        assert second == first and hit.n_items_cached == 1 and not hit.calls
        (stored,) = hit.hits.values()
        assert stored.usage == {"gpu_seconds": 0.015} and stored.batch_size == 1
    finally:
        cache.close()


# --- the torch side with fakes (DESIGN.md §3.6, §4.6) ---------------------------------------------------------------


class FakePixels:
    def __init__(self, log: list[Any]) -> None:
        self.log = log

    def to(self, device: str, dtype: Any = None) -> FakePixels:
        self.log.append(("to", device, dtype))
        return self


class FakeTorch:
    float16 = "float16-dtype"

    def __init__(self, log: list[Any], *, cuda: bool = True, mps: bool = False) -> None:
        self.log = log
        self.__version__ = "9.9.9"
        self.version = SimpleNamespace(cuda="12.4" if cuda else None)
        self.cuda = SimpleNamespace(
            synchronize=lambda: log.append("cuda.synchronize"),
            is_available=lambda: cuda,
            get_device_name=lambda index: f"Fake GPU {index}",
        )
        self.mps = SimpleNamespace(synchronize=lambda: log.append("mps.synchronize"))
        self.set_num_threads = lambda threads: log.append(("set_num_threads", threads))
        self.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: mps))

    @contextmanager
    def inference_mode(self) -> Any:
        self.log.append("inference_mode enter")
        yield
        self.log.append("inference_mode exit")


class FakeProcessor:
    def __init__(self, log: list[Any], resample: Any = 3) -> None:
        self.log, self.resample = log, resample

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.log.append(("processor", kwargs))
        return {"pixel_values": FakePixels(self.log)}


class FakeModel:
    def __init__(self, log: list[Any], outputs: Any, hidden_size: int = DIM) -> None:
        self.log, self.outputs = log, outputs
        self.config = SimpleNamespace(hidden_size=hidden_size)

    def __call__(self, **kwargs: Any) -> Any:
        self.log.append(("model", sorted(kwargs)))
        return self.outputs

    def to(self, device: str) -> FakeModel:
        self.log.append(("model.to", device))
        return self

    def eval(self) -> FakeModel:
        self.log.append("model.eval")
        return self


def test_the_processor_only_rescales_and_normalises() -> None:
    log: list[Any] = []
    backend = TorchBackend(variant="b-dinov2", torch=FakeTorch(log), processor=FakeProcessor(log), model=FakeModel(log, None), device="cuda")
    squares = [Image.new("RGB", (224, 224)), Image.new("RGB", (224, 224))]
    backend.preprocess(squares)
    ((_, kwargs),) = log
    assert kwargs["do_resize"] is False and kwargs["do_center_crop"] is False and kwargs["return_tensors"] == "pt"
    assert kwargs["images"] == squares


def test_forward_runs_under_inference_mode_in_fp16_on_the_device() -> None:
    log: list[Any] = []
    hidden = FakeTensor(np.arange(2 * 3 * DIM, dtype=np.float16).reshape(2, 3, DIM), log)
    model = FakeModel(log, SimpleNamespace(last_hidden_state=hidden))
    backend = TorchBackend(variant="b-dinov2", torch=FakeTorch(log), processor=FakeProcessor(log), model=model, device="cuda")
    vectors = backend.forward(FakePixels(log))
    assert ("to", "cuda", "float16-dtype") in log  # the host-to-device copy, in fp16
    assert log.index("inference_mode enter") < log.index(("model", ["pixel_values"])) < log.index("inference_mode exit")
    assert vectors.dtype == np.float32 and vectors.shape == (2, DIM)
    assert np.array_equal(vectors, np.arange(2 * 3 * DIM, dtype=np.float32).reshape(2, 3, DIM)[:, 0])


def test_synchronize_is_the_cuda_synchronize() -> None:
    log: list[Any] = []
    backend = TorchBackend(variant="b-siglip2", torch=FakeTorch(log), processor=FakeProcessor(log), model=FakeModel(log, None), device="cuda")
    backend.synchronize()
    assert log == ["cuda.synchronize"]


def test_synchronize_on_mps_is_the_mps_synchronize() -> None:
    log: list[Any] = []
    backend = TorchBackend(variant="b-siglip2", torch=FakeTorch(log, cuda=False, mps=True), processor=FakeProcessor(log), model=FakeModel(log, None), device="mps")
    backend.synchronize()
    assert log == ["mps.synchronize"]


def test_an_unknown_device_is_refused_by_the_backend() -> None:
    log: list[Any] = []
    with pytest.raises(ValueError, match="cpu"):
        TorchBackend(variant="b-dinov2", torch=FakeTorch(log), processor=FakeProcessor(log), model=FakeModel(log, None), device="cpu")


def test_forward_copies_to_mps_and_the_timed_interval_is_synchronised_on_both_sides() -> None:
    log: list[Any] = []
    hidden = FakeTensor(np.ones((1, 3, DIM), dtype=np.float16), log)
    model = FakeModel(log, SimpleNamespace(last_hidden_state=hidden))
    backend = TorchBackend(variant="b-dinov2", torch=FakeTorch(log, cuda=False, mps=True), processor=FakeProcessor(log), model=model, device="mps")
    embedder = LocalImageEmbedder(resolved(device="mps"), backend, batch_size=1)
    embedder.embed_image_queries([png(wide_object())])
    synchronizes = [i for i, entry in enumerate(log) if entry == "mps.synchronize"]
    assert len(synchronizes) == 2 and "cuda.synchronize" not in log
    assert synchronizes[0] < log.index(("to", "mps", "float16-dtype")) < log.index(("model", ["pixel_values"])) < synchronizes[1]


# --- load_variant with fake libraries -----------------------------------------------------------------------------


def variant_config(revision: str | None = None, *, size: int = 224, batch_size: int = 64) -> OpenWeightVariant:
    return OpenWeightVariant(
        hf_model="facebook/dinov2-large", revision=revision, dtype="fp16", preprocess="pad", image_size=size, batch_size=batch_size
    )


@pytest.fixture
def fake_libraries(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """``torch``, ``transformers`` and ``huggingface_hub`` fakes that record how the loader uses them."""
    log: list[Any] = []

    def loader(kind: str, outputs: Any = None, hidden: int = 1024) -> Any:
        def from_pretrained(name: str, **kwargs: Any) -> Any:
            log.append((kind, name, kwargs))
            if "Model" in kind:
                return FakeModel(log, outputs, hidden)
            resample = Image.Resampling.BILINEAR if "Siglip" in kind else Image.Resampling.BICUBIC  # 2 and 3, as the checkpoints
            return FakeProcessor(log, resample=resample)

        return SimpleNamespace(from_pretrained=from_pretrained)

    transformers = types.ModuleType("transformers")
    transformers.__version__ = "5.27.1"  # type: ignore[attr-defined]
    transformers.AutoModel = loader("AutoModel", hidden=1024)  # type: ignore[attr-defined]
    transformers.SiglipVisionModel = loader("SiglipVisionModel", hidden=1152)  # type: ignore[attr-defined]
    transformers.BitImageProcessorPil = loader("BitImageProcessorPil")  # type: ignore[attr-defined]
    transformers.SiglipImageProcessorPil = loader("SiglipImageProcessorPil")  # type: ignore[attr-defined]

    class FakeApi:
        def resolve_revision(self, repo_id: str, *, revision: str | None = None) -> Any:
            log.append(("resolve_revision", repo_id, revision))
            return SimpleNamespace(resolved=SHA)

    hub = types.ModuleType("huggingface_hub")
    hub.HfApi = FakeApi  # type: ignore[attr-defined]
    torch = types.ModuleType("torch")
    fake = FakeTorch(log)
    for name in ("float16", "version", "cuda", "mps", "backends", "inference_mode", "set_num_threads", "__version__"):
        setattr(torch, name, getattr(fake, name))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(local_image, "_driver_version", lambda: "550.54.15")
    monkeypatch.setattr(local_image, "_chip_name", lambda: "Apple M4 Max")
    monkeypatch.setattr(local_image, "_macos_version", lambda: "15.4.1")
    monkeypatch.delenv("PYTORCH_ENABLE_MPS_FALLBACK", raising=False)
    return log


def test_load_resolves_the_revision_to_a_sha_and_pins_the_files_to_it(fake_libraries: list[Any]) -> None:
    loaded = load_variant("b-dinov2", variant_config(), 1)
    assert loaded.resolved == ResolvedVariant("b-dinov2", "facebook/dinov2-large", SHA, "BitImageProcessorPil", 3, 1024, 224, "cuda")
    assert type(loaded.resolved.resample) is int  # int(), not Pillow's enum
    assert ("resolve_revision", "facebook/dinov2-large", None) in fake_libraries
    loads = {entry[0]: entry for entry in fake_libraries if isinstance(entry, tuple) and entry[0] in ("AutoModel", "BitImageProcessorPil")}
    assert loads["AutoModel"][2]["revision"] == SHA and loads["BitImageProcessorPil"][2]["revision"] == SHA
    assert loads["AutoModel"][2]["dtype"] == "float16-dtype"
    assert ("model.to", "cuda") in fake_libraries and "model.eval" in fake_libraries


def test_load_sets_torch_to_the_faiss_thread_count_before_the_model_is_loaded(fake_libraries: list[Any]) -> None:
    # DESIGN.md §5.3: torch resets the shared OpenMP count lazily, in its first parallel CPU operation.
    load_variant("b-dinov2", variant_config(), 3)
    assert ("set_num_threads", 3) in fake_libraries
    assert fake_libraries.index(("set_num_threads", 3)) < fake_libraries.index(("model.to", "cuda"))


def test_a_non_positive_thread_count_is_refused_before_anything_is_loaded(fake_libraries: list[Any]) -> None:
    with pytest.raises(ValueError, match="faiss_threads"):
        load_variant("b-dinov2", variant_config(), 0)
    assert ("set_num_threads", 0) not in fake_libraries and ("model.to", "cuda") not in fake_libraries


def test_a_configured_revision_is_resolved_too(fake_libraries: list[Any]) -> None:
    load_variant("b-dinov2", variant_config(revision="main"), 1)
    assert ("resolve_revision", "facebook/dinov2-large", "main") in fake_libraries


def test_a_commit_sha_is_loaded_as_it_is_without_asking_the_hub(fake_libraries: list[Any]) -> None:
    other = "f" * 40
    loaded = load_variant("b-dinov2", variant_config(revision=other), 1)
    assert loaded.resolved.revision == other
    assert not any(entry[0] == "resolve_revision" for entry in fake_libraries if isinstance(entry, tuple))
    loads = {entry[0]: entry for entry in fake_libraries if isinstance(entry, tuple) and entry[0] in ("AutoModel", "BitImageProcessorPil")}
    assert loads["AutoModel"][2]["revision"] == other and loads["BitImageProcessorPil"][2]["revision"] == other


def test_siglip2_loads_only_the_vision_tower_with_its_own_processor(fake_libraries: list[Any]) -> None:
    config = OpenWeightVariant("google/siglip2-so400m-patch14-384", None, "fp16", "pad", 384, 64)
    loaded = load_variant("b-siglip2", config, 1)
    kinds = [entry[0] for entry in fake_libraries if isinstance(entry, tuple) and entry[0] in ("SiglipVisionModel", "SiglipImageProcessorPil", "AutoModel")]
    assert sorted(kinds) == ["SiglipImageProcessorPil", "SiglipVisionModel"]
    assert loaded.resolved.dimension == 1152 and loaded.resolved.processor_class == "SiglipImageProcessorPil"
    assert loaded.resolved.resample == 2  # SigLIP2 resamples bilinearly, DINOv2 bicubically (3)


def test_the_gpu_description_records_type_driver_cuda_and_versions(fake_libraries: list[Any]) -> None:
    gpu = load_variant("b-dinov2", variant_config(), 1).gpu
    assert gpu == {
        "device": "cuda", "type": "Fake GPU 0", "driver": "550.54.15", "cuda": "12.4", "torch": "9.9.9", "transformers": "5.27.1",
        "dtype": "fp16",
    }  # fmt: skip


def test_a_revision_that_is_not_a_commit_sha_is_refused(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    class Api:
        def resolve_revision(self, repo_id: str, *, revision: str | None = None) -> Any:
            return SimpleNamespace(resolved="main")

    monkeypatch.setattr(sys.modules["huggingface_hub"], "HfApi", Api)
    with pytest.raises(ConfigError, match="commit SHA"):
        load_variant("b-dinov2", variant_config(), 1)


def set_devices(monkeypatch: pytest.MonkeyPatch, *, cuda: bool, mps: bool) -> None:
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: mps)
    torch.version = SimpleNamespace(cuda="12.4" if cuda else None)


def test_loading_without_any_device_is_a_config_error_naming_both(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    set_devices(monkeypatch, cuda=False, mps=False)
    with pytest.raises(ConfigError, match="CUDA.*MPS"):
        load_variant("b-dinov2", variant_config(), 1)
    assert not any(isinstance(entry, tuple) and entry[0] == "AutoModel" for entry in fake_libraries)  # nothing was loaded


def test_cuda_only_loads_on_cuda(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    set_devices(monkeypatch, cuda=True, mps=False)
    loaded = load_variant("b-dinov2", variant_config(), 1)
    assert loaded.resolved.device == "cuda" and ("model.to", "cuda") in fake_libraries
    assert loaded.gpu["device"] == "cuda"


def test_mps_only_loads_on_mps_and_describes_the_mac(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    set_devices(monkeypatch, cuda=False, mps=True)
    loaded = load_variant("b-dinov2", variant_config(), 1)
    assert loaded.resolved.device == "mps"
    assert ("model.to", "mps") in fake_libraries and ("model.to", "cuda") not in fake_libraries
    assert loaded.gpu == {
        "device": "mps", "type": "Apple M4 Max", "driver": "15.4.1", "cuda": None, "torch": "9.9.9", "transformers": "5.27.1",
        "dtype": "fp16",
    }  # fmt: skip


def test_cuda_wins_when_both_are_available(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    set_devices(monkeypatch, cuda=True, mps=True)
    assert load_variant("b-siglip2", OpenWeightVariant("google/siglip2-so400m-patch14-384", None, "fp16", "pad", 384, 64), 1).resolved.device == "cuda"


def test_the_device_is_in_the_record_of_a_resolved_model() -> None:
    assert resolved(device="mps").record()["device"] == "mps"
    assert resolved().record() == {
        "hf_model": "facebook/dinov2-large", "revision": SHA, "processor_class": "BitImageProcessorPil", "dimension": DIM, "device": "cuda",
    }  # fmt: skip


@pytest.mark.parametrize("value", ["", "1", "2", "true", "False", "00"])
def test_mps_refuses_the_cpu_fallback_switch(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    set_devices(monkeypatch, cuda=False, mps=True)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    with pytest.raises(ConfigError, match="PYTORCH_ENABLE_MPS_FALLBACK"):
        load_variant("b-dinov2", variant_config(), 1)
    assert not any(isinstance(entry, tuple) and entry[0] == "AutoModel" for entry in fake_libraries)


@pytest.mark.parametrize("value", [None, "0"])
def test_mps_runs_without_the_cpu_fallback_switch(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    set_devices(monkeypatch, cuda=False, mps=True)
    if value is not None:
        monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    assert load_variant("b-dinov2", variant_config(), 1).resolved.device == "mps"


@pytest.mark.parametrize("value", ["", "1"])
def test_cuda_ignores_the_mps_fallback_switch(fake_libraries: list[Any], monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    set_devices(monkeypatch, cuda=True, mps=False)
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", value)
    assert load_variant("b-dinov2", variant_config(), 1).resolved.device == "cuda"


def test_the_mps_description_needs_the_chip_name(monkeypatch: pytest.MonkeyPatch) -> None:
    def run(command: list[str], **kwargs: Any) -> Any:
        assert command == ["sysctl", "-n", "machdep.cpu.brand_string"]
        return SimpleNamespace(stdout="Apple M4 Max\n")

    monkeypatch.setattr(local_image.subprocess, "run", run)
    assert local_image._chip_name() == "Apple M4 Max"

    def broken(command: list[str], **kwargs: Any) -> Any:
        raise OSError("no sysctl")

    monkeypatch.setattr(local_image.subprocess, "run", broken)
    with pytest.raises(ConfigError, match="sysctl"):
        local_image._chip_name()


def test_the_macos_version_is_the_driver(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(local_image.platform, "mac_ver", lambda: ("15.4.1", ("", "", ""), "arm64"))
    assert local_image._macos_version() == "15.4.1"
    monkeypatch.setattr(local_image.platform, "mac_ver", lambda: ("", ("", "", ""), ""))
    with pytest.raises(ConfigError, match="macOS"):
        local_image._macos_version()


def test_a_variant_that_is_not_open_weight_is_refused(fake_libraries: list[Any]) -> None:
    with pytest.raises(ValueError, match="a-large"):
        load_variant("a-large", variant_config(), 1)


def test_driver_version_comes_from_nvidia_smi(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []

    def run(command: list[str], **kwargs: Any) -> Any:
        seen.append(command)
        return SimpleNamespace(stdout="550.54.15\n")

    monkeypatch.setattr(local_image.subprocess, "run", run)
    assert local_image._driver_version() == "550.54.15"
    assert seen[0][0] == "nvidia-smi"


# --- tests that need the real libraries, a GPU or weights ------------------------------------------------------------


def test_the_real_processors_give_the_model_input_sizes() -> None:
    """A padded square at the model's input size leaves the processor a 224 × 224 (DINOv2) or 384 × 384 (SigLIP2) tensor."""
    transformers = pytest.importorskip("transformers", reason="the optional open-weight dependency group is not installed")
    for cls, size in ((transformers.BitImageProcessorPil, 224), (transformers.SiglipImageProcessorPil, 384)):
        processor = cls()
        square = square_input(png(wide_object()), size=size, resample=int(processor.resample))
        out = processor(images=[square], do_resize=False, do_center_crop=False, return_tensors="np")["pixel_values"]
        assert out.shape == (1, 3, size, size) and out.dtype == np.float32


def test_the_real_vision_towers_return_the_features_extract_features_expects() -> None:
    """On tiny random models: DINOv2's CLS slice and SigLIP2's ``pooler_output`` are 2D float tensors (no weights)."""
    torch = pytest.importorskip("torch", reason="the optional open-weight dependency group is not installed")
    transformers = pytest.importorskip("transformers", reason="the optional open-weight dependency group is not installed")
    dino = transformers.Dinov2Model(
        transformers.Dinov2Config(hidden_size=32, num_hidden_layers=1, num_attention_heads=2, mlp_ratio=2, image_size=56, patch_size=14)
    ).eval()
    siglip = transformers.SiglipVisionModel(
        transformers.SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=2, image_size=56, patch_size=14)
    ).eval()
    pixels = torch.zeros(2, 3, 56, 56)
    with torch.inference_mode():
        cls_token = extract_features("b-dinov2", dino(pixel_values=pixels))
        pooled = extract_features("b-siglip2", siglip(pixel_values=pixels))
    for feature in (cls_token, pooled):
        assert feature.ndim == 2 and tuple(feature.shape) == (2, 32) and feature.dtype == torch.float32
    assert to_float32(pooled).shape == (2, 32)


@pytest.mark.skipif(
    not os.environ.get("PTC_OPEN_WEIGHT_TESTS"),
    reason="set PTC_OPEN_WEIGHT_TESTS=1 on a CUDA or Apple (MPS) machine with Hugging Face access (or a cache) to load the real checkpoints",
)
def test_the_real_checkpoints_embed_on_a_gpu() -> None:
    torch = pytest.importorskip("torch", reason="the optional open-weight dependency group is not installed")
    if not (torch.cuda.is_available() or torch.backends.mps.is_available()):
        pytest.skip("no CUDA or MPS device")
    config = OpenWeightVariant("facebook/dinov2-large", os.environ.get("PTC_DINOV2_REVISION"), "fp16", "pad", 224, 4)
    loaded = load_variant("b-dinov2", config, 1)
    assert loaded.resolved.device == ("cuda" if torch.cuda.is_available() else "mps")
    assert loaded.gpu["device"] == loaded.resolved.device
    assert len(loaded.resolved.revision) == 40 and loaded.resolved.dimension == 1024 and loaded.resolved.resample == 3
    embedder = loaded.embedder(batch_size=4)
    vectors = embedder.embed_image_queries([png(wide_object()), image_bytes(10)])
    assert np.asarray(vectors).shape == (2, 1024)
    meta = embedder.read_call()
    assert meta is not None and meta.record.ms is not None and meta.record.ms > 0
