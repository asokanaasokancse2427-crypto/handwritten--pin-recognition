"""Backend preprocessing, digit segmentation, and CNN inference pipeline.

Uses the existing trained single-digit Keras CNN model
(``handwritten_digit_cnn.keras``) without retraining or modifying it.
"""

from __future__ import annotations

import io
import json
import os
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Quiet verbose TensorFlow informational logs.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_NAME = "handwritten_digit_cnn.keras"
EXPECTED_INPUT_SHAPE = (None, 28, 28, 1)
EXPECTED_OUTPUT_SHAPE = (None, 10)
EXPECTED_PIN_LENGTH = 6
TARGET_SIZE = 28
INNER_DIGIT_SIZE = 20
MAX_WORKING_WIDTH = 1400
LOW_CONFIDENCE_THRESHOLD = 0.60
HIGH_CONFIDENCE_THRESHOLD = 0.85
SUPPORTED_IMAGE_FORMATS = {"JPEG", "JPG", "PNG"}

SEGMENTATION_MODES: Tuple[str, ...] = (
    "Auto",
    "Contour Detection",
    "6 Equal Boxes",
)

THRESHOLD_MODES: Tuple[str, ...] = (
    "Auto (Otsu / Adaptive)",
    "Manual",
)

POSTAL_ZONE_DETAILS: list[dict[str, str]] = [
    {"Digit": "1", "Postal Zone": "Northern Zone", "States and Regions": "Delhi, Haryana, Punjab, Himachal Pradesh, Jammu & Kashmir, Chandigarh, Ladakh"},
    {"Digit": "2", "Postal Zone": "Northern Zone", "States and Regions": "Uttar Pradesh, Uttarakhand"},
    {"Digit": "3", "Postal Zone": "Western Zone", "States and Regions": "Rajasthan, Gujarat, Daman & Diu, Dadra & Nagar Haveli"},
    {"Digit": "4", "Postal Zone": "Western Zone", "States and Regions": "Maharashtra, Goa, Madhya Pradesh, Chhattisgarh"},
    {"Digit": "5", "Postal Zone": "Southern Zone", "States and Regions": "Telangana, Andhra Pradesh, Karnataka"},
    {"Digit": "6", "Postal Zone": "Southern Zone", "States and Regions": "Tamil Nadu, Kerala, Puducherry, Lakshadweep"},
    {"Digit": "7", "Postal Zone": "Eastern Zone", "States and Regions": "West Bengal, Odisha, North-Eastern States, Andaman & Nicobar Islands"},
    {"Digit": "8", "Postal Zone": "Eastern Zone", "States and Regions": "Bihar, Jharkhand"},
    {"Digit": "9", "Postal Zone": "Army Postal Service", "States and Regions": "Army Postal Service (APS) & Field Post Offices"},
]

POSTAL_ZONE_STRUCTURE: dict[str, str] = {
    "1": "Zone 1 — Northern (Delhi, Haryana, Punjab, HP, J&K, Chandigarh, Ladakh)",
    "2": "Zone 2 — Northern (Uttar Pradesh, Uttarakhand)",
    "3": "Zone 3 — Western (Rajasthan, Gujarat, Daman & Diu, Dadra & Nagar Haveli)",
    "4": "Zone 4 — Western (Maharashtra, Goa, Madhya Pradesh, Chhattisgarh)",
    "5": "Zone 5 — Southern (Telangana, Andhra Pradesh, Karnataka)",
    "6": "Zone 6 — Southern (Tamil Nadu, Kerala, Puducherry, Lakshadweep)",
    "7": "Zone 7 — Eastern (West Bengal, Odisha, North-Eastern States, A&N Islands)",
    "8": "Zone 8 — Eastern (Bihar, Jharkhand)",
    "9": "Zone 9 — Army Postal Service (APS)",
}


@dataclass
class PinPredictionResult:
    """Structured result returned by ``predict_pin_code``."""

    # Core required fields
    predicted_pin: str
    predicted_digits: list[int]
    confidence_scores: list[float]  # 0.0 to 1.0 per digit
    segmented_images: list[np.ndarray]  # Six 28x28 uint8 images fed to CNN
    segmentation_status: str  # "success" | "success_with_warning" | "failed"
    recognition_status: str  # "success" | "low_confidence" | "failed"
    error_message: Optional[str] = None

    # Extended metadata for UI & diagnostics
    average_confidence: float = 0.0
    min_confidence: float = 0.0
    probabilities: list[list[float]] = field(default_factory=list)
    bboxes: list[Tuple[int, int, int, int]] = field(default_factory=list)
    crop_images: list[np.ndarray] = field(default_factory=list)
    annotated_image: Optional[np.ndarray] = None
    binary_mask: Optional[np.ndarray] = None
    segmentation_method: str = ""
    raw_contour_count: int = 0
    skew_angle_deg: float = 0.0
    leading_digit_note: str = ""
    warnings: list[str] = field(default_factory=list)
    model_path: str = ""
    inference_time_ms: float = 0.0

    @property
    def ok(self) -> bool:
        return (
            self.segmentation_status != "failed"
            and self.recognition_status != "failed"
            and self.error_message is None
            and len(self.predicted_pin) == EXPECTED_PIN_LENGTH
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a dictionary representation with the core required keys."""
        return {
            "predicted_pin": self.predicted_pin,
            "predicted_digits": list(self.predicted_digits),
            "confidence_scores": list(self.confidence_scores),
            "segmented_images": list(self.segmented_images),
            "segmentation_status": self.segmentation_status,
            "recognition_status": self.recognition_status,
            "error_message": self.error_message,
            "average_confidence": self.average_confidence,
            "min_confidence": self.min_confidence,
            "segmentation_method": self.segmentation_method,
            "raw_contour_count": self.raw_contour_count,
            "warnings": list(self.warnings),
            "leading_digit_note": self.leading_digit_note,
            "inference_time_ms": self.inference_time_ms,
        }


# ---------------------------------------------------------------------------
# Model loading & validation
# ---------------------------------------------------------------------------
def resolve_model_path(model_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the path to ``handwritten_digit_cnn.keras`` using pathlib."""
    if model_path is not None:
        candidate = Path(model_path).expanduser()
        if not candidate.is_absolute():
            candidate = PROJECT_DIR / candidate
        if candidate.is_file():
            return candidate.resolve()
        raise FileNotFoundError(
            f"Model file not found at '{candidate}'. "
            f"Please ensure '{DEFAULT_MODEL_NAME}' is in '{PROJECT_DIR}'."
        )

    default_path = PROJECT_DIR / DEFAULT_MODEL_NAME
    if default_path.is_file():
        return default_path.resolve()

    raise FileNotFoundError(
        f"Trained CNN model '{DEFAULT_MODEL_NAME}' was not found in '{PROJECT_DIR}'. "
        "Please place the model file in the project root folder."
    )


def _strip_unsupported_config_keys(obj: Any) -> Any:
    """Remove newer Keras 3 config keys when loading on an older Keras 3.x runtime."""
    unsupported_layer_keys = {"quantization_config", "optional"}
    unsupported_init_keys = {"input_axes", "output_axes"}

    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        class_name = obj.get("class_name")
        for key, value in obj.items():
            if key in unsupported_layer_keys:
                continue
            if key in unsupported_init_keys and class_name != "InputLayer":
                continue
            cleaned[key] = _strip_unsupported_config_keys(value)
        return cleaned
    if isinstance(obj, list):
        return [_strip_unsupported_config_keys(item) for item in obj]
    return obj


def _load_keras_compat_fallback(keras_mod: Any, model_path: Path) -> Any:
    """Fallback loader for .keras archives saved with a newer Keras 3 version.

    Reads config.json and model.weights.h5 from the zip archive in memory / temp
    file without altering the original model file on disk.
    """
    with zipfile.ZipFile(model_path, "r") as zf:
        raw_config = json.loads(zf.read("config.json").decode("utf-8"))
        cleaned_config = _strip_unsupported_config_keys(raw_config)
        model = keras_mod.models.model_from_json(json.dumps(cleaned_config))

        if not model.built:
            input_shape = (
                raw_config.get("config", {}).get("build_input_shape")
                or raw_config.get("build_config", {}).get("input_shape")
            )
            if input_shape:
                model.build(tuple(input_shape))

        with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
            tmp.write(zf.read("model.weights.h5"))
            tmp_weights_path = tmp.name

    try:
        model.load_weights(tmp_weights_path)
    finally:
        try:
            os.remove(tmp_weights_path)
        except OSError:
            pass

    return model


def _validate_model_io_shapes(model: Any, model_path: Path) -> None:
    """Verify the loaded CNN matches expected MNIST input/output dimensions."""
    raw_in = getattr(model, "input_shape", None)
    raw_out = getattr(model, "output_shape", None)

    in_shape = tuple(raw_in) if isinstance(raw_in, (tuple, list)) else None
    out_shape = tuple(raw_out) if isinstance(raw_out, (tuple, list)) else None

    if in_shape is None or len(in_shape) != 4 or in_shape[1:] != EXPECTED_INPUT_SHAPE[1:]:
        raise ValueError(
            f"Unexpected input shape {in_shape} in '{model_path.name}'. "
            f"Expected {EXPECTED_INPUT_SHAPE}."
        )
    if out_shape is None or len(out_shape) != 2 or out_shape[1:] != EXPECTED_OUTPUT_SHAPE[1:]:
        raise ValueError(
            f"Unexpected output shape {out_shape} in '{model_path.name}'. "
            f"Expected {EXPECTED_OUTPUT_SHAPE}."
        )


class _SimpleLayerProxy:
    """Lightweight layer metadata wrapper matching Keras layer attributes."""

    def __init__(self, name: str, layer_type: str, output_shape: tuple, num_params: int) -> None:
        self.name = name
        self._layer_type = layer_type
        self.output_shape = output_shape
        self._num_params = num_params

    def count_params(self) -> int:
        return self._num_params


class _KerasH5NumpyModel:
    """Exact forward-pass runtime for a Keras 3 Sequential CNN loaded from .keras.

    Used automatically only when TensorFlow's native DLL is blocked by an OS
    policy (such as Windows Smart App Control / Application Control). Reads the
    exact architecture from ``config.json`` and the exact trained ``float32``
    weights from ``model.weights.h5`` inside the ``.keras`` archive without
    modifying or retraining the model.
    """

    def __init__(self, model_path: Path) -> None:
        import h5py

        self.runtime_backend = "NumPy (Exact Trained Keras Weights)"
        with zipfile.ZipFile(model_path, "r") as zf:
            raw_cfg = json.loads(zf.read("config.json").decode("utf-8"))
            weights_bytes = zf.read("model.weights.h5")

        if raw_cfg.get("class_name") != "Sequential":
            raise RuntimeError(
                f"Fallback runtime supports Sequential CNN models; got '{raw_cfg.get('class_name')}'."
            )

        with tempfile.NamedTemporaryFile(suffix=".weights.h5", delete=False) as tmp:
            tmp.write(weights_bytes)
            tmp_path = tmp.name

        try:
            with h5py.File(tmp_path, "r") as hf:
                layer_groups = hf["layers"]
                type_counts: dict[str, int] = {}
                self._ops: list[dict[str, Any]] = []
                self.layers: list[_SimpleLayerProxy] = []
                current_shape: Tuple[Any, ...] = (None, 28, 28, 1)
                total_params = 0

                for layer_def in raw_cfg["config"]["layers"]:
                    cls_name = layer_def["class_name"]
                    cfg = layer_def.get("config", {})
                    layer_name = cfg.get("name", cls_name.lower())

                    if cls_name == "InputLayer":
                        current_shape = tuple(cfg["batch_shape"])
                        self.input_shape = current_shape
                        self.layers.append(
                            _SimpleLayerProxy(layer_name, cls_name, current_shape, 0)
                        )
                        continue

                    if cls_name == "Conv2D":
                        group_key = self._next_group_key("conv2d", type_counts)
                        kernel = np.array(layer_groups[group_key]["vars"]["0"], dtype=np.float32)
                        bias = np.array(layer_groups[group_key]["vars"]["1"], dtype=np.float32)
                        kh, kw, _, out_c = kernel.shape
                        sh, sw = cfg.get("strides", [1, 1])
                        padding = cfg.get("padding", "valid")
                        if padding != "valid" or (sh, sw) != (1, 1):
                            raise RuntimeError(
                                f"Unsupported Conv2D config: padding={padding}, strides={(sh, sw)}"
                            )
                        _, h, w, _ = current_shape
                        current_shape = (None, h - kh + 1, w - kw + 1, out_c)
                        n_params = int(kernel.size + bias.size)
                        total_params += n_params
                        self._ops.append(
                            {
                                "type": "Conv2D",
                                "kernel": kernel,
                                "bias": bias,
                                "activation": cfg.get("activation", "linear"),
                            }
                        )
                        proxy = _SimpleLayerProxy(layer_name, cls_name, current_shape, n_params)
                        proxy.__class__ = type("Conv2D", (_SimpleLayerProxy,), {})
                        self.layers.append(proxy)

                    elif cls_name == "MaxPooling2D":
                        group_key = self._next_group_key("max_pooling2d", type_counts)
                        _ = group_key
                        ph, pw = cfg.get("pool_size", [2, 2])
                        sh, sw = cfg.get("strides", [ph, pw])
                        _, h, w, c = current_shape
                        current_shape = (None, (h - ph) // sh + 1, (w - pw) // sw + 1, c)
                        self._ops.append(
                            {"type": "MaxPooling2D", "pool_size": (ph, pw), "strides": (sh, sw)}
                        )
                        proxy = _SimpleLayerProxy(layer_name, cls_name, current_shape, 0)
                        proxy.__class__ = type("MaxPooling2D", (_SimpleLayerProxy,), {})
                        self.layers.append(proxy)

                    elif cls_name == "Flatten":
                        self._next_group_key("flatten", type_counts)
                        _, h, w, c = current_shape
                        current_shape = (None, int(h * w * c))
                        self._ops.append({"type": "Flatten"})
                        proxy = _SimpleLayerProxy(layer_name, cls_name, current_shape, 0)
                        proxy.__class__ = type("Flatten", (_SimpleLayerProxy,), {})
                        self.layers.append(proxy)

                    elif cls_name == "Dense":
                        group_key = self._next_group_key("dense", type_counts)
                        kernel = np.array(layer_groups[group_key]["vars"]["0"], dtype=np.float32)
                        bias = np.array(layer_groups[group_key]["vars"]["1"], dtype=np.float32)
                        current_shape = (None, int(kernel.shape[1]))
                        n_params = int(kernel.size + bias.size)
                        total_params += n_params
                        self._ops.append(
                            {
                                "type": "Dense",
                                "kernel": kernel,
                                "bias": bias,
                                "activation": cfg.get("activation", "linear"),
                            }
                        )
                        proxy = _SimpleLayerProxy(layer_name, cls_name, current_shape, n_params)
                        proxy.__class__ = type("Dense", (_SimpleLayerProxy,), {})
                        self.layers.append(proxy)

                    elif cls_name == "Dropout":
                        self._next_group_key("dropout", type_counts)
                        # Identity during inference.
                        proxy = _SimpleLayerProxy(layer_name, cls_name, current_shape, 0)
                        proxy.__class__ = type("Dropout", (_SimpleLayerProxy,), {})
                        self.layers.append(proxy)

                    else:
                        raise RuntimeError(f"Unsupported layer '{cls_name}' in fallback runtime.")

                self.output_shape = current_shape
                self._total_params = total_params
        finally:
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    @staticmethod
    def _next_group_key(prefix: str, counts: dict[str, int]) -> str:
        idx = counts.get(prefix, 0)
        counts[prefix] = idx + 1
        return prefix if idx == 0 else f"{prefix}_{idx}"

    @staticmethod
    def _apply_activation(x: np.ndarray, activation: str) -> np.ndarray:
        if activation == "relu":
            return np.maximum(x, 0.0)
        if activation == "softmax":
            shifted = x - np.max(x, axis=-1, keepdims=True)
            exp = np.exp(shifted)
            return exp / np.sum(exp, axis=-1, keepdims=True)
        if activation in ("linear", None):
            return x
        raise RuntimeError(f"Unsupported activation '{activation}' in fallback runtime.")

    def count_params(self) -> int:
        return self._total_params

    def predict(self, x: np.ndarray, verbose: int = 0) -> np.ndarray:
        """Execute the exact trained CNN forward pass on float32 batch (N, 28, 28, 1)."""
        _ = verbose
        out = np.asarray(x, dtype=np.float32)
        for op in self._ops:
            op_type = op["type"]
            if op_type == "Conv2D":
                k = op["kernel"]
                b = op["bias"]
                kh, kw, cin, cout = k.shape
                # Sliding window cross-correlation matching TensorFlow/Keras Conv2D (valid).
                windows = np.lib.stride_tricks.sliding_window_view(out, (kh, kw), axis=(1, 2))
                # windows shape: (N, out_h, out_w, cin, kh, kw) -> transpose to (N, out_h, out_w, kh, kw, cin)
                n, oh, ow = windows.shape[:3]
                cols = windows.transpose(0, 1, 2, 4, 5, 3).reshape(n * oh * ow, kh * kw * cin)
                w_mat = k.reshape(kh * kw * cin, cout)
                out = (cols @ w_mat + b).reshape(n, oh, ow, cout)
                out = self._apply_activation(out, op["activation"])
            elif op_type == "MaxPooling2D":
                ph, pw = op["pool_size"]
                sh, sw = op["strides"]
                n, h, w, c = out.shape
                oh = (h - ph) // sh + 1
                ow = (w - pw) // sw + 1
                if (ph, pw) == (sh, sw):
                    out = out[:, : oh * ph, : ow * pw, :].reshape(n, oh, ph, ow, pw, c).max(axis=(2, 4))
                else:
                    windows = np.lib.stride_tricks.sliding_window_view(out, (ph, pw), axis=(1, 2))
                    out = windows[:, ::sh, ::sw, :, :, :].max(axis=(4, 5))
            elif op_type == "Flatten":
                out = out.reshape(out.shape[0], -1)
            elif op_type == "Dense":
                out = out @ op["kernel"] + op["bias"]
                out = self._apply_activation(out, op["activation"])
        return out


def load_digit_model(model_path: Optional[Union[str, Path]] = None) -> Tuple[Any, Path]:
    """Load and validate the existing trained Keras CNN model for inference.

    Uses native TensorFlow/Keras first; if TensorFlow's native DLL is blocked by
    an OS Application Control policy (e.g., Windows Smart App Control), falls back
    seamlessly to an exact NumPy forward pass using the real trained weights read
    directly from ``handwritten_digit_cnn.keras`` via ``h5py``.

    Returns ``(model, resolved_path)``.
    """
    resolved = resolve_model_path(model_path)

    if not zipfile.is_zipfile(resolved):
        raise RuntimeError(
            f"Model file '{resolved.name}' appears corrupted or is not a valid Keras 3 archive."
        )

    tf = None
    tf_dll_error: Optional[str] = None
    try:
        import tensorflow as tf  # type: ignore[no-redef]
    except ModuleNotFoundError as exc:
        tf_dll_error = f"TensorFlow not installed ({exc})"
    except ImportError as exc:
        tf_dll_error = str(exc)

    if tf is not None:
        keras_mod = getattr(tf, "keras", None)
        if keras_mod is None:
            import keras as keras_mod  # type: ignore[no-redef]
        try:
            model = keras_mod.models.load_model(str(resolved), compile=False)
            setattr(model, "runtime_backend", "TensorFlow / Keras")
        except Exception as native_exc:
            err_text = str(native_exc)
            compat_markers = (
                "quantization_config",
                "input_axes",
                "output_axes",
                "optional",
                "Unrecognized keyword arguments",
            )
            if any(marker in err_text for marker in compat_markers):
                try:
                    model = _load_keras_compat_fallback(keras_mod, resolved)
                    setattr(model, "runtime_backend", "TensorFlow / Keras (Compat Loader)")
                except Exception as fallback_exc:
                    raise RuntimeError(
                        f"Failed to load model '{resolved.name}'. "
                        f"Native error: {native_exc} | Compatibility fallback error: {fallback_exc}"
                    ) from fallback_exc
            else:
                raise RuntimeError(
                    f"Failed to load model '{resolved.name}': {native_exc}"
                ) from native_exc
    else:
        # Execute the real trained Keras weights via h5py + NumPy when TF DLLs are blocked.
        try:
            model = _KerasH5NumpyModel(resolved)
        except Exception as np_exc:
            raise RuntimeError(
                f"TensorFlow failed to load ({tf_dll_error}), and exact weight fallback "
                f"also failed: {np_exc}"
            ) from np_exc

    _validate_model_io_shapes(model, resolved)
    return model, resolved


def read_keras_metadata(model_path: Union[str, Path]) -> dict[str, Any]:
    """Read metadata.json inside a .keras archive if present."""
    path = Path(model_path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        return {}
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if "metadata.json" in zf.namelist():
                return json.loads(zf.read("metadata.json").decode("utf-8"))
    except Exception:
        pass
    return {}


def get_model_info(model: Any, model_path: Union[str, Path]) -> dict[str, Any]:
    """Extract architecture and file metadata for display in the sidebar."""
    path = Path(model_path)
    meta = read_keras_metadata(path)

    layers_summary: list[dict[str, Any]] = []
    for layer in getattr(model, "layers", []):
        out_shape = None
        try:
            out_shape = tuple(layer.output.shape)
        except Exception:
            try:
                out_shape = tuple(layer.output_shape)
            except Exception:
                out_shape = None
        layers_summary.append(
            {
                "Layer": layer.name,
                "Type": layer.__class__.__name__,
                "Output Shape": str(out_shape) if out_shape is not None else "N/A",
                "Parameters": int(layer.count_params()),
            }
        )

    size_mb = path.stat().st_size / (1024 * 1024) if path.is_file() else 0.0
    return {
        "file_name": path.name,
        "file_path": str(path),
        "file_size_mb": round(size_mb, 2),
        "keras_version_saved": meta.get("keras_version", "Unknown"),
        "date_saved": meta.get("date_saved", "Unknown"),
        "input_shape": str(tuple(model.input_shape)),
        "output_shape": str(tuple(model.output_shape)),
        "total_params": int(model.count_params()),
        "num_layers": len(layers_summary),
        "runtime_backend": getattr(model, "runtime_backend", "TensorFlow / Keras"),
        "layers": layers_summary,
    }


# ---------------------------------------------------------------------------
# Image validation & preprocessing
# ---------------------------------------------------------------------------
def validate_and_load_image(
    image: Union[Image.Image, np.ndarray, bytes, str, Path],
    strict_format: bool = False,
) -> np.ndarray:
    """Validate an input image and return an RGB uint8 NumPy array."""
    if image is None:
        raise ValueError("No image was provided.")

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("Uploaded image array is empty.")
        arr = image.copy()
        if arr.dtype != np.uint8:
            max_val = float(np.max(arr))
            if not np.isfinite(max_val):
                raise ValueError("Image array contains NaN or infinite values.")
            arr = (arr * 255.0).clip(0, 255).astype(np.uint8) if max_val <= 1.0 else arr.clip(0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
        if arr.ndim == 3 and arr.shape[2] == 4:
            pil_rgba = Image.fromarray(arr, mode="RGBA")
            bg = Image.new("RGB", pil_rgba.size, (255, 255, 255))
            bg.paste(pil_rgba, mask=pil_rgba.split()[3])
            return np.array(bg, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 3:
            return arr
        raise ValueError(f"Unsupported image array shape: {arr.shape}")

    try:
        if isinstance(image, (bytes, bytearray)):
            if len(image) == 0:
                raise ValueError("Uploaded file is empty.")
            pil_img = Image.open(io.BytesIO(image))
        elif isinstance(image, (str, Path)):
            p = Path(image)
            if not p.is_file():
                raise FileNotFoundError(f"Image file not found: '{p}'.")
            if p.stat().st_size == 0:
                raise ValueError("Image file is empty.")
            pil_img = Image.open(p)
        elif isinstance(image, Image.Image):
            pil_img = image
        else:
            raise TypeError(f"Unsupported image input type: {type(image).__name__}")

        fmt = (pil_img.format or "").upper()
        if strict_format and fmt and fmt not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(
                f"Unsupported image format '{fmt}'. Please upload a JPG, JPEG, or PNG image."
            )

        pil_img.load()
        pil_img = ImageOps.exif_transpose(pil_img)
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(
            "Invalid or corrupted image file. Please upload a valid JPG, JPEG, or PNG image."
        ) from exc

    if pil_img.width < 12 or pil_img.height < 12:
        raise ValueError(
            f"Image resolution ({pil_img.width}×{pil_img.height}) is too small to recognize 6 digits."
        )

    if pil_img.mode in ("RGBA", "LA") or (
        pil_img.mode == "P" and "transparency" in pil_img.info
    ):
        rgba = pil_img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[3])
        return np.array(bg, dtype=np.uint8)

    return np.array(pil_img.convert("RGB"), dtype=np.uint8)


def _resize_working_image(rgb: np.ndarray, max_width: int = MAX_WORKING_WIDTH) -> np.ndarray:
    """Resize large images while preserving aspect ratio for consistent processing."""
    h, w = rgb.shape[:2]
    if w <= max_width:
        return rgb
    scale = max_width / float(w)
    new_h = max(1, int(round(h * scale)))
    return cv2.resize(rgb, (max_width, new_h), interpolation=cv2.INTER_AREA)


def _remove_grid_lines(binary: np.ndarray) -> np.ndarray:
    """Remove long horizontal and vertical postal box borders if detected."""
    h, w = binary.shape[:2]
    cleaned = binary.copy()

    horiz_len = max(25, int(w * 0.45))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (horiz_len, 1))
    horiz_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, horiz_kernel)
    horiz_lines = cv2.dilate(horiz_lines, np.ones((3, 1), dtype=np.uint8), iterations=1)

    vert_len = max(25, int(h * 0.60))
    vert_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, vert_len))
    vert_lines = cv2.morphologyEx(cleaned, cv2.MORPH_OPEN, vert_kernel)
    vert_lines = cv2.dilate(vert_lines, np.ones((1, 3), dtype=np.uint8), iterations=1)

    grid_mask = cv2.bitwise_or(horiz_lines, vert_lines)
    if np.count_nonzero(grid_mask) > 0:
        remaining = cv2.subtract(cleaned, grid_mask)
        if np.count_nonzero(remaining) > max(40, int(0.10 * np.count_nonzero(cleaned))):
            cleaned = remaining

    return cleaned


def _estimate_and_deskew(
    rgb: np.ndarray, binary: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Correct moderate line tilt (2–18 degrees) using the foreground orientation."""
    coords = cv2.findNonZero(binary)
    if coords is None or len(coords) < 50:
        return rgb, binary, 0.0

    # Only deskew wide horizontal strips typical of a 6-digit PIN row.
    _, _, bw, bh = cv2.boundingRect(coords)
    if bw < bh * 1.6:
        return rgb, binary, 0.0

    rect = cv2.minAreaRect(coords)
    angle = float(rect[-1])
    if angle < -45.0:
        angle += 90.0
    elif angle > 45.0:
        angle -= 90.0

    # Skip near-zero tilt or extreme angles that likely reflect box/digit shape.
    if abs(angle) < 2.0 or abs(angle) > 18.0:
        return rgb, binary, 0.0

    h, w = binary.shape[:2]
    center = (w / 2.0, h / 2.0)
    rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    deskewed_bin = cv2.warpAffine(
        binary,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    border_rgb = tuple(int(v) for v in np.median(rgb[0, :], axis=0))
    deskewed_rgb = cv2.warpAffine(
        rgb,
        rot_matrix,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_rgb,
    )
    return deskewed_rgb, deskewed_bin, angle


def preprocess_image(
    image: Union[Image.Image, np.ndarray, bytes, str, Path],
    remove_box_lines: bool = True,
    auto_deskew: bool = True,
    strict_format: bool = False,
    threshold_mode: str = "Auto (Otsu / Adaptive)",
    manual_threshold: int = 127,
) -> dict[str, Any]:
    """Run the full preprocessing pipeline and return working arrays and mask."""
    rgb_raw = validate_and_load_image(image, strict_format=strict_format)
    rgb = _resize_working_image(rgb_raw)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    h, w = gray.shape[:2]
    blur = cv2.GaussianBlur(gray, (5, 5), 0)

    border_pixels = np.concatenate([blur[0, :], blur[-1, :], blur[:, 0], blur[:, -1]])
    border_median = float(np.median(border_pixels))
    is_light_bg = border_median >= 127.0

    thresh_type = cv2.THRESH_BINARY_INV if is_light_bg else cv2.THRESH_BINARY
    if threshold_mode == "Manual":
        t_val = int(np.clip(manual_threshold, 1, 254))
        _, binary = cv2.threshold(blur, t_val, 255, thresh_type)
        threshold_method = f"Manual ({t_val})"
    else:
        tile_h = max(1, h // 4)
        tile_w = max(1, w // 4)
        corner_medians = [
            float(np.median(blur[:tile_h, :tile_w])),
            float(np.median(blur[:tile_h, -tile_w:])),
            float(np.median(blur[-tile_h:, :tile_w])),
            float(np.median(blur[-tile_h:, -tile_w:])),
        ]
        uneven_lighting = (max(corner_medians) - min(corner_medians)) > 35.0
        if uneven_lighting:
            block_size = max(15, (min(h, w) // 8) | 1)
            block_size = min(block_size, 71)
            binary = cv2.adaptiveThreshold(
                blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, thresh_type, block_size, 10
            )
            threshold_method = "Adaptive Gaussian"
        else:
            _, binary = cv2.threshold(blur, 0, 255, thresh_type + cv2.THRESH_OTSU)
            threshold_method = "Otsu"

    fg_ratio = float(np.count_nonzero(binary)) / float(binary.size)
    if fg_ratio > 0.60 and threshold_mode != "Manual":
        binary = cv2.bitwise_not(binary)

    if remove_box_lines:
        binary = _remove_grid_lines(binary)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, open_kernel, iterations=1)

    skew_angle = 0.0
    if auto_deskew:
        rgb, binary, skew_angle = _estimate_and_deskew(rgb, binary)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    return {
        "rgb": rgb,
        "gray": gray,
        "binary": binary,
        "is_light_background": is_light_bg,
        "threshold_method": threshold_method,
        "skew_angle_deg": skew_angle,
    }


# ---------------------------------------------------------------------------
# Digit segmentation & MNIST-style normalization
# ---------------------------------------------------------------------------
def _bbox_union(
    a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]
) -> Tuple[int, int, int, int]:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = min(ax, bx)
    y1 = min(ay, by)
    x2 = max(ax + aw, bx + bw)
    y2 = max(ay + ah, by + bh)
    return (x1, y1, x2 - x1, y2 - y1)


def _tighten_box(
    binary: np.ndarray, box: Tuple[int, int, int, int]
) -> Tuple[int, int, int, int]:
    x, y, bw, bh = box
    h, w = binary.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(w, x + max(1, bw))
    y2 = min(h, y + max(1, bh))
    roi = binary[y1:y2, x1:x2]
    coords = cv2.findNonZero(roi)
    if coords is None:
        return (x1, y1, max(1, x2 - x1), max(1, y2 - y1))
    rx, ry, rw, rh = cv2.boundingRect(coords)
    return (x1 + rx, y1 + ry, max(1, rw), max(1, rh))


def _box_has_ink(binary: np.ndarray, box: Tuple[int, int, int, int], min_pixels: int = 8) -> bool:
    x, y, bw, bh = box
    roi = binary[y : y + bh, x : x + bw]
    return int(np.count_nonzero(roi)) >= min_pixels


def _extract_contour_boxes(
    binary: np.ndarray, spacing_factor: float = 1.0
) -> list[Tuple[int, int, int, int]]:
    """Detect candidate digit bounding boxes from a binary mask, left to right."""
    h, w = binary.shape[:2]
    k_size = max(1, min(5, int(round(2 * float(np.clip(spacing_factor, 0.5, 1.8))))))
    connect_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_size, k_size))
    working = cv2.dilate(binary, connect_kernel, iterations=1) if k_size > 1 else binary

    contours, _ = cv2.findContours(working, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_h = max(8, int(h * 0.14))
    min_w = max(3, int(w * 0.008))
    min_area = max(25, int(h * w * 0.0006))

    boxes: list[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw >= int(w * 0.94) and bh >= int(h * 0.94):
            continue
        if bh < min_h or bw < min_w or (bw * bh) < min_area:
            continue
        if bw > bh * 7.0 and bh < h * 0.25:
            continue
        boxes.append(_tighten_box(binary, (x, y, bw, bh)))

    if len(boxes) > EXPECTED_PIN_LENGTH:
        heights = sorted(b[3] for b in boxes)
        median_h = heights[len(heights) // 2]
        filtered = [b for b in boxes if b[3] >= median_h * 0.35]
        if len(filtered) >= EXPECTED_PIN_LENGTH:
            boxes = filtered

    boxes.sort(key=lambda b: (b[0], b[1]))
    return boxes


def _merge_close_boxes(
    boxes: list[Tuple[int, int, int, int]],
    target_count: int,
    spacing_factor: float = 1.0,
) -> list[Tuple[int, int, int, int]]:
    """Iteratively merge broken fragments (horizontally overlapping or closest pair)."""
    merged = list(boxes)
    size_weight = 0.35 / max(0.5, float(spacing_factor))
    while len(merged) > target_count:
        best_idx = 0
        best_score = float("inf")
        for i in range(len(merged) - 1):
            ax, _, aw, _ = merged[i]
            bx, _, bw, _ = merged[i + 1]
            gap = bx - (ax + aw)
            size_penalty = min(aw, bw) * size_weight
            score = gap + size_penalty
            if score < best_score:
                best_score = score
                best_idx = i
        merged[best_idx] = _bbox_union(merged[best_idx], merged[best_idx + 1])
        merged.pop(best_idx + 1)
    return merged


def _split_box_by_valley(
    binary: np.ndarray, box: Tuple[int, int, int, int]
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Split a wide touching-digit box at its minimum vertical ink projection valley."""
    x, y, bw, bh = box
    if bw < 14:
        return None

    roi = binary[y : y + bh, x : x + bw]
    col_sums = roi.sum(axis=0).astype(np.float64)
    if bw >= 9:
        kernel = np.array([1, 2, 3, 2, 1], dtype=np.float64) / 9.0
        col_sums = np.convolve(col_sums, kernel, mode="same")

    left_margin = max(3, int(bw * 0.18))
    right_margin = max(left_margin + 1, int(bw * 0.82))
    search = col_sums[left_margin:right_margin]
    if search.size == 0:
        return None

    split_rel = int(np.argmin(search)) + left_margin
    split_x = x + split_rel
    left_box = _tighten_box(binary, (x, y, max(1, split_x - x), bh))
    right_box = _tighten_box(binary, (split_x, y, max(1, (x + bw) - split_x), bh))

    if not _box_has_ink(binary, left_box) or not _box_has_ink(binary, right_box):
        return None
    return left_box, right_box


def _split_touching_boxes(
    binary: np.ndarray, boxes: list[Tuple[int, int, int, int]], target_count: int
) -> list[Tuple[int, int, int, int]]:
    """Split genuinely wide contours into individual digit regions when feasible."""
    current = list(boxes)
    if not current:
        return current

    heights = [b[3] for b in current]
    median_h = float(np.median(heights)) if heights else 1.0
    # Only allow splitting when a box is wide enough to plausibly contain >= 2 digits.
    min_splittable_width = max(18, int(median_h * 0.72))

    max_iters = target_count * 2
    iters = 0
    while len(current) < target_count and iters < max_iters:
        iters += 1
        candidates = [
            (i, b[2])
            for i, b in enumerate(current)
            if b[2] >= min_splittable_width
        ]
        if not candidates:
            break
        widest_idx = max(candidates, key=lambda item: item[1])[0]
        split_pair = _split_box_by_valley(binary, current[widest_idx])
        if split_pair is None:
            break
        current[widest_idx : widest_idx + 1] = [split_pair[0], split_pair[1]]

    current.sort(key=lambda b: (b[0], b[1]))
    return current


def _equal_box_segmentation(
    binary: np.ndarray, target_count: int = EXPECTED_PIN_LENGTH
) -> list[Tuple[int, int, int, int]]:
    """Divide the active horizontal ink span into ``target_count`` equal boxes."""
    h, w = binary.shape[:2]
    coords = cv2.findNonZero(binary)
    if coords is None:
        return []
    ax, ay, aw, ah = cv2.boundingRect(coords)
    if aw < target_count * 6:
        return []

    step = aw / float(target_count)
    boxes: list[Tuple[int, int, int, int]] = []
    for i in range(target_count):
        x1 = int(round(ax + i * step))
        x2 = int(round(ax + (i + 1) * step))
        x2 = max(x1 + 1, min(w, x2))
        box = _tighten_box(binary, (x1, ay, x2 - x1, max(1, ah)))
        boxes.append(box)
    return boxes


def segment_digits(
    binary: np.ndarray,
    expected_digits: int = EXPECTED_PIN_LENGTH,
    mode: str = "Auto",
    spacing_factor: float = 1.0,
) -> Tuple[list[Tuple[int, int, int, int]], str, str, int, list[str]]:
    """Segment binary PIN mask into exactly ``expected_digits`` regions.

    Returns ``(boxes, segmentation_status, method_label, raw_contour_count, warnings)``.
    ``segmentation_status`` is ``"success"``, ``"success_with_warning"``, or ``"failed"``.
    """
    warnings: list[str] = []
    if binary is None or binary.size == 0 or np.count_nonzero(binary) == 0:
        return [], "failed", "No foreground detected", 0, [
            "No handwritten digits were detected in the image."
        ]

    raw_boxes = _extract_contour_boxes(binary, spacing_factor=spacing_factor)
    raw_count = len(raw_boxes)

    if mode == "6 Equal Boxes":
        boxes = _equal_box_segmentation(binary, expected_digits)
        valid_count = sum(1 for b in boxes if _box_has_ink(binary, b))
        if len(boxes) == expected_digits and valid_count == expected_digits:
            return boxes, "success_with_warning", "6 Equal Boxes (Manual Mode)", raw_count, [
                "Manual '6 Equal Boxes' mode was used. Verify each cropped digit below."
            ]
        return [], "failed", "6 Equal Boxes (Insufficient Ink)", raw_count, [
            f"Only {valid_count} of {expected_digits} equal boxes contain visible ink. "
            "Upload a clear 6-digit PIN code image."
        ]

    # Exact 6 clean contours found.
    if raw_count == expected_digits:
        return raw_boxes, "success", "Contour Detection (6 Exact Digits)", raw_count, warnings

    # More than 6 contours: merge broken fragments / detached strokes.
    if raw_count > expected_digits:
        merged = _merge_close_boxes(raw_boxes, expected_digits, spacing_factor=spacing_factor)
        valid_count = sum(1 for b in merged if _box_has_ink(binary, b))
        if len(merged) == expected_digits and valid_count == expected_digits:
            warnings.append(
                f"Detected {raw_count} components; merged nearby fragments into {expected_digits} digits. "
                "Check the segmented digit cards below to confirm."
            )
            return merged, "success_with_warning", "Contour Detection (Merged Fragments)", raw_count, warnings

    # Fewer than 6 contours: attempt touching-digit splitting via vertical ink valleys.
    if 0 < raw_count < expected_digits:
        split = _split_touching_boxes(binary, raw_boxes, expected_digits)
        if len(split) == expected_digits and all(_box_has_ink(binary, b) for b in split):
            areas = [b[2] * b[3] for b in split]
            if min(areas) >= max(20, int(max(areas) * 0.04)):
                warnings.append(
                    f"Detected {raw_count} contour(s); split touching digit(s) along vertical ink valleys. "
                    "Please inspect each segmented digit card below."
                )
                return split, "success_with_warning", "Auto (Split Touching Digits)", raw_count, warnings

    # Do NOT invent fake 6-digit predictions when segmentation cannot find 6 digits!
    return [], "failed", f"Segmentation Failed ({raw_count} contour(s))", raw_count, [
        f"Could not reliably segment exactly {expected_digits} digits "
        f"(detected {raw_count} valid contour region(s)). "
        "Please upload a clearer image with 6 separated digits, or switch "
        "Segmentation Mode to '6 Equal Boxes' if the digits are written inside 6 evenly spaced boxes."
    ]


def prepare_digit_for_model(binary_roi: np.ndarray) -> np.ndarray:
    """Normalize a binary digit ROI (white ink on black bg) to MNIST-style 28×28 uint8."""
    coords = cv2.findNonZero(binary_roi)
    if coords is None:
        return np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)

    x, y, bw, bh = cv2.boundingRect(coords)
    cropped = binary_roi[y : y + bh, x : x + bw]

    # Maintain aspect ratio: fit longer side into 20x20.
    if bh >= bw:
        new_h = INNER_DIGIT_SIZE
        new_w = max(1, int(round(bw * (INNER_DIGIT_SIZE / float(bh)))))
    else:
        new_w = INNER_DIGIT_SIZE
        new_h = max(1, int(round(bh * (INNER_DIGIT_SIZE / float(bw)))))

    if max(bh, bw) > 80:
        dil_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        cropped = cv2.dilate(cropped, dil_kernel, iterations=1)

    interp = cv2.INTER_AREA if max(bh, bw) >= INNER_DIGIT_SIZE else cv2.INTER_CUBIC
    resized = cv2.resize(cropped, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((TARGET_SIZE, TARGET_SIZE), dtype=np.uint8)
    y_off = (TARGET_SIZE - new_h) // 2
    x_off = (TARGET_SIZE - new_w) // 2
    canvas[y_off : y_off + new_h, x_off : x_off + new_w] = resized

    # Shift gently to center of mass (MNIST convention) without clipping.
    moments = cv2.moments(canvas)
    if moments["m00"] > 0:
        cx = moments["m10"] / moments["m00"]
        cy = moments["m01"] / moments["m00"]
        shift_x = int(round((TARGET_SIZE / 2.0) - cx))
        shift_y = int(round((TARGET_SIZE / 2.0) - cy))
        nz_y, nz_x = np.nonzero(canvas)
        min_sx = 1 - int(nz_x.min())
        max_sx = (TARGET_SIZE - 2) - int(nz_x.max())
        min_sy = 1 - int(nz_y.min())
        max_sy = (TARGET_SIZE - 2) - int(nz_y.max())
        shift_x = int(np.clip(shift_x, min(min_sx, max_sx), max(min_sx, max_sx)))
        shift_y = int(np.clip(shift_y, min(min_sy, max_sy), max(min_sy, max_sy)))
        shift_x = int(np.clip(shift_x, -4, 4))
        shift_y = int(np.clip(shift_y, -4, 4))
        if shift_x != 0 or shift_y != 0:
            matrix = np.float32([[1, 0, shift_x], [0, 1, shift_y]])
            canvas = cv2.warpAffine(canvas, matrix, (TARGET_SIZE, TARGET_SIZE), borderValue=0)

    return canvas


def _confidence_color_rgb(confidence: float) -> Tuple[int, int, int]:
    """Navy/blue/emerald/amber/crimson annotation palette."""
    if confidence >= HIGH_CONFIDENCE_THRESHOLD:
        return (16, 148, 108)  # Teal-green
    if confidence >= LOW_CONFIDENCE_THRESHOLD:
        return (217, 119, 6)  # Amber
    return (214, 48, 49)  # Red


def _annotate_image(
    rgb: np.ndarray,
    bboxes: Sequence[Tuple[int, int, int, int]],
    digits: Sequence[int],
    confidences: Sequence[float],
) -> np.ndarray:
    """Draw bounding boxes and predicted digit labels on an RGB image copy."""
    annotated = rgb.copy()
    h, w = annotated.shape[:2]
    thickness = max(2, int(round(min(h, w) / 220)))
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, min(1.25, h / 320.0))
    text_thickness = max(1, int(round(font_scale * 2.2)))

    for (x, y, bw, bh), digit, conf in zip(bboxes, digits, confidences):
        color = _confidence_color_rgb(conf)
        cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, thickness)
        label = f"{digit} ({conf * 100:.0f}%)"
        (tw, th), baseline = cv2.getTextSize(label, font, font_scale, text_thickness)
        label_y1 = max(0, y - th - baseline - 8)
        label_y2 = max(th + baseline + 8, y)
        label_x2 = min(w, x + tw + 10)
        cv2.rectangle(annotated, (x, label_y1), (label_x2, label_y2), color, -1)
        cv2.putText(
            annotated,
            label,
            (x + 5, label_y2 - baseline - 4),
            font,
            font_scale,
            (255, 255, 255),
            text_thickness,
            cv2.LINE_AA,
        )

    return annotated


def _make_failure_result(
    error_message: str,
    segmentation_status: str = "failed",
    binary_mask: Optional[np.ndarray] = None,
    annotated_image: Optional[np.ndarray] = None,
    segmentation_method: str = "",
    raw_contour_count: int = 0,
    warnings: Optional[list[str]] = None,
    model_path: str = "",
    elapsed_ms: float = 0.0,
) -> PinPredictionResult:
    """Create a clean structured failure result without fabricating digits."""
    return PinPredictionResult(
        predicted_pin="",
        predicted_digits=[],
        confidence_scores=[],
        segmented_images=[],
        segmentation_status=segmentation_status,
        recognition_status="failed",
        error_message=error_message,
        binary_mask=binary_mask,
        annotated_image=annotated_image,
        segmentation_method=segmentation_method,
        raw_contour_count=raw_contour_count,
        warnings=list(warnings or []),
        model_path=model_path,
        inference_time_ms=elapsed_ms,
    )


# ---------------------------------------------------------------------------
# Public prediction entry point
# ---------------------------------------------------------------------------
def predict_pin_code(
    image: Union[Image.Image, np.ndarray, bytes, str, Path],
    model: Any,
    model_path: Optional[Union[str, Path]] = None,
    segmentation_mode: str = "Auto",
    remove_box_lines: bool = True,
    auto_deskew: bool = True,
    strict_format: bool = False,
    threshold_mode: str = "Auto (Otsu / Adaptive)",
    manual_threshold: int = 127,
    spacing_factor: float = 1.0,
) -> PinPredictionResult:
    """Preprocess an image, segment 6 digits, and run the actual trained CNN model."""
    start_time = time.perf_counter()
    model_path_str = str(model_path) if model_path is not None else ""

    if model is None:
        return _make_failure_result(
            "CNN model is not loaded. Verify that 'handwritten_digit_cnn.keras' exists.",
            model_path=model_path_str,
        )

    try:
        prep = preprocess_image(
            image=image,
            remove_box_lines=remove_box_lines,
            auto_deskew=auto_deskew,
            strict_format=strict_format,
            threshold_mode=threshold_mode,
            manual_threshold=manual_threshold,
        )
    except Exception as exc:
        return _make_failure_result(
            str(exc),
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    rgb = prep["rgb"]
    gray = prep["gray"]
    binary = prep["binary"]
    skew_angle = prep["skew_angle_deg"]

    if np.count_nonzero(binary) == 0:
        return _make_failure_result(
            "No handwritten digits detected. Upload a clearer image with strong contrast between ink and background.",
            binary_mask=binary,
            annotated_image=rgb,
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    boxes, seg_status, method_label, raw_count, warnings = segment_digits(
        binary,
        expected_digits=EXPECTED_PIN_LENGTH,
        mode=segmentation_mode,
        spacing_factor=spacing_factor,
    )

    if seg_status == "failed" or len(boxes) != EXPECTED_PIN_LENGTH:
        # Draw detected raw contours for visual debugging so the user sees what went wrong.
        debug_img = rgb.copy()
        for bx, by, bw, bh in _extract_contour_boxes(binary, spacing_factor=spacing_factor):
            cv2.rectangle(debug_img, (bx, by), (bx + bw, by + bh), (30, 64, 175), 2)
        err_msg = warnings[0] if warnings else "Unable to reliably segment six digits."
        return _make_failure_result(
            error_message=err_msg,
            segmentation_status="failed",
            binary_mask=binary,
            annotated_image=debug_img,
            segmentation_method=method_label,
            raw_contour_count=raw_count,
            warnings=warnings,
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    segmented_uint8: list[np.ndarray] = []
    crop_images: list[np.ndarray] = []
    for x, y, bw, bh in boxes:
        roi_bin = binary[y : y + bh, x : x + bw]
        roi_gray = gray[y : y + bh, x : x + bw]
        segmented_uint8.append(prepare_digit_for_model(roi_bin))
        crop_images.append(roi_gray)

    batch = np.stack(segmented_uint8, axis=0).astype("float32") / 255.0
    batch = np.expand_dims(batch, axis=-1)

    if batch.shape != (EXPECTED_PIN_LENGTH, TARGET_SIZE, TARGET_SIZE, 1):
        return _make_failure_result(
            f"Prepared CNN input batch has unexpected shape {batch.shape}; expected (6, 28, 28, 1).",
            segmentation_status="failed",
            binary_mask=binary,
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    try:
        preds = np.asarray(model.predict(batch, verbose=0), dtype=np.float64)
    except Exception as exc:
        return _make_failure_result(
            f"CNN prediction failed: {exc}",
            segmentation_status=seg_status,
            binary_mask=binary,
            segmentation_method=method_label,
            raw_contour_count=raw_count,
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    if preds.shape != (EXPECTED_PIN_LENGTH, 10) or not np.isfinite(preds).all():
        return _make_failure_result(
            f"CNN returned invalid prediction output with shape {preds.shape}.",
            segmentation_status=seg_status,
            binary_mask=binary,
            model_path=model_path_str,
            elapsed_ms=(time.perf_counter() - start_time) * 1000.0,
        )

    # Validate probabilities are safely clamped in [0, 1].
    preds = np.clip(preds, 0.0, 1.0)
    predicted_digits = [int(np.argmax(row)) for row in preds]
    confidence_scores = [float(row[d]) for row, d in zip(preds, predicted_digits)]
    # Preserve leading zeroes by always keeping string format!
    predicted_pin = "".join(str(d) for d in predicted_digits)

    avg_conf = float(np.mean(confidence_scores))
    min_conf = float(np.min(confidence_scores))

    if predicted_pin[0] == "0":
        leading_note = (
            "Leading digit is '0'. Standard Indian postal PIN codes start with digits 1–9 "
            "(note: this app does not verify against an official India Post database)."
        )
        warnings.append(leading_note)
    else:
        zone_desc = POSTAL_ZONE_STRUCTURE.get(predicted_pin[0], "")
        leading_note = (
            f"Structural prefix: {zone_desc}. "
            "Not verified against an official India Post PIN database."
        )

    if min_conf < LOW_CONFIDENCE_THRESHOLD:
        low_slots = [
            str(i + 1)
            for i, c in enumerate(confidence_scores)
            if c < LOW_CONFIDENCE_THRESHOLD
        ]
        recognition_status = "low_confidence"
        warnings.append(
            f"Low model confidence (< 60%) on digit position(s): {', '.join(low_slots)}. "
            "Confidence scores are NOT a guarantee of correctness — inspect the 28×28 digit images below."
        )
    else:
        recognition_status = "success"

    annotated = _annotate_image(rgb, boxes, predicted_digits, confidence_scores)
    elapsed_ms = (time.perf_counter() - start_time) * 1000.0

    return PinPredictionResult(
        predicted_pin=predicted_pin,
        predicted_digits=predicted_digits,
        confidence_scores=confidence_scores,
        segmented_images=segmented_uint8,
        segmentation_status=seg_status,
        recognition_status=recognition_status,
        error_message=None,
        average_confidence=avg_conf,
        min_confidence=min_conf,
        probabilities=[[float(v) for v in row] for row in preds],
        bboxes=list(boxes),
        crop_images=crop_images,
        annotated_image=annotated,
        binary_mask=binary,
        segmentation_method=method_label,
        raw_contour_count=raw_count,
        skew_angle_deg=skew_angle,
        leading_digit_note=leading_note,
        warnings=warnings,
        model_path=model_path_str,
        inference_time_ms=elapsed_ms,
    )
