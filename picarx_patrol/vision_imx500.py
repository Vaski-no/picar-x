"""Unified Raspberry Pi AI Camera (Sony IMX500) + AprilTag + MJPEG Vision Service.

Replaces SunFounder's ``vilib`` so that ``IMX500(model_path)`` is instantiated
*before* ``Picamera2(imx500.camera_num)``, enabling full on-sensor INT8 neural
network inference (YOLO11n / NanoDet / SSD MobileNetV2) at ~15-30 FPS with
near-zero Pi 4B CPU usage.

HTTP endpoints served on ``stream_host:stream_port`` (default ``0.0.0.0:9000``):
- ``/mjpg``            Clean MJPEG stream (ideal input for Frigate + Google Coral)
- ``/mjpg_annotated``  MJPEG stream with IMX500 boxes + AprilTag overlays
- ``/snapshot.jpg``    Latest clean JPEG frame (thread-safe, zero camera lock clash)
- ``/annotated.jpg``   Latest annotated JPEG frame
- ``/detections.json`` Latest IMX500 detections + AprilTag observations
- ``/patrol_map.png``  Latest Dreame + PiCar-X patrol map overlay (when registered)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import logging
from pathlib import Path
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore

logger = logging.getLogger(__name__)

# Standard 80 COCO class names used by IMX500 YOLO11n / YOLOv8n / NanoDet / SSD
COCO_LABELS: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)


@dataclass(frozen=True)
class Detection:
    """Single object detection in pixel coordinates of the output frame."""

    label: str
    confidence: float
    x: int
    y: int
    width: int
    height: int
    source: str = "imx500"
    identity: Optional[str] = None
    timestamp: float = field(default_factory=time.time)

    @property
    def center(self) -> Tuple[float, float]:
        return (self.x + self.width / 2.0, self.y + self.height / 2.0)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "label": self.label,
            "identity": self.identity,
            "confidence": round(self.confidence, 3),
            "box": [self.x, self.y, self.width, self.height],
            "source": self.source,
            "timestamp": round(self.timestamp, 3),
        }


@dataclass(frozen=True)
class TagObservation:
    """Observed AprilTag 36h11 marker in frame coordinates."""

    tag_id: int
    center_x: float
    center_y: float
    pixel_size: float
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "tag_id": self.tag_id,
            "center": [round(self.center_x, 1), round(self.center_y, 1)],
            "pixel_size": round(self.pixel_size, 1),
            "timestamp": round(self.timestamp, 3),
        }


def parse_imx500_detection_outputs(
    np_outputs: Sequence[Any],
    labels: Sequence[str],
    threshold: float,
    convert_coords: Callable[[Sequence[float]], Tuple[int, int, int, int]],
    bbox_order: str = "yx",
    bbox_normalization: bool = False,
    input_size: Tuple[int, int] = (640, 640),
    max_detections: int = 20,
) -> List[Detection]:
    """Parse raw IMX500 post-processed output tensors into Detection objects.

    Supports both ``SSD/NanoDet`` (y0, x0, y1, x1 normalized) and
    ``YOLO11n/YOLOv8n`` (x0, y0, x1, y1 pixel-scaled) IMX500 ``_pp.rpk`` models.
    """
    if not np_outputs or len(np_outputs) < 3:
        return []

    boxes_raw = np_outputs[0][0]
    scores_raw = np_outputs[1][0]
    classes_raw = np_outputs[2][0]

    # Normalize coordinates if model outputs input-tensor pixels instead of [0, 1]
    in_h, in_w = input_size[1], input_size[0]
    results: List[Detection] = []
    now = time.time()

    for box, score, cls_idx in zip(boxes_raw, scores_raw, classes_raw):
        conf = float(score)
        if conf < threshold:
            continue
        coords = [float(v) for v in box]
        if len(coords) != 4:
            continue
        if bbox_normalization:
            coords = [coords[0] / in_h, coords[1] / in_w, coords[2] / in_h, coords[3] / in_w]
        if bbox_order == "xy":
            coords = [coords[1], coords[0], coords[3], coords[2]]

        x, y, w, h = convert_coords(coords)
        idx = int(cls_idx)
        label = labels[idx] if 0 <= idx < len(labels) else f"class_{idx}"
        results.append(
            Detection(
                label=label,
                confidence=conf,
                x=int(x),
                y=int(y),
                width=int(w),
                height=int(h),
                source="imx500",
                timestamp=now,
            )
        )
        if len(results) >= max_detections:
            break
    return results


DEFAULT_IMX500_MODEL_DIR = Path("/usr/share/imx500-models")
DEFAULT_IMX500_MODEL_CANDIDATES: Tuple[str, ...] = (
    "imx500_network_yolo11n_pp.rpk",
    "imx500_network_ssd_mobilenetv2_fpnlite_320x320_pp.rpk",
    "imx500_network_nanodet_plus_416x416_pp.rpk",
    "imx500_network_efficientdet_lite0_pp.rpk",
    "imx500_network_yolov8n_pp.rpk",
)


def resolve_imx500_model_path(
    configured_path: str,
    search_dir: Path = DEFAULT_IMX500_MODEL_DIR,
) -> Optional[Path]:
    """Return the configured ``.rpk`` if present, else auto-discover an installed detection model."""
    if configured_path:
        cfg_file = Path(configured_path)
        if cfg_file.is_file():
            return cfg_file
    if search_dir.is_dir():
        for name in DEFAULT_IMX500_MODEL_CANDIDATES:
            candidate = search_dir / name
            if candidate.is_file():
                return candidate
        pp_models = sorted(search_dir.glob("*_pp.rpk"))
        if pp_models:
            return pp_models[0]
    return None


def check_imx500_firmware_installed(firmware_dir: Path = Path("/lib/firmware")) -> bool:
    """Return True if IMX500 loader & main firmware files exist in ``/lib/firmware``."""
    if not firmware_dir.is_dir():
        return False
    has_loader = any(firmware_dir.glob("imx500_loader.fpk*"))
    has_main = any(firmware_dir.glob("imx500_firmware.fpk*"))
    return has_loader and has_main


def disable_imx500_i2c_autosuspend(sysfs_root: Path = Path("/sys/bus/i2c/devices")) -> bool:
    """Best-effort disable runtime-PM autosuspend on IMX500 (0x1a) to avoid Pi 4 Unicam EIO wedges."""
    if not sysfs_root.is_dir():
        return False
    updated = False
    for dev_dir in sorted(sysfs_root.glob("*-001a")):
        ctrl = dev_dir / "power" / "control"
        if not ctrl.is_file():
            continue
        try:
            current = ctrl.read_text(encoding="utf-8").strip()
            if current != "on":
                ctrl.write_text("on\n", encoding="utf-8")
                logger.info("Disabled I2C runtime autosuspend on %s (power/control=on)", dev_dir.name)
            updated = True
        except OSError as exc:
            logger.debug("Could not set %s=on: %s", ctrl, exc)
    return updated


def coerce_box_tuple(scaled: Any) -> Tuple[int, int, int, int]:
    """Handle both Picamera2's 4-tuple ``(x, y, w, h)`` and Rectangle-like objects."""
    if isinstance(scaled, (tuple, list)) and len(scaled) >= 4:
        return (int(scaled[0]), int(scaled[1]), int(scaled[2]), int(scaled[3]))
    return (int(scaled.x), int(scaled.y), int(scaled.width), int(scaled.height))


def _make_placeholder_jpeg(width: int, height: int, text: str) -> bytes:
    if Image is None or ImageDraw is None:
        return b""
    img = Image.new("RGB", (width, height), (20, 28, 40))
    draw = ImageDraw.Draw(img)
    draw.rectangle((12, 12, width - 12, height - 12), outline=(0, 210, 150), width=2)
    draw.text((28, 28), text, fill=(235, 245, 255))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return buf.getvalue()


class VisionService:
    """Thread-safe camera, IMX500 inference, AprilTag, and MJPEG HTTP server."""

    def __init__(
        self,
        model_path: str = "/usr/share/imx500-models/imx500_network_yolo11n_pp.rpk",
        labels_path: str = "",
        threshold: float = 0.45,
        width: int = 640,
        height: int = 480,
        fps: int = 15,
        hflip: bool = False,
        vflip: bool = False,
        enable_apriltags: bool = True,
        stream_host: str = "0.0.0.0",
        stream_port: int = 9000,
        simulate: bool = False,
    ):
        self.model_path = model_path
        self.labels_path = labels_path
        self.threshold = threshold
        self.width = width
        self.height = height
        self.fps = fps
        self.hflip = hflip
        self.vflip = vflip
        self.enable_apriltags = enable_apriltags
        self.stream_host = stream_host
        self.stream_port = stream_port
        self.simulate = simulate

        self._lock = threading.Lock()
        self._running = False
        self._capture_thread: Optional[threading.Thread] = None
        self._http_server: Optional[ThreadingHTTPServer] = None
        self._http_thread: Optional[threading.Thread] = None

        self._picam2: Any = None
        self._imx500: Any = None
        self._intrinsics: Any = None
        self._active_model_path: str = ""
        self._aruco_detector: Any = None
        self._aruco_dict: Any = None
        self._face_cascade: Any = None
        self._labels: Tuple[str, ...] = self._load_labels(labels_path)

        self._clean_jpeg: bytes = _make_placeholder_jpeg(width, height, "PiCar-X IMX500 Initializing...")
        self._annotated_jpeg: bytes = self._clean_jpeg
        self._detections: List[Detection] = []
        self._faces: List[Detection] = []
        self._tags: List[TagObservation] = []
        self._map_png_provider: Optional[Callable[[], bytes]] = None
        self._tag_callbacks: List[Callable[[TagObservation], None]] = []
        self._backend_mode: str = "simulated" if simulate else "uninitialized"
        self._last_error: str = ""

    @staticmethod
    def _load_labels(labels_path: str) -> Tuple[str, ...]:
        if labels_path and Path(labels_path).is_file():
            lines = [ln.strip() for ln in Path(labels_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines:
                return tuple(lines)
        return COCO_LABELS

    @property
    def backend_mode(self) -> str:
        return self._backend_mode

    def set_map_png_provider(self, provider: Callable[[], bytes]) -> None:
        self._map_png_provider = provider

    def register_tag_callback(self, callback: Callable[[TagObservation], None]) -> None:
        self._tag_callbacks.append(callback)

    def inject_simulated_state(
        self,
        detections: Optional[Sequence[Detection]] = None,
        tags: Optional[Sequence[TagObservation]] = None,
        faces: Optional[Sequence[Detection]] = None,
        label_text: str = "PiCar-X Simulated Feed",
    ) -> None:
        """Inject detections/tags/faces in simulation or unit tests."""
        with self._lock:
            if detections is not None:
                self._detections = list(detections)
            if tags is not None:
                self._tags = list(tags)
            if faces is not None:
                self._faces = list(faces)
            self._clean_jpeg = _make_placeholder_jpeg(self.width, self.height, label_text)
            self._annotated_jpeg = self._clean_jpeg
        for tag in tags or []:
            for cb in self._tag_callbacks:
                cb(tag)

    def get_latest_detections(self, max_age_s: float = 2.0) -> List[Detection]:
        now = time.time()
        with self._lock:
            return [d for d in self._detections if (now - d.timestamp) <= max_age_s]

    def get_latest_faces(self, max_age_s: float = 2.0) -> List[Detection]:
        now = time.time()
        with self._lock:
            return [f for f in self._faces if (now - f.timestamp) <= max_age_s]

    def get_latest_tags(self, max_age_s: float = 2.0) -> List[TagObservation]:
        now = time.time()
        with self._lock:
            return [t for t in self._tags if (now - t.timestamp) <= max_age_s]

    def get_snapshot_jpeg(self, annotated: bool = False) -> bytes:
        with self._lock:
            return self._annotated_jpeg if annotated else self._clean_jpeg

    def _init_apriltag_detector(self) -> None:
        if not self.enable_apriltags:
            return
        try:
            import cv2  # type: ignore

            if not hasattr(cv2, "aruco"):
                logger.warning("OpenCV built without aruco module; AprilTag localization disabled.")
                return
            self._aruco_dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
            if hasattr(cv2.aruco, "ArucoDetector"):
                params = cv2.aruco.DetectorParameters()
                self._aruco_detector = cv2.aruco.ArucoDetector(self._aruco_dict, params)
            else:
                self._aruco_detector = "legacy"
        except Exception as exc:
            logger.warning("Failed to initialize AprilTag detector: %s", exc)

    def _init_face_detector(self) -> None:
        """Load OpenCV Haar frontal face cascade (runs only inside IMX500 person crops)."""
        try:
            import cv2  # type: ignore

            candidates: List[Path] = []
            if hasattr(cv2, "data") and getattr(cv2.data, "haarcascades", None):
                candidates.append(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml")
            candidates.extend([
                Path("/usr/share/opencv4/haarcascades/haarcascade_frontalface_default.xml"),
                Path("/usr/share/opencv/haarcascades/haarcascade_frontalface_default.xml"),
            ])
            for path in candidates:
                if path.is_file():
                    cascade = cv2.CascadeClassifier(str(path))
                    if not cascade.empty():
                        self._face_cascade = cascade
                        logger.info("Face-lock Haar cascade loaded from %s", path)
                        return
            logger.debug("OpenCV Haar face cascade not found; face-lock will use upper-person head framing.")
        except Exception as exc:
            logger.debug("Face detector init skipped: %s", exc)

    def _init_camera(self) -> None:
        if self.simulate:
            self._backend_mode = "simulated"
            return

        from picamera2 import Picamera2  # type: ignore

        cam_transform = None
        if self.hflip or self.vflip:
            from libcamera import Transform  # type: ignore

            cam_transform = Transform(hflip=int(self.hflip), vflip=int(self.vflip))

        disable_imx500_i2c_autosuspend()

        if not check_imx500_firmware_installed():
            logger.error(
                "IMX500 sensor firmware (/lib/firmware/imx500_loader.fpk & imx500_firmware.fpk) "
                "not found! Install with: sudo apt update && sudo apt install -y imx500-all && sudo reboot"
            )

        model_file = resolve_imx500_model_path(self.model_path)
        if model_file is not None and str(model_file) != self.model_path:
            logger.info(
                "Configured IMX500 model '%s' not found; auto-selected installed model '%s'.",
                self.model_path,
                model_file,
            )
        elif model_file is None:
            logger.warning(
                "No IMX500 .rpk model found (configured='%s', dir='%s'). "
                "Install 'imx500-all' for on-sensor AI.",
                self.model_path,
                DEFAULT_IMX500_MODEL_DIR,
            )

        if model_file is not None:
            try:
                from picamera2.devices.imx500 import IMX500, NetworkIntrinsics  # type: ignore

                # CRITICAL: IMX500 MUST be created before Picamera2!
                self._imx500 = IMX500(str(model_file))
                intrinsics = self._imx500.network_intrinsics
                if not intrinsics:
                    intrinsics = NetworkIntrinsics()
                    intrinsics.task = "object detection"
                if hasattr(intrinsics, "update_with_defaults"):
                    intrinsics.update_with_defaults()
                self._intrinsics = intrinsics

                if not self.labels_path and getattr(intrinsics, "labels", None):
                    raw_labels = list(intrinsics.labels)
                    if getattr(intrinsics, "ignore_dash_labels", False):
                        raw_labels = [lbl for lbl in raw_labels if lbl and lbl != "-"]
                    if raw_labels:
                        self._labels = tuple(raw_labels)

                target_fps = float(self.fps)
                inf_rate = getattr(intrinsics, "inference_rate", None)
                if inf_rate and float(inf_rate) > 0:
                    target_fps = min(target_fps, float(inf_rate))

                self._picam2 = Picamera2(self._imx500.camera_num)
                cfg_kwargs: Dict[str, Any] = {
                    "main": {"size": (self.width, self.height), "format": "RGB888"},
                    "controls": {"FrameRate": target_fps},
                    "buffer_count": 12,
                }
                if cam_transform is not None:
                    cfg_kwargs["transform"] = cam_transform
                config = self._picam2.create_preview_configuration(**cfg_kwargs)
                self._imx500.show_network_fw_progress_bar()
                self._picam2.start(config, show_preview=False)
                if getattr(intrinsics, "preserve_aspect_ratio", False):
                    self._imx500.set_auto_aspect_ratio()
                self._active_model_path = str(model_file)
                self._backend_mode = "imx500"
                logger.info(
                    "Started Raspberry Pi AI Camera (IMX500) with %s (fps=%.1f, labels=%d, hflip=%s, vflip=%s)",
                    model_file.name,
                    target_fps,
                    len(self._labels),
                    self.hflip,
                    self.vflip,
                )
                return
            except Exception as exc:
                logger.warning("IMX500 init failed (%s); falling back to plain Picamera2.", exc)
                self._imx500 = None
                self._intrinsics = None
                if self._picam2 is not None:
                    try:
                        self._picam2.close()
                    except Exception:
                        pass
                    self._picam2 = None

        self._picam2 = Picamera2()
        cfg_kwargs = {
            "main": {"size": (self.width, self.height), "format": "RGB888"},
            "controls": {"FrameRate": float(self.fps)},
            "buffer_count": 6,
        }
        if cam_transform is not None:
            cfg_kwargs["transform"] = cam_transform
        config = self._picam2.create_preview_configuration(**cfg_kwargs)
        self._picam2.start(config, show_preview=False)
        self._backend_mode = "picamera2"
        logger.info("Started standard Picamera2 stream (no IMX500 model loaded, hflip=%s, vflip=%s).", self.hflip, self.vflip)

    def start(self, start_http: bool = True) -> None:
        if self._running:
            return
        self._running = True
        self._init_apriltag_detector()
        self._init_face_detector()
        self._init_camera()

        if not self.simulate:
            self._capture_thread = threading.Thread(target=self._capture_loop, name="vision-imx500", daemon=True)
            self._capture_thread.start()

        if start_http:
            self._start_http_server()

    def stop(self) -> None:
        self._running = False
        if self._http_server:
            srv = self._http_server
            self._http_server = None
            # Run shutdown() on a daemon thread with bounded wait so persistent MJPEG clients
            # (e.g. Frigate) cannot stall Ctrl+C shutdown.
            t_srv = threading.Thread(target=srv.shutdown, name="vision-http-stop", daemon=True)
            t_srv.start()
            t_srv.join(timeout=1.5)
            try:
                srv.server_close()
            except Exception:
                pass
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        if self._picam2 is not None:
            cam = self._picam2
            self._picam2 = None

            def _close_cam() -> None:
                try:
                    cam.stop()
                except Exception:
                    pass
                try:
                    cam.close()
                except Exception:
                    pass

            t_cam = threading.Thread(target=_close_cam, name="vision-cam-stop", daemon=True)
            t_cam.start()
            t_cam.join(timeout=3.0)

    def _detect_apriltags(self, frame_bgr: Any) -> List[TagObservation]:
        if self._aruco_detector is None:
            return []
        import cv2  # type: ignore

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._aruco_detector == "legacy":
            corners, ids, _ = cv2.aruco.detectMarkers(gray, self._aruco_dict)
        else:
            corners, ids, _ = self._aruco_detector.detectMarkers(gray)
        if ids is None:
            return []
        now = time.time()
        observations: List[TagObservation] = []
        for marker_corners, raw_id in zip(corners, ids.flatten()):
            pts = marker_corners[0]
            cx = float(pts[:, 0].mean())
            cy = float(pts[:, 1].mean())
            side = float(((pts[0][0] - pts[1][0]) ** 2 + (pts[0][1] - pts[1][1]) ** 2) ** 0.5)
            observations.append(TagObservation(tag_id=int(raw_id), center_x=cx, center_y=cy, pixel_size=side, timestamp=now))
        return observations

    def _detect_faces_in_people(self, frame_bgr: Any, detections: Sequence[Detection]) -> List[Detection]:
        """Run fast Haar face detection inside the upper region of IMX500 person boxes."""
        if self._face_cascade is None:
            return []
        people = sorted(
            (d for d in detections if d.label.lower() == "person" and d.width >= 30 and d.height >= 30),
            key=lambda d: d.width * d.height,
            reverse=True,
        )[:3]
        if not people:
            return []

        import cv2  # type: ignore

        img_h, img_w = frame_bgr.shape[:2]
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        now = time.time()
        faces: List[Detection] = []
        for person in people:
            pad_x = int(person.width * 0.1)
            x0 = max(0, person.x - pad_x)
            y0 = max(0, person.y - 10)
            x1 = min(img_w, person.x + person.width + pad_x)
            y1 = min(img_h, person.y + max(48, int(person.height * 0.65)))
            if x1 - x0 < 28 or y1 - y0 < 28:
                continue
            crop = gray[y0:y1, x0:x1]
            rects = self._face_cascade.detectMultiScale(
                crop, scaleFactor=1.15, minNeighbors=4, minSize=(24, 24)
            )
            for fx, fy, fw, fh in rects:
                faces.append(
                    Detection(
                        label="face",
                        confidence=person.confidence,
                        x=int(x0 + fx),
                        y=int(y0 + fy),
                        width=int(fw),
                        height=int(fh),
                        source="face_haar",
                        timestamp=now,
                    )
                )
        return faces

    def _capture_loop(self) -> None:  # pragma: no cover - requires Pi hardware
        import cv2  # type: ignore

        active_name = Path(self._active_model_path or self.model_path).name.lower()
        is_yolo = "yolo" in active_name
        last_err_log = 0.0
        while self._running and self._picam2 is not None:
            try:
                request = self._picam2.capture_request()
                try:
                    # Picamera2's "RGB888" format stores pixels in BGR order (native for OpenCV).
                    frame_bgr = request.make_array("main")
                    metadata = request.get_metadata()
                finally:
                    request.release()

                detections: List[Detection] = []
                if self._imx500 is not None:
                    np_outputs = self._imx500.get_outputs(metadata, add_batch=True)
                    if np_outputs is not None:
                        intrinsics = self._intrinsics or self._imx500.network_intrinsics
                        raw_order = getattr(intrinsics, "bbox_order", None)
                        raw_norm = getattr(intrinsics, "bbox_normalization", None)
                        if is_yolo:
                            # Official Raspberry Pi YOLO11n/YOLOv8n _pp.rpk models output pixel xyxy coords
                            # and require --bbox-normalization --bbox-order xy even after update_with_defaults().
                            bbox_order = "xy"
                            bbox_norm = True
                        else:
                            bbox_order = raw_order if raw_order in ("xy", "yx") else "yx"
                            bbox_norm = bool(raw_norm) if raw_norm is not None else False
                        in_size = self._imx500.get_input_size()

                        def _conv(coords: Sequence[float]) -> Tuple[int, int, int, int]:
                            scaled = self._imx500.convert_inference_coords(coords, metadata, self._picam2)
                            return coerce_box_tuple(scaled)

                        detections = parse_imx500_detection_outputs(
                            np_outputs=np_outputs,
                            labels=self._labels,
                            threshold=self.threshold,
                            convert_coords=_conv,
                            bbox_order=bbox_order,
                            bbox_normalization=bbox_norm,
                            input_size=in_size,
                        )

                faces = self._detect_faces_in_people(frame_bgr, detections)
                tags = self._detect_apriltags(frame_bgr)

                ok_clean, clean_buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                annotated = frame_bgr.copy()
                for det in detections:
                    cv2.rectangle(annotated, (det.x, det.y), (det.x + det.width, det.y + det.height), (0, 220, 120), 2)
                    cv2.putText(
                        annotated,
                        f"{det.label} {det.confidence:.2f}",
                        (det.x + 4, max(16, det.y + 16)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (0, 255, 160),
                        1,
                    )
                for face in faces:
                    cv2.rectangle(annotated, (face.x, face.y), (face.x + face.width, face.y + face.height), (255, 220, 0), 2)
                    cv2.putText(
                        annotated,
                        "face",
                        (face.x + 4, max(16, face.y - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 230, 0),
                        1,
                    )
                for tag in tags:
                    cv2.circle(annotated, (int(tag.center_x), int(tag.center_y)), 6, (255, 180, 0), -1)
                    cv2.putText(
                        annotated,
                        f"Tag #{tag.tag_id}",
                        (int(tag.center_x) + 8, int(tag.center_y)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 200, 0),
                        2,
                    )
                ok_ann, ann_buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 80])

                with self._lock:
                    if ok_clean:
                        self._clean_jpeg = clean_buf.tobytes()
                    if ok_ann:
                        self._annotated_jpeg = ann_buf.tobytes()
                    self._detections = detections
                    self._faces = faces
                    self._tags = tags
                    self._last_error = ""

                for tag in tags:
                    for cb in self._tag_callbacks:
                        try:
                            cb(tag)
                        except Exception as exc:
                            logger.debug("Tag callback error: %s", exc)
            except Exception as exc:
                now = time.time()
                err_msg = str(exc)
                if now - last_err_log >= 5.0:
                    logger.error("Vision capture error: %s", err_msg)
                    last_err_log = now
                with self._lock:
                    self._last_error = err_msg
                    self._clean_jpeg = _make_placeholder_jpeg(
                        self.width,
                        self.height,
                        f"Camera Error: {err_msg[:60]}",
                    )
                    self._annotated_jpeg = self._clean_jpeg
                time.sleep(0.25)

    def _start_http_server(self) -> None:
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep terminal clean

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                if path in ("/mjpg", "/mjpg_annotated"):
                    annotated = path == "/mjpg_annotated"
                    try:
                        self.connection.settimeout(2.0)
                    except Exception:
                        pass
                    self.send_response(200)
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    interval = 1.0 / max(1, service.fps)
                    try:
                        while service._running:
                            frame = service.get_snapshot_jpeg(annotated=annotated)
                            if frame:
                                self.wfile.write(
                                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                    + str(len(frame)).encode("ascii")
                                    + b"\r\n\r\n"
                                    + frame
                                    + b"\r\n"
                                )
                            time.sleep(interval)
                    except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                        pass
                    return

                if path in ("/snapshot.jpg", "/mjpg.jpg", "/annotated.jpg"):
                    frame = service.get_snapshot_jpeg(annotated=(path == "/annotated.jpg"))
                    self.send_response(200)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.end_headers()
                    self.wfile.write(frame)
                    return

                if path == "/detections.json":
                    payload = json.dumps(
                        {
                            "backend": service.backend_mode,
                            "model": Path(service._active_model_path).name if service._active_model_path else None,
                            "error": service._last_error or None,
                            "detections": [d.to_dict() for d in service.get_latest_detections()],
                            "faces": [f.to_dict() for f in service.get_latest_faces()],
                            "tags": [t.to_dict() for t in service.get_latest_tags()],
                        }
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return

                if path == "/patrol_map.png" and service._map_png_provider is not None:
                    png = service._map_png_provider()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(png)))
                    self.end_headers()
                    self.wfile.write(png)
                    return

                if path == "/":
                    html = (
                        "<html><body style='background:#111;color:#eee;font-family:sans-serif'>"
                        "<h2>PiCar-X IMX500 Vision Service</h2>"
                        "<ul>"
                        "<li><a style='color:#6cf' href='/mjpg'>/mjpg</a> (Clean stream for Frigate + Coral)</li>"
                        "<li><a style='color:#6cf' href='/mjpg_annotated'>/mjpg_annotated</a> (IMX500 + AprilTag overlays)</li>"
                        "<li><a style='color:#6cf' href='/snapshot.jpg'>/snapshot.jpg</a></li>"
                        "<li><a style='color:#6cf' href='/detections.json'>/detections.json</a></li>"
                        "<li><a style='color:#6cf' href='/patrol_map.png'>/patrol_map.png</a> (Dreame + PiCar-X overlay)</li>"
                        "</ul></body></html>"
                    ).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html")
                    self.send_header("Content-Length", str(len(html)))
                    self.end_headers()
                    self.wfile.write(html)
                    return

                self.send_error(404, "Not Found")

        self._http_server = ThreadingHTTPServer((self.stream_host, self.stream_port), Handler)
        self._http_server.daemon_threads = True
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever, name="vision-http", daemon=True
        )
        self._http_thread.start()
        logger.info("Vision HTTP/MJPEG server listening on http://%s:%d/mjpg", self.stream_host, self.stream_port)
