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
        self._aruco_detector: Any = None
        self._aruco_dict: Any = None
        self._labels: Tuple[str, ...] = self._load_labels(labels_path)

        self._clean_jpeg: bytes = _make_placeholder_jpeg(width, height, "PiCar-X IMX500 Initializing...")
        self._annotated_jpeg: bytes = self._clean_jpeg
        self._detections: List[Detection] = []
        self._tags: List[TagObservation] = []
        self._map_png_provider: Optional[Callable[[], bytes]] = None
        self._tag_callbacks: List[Callable[[TagObservation], None]] = []
        self._backend_mode: str = "simulated" if simulate else "uninitialized"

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
        label_text: str = "PiCar-X Simulated Feed",
    ) -> None:
        """Inject detections/tags in simulation or unit tests."""
        with self._lock:
            if detections is not None:
                self._detections = list(detections)
            if tags is not None:
                self._tags = list(tags)
            self._clean_jpeg = _make_placeholder_jpeg(self.width, self.height, label_text)
            self._annotated_jpeg = self._clean_jpeg
        for tag in tags or []:
            for cb in self._tag_callbacks:
                cb(tag)

    def get_latest_detections(self, max_age_s: float = 2.0) -> List[Detection]:
        now = time.time()
        with self._lock:
            return [d for d in self._detections if (now - d.timestamp) <= max_age_s]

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

    def _init_camera(self) -> None:
        if self.simulate:
            self._backend_mode = "simulated"
            return

        from picamera2 import Picamera2  # type: ignore

        model_file = Path(self.model_path)
        if model_file.is_file():
            try:
                from picamera2.devices.imx500 import IMX500  # type: ignore

                # CRITICAL: IMX500 MUST be created before Picamera2!
                self._imx500 = IMX500(str(model_file))
                intrinsics = self._imx500.network_intrinsics
                if intrinsics and getattr(intrinsics, "labels", None):
                    self._labels = tuple(intrinsics.labels)
                self._picam2 = Picamera2(self._imx500.camera_num)
                config = self._picam2.create_preview_configuration(
                    main={"size": (self.width, self.height), "format": "RGB888"},
                    controls={"FrameRate": self.fps},
                    buffer_count=4,
                )
                self._imx500.show_network_fw_progress_bar()
                self._picam2.configure(config)
                self._picam2.start()
                self._backend_mode = "imx500"
                logger.info("Started Raspberry Pi AI Camera (IMX500) with %s", model_file.name)
                return
            except Exception as exc:
                logger.warning("IMX500 init failed (%s); falling back to plain Picamera2.", exc)
                self._imx500 = None

        self._picam2 = Picamera2()
        config = self._picam2.create_preview_configuration(
            main={"size": (self.width, self.height), "format": "RGB888"},
            controls={"FrameRate": self.fps},
        )
        self._picam2.configure(config)
        self._picam2.start()
        self._backend_mode = "picamera2"
        logger.info("Started standard Picamera2 stream (no IMX500 model loaded).")

    def start(self, start_http: bool = True) -> None:
        if self._running:
            return
        self._running = True
        self._init_apriltag_detector()
        self._init_camera()

        if not self.simulate:
            self._capture_thread = threading.Thread(target=self._capture_loop, name="vision-imx500", daemon=True)
            self._capture_thread.start()

        if start_http:
            self._start_http_server()

    def stop(self) -> None:
        self._running = False
        if self._http_server:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        if self._capture_thread and self._capture_thread.is_alive():
            self._capture_thread.join(timeout=2.0)
        if self._picam2 is not None:
            try:
                self._picam2.stop()
                self._picam2.close()
            except Exception:
                pass
            self._picam2 = None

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

    def _capture_loop(self) -> None:  # pragma: no cover - requires Pi hardware
        import cv2  # type: ignore

        is_yolo = "yolo" in Path(self.model_path).name.lower()
        while self._running and self._picam2 is not None:
            try:
                request = self._picam2.capture_request()
                try:
                    frame_rgb = request.make_array("main")
                    metadata = request.get_metadata()
                finally:
                    request.release()

                frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
                detections: List[Detection] = []
                if self._imx500 is not None:
                    np_outputs = self._imx500.get_outputs(metadata, add_batch=True)
                    if np_outputs is not None:
                        intrinsics = self._imx500.network_intrinsics
                        bbox_order = getattr(intrinsics, "bbox_order", "xy" if is_yolo else "yx")
                        bbox_norm = getattr(intrinsics, "bbox_normalization", is_yolo)
                        in_size = self._imx500.get_input_size()

                        def _conv(coords: Sequence[float]) -> Tuple[int, int, int, int]:
                            scaled = self._imx500.convert_inference_coords(coords, metadata, self._picam2)
                            return (int(scaled.x), int(scaled.y), int(scaled.width), int(scaled.height))

                        detections = parse_imx500_detection_outputs(
                            np_outputs=np_outputs,
                            labels=self._labels,
                            threshold=self.threshold,
                            convert_coords=_conv,
                            bbox_order=bbox_order,
                            bbox_normalization=bbox_norm,
                            input_size=in_size,
                        )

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
                    self._tags = tags

                for tag in tags:
                    for cb in self._tag_callbacks:
                        try:
                            cb(tag)
                        except Exception as exc:
                            logger.debug("Tag callback error: %s", exc)
            except Exception as exc:
                logger.error("Vision capture error: %s", exc)
                time.sleep(0.1)

    def _start_http_server(self) -> None:
        service = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return  # Keep terminal clean

            def do_GET(self) -> None:  # noqa: N802
                path = self.path.split("?")[0]
                if path in ("/mjpg", "/mjpg_annotated"):
                    annotated = path == "/mjpg_annotated"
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
                    except (BrokenPipeError, ConnectionResetError):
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
                            "detections": [d.to_dict() for d in service.get_latest_detections()],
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
