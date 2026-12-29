import io
import logging
import socketserver
from http import server
from threading import Condition, Thread
from typing import override

import cv2
from ntcore import NetworkTableInstance
from picamera2 import Picamera2  # pyright: ignore[reportMissingImports]
from robotpy_apriltag import AprilTagDetector, AprilTagPoseEstimator
from wpimath.geometry import Pose3d, Rotation3d, Translation3d

PAGE = """\
<html>
<head>
<title>Stream 📸</title>
</head>
<body>
<h1>RPi Camera Stream 📸</h1>
<img src="stream.mjpg" width="640" height="480" />
</body>
</html>
"""

logger = logging.getLogger(__name__)


class StreamingOutput(io.BufferedIOBase):
    def __init__(self) -> None:
        self.frame: bytes | None = None
        self.condition = Condition()

    @override
    def write(self, buf) -> int:
        frame_bytes = bytes(buf)
        with self.condition:
            self.frame = frame_bytes
            self.condition.notify_all()
        return len(frame_bytes)


class StreamingHandler(server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path == "/":
            self.send_response(301)
            self.send_header("Location", "/index.html")
            self.end_headers()

        elif self.path == "/index.html":
            content = PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            _ = self.wfile.write(content)

        elif self.path == "/stream.mjpg":
            self.send_response(200)
            self.send_header("Age", "0")
            self.send_header("Cache-Control", "no-cache, private")
            self.send_header("Pragma", "no-cache")
            self.send_header(
                "Content-Type", "multipart/x-mixed-replace; boundary=FRAME"
            )
            self.end_headers()

            try:
                while True:
                    with output.condition:
                        output.condition.wait()
                        frame = output.frame
                    if frame is None:
                        continue
                    self.wfile.write(b"--FRAME\r\n")
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Content-Length", str(len(frame)))
                    self.end_headers()
                    self.wfile.write(frame)
                    self.wfile.write(b"\r\n")

            except OSError as e:
                logger.warning(
                    "Removed streaming client %s: %s", self.client_address, str(e)
                )

        else:
            self.send_error(404)
            self.end_headers()


class StreamingServer(socketserver.ThreadingMixIn, server.HTTPServer):
    allow_reuse_address = True
    daemon_threads = True


inst = NetworkTableInstance.getDefault()
inst.startServer()
tag_poses_pub = inst.getStructArrayTopic("/Vision/TagPoses", Pose3d).publish()
tag_poses_pub.set([Pose3d()])

address = ("", 8000)
httpd = StreamingServer(address, StreamingHandler)
Thread(target=httpd.serve_forever, daemon=True).start()

picam2 = Picamera2()
picam2.configure(
    picam2.create_video_configuration(main={"size": (640, 480), "format": "YUV420"})
)
output = StreamingOutput()
picam2.start()
picam2.set_controls({"AfMode": 0, "LensPosition": 0.0})

detector = AprilTagDetector()
detector.addFamily("tag36h11")

tag_size = 0.1651
# camera intrinsic parameters with uncalibrated magic numbers
# focal lengths
fx = 550.0
fy = 550.0
# principal point
cx = 320.0
cy = 240.0
config = AprilTagPoseEstimator.Config(tag_size, fx, fy, cx, cy)
detector_config = detector.getConfig()
detector_config.quadDecimate = 2.0
detector.setConfig(detector_config)
estimator = AprilTagPoseEstimator(config)

try:
    while True:
        frame = picam2.capture_array()
        gray = frame[:480, :]
        display = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        detections = detector.detect(gray)
        tag_poses = []
        for detection in detections:
            if detection.getDecisionMargin() < 35:
                continue
            transform = estimator.estimate(detection)
            t = transform.translation()
            tag_poses.append(Pose3d(Translation3d(t.Z(), -t.X(), -t.Y()), Rotation3d()))

            corners = []
            for i in range(4):
                corner = detection.getCorner(i)
                corners.append((int(corner.x), int(corner.y)))

            for i in range(4):
                point1 = corners[i]
                point2 = corners[(i + 1) % 4]
                cv2.line(display, point1, point2, (0, 255, 0), 2)

            center = detection.getCenter()
            center_point = (int(center.x), int(center.y))
            cv2.putText(
                display,
                f"ID: {detection.getId()}",
                center_point,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2,
            )

        tag_poses_pub.set(tag_poses)
        ok, jpeg = cv2.imencode(".jpg", display)
        if ok:
            output.write(jpeg.tobytes())
finally:
    picam2.stop()
    httpd.shutdown()
