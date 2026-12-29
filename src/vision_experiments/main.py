import time

from ntcore import NetworkTableInstance
from picamera2 import Picamera2
from robotpy_apriltag import AprilTagDetector, AprilTagPoseEstimator
from wpimath.geometry import Pose3d

inst = NetworkTableInstance.getDefault()
inst.startServer()
tag_poses_pub = inst.getStructArrayTopic("/Vision/TagPoses", Pose3d).publish()
tag_poses_pub.set([Pose3d()])

picam2 = Picamera2()
picam2.configure(
    picam2.create_video_configuration(main={"size": (640, 480), "format": "YUV420"})
)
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

frame = picam2.capture_array()
print(f"Frame shape: {frame.shape}\nFrame type: {frame.dtype}")
time.sleep(30)
