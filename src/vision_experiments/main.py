import time

from ntcore import NetworkTableInstance
from picamera2 import Picamera2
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

frame = picam2.capture_array()
print(f"Frame shape: {frame.shape}\nFrame type: {frame.dtype}")
time.sleep(30)
