#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import cv2
from cv_bridge import CvBridge

class CameraPublisher(Node):
    def __init__(self):
        super().__init__('camera_publisher')
        # Publisher for raw image stream
        self.publisher_ = self.create_publisher(Image, 'camera/image_raw', 10)
        # Timer to publish frames at approximately 30 Hz
        self.timer = self.create_timer(0.033, self.timer_callback)
        self.bridge = CvBridge()

        # GStreamer pipeline string (MJPEG example)
        gst_pipeline = (
            "v4l2src device=/dev/video0 ! "
            "image/jpeg, width=640, height=480, framerate=30/1 ! "
            "jpegdec ! "
            "videoconvert ! "
            "appsink"
        )


        # Open the video stream using OpenCV with GStreamer
        self.cap = cv2.VideoCapture(gst_pipeline, cv2.CAP_GSTREAMER)


        if not self.cap.isOpened():
            self.get_logger().error("Failed to open camera using GStreamer pipeline.")
            rclpy.shutdown()
        else:
            self.get_logger().info("Camera stream successfully opened.")
    
    def timer_callback(self):
        ret, frame = self.cap.read()
        if not ret:
            self.get_logger().warning("Failed to capture frame from camera.")
            return

        # Convert the OpenCV image to a ROS Image message
        img_msg = self.bridge.cv2_to_imgmsg(frame, encoding='bgr8')
        img_msg.header.stamp = self.get_clock().now().to_msg()
        img_msg.header.frame_id = "camera_frame"
        self.publisher_.publish(img_msg)
        self.get_logger().debug("Published image frame.")
    
    def destroy_node(self):
        if self.cap.isOpened():
            self.cap.release()
        super().destroy_node()

def main(args=None):
    rclpy.init(args=args)
    node = CameraPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Camera publisher node interrupted.")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()
