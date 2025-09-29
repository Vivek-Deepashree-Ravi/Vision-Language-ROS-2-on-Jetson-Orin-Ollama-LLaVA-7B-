#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from std_msgs.msg import String
import cv2
from cv_bridge import CvBridge
import tempfile
import threading
import time
import subprocess
import os

class LLaVASceneDescriberNode(Node):
    def __init__(self):
        super().__init__('llava_scene_describer_node')
        self.bridge = CvBridge()
        self.latest_image_path = None    # Latest image file path
        self.image_received = False      # Flag indicating a new image has been received
        self.live_description = "Waiting for scene description..."

        # Subscribe to the raw camera topic.
        self.image_sub = self.create_subscription(
            Image,
            "camera/image_raw",
            self.image_callback,
            10
        )

        # Publisher for the annotated image (with overlaid scene description).
        self.annotated_image_pub = self.create_publisher(Image, "video_with_subtitles", 10)
        # Optional: Publisher for the raw description text.
        self.description_pub = self.create_publisher(String, "video_description", 10)

        # Start a thread to update the live description using LLaVA.
        self.description_thread = threading.Thread(target=self.update_scene_description, daemon=True)
        self.description_thread.start()

        self.get_logger().info("LLaVA Scene Describer Node Started. Waiting for camera frames...")

    def image_callback(self, msg):
        """
        Processes incoming camera frames:
          - Converts to an OpenCV image.
          - Writes to a temporary file (so the model can access the latest frame).
          - Annotates the image with the current live description.
          - Publishes the annotated image.
        """
        try:
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
            # Save the image to a temporary file so it can be accessed by LLaVA.
            temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            cv2.imwrite(temp_file.name, cv_image)
            self.latest_image_path = temp_file.name
            self.image_received = True  # Mark that a new image is available

            # Annotate the image with the latest scene description.
            annotated_image = self.annotate_image(cv_image.copy(), self.live_description)
            annotated_msg = self.bridge.cv2_to_imgmsg(annotated_image, encoding="bgr8")
            self.annotated_image_pub.publish(annotated_msg)
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")

    def annotate_image(self, image, text):
        """
        Overlays the provided text as subtitles onto the bottom of the image.
        """
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 1
        thickness = 2
        text_color = (255, 255, 255)   # White text
        bg_color = (0, 0, 0)           # Black background

        # Get the text size.
        (text_width, text_height), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        # Calculate position: center the text horizontally and position near the bottom.
        x = int((image.shape[1] - text_width) / 2)
        y = image.shape[0] - 10

        # Draw a rectangle as background for readability.
        cv2.rectangle(image, (x - 5, y - text_height - 5),
                      (x + text_width + 5, y + 5), bg_color, -1)
        # Put the text on top of the rectangle.
        cv2.putText(image, text, (x, y), font, font_scale, text_color, thickness, cv2.LINE_AA)
        return image

    def update_scene_description(self):
        """
        This function runs in a separate thread.
        Every few seconds (e.g. 10 seconds) it calls the LLaVA model with the latest image and a prompt
        to "Describe the scene in the live video" and then updates the live_description.
        """
        while rclpy.ok():
            if self.image_received and self.latest_image_path is not None:
                # Build the prompt for LLaVA.
                prompt = (
                    "Role: You are a detailed scene describer. "
                    "Describe the scene in the live video frame briefly and accurately. "
                    f"Image: {self.latest_image_path}\n"
                    "Instruction: Provide a concise scene description."
                )
                description = self.run_llava(prompt)
                if description:
                    self.live_description = description
                    # Optionally publish the description as a String message.
                    desc_msg = String()
                    desc_msg.data = self.live_description
                    self.description_pub.publish(desc_msg)
                    self.get_logger().info(f"Scene description updated: {self.live_description}")
            # Update every 10 seconds (adjust as needed).
            time.sleep(10)

    def run_llava(self, prompt):
        """
        Calls LLaVA using subprocess to generate a description from the provided prompt.
        Adjust the command and parameters as needed for your system.
        """
        try:
            result = subprocess.run(
                ["ollama", "run", "llava:7b"],
                input=prompt,
                text=True,
                capture_output=True,
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            self.get_logger().error(f"LLaVA error: {e.stderr}")
            return "Scene description error"

def main():
    # Set CUDA_VISIBLE_DEVICES if needed.
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    rclpy.init()
    node = LLaVASceneDescriberNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.get_logger().info("Shutting down LLaVA Scene Describer Node...")
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == "__main__":
    main()
