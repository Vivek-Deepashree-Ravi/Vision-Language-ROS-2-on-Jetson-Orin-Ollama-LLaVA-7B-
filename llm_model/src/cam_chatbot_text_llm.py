#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
import subprocess
import os
import cv2
from cv_bridge import CvBridge
import tempfile

class LLaVAChatNode(Node):
    def __init__(self):
        super().__init__('llava_chat_node')
        # Define role with clear instruction for short and crispy, human-like responses.   
        self.role = (
            "You are Saya, a humanoid robot developed by Asimov Robotics. You have an arm and can pick and place objects. "
            "Your primary function is to help around the house by assisting with daily chores, organizing items, and making life easier. "
            "You respond naturally, like a human, with short, engaging, and expressive replies. "
            "Keep your answers concise while still feeling warm and friendly, like a natural conversation."
        )
        self.bridge = CvBridge()
        self.latest_image_path = None  # Latest image file path
        self.image_received = False    # Flag to indicate if an image has been received

        # Subscribe to the camera topic
        self.subscription = self.create_subscription(
            Image,
            'camera/image_raw',
            self.image_callback,
            10
        )

        self.check_gpu()

        self.get_logger().info("LLaVA Multimodal Chatbot Node Started. Waiting for the first image...")

        # Wait until the first image is received before starting chat
        while not self.image_received and rclpy.ok():
            self.get_logger().warn("Waiting for the first camera frame...")
            rclpy.spin_once(self, timeout_sec=1.0)
        self.get_logger().info("First image received. Chatbot is ready.")

        self.run_chat()

    def check_gpu(self):
        cuda_devices = os.getenv("CUDA_VISIBLE_DEVICES", "Not Set")
        try:
            gpu_status = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                text=True, capture_output=True, check=True
            )
            gpu_name = gpu_status.stdout.strip()
            if gpu_name:
                self.get_logger().info(f"GPU Detected: {gpu_name} (CUDA_VISIBLE_DEVICES={cuda_devices})")
            else:
                self.get_logger().warn("No GPU detected. Running on CPU.")
        except subprocess.CalledProcessError:
            self.get_logger().error("Failed to check GPU status. Ensure NVIDIA drivers are installed.")

    def image_callback(self, msg):
        """Process incoming camera frames."""
        try:
            # Convert ROS2 Image message to an OpenCV image
            cv_image = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
            
            # Save the latest image as a temporary file
            temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
            cv2.imwrite(temp_file.name, cv_image)
            self.latest_image_path = temp_file.name
            self.image_received = True  # Mark that an image has been received

            self.get_logger().info(f"Received new image. Saved to {self.latest_image_path}")
        except Exception as e:
            self.get_logger().error(f"Error processing image: {e}")

    def run_llava(self, prompt):
        if not self.image_received:
            return "No image received yet. Please wait for a camera frame."

        # Build the prompt with role, user query, image path, and an instruction for short, human-like output.
        full_prompt = (
            f"Role: {self.role}\n"
            f"User: {prompt}\n"
            f"Image: {self.latest_image_path}\n"
            "Instruction: Respond like a human with a brief and direct answer."
        )
        try:
            result = subprocess.run(
                ["ollama", "run", "llava:7b"],
                input=full_prompt,
                text=True,
                capture_output=True,
                check=True
            )
            return result.stdout.strip()
        except subprocess.CalledProcessError as e:
            return f"Error: {e.stderr}"

    def run_chat(self):
        while rclpy.ok():
            try:
                user_prompt = input("You: ")
                if not user_prompt.strip():
                    continue

                # --- ADDED SNIPPET START ---
                # For every new user input, wait for a new camera frame to be received.
                self.image_received = False
                self.get_logger().info("Waiting for new image for current prompt...")
                while not self.image_received and rclpy.ok():
                    rclpy.spin_once(self, timeout_sec=1.0)
                # --- ADDED SNIPPET END ---

                response = self.run_llava(user_prompt)
                print("LLaVA:", response)
            except EOFError:
                print("\nExiting chat...")
                break
            except KeyboardInterrupt:
                print("\nInterrupted. Type a new prompt or press Ctrl+D to exit.")
                continue

def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    rclpy.init()
    node = LLaVAChatNode()
    node.destroy_node()
    rclpy.shutdown()

if __name__ == "__main__":
    main()
 