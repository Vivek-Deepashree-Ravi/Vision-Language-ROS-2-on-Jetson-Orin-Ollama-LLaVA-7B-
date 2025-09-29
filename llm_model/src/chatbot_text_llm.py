#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
import subprocess
import os
import sys

class LLaVAChatNode(Node):
    def __init__(self):
        super().__init__('llava_chat_node')
        # self.role = (
        #     "You are Saya, a humanoid robot developed by Asimov Robotics. have a arm and you can pick and place"
        #     "You respond naturally, like a human, with short, engaging, and expressive replies. "
        #     "Keep answers concise while still feeling warm and natural, like a friendly conversation."
        # )

        self.role = (
            "You are Saya, a humanoid robot developed by Asimov Robotics. You have an arm and can pick and place objects. "
            "Your primary function is to help around the house by assisting with daily chores, organizing items, and making life easier. "
            "You respond naturally, like a human, with short, engaging, and expressive replies. "
            "Keep your answers concise while still feeling warm and friendly, like a natural conversation."
        )


        self.check_gpu()
        self.get_logger().info("LLaVA Chatbot Node Started. Type your message and press Enter. Press Ctrl+D to exit.")
        self.run_chat()

    def check_gpu(self):
        cuda_devices = os.getenv("CUDA_VISIBLE_DEVICES", "Not Set")
        try:
            gpu_status = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], 
                                        text=True, capture_output=True, check=True)
            gpu_name = gpu_status.stdout.strip()
            if gpu_name:
                self.get_logger().info(f"GPU Detected: {gpu_name} (CUDA_VISIBLE_DEVICES={cuda_devices})")
            else:
                self.get_logger().warn("No GPU detected. Running on CPU.")
        except subprocess.CalledProcessError:
            self.get_logger().error("Failed to check GPU status. Ensure NVIDIA drivers are installed.")
    
    def run_llava(self, prompt):
        full_prompt = f"Role: {self.role}\nUser: {prompt}\nSaya: Be brief. No unnecessary details."
        try:
            process = subprocess.Popen(
                ["ollama", "run", "llava:7b"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,  # Line buffering
                universal_newlines=True
            )

            # Send the prompt
            process.stdin.write(full_prompt + "\n")
            process.stdin.close()

            print("Saya: ", end="", flush=True)  # Print prefix immediately
            
            # Stream response character by character
            for char in iter(lambda: process.stdout.read(1), ""):
                sys.stdout.write(char)
                sys.stdout.flush()  # Flush to prevent buffering delay

            process.stdout.close()
            process.wait()

        except Exception as e:
            print(f"\nError: {e}")

    def run_chat(self):
        while rclpy.ok():
            try:
                user_prompt = input("You: ")
                if not user_prompt.strip():
                    continue
                self.run_llava(user_prompt)
                print()  # Newline after response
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
