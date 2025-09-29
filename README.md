## Vision-Language ROS 2 on Jetson Orin (Ollama + LLaVA 7B)

This repository demonstrates a full local Vision-Language Model (VLM) pipeline on NVIDIA Jetson Orin Super Nano using Ollama with the LLaVA 7B model, integrated with ROS 2. It provides:

- A camera publisher node that streams frames via GStreamer/OpenCV to `sensor_msgs/Image` on `camera/image_raw`
- Two LLaVA-powered nodes:
  - `cam_chatbot_text_llm.py`: interactive chat grounded in the latest camera frame
  - `live_video_description.py`: periodic scene descriptions overlaid as subtitles and published as text
- Simple, reproducible steps to run LLaVA 7B locally on-device using Ollama


### Why this is interesting
- **On-device VLM**: Completely local inference via Ollama; no cloud dependency
- **ROS 2 native**: Nodes subscribe to live camera topics and return multimodal outputs
- **Jetson-optimized pipeline**: GStreamer + OpenCV capture for efficient camera input on Jetson


## Project Layout

```
src/
  camera_controller/
    src/camera.py                 # Publishes /camera/image_raw at ~30 FPS using GStreamer
  llm_model/
    src/cam_chatbot_text_llm.py   # Text chat grounded with latest camera frame via LLaVA 7B
    src/chatbot_text_llm.py       # Plain text chat streamed via LLaVA 7B (no image)
    src/live_video_description.py # Periodic scene descriptions + overlaid subtitles
```


## Prerequisites

- ROS 2 (Humble or later recommended) with `rclpy`, `sensor_msgs`, `std_msgs`
- Python 3 with `opencv-python`, `cv-bridge` (ROS binding), and GStreamer runtime
- NVIDIA Jetson Orin Super Nano with NVIDIA drivers and CUDA
- Ollama installed and the LLaVA model pulled

### Install ROS 2 (Humble)
Follow the official instructions for Ubuntu 22.04 on Jetson. Ensure workspace overlays are sourced.

```bash
sudo apt update
sudo apt install -y ros-humble-desktop python3-colcon-common-extensions \
  ros-humble-cv-bridge ros-humble-image-transport \
  ros-humble-sensor-msgs ros-humble-std-msgs
```

### Jetson multimedia dependencies
```bash
sudo apt install -y python3-opencv gstreamer1.0-tools gstreamer1.0-plugins-{base,good,bad} \
  v4l-utils
```

### Install Ollama and LLaVA 7B
On Jetson (ARM64), use the official installer or build from source if necessary.

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve &
ollama pull llava:7b
```

Notes:
- Keep `ollama serve` running in the background.
- The code invokes `ollama run llava:7b` via `subprocess`. Ensure the model is available.


## Build the Workspace

This repo is a ROS 2 workspace (`src_llama`). From the workspace root:

```bash
cd /home/admin/src_llama
source /opt/ros/humble/setup.bash
colcon build
source install/setup.bash
```


## Nodes and Topics

- **Node**: `camera_controller/src/camera.py`
  - Publishes: `camera/image_raw` (`sensor_msgs/Image`)
  - Camera pipeline: GStreamer via OpenCV `cv2.VideoCapture`
  - Default device: `/dev/video0` at 640x480 @ 30 FPS

- **Node**: `llm_model/src/cam_chatbot_text_llm.py`
  - Subscribes: `camera/image_raw` (`sensor_msgs/Image`)
  - Behavior: waits for at least one frame, then provides an interactive chat where each prompt is grounded on the latest camera frame
  - Inference: `ollama run llava:7b` with prompt containing `Image: <temp_file.jpg>`

- **Node**: `llm_model/src/live_video_description.py`
  - Subscribes: `camera/image_raw`
  - Publishes: `video_with_subtitles` (`sensor_msgs/Image`), `video_description` (`std_msgs/String`)
  - Behavior: every ~10 seconds, requests a concise scene description from LLaVA for the latest frame, overlays as subtitles, and publishes

- **Node**: `llm_model/src/chatbot_text_llm.py`
  - Behavior: plain text-only chat streamed from LLaVA (no image grounding)


## Running the Demo

Open three terminals, source the workspace in each, and ensure `ollama serve` is running.

1) Start the camera publisher
```bash
source /opt/ros/humble/setup.bash
cd /home/admin/src_llama
source install/setup.bash
ros2 run camera_controller camera.py
```

2) Option A: Interactive camera-grounded chat
```bash
ros2 run llm_model cam_chatbot_text_llm.py
```
Then type prompts in the terminal. The node waits for a fresh frame for each prompt and calls LLaVA 7B.

2) Option B: Live scene description overlay
```bash
ros2 run llm_model live_video_description.py
```
Subscribe to the annotated stream or visualize with RViz/Image tools.

3) Optional: Text-only LLM chat
```bash
ros2 run llm_model chatbot_text_llm.py
```


## Configuration Tips

- Change camera device or resolution in `camera_controller/src/camera.py` by editing the GStreamer pipeline.
- If using CSI cameras or different formats, adapt the GStreamer pipeline accordingly.
- Set `CUDA_VISIBLE_DEVICES` if multiple GPUs are present; nodes default to `0`.
- Ensure `nvidia-smi` works; nodes log GPU presence at startup.


## Performance Notes on Jetson Orin

- LLaVA 7B is large; make sure adequate swap and cooling are configured.
- Prefer INT8/FP16 GPU inference paths provided by Ollama (internally uses GGUF/llama.cpp backends); monitor `tegrastats` and `nvidia-smi`.
- Reduce frame rate or resolution if CPU/GPU bound.
- The nodes save the latest frame to a temporary JPEG file for LLaVA consumption. Use fast storage.


## Troubleshooting

- `ollama: command not found`: re-run the installer and verify `$PATH`. Ensure `ollama serve` is running.
- `model llava:7b not found`: run `ollama pull llava:7b` first.
- No camera frames: verify `/dev/video0`, try `v4l2-ctl --list-devices` and `--list-formats-ext`.
- `cv_bridge` import errors: ensure ROS 2 Python overlays are sourced and `ros-humble-cv-bridge` installed.
- Permission issues on `/dev/video0`: add your user to `video` group or adjust udev rules.


## Technical Deep Dive

- The VLM call pattern is simple and robust: the ROS node writes the latest frame to a temp file and includes its absolute path in the prompt sent to Ollama. LLaVA (via Ollama) parses the `Image:` directive and consumes the file as the visual context.
- Prompt shape for grounded chat (simplified):

```text
Role: <persona/system>
User: <your question>
Image: /tmp/frame_XXXX.jpg
Instruction: Respond concisely like a human.
```

- Scene description uses a periodic loop that updates a `live_description` string, overlays it on the image with OpenCV, and publishes both an annotated image and the raw text.
- Using subprocess with `ollama run` keeps the integration language-agnostic and stable across model updates.


## License

Add a license in `package.xml` and here if you plan to distribute.


## Acknowledgements

- LLaVA model family and community
- Ollama for convenient local model serving
- ROS 2 and Open Robotics


