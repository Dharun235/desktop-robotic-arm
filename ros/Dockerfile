# Everything runs here: ROS 2 Jazzy, MoveIt 2, MuJoCo under ros2_control, the Foxglove
# bridge and our perception, for arm64 (Apple Silicon under Colima).
# The official moveit/moveit2:jazzy images are amd64 only (Docker Hub, 2026-12-07), so the
# ROS parts come from the ROS apt repository.
#
#   docker build -t desktop-arm-ros:jazzy -f ros/Dockerfile .
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        ros-jazzy-moveit \
        ros-jazzy-moveit-py \
        ros-jazzy-pick-ik \
        ros-jazzy-mujoco-ros2-control \
        ros-jazzy-ros2-controllers \
        ros-jazzy-foxglove-bridge \
        ros-jazzy-rmw-cyclonedds-cpp \
        libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 python3-pip \
    && rm -rf /var/lib/apt/lists/*

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PIP_BREAK_SYSTEM_PACKAGES=1

# CPU build of torch: PyPI's aarch64 torch pulls CUDA libraries a Mac cannot use.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt "numpy<2" \
    && pip uninstall -y opencv-python 2>/dev/null; pip install --no-cache-dir --force-reinstall \
       --no-deps "opencv-python-headless>=4.9,<5"

# The repo is mounted at /ws; a .pth survives the ROS entrypoint resetting PYTHONPATH.
RUN echo /ws/src > /usr/local/lib/python3.12/dist-packages/desktop_arm.pth \
    && echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc
WORKDIR /ws
