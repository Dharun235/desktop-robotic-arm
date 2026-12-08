# The ROS side only: ROS 2 Jazzy, MoveIt 2, MuJoCo under ros2_control, the Foxglove bridge
# and arm_node, for arm64 (Apple Silicon under Colima). The models run outside, natively
# (`make chooser`), where they can use the GPU.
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
        ros-jazzy-py-trees-ros \
        ros-jazzy-rmw-cyclonedds-cpp \
        libegl1 libgl1 libgl1-mesa-dri libglib2.0-0 python3-pip \
    && rm -rf /var/lib/apt/lists/*

ENV RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    PIP_BREAK_SYSTEM_PACKAGES=1

COPY ros/requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# The repo is mounted at /ws; a .pth survives the ROS entrypoint resetting PYTHONPATH.
RUN echo /ws/src > /usr/local/lib/python3.12/dist-packages/desktop_arm.pth \
    && echo "source /opt/ros/jazzy/setup.bash" >> /root/.bashrc
WORKDIR /ws
