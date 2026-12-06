# ROS 2 Jazzy + MuJoCo (headless OSMesa rendering) for the desktop arm sim node.
FROM ros:jazzy-ros-base

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip python3-numpy python3-opengl libosmesa6 \
    && rm -rf /var/lib/apt/lists/*
RUN pip3 install --no-cache-dir --break-system-packages "mujoco>=3.3,<4" \
    && pip3 install --no-cache-dir --break-system-packages torch \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --no-cache-dir --break-system-packages "gliner2>=2.2,<3"

ENV MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa PYTHONPATH=/workspace/src
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo '[ -f /workspace/ros2_ws/install/setup.bash ] && source /workspace/ros2_ws/install/setup.bash' >> /root/.bashrc
WORKDIR /workspace/ros2_ws
