"""ament_python install for the desktop_arm_ros nodes."""

from glob import glob

from setuptools import setup

PACKAGE = "desktop_arm_ros"

setup(
    name=PACKAGE,
    version="0.1.0",
    packages=[PACKAGE],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{PACKAGE}"]),
        (f"share/{PACKAGE}", ["package.xml"]),
        (f"share/{PACKAGE}/launch", glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    description="ROS 2 nodes wrapping the desktop_arm MuJoCo simulation",
    license="Apache-2.0",
    entry_points={
        "console_scripts": [
            "sim_node = desktop_arm_ros.sim_node:main",
            "say = desktop_arm_ros.say:main",
        ],
    },
)
