.PHONY: image chooser sim test lint fetch-resources

IMAGE = desktop-arm-ros:jazzy
PYTHON ?= .venv/bin/python
SCENE ?= tabletop

image:
	docker build -t $(IMAGE) -f ros/Dockerfile .

chooser:
	$(PYTHON) -m desktop_arm.chooser

sim:
	docker run --rm -v "$(CURDIR)":/ws -p 8765:8765 $(IMAGE) \
		bash -lc "ros2 launch /ws/ros/sim.launch.py scene:=$(SCENE)"

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(PYTHON) -m ruff check .

fetch-resources:
	bash scripts/fetch_resources.sh
