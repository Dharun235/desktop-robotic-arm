.PHONY: image sim test lint fetch-resources

IMAGE = desktop-arm-ros:jazzy
RUN = docker run --rm -v "$(CURDIR)":/ws -v "$(HOME)/.cache/huggingface":/root/.cache/huggingface
SCENE ?= tabletop

image:
	docker build -t $(IMAGE) -f ros/Dockerfile .

sim:
	$(RUN) -p 8765:8765 $(IMAGE) bash -lc "ros2 launch /ws/ros/sim.launch.py scene:=$(SCENE)"

test:
	$(RUN) $(IMAGE) python3 -m unittest discover -s tests -v

lint:
	ruff check .

fetch-resources:
	bash scripts/fetch_resources.sh
