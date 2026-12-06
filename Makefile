.PHONY: lint test sim chess grippers tabletop fetch-resources ros-up ros-sim

lint:
	ruff check .

test:
	python -m unittest discover -s tests -v

sim:
	python -m desktop_arm.block_demo --cell b2 --camera

chess:
	python -m desktop_arm.chess_sim --move e2e4

grippers:
	python -m desktop_arm.grippers

tabletop:
	python -m desktop_arm.tabletop

fetch-resources:
	bash scripts/fetch_resources.sh

ros-up:
	scripts/ros up

ros-sim:
	scripts/ros sim
