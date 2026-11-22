.PHONY: sim test fetch-resources

sim:
	python demo.py --cell b2 --camera

test:
	python -m unittest discover -s tests -v

fetch-resources:
	bash scripts/fetch_resources.sh
