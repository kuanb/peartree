test:
	MPLBACKEND=Agg python -m pytest

performance:
	python -m performance.benchmark tests/fixtures/tiny_gtfs.zip --end 25800

notebook:
	docker-compose build
	mkdir -p ./notebooks
	docker-compose up notebook

docker-clean:
	docker network prune --force
	docker volume prune --force
	docker image prune --force

cprofile:
	pip install snakeviz
	python -m cProfile -o performance/cprof-output.py performance/run_etl.py
	snakeviz performance/cprof-output.py

install-graph-viz:
	apt-get update && \
	apt-get install xdg-utils && \
	apt-get install graphviz && \
	pip install pygraphviz

dist:
	python -m build
	python -m twine check --strict dist/*

.PHONY: test dist performance
