FROM python:3.13-slim

WORKDIR /code
COPY pyproject.toml README.rst LICENSE ./
COPY peartree ./peartree
RUN python -m pip install --no-cache-dir '.[notebooks,plot]'
