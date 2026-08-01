# Pre-built sandbox image: common libraries baked in so generated scripts
# never need runtime pip installs (which fail anyway, since the sandbox
# runs with network disabled by default).
#
# Build once:
#   docker build -t coding-agent-sandbox:latest .
#
# Rebuild whenever you want to add a package to this list.

FROM python:3.11-slim

RUN pip install --no-cache-dir \
    matplotlib \
    numpy \
    pandas \
    requests \
    beautifulsoup4 \
    pillow \
    openpyxl

WORKDIR /workspace