# Dev container: Python 3.13, git, uv, and a baked post-create helper (no inline shell in devcontainer.json).
FROM mcr.microsoft.com/devcontainers/python:3.13-bookworm

USER root
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        python3-tk \
        sudo \
        xvfb \
    && rm -rf /var/lib/apt/lists/*

# Root-owned so it stays executable after Dev Containers remaps vscode UID on Linux bind mounts.
COPY --chmod=755 .devcontainer/postCreateCommand.sh /usr/local/bin/frameflow-post-create

USER vscode
ENV UV_TOOL_BIN_DIR=/home/vscode/.local/bin
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/home/vscode/.local/bin:${PATH}"

WORKDIR /workspace
