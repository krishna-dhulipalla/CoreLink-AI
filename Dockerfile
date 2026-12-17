FROM ghcr.io/astral-sh/uv:python3.13-bookworm

# Add the agent user early to keep it consistent
RUN adduser --disabled-password --gecos "" agent

# Set production environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/home/agent/src

USER agent
WORKDIR /home/agent

# Install third-party dependencies first for better caching.
# Do not install the local project yet, because setuptools expects `src/`
# to exist when building the package.
COPY --chown=agent:agent pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/home/agent/.cache/uv,uid=1000 \
    uv sync --locked --no-dev --no-install-project

# Copy source code
COPY --chown=agent:agent src src

# Install the local project after source is present.
# Use a non-editable install for container builds so setuptools does not try
# to write egg-info back into the source tree.
RUN --mount=type=cache,target=/home/agent/.cache/uv,uid=1000 \
    uv sync --locked --no-dev --no-editable

# Production entrypoint
ENTRYPOINT ["/home/agent/.venv/bin/python", "-m", "engine.a2a.server"]
CMD ["--host", "0.0.0.0", "--port", "9009"]

EXPOSE 9009
