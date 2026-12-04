# qwengine runtime image: Python + the exact packages of the validated venv. The engine code is NOT baked in:
# compose mounts the repo read-only at /app, so code changes need a container restart, not a rebuild.
# Build (context = this directory, ~6 GB of wheels downloaded once), from the repo root:
#   docker build -t qwengine:local -f deploy/Dockerfile deploy
# CPU smoke test (no GPU): docker run --rm -v "$PWD:/app:ro" qwengine:local python -c "import server"
# Weights, the disk prefix cache and the JIT caches are mounted by compose, never copied in.
# No CUDA base image: the torch cu132 wheels bring the CUDA runtime (cuda-toolkit, nvidia-* in requirements.lock) and
# libcuda comes from the NVIDIA container runtime. Base pinned to the venv's interpreter (CPython 3.12.16) by digest.
FROM python:3.12.16-slim-bookworm@sha256:935c3c5b12357a7e10caa9c1e6ca5692344d97cf229832ef584be2cec9fc03df

# requirements.lock = `uv pip freeze` of the venv minus test/oracle-only packages. Regenerate it whenever the venv
# changes, then rebuild.
COPY requirements.lock /tmp/requirements.lock
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cu132 -r /tmp/requirements.lock \
 && rm /tmp/requirements.lock \
 && python -c "import torch, triton, xgrammar, tiktoken, PIL, fastapi, uvicorn; \
assert torch.__version__ == '2.15.0+cu132' and triton.__version__ == '3.9.0' and tiktoken.__version__ == '0.14.0'"

# Triton compiles small C launchers at first use and needs `cc`. No apt gcc: ziglang (in the lock) stands in as
# cc/c++, the same toolchain the host venv uses. python images ship Python.h, which the launchers include.
RUN for t in cc gcc; do printf '#!/bin/sh\nexec python -m ziglang cc "$@"\n' > /usr/local/bin/$t; done \
 && for t in c++ g++; do printf '#!/bin/sh\nexec python -m ziglang c++ "$@"\n' > /usr/local/bin/$t; done \
 && chmod +x /usr/local/bin/cc /usr/local/bin/gcc /usr/local/bin/c++ /usr/local/bin/g++

ENV CC=/usr/local/bin/cc CXX=/usr/local/bin/c++ PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app
EXPOSE 30000
CMD ["python", "server.py"]
