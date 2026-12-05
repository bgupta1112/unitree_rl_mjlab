# Training image for unitree_rl_mjlab on an RTX 5060 (Blackwell, sm_120).
# Every line is explained in docs/SETUP.md, step 4.

FROM nvidia/cuda:12.8.1-base-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        software-properties-common gpg-agent \
    && add-apt-repository -y ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
        python3.11 python3.11-venv python3.11-dev \
        build-essential git ffmpeg tmux \
        libegl1 libgl1 libglvnd0 libosmesa6 \
        libyaml-cpp-dev libboost-all-dev libeigen3-dev libspdlog-dev libfmt-dev \
    && rm -rf /var/lib/apt/lists/*

RUN git config --system --add safe.directory /workspace

RUN python3.11 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

RUN pip install --upgrade pip==25.3

RUN pip install torch==2.9.1 torchvision==0.24.1 \
        --index-url https://download.pytorch.org/whl/cu128

WORKDIR /workspace
COPY setup.py pyproject.toml MANIFEST.in ./
COPY requirements ./requirements
RUN mkdir -p src && touch src/__init__.py \
    && pip install -e . --config-settings editable_mode=compat \
    && pip check

ARG UID=1000
ARG GID=1000
RUN groupadd -g ${GID} dev && useradd -m -u ${UID} -g ${GID} -s /bin/bash dev \
    && mkdir -p /home/dev/.cache && chown -R dev:dev /home/dev /workspace
USER dev

CMD ["sleep", "infinity"]
