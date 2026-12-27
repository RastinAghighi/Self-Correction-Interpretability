# FALLBACK image for TV-1 (TV-1-P6; DE4, DE5, FR4). NEVER BUILT, NEVER PUBLISHED. An existing image that passes `tv.py check-environment
# --inspect-machine` unchanged is preferred, and then this file is not needed. Building and publishing each need their own authorization.
#
#     docker build --platform linux/amd64 --build-arg BASE=ubuntu:24.04@sha256:<digest that was looked up> -f containers/tv1-h200/Dockerfile constraints
#
# BASE has no default: without the digest that somebody looked up, the build stops. The digest of the built image is the one that the
# registry states after a push; it belongs into provisioned.json and is never written down in advance.
# The build context is constraints/ alone, so no model file, accounting history, output or credential can enter a layer. The repository is a
# clean checkout of the reviewed commit on the volume.
ARG BASE
FROM ${BASE}
RUN . /etc/os-release && test "$ID $VERSION_ID" = "ubuntu 24.04" && test "$(uname -m)" = x86_64
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git python3.12 python3.12-venv && rm -rf /var/lib/apt/lists/*
COPY tv1-h200.txt models-test.lock.txt /opt/tv1/
RUN python3.12 -m venv /opt/venv && /opt/venv/bin/python -m pip install --no-cache-dir --only-binary :all: -r /opt/tv1/tv1-h200.txt \
 && /opt/venv/bin/python -c "import torch; assert (torch.__version__, torch.version.cuda) == ('2.14.0+cu130', '13.0')"
ENV PATH=/opt/venv/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
