# FALLBACK image for TV-1 (TV-1-P6; DE4, DE5, FR4; TV-1-P7). NEVER BUILT, NEVER PUBLISHED. An existing image that passes `tv.py check-environment
# --inspect-machine` unchanged is preferred, and then this file is not needed. Building and publishing each need their own authorization.
#
# It is built by .github/workflows/tv1-image.yml through build_image.py, which takes BASE from base_image.json and copies the four other inputs
# into a new directory. That directory is the whole build context, so no model file, accounting history, output or credential can enter a layer.
# BASE has no default: without a digest that somebody reviewed, the build stops. The digest of the built image is the one that the registry
# states after a push; it belongs into provisioned.json and is never written down in advance.
# The repository is not in the image: it is a clean checkout of the reviewed commit on the volume.
ARG BASE
FROM ${BASE}
ARG BASE
RUN printf '%s' "$BASE" | grep -Eqx 'docker\.io/library/ubuntu:24\.04@sha256:[0-9a-f]{64}'
RUN . /etc/os-release && test "$ID $VERSION_ID" = "ubuntu 24.04" && test "$(uname -m)" = x86_64
# The package of the SSH daemon makes host keys when it is installed. They are deleted in the same layer; each container makes its own.
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends ca-certificates git openssh-server python3.12 python3.12-venv \
 && rm -rf /var/lib/apt/lists/* /etc/ssh/ssh_host_*
COPY tv1-h200.txt models-test.lock.txt /opt/tv1/
RUN python3.12 -m venv /opt/venv && /opt/venv/bin/python -m pip install --no-cache-dir --only-binary :all: -r /opt/tv1/tv1-h200.txt \
 && /opt/venv/bin/python -c "import torch; assert (torch.__version__, torch.version.cuda) == ('2.14.0+cu130', '13.0')"
# Last, so that a change of the access does not repeat the large layer.
RUN --mount=type=bind,target=/context install -m 0644 /context/start_ssh.py /context/sshd_config /opt/tv1/
ENV PATH=/opt/venv/bin:$PATH HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
WORKDIR /workspace
EXPOSE 22
# It starts the SSH daemon and nothing else. Any other command given to `docker run` replaces it.
CMD ["/usr/bin/python3.12", "-I", "/opt/tv1/start_ssh.py"]
