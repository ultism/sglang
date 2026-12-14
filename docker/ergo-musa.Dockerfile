# syntax=docker/dockerfile:1.7

# Ergo MUSA runtime image.  The base image already contains the MUSA 5.2,
# torch/torch_musa and AOT kernel stack; this layer adds the Ergo source and
# builds the two TORCH_LIBRARY extensions used by the integration.
#
# Build from a clean checkout:
#   docker build -f docker/ergo-musa.Dockerfile \
#     --build-arg ERGO_BUILD_COMMIT="$(git rev-parse HEAD)" \
#     -t <registry>/sglang-musa:ergo-<commit>-musa52-py312-torch2.13 .

ARG BASE_IMAGE=172.31.0.140:8080/library/sglang-musa:main-507aad966b38-musa52-py312-torch2.13
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

WORKDIR /workspace/sglang
# Copy only the source trees needed at runtime.  Keeping the staged runtime
# assets out of this COPY avoids a duplicate 876 MiB MTSHMEM layer.
COPY python ./python
COPY tools ./tools

# Runtime assets that are not stored in git.  Prepare them in the build
# context before building:
#   cp -a /home/ubuntu/mtshmem325 <context>/mtshmem
#   cp /usr/lib/libmtml.so <context>/libmtml.bin
# The EPLB map is a small deployment artifact and is kept in tools/ergo.
COPY mtshmem /usr/local/mtshmem/lib
COPY libmtml.bin /usr/local/lib/libmtml.so
COPY tools/ergo/eplb_map17_sglang.json /opt/ergo/eplb_map17_sglang.json

ENV TORCH_MUSA_ARCH_LIST=31 \
    MATE_MUSA_ARCH_LIST=3.1 \
    NVSHMEM_PREFIX=/usr/local/mtshmem

RUN cd python/sglang/kernels/csrc/ergo_musa \
    && bash build.sh \
    && cd ../lplb_musa \
    && bash build.sh \
    && rm -rf /workspace/sglang/python/sglang/kernels/csrc/ergo_musa/build \
              /workspace/sglang/python/sglang/kernels/csrc/lplb_musa/build \
    && test -n "$(find /workspace/sglang/python/sglang/kernels \
        -maxdepth 1 -name 'sglang_ergo_musa_ops.cpython-*.so' -print -quit)" \
    && test -n "$(find /workspace/sglang/python/sglang/kernels \
        -maxdepth 1 -name 'sglang_lplb_musa_ops.cpython-*.so' -print -quit)"

# Use distinct ARG names: the base image already exports SGLANG_BUILD_*
# as ENV values, and an inherited ENV takes precedence over a same-name ARG.
ARG ERGO_BUILD_COMMIT=unknown
ARG ERGO_BUILD_URL=
ARG ERGO_IMAGE_TAG=local/sglang-musa:ergo
ENV SGLANG_BUILD_COMMIT=${ERGO_BUILD_COMMIT} \
    SGLANG_BUILD_URL=${ERGO_BUILD_URL} \
    SGLANG_IMAGE_TAG=${ERGO_IMAGE_TAG}
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="${ERGO_BUILD_COMMIT}" \
      org.opencontainers.image.version="${ERGO_IMAGE_TAG}" \
      org.opencontainers.image.url="${ERGO_BUILD_URL}" \
      ai.sglang.build.commit="${ERGO_BUILD_COMMIT}" \
      ai.sglang.build.url="${ERGO_BUILD_URL}" \
      ai.sglang.image.tag="${ERGO_IMAGE_TAG}"

CMD ["/bin/bash"]