# syntax=docker/dockerfile:1.7

# Ergo MUSA runtime image.  The base image already contains the MUSA 5.2,
# torch/torch_musa and AOT kernel stack; this layer adds the Ergo source and
# builds the two TORCH_LIBRARY extensions used by the integration.
#
# Build from a clean checkout:
#   docker build -f docker/ergo-musa.Dockerfile \
#     --build-arg SGLANG_BUILD_COMMIT="$(git rev-parse HEAD)" \
#     -t <registry>/sglang-musa:ergo-<commit>-musa52-py312-torch2.13 .

ARG BASE_IMAGE=172.31.0.140:8080/library/sglang-musa:main-507aad966b38-musa52-py312-torch2.13
FROM ${BASE_IMAGE}

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

WORKDIR /workspace/sglang
COPY . .

ENV TORCH_MUSA_ARCH_LIST=31 \
    MATE_MUSA_ARCH_LIST=3.1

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

ARG SGLANG_BUILD_COMMIT=unknown
ARG SGLANG_BUILD_URL=
ARG SGLANG_IMAGE_TAG=local/sglang-musa:ergo
ENV SGLANG_BUILD_COMMIT=${SGLANG_BUILD_COMMIT} \
    SGLANG_BUILD_URL=${SGLANG_BUILD_URL} \
    SGLANG_IMAGE_TAG=${SGLANG_IMAGE_TAG}
LABEL org.opencontainers.image.source="https://github.com/sgl-project/sglang" \
      org.opencontainers.image.revision="${SGLANG_BUILD_COMMIT}" \
      org.opencontainers.image.version="${SGLANG_IMAGE_TAG}" \
      org.opencontainers.image.url="${SGLANG_BUILD_URL}" \
      ai.sglang.build.commit="${SGLANG_BUILD_COMMIT}" \
      ai.sglang.build.url="${SGLANG_BUILD_URL}" \
      ai.sglang.image.tag="${SGLANG_IMAGE_TAG}"

CMD ["/bin/bash"]