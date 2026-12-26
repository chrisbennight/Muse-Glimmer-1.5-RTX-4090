FROM nvidia/cuda:13.2.1-devel-ubuntu24.04@sha256:44a9504c6dfb50b1241464241b02a93871928f373de6f5a644cf5fe9f080aa63 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libssl-dev
WORKDIR /src
COPY build_llama.sh ./
COPY patches/ patches/
# Compile for a common AVX2 CPU instead of the build runner's CPU.
RUN CPU_ARCH=x86-64-v3 USE_DOCKER=0 bash build_llama.sh

FROM nvidia/cuda:13.2.1-runtime-ubuntu24.04@sha256:4c17c2e7474ca1d470428b25e87e95756f51e7da3b663859894a03bc5a7ebdae
RUN apt-get update && apt-get install -y --no-install-recommends curl libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=build /src/llama.cpp/bin/llama-server /usr/local/bin/
COPY --from=build /src/llama.cpp/src/LICENSE /usr/share/doc/glimmer/llama.cpp-LICENSE
COPY LICENSE NOTICE /usr/share/doc/glimmer/
USER 65532:65532
# CI has no NVIDIA driver. Bind its SDK stub for this check only.
RUN --mount=from=build,source=/usr/local/cuda/targets/x86_64-linux/lib/stubs/libcuda.so,target=/tmp/libcuda.so.1 \
    LD_LIBRARY_PATH=/tmp:$LD_LIBRARY_PATH llama-server --version
ENTRYPOINT ["/usr/local/bin/llama-server"]
