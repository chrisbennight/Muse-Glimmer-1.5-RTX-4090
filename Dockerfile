FROM nvidia/cuda:13.5.1-devel-ubuntu24.04@sha256:eb219cfc50a7073426a21de46fdd8756394ca71ed115b6a33963536ceb199971 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libssl-dev
WORKDIR /src
COPY build_llama.sh ./
COPY patches/ patches/
# Compile for a common AVX2 CPU instead of the build runner's CPU.
RUN CPU_ARCH=x86-64-v3 USE_DOCKER=0 bash build_llama.sh

FROM nvidia/cuda:13.5.1-runtime-ubuntu24.04@sha256:3cc4d3a61405857af7a8454514808b8b7b54ff5382a0aeab99eeabe1b2512b5e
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
