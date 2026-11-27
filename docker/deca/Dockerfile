# DECA (FLAME). Needs an NVIDIA GPU at run time. FLAME and the DECA weights are mounted, not baked in.
FROM pytorch/pytorch:1.6.0-cuda10.1-cudnn7-devel

ARG UPSTREAM_SHA=a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
# CUDA compute capability to compile for. 7.5 is the GTX 16xx / RTX 20xx family.
ARG CUDA_ARCH=7.5

# The base image's NVIDIA apt sources fail signature checks, and nothing here needs them.
RUN rm -f /etc/apt/sources.list.d/cuda.list /etc/apt/sources.list.d/nvidia-ml.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends git gcc-7 g++-7 libglib2.0-0 libgl1 \
 && rm -rf /var/lib/apt/lists/*

# PyYAML stays at the preinstalled version: pip cannot uninstall it, and DECA works with it.
# face-alignment depends on opencv-python (not the headless build), so pin that one.
RUN pip install --no-cache-dir \
    numpy==1.19.5 \
    scipy==1.5.4 \
    scikit-image==0.17.2 \
    opencv-python==4.5.1.48 \
    yacs==0.1.8 \
    kornia==0.4.0 \
    numba==0.53.1 \
    face-alignment==1.3.4 \
    chumpy==0.70 \
    imageio==2.9.0 \
    gdown==4.7.3

RUN git clone https://github.com/YadiraF/DECA.git /opt/DECA \
 && git -C /opt/DECA checkout --quiet ${UPSTREAM_SHA}

COPY patch_rasterizer.py /opt/patch_rasterizer.py
WORKDIR /opt/DECA/decalib/utils/rasterizer
RUN TORCH_CUDA_ARCH_LIST=${CUDA_ARCH} python setup.py build_ext -i
WORKDIR /opt/DECA
RUN python /opt/patch_rasterizer.py

# Fetch the face detector weights now, so runs work offline.
RUN python -c "import face_alignment as fa; fa.FaceAlignment(fa.LandmarksType._2D, device='cpu', flip_input=False)"

ENV UPSTREAM_DIR=/opt/DECA \
    UPSTREAM_SHA=${UPSTREAM_SHA} \
    PYTHONPATH=/opt/DECA \
    MPLBACKEND=Agg
