# 3DDFA_V2 (BFM), CPU only.
FROM python:3.8-slim

ARG UPSTREAM_SHA=1b6c67601abffc1e9f248b291708aef0e43b55ae

RUN apt-get update \
 && apt-get install -y --no-install-recommends build-essential git libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# The image's older pip rejects some wheels on the PyTorch index over name spelling.
RUN pip install --no-cache-dir pip==25.0.1
RUN pip install --no-cache-dir torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cpu
# numpy must stay below 1.24: upstream still uses np.int and np.long.
RUN pip install --no-cache-dir \
    numpy==1.23.5 \
    cython==0.29.37 \
    opencv-python-headless==4.8.1.78 \
    pyyaml==6.0.1 \
    scipy==1.10.1 \
    scikit-image==0.21.0 \
    matplotlib==3.7.5

RUN git clone https://github.com/cleardusk/3DDFA_V2.git /opt/3DDFA_V2 \
 && git -C /opt/3DDFA_V2 checkout --quiet ${UPSTREAM_SHA}

WORKDIR /opt/3DDFA_V2
RUN sh ./build.sh

ENV UPSTREAM_DIR=/opt/3DDFA_V2 \
    UPSTREAM_SHA=${UPSTREAM_SHA} \
    PYTHONPATH=/opt/3DDFA_V2 \
    MPLBACKEND=Agg
