# Light image for the comparison tools and the tests. Renders headless with OSMesa.
FROM python:3.10-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends libosmesa6 libglu1-mesa libgl1 \
 && rm -rf /var/lib/apt/lists/*

# pyrender needs numpy 1.x.
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    trimesh==4.4.9 \
    pillow==10.4.0 \
    pyrender==0.1.45 \
    pyglet==1.5.31 \
    pytest==8.3.3
# pyrender pins PyOpenGL 3.1.0, whose OSMesa bindings are too old.
RUN pip install --no-cache-dir PyOpenGL==3.1.7

ENV PYOPENGL_PLATFORM=osmesa
WORKDIR /work
