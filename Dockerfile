# FROM nvcr.io/nvidia/pytorch:25.12-py3
# FROM nvcr.io/nvidia/pytorch:25.11-py3
FROM pytorch/pytorch:2.6.0-cuda12.6-cudnn9-runtime
LABEL maintainer="boltzmann6@example.com"

# Update pip and basic tools
RUN pip install --upgrade pip

# Install System Dependencies
# Gmsh requires libGLU/libXcursor etc usually, adding commonly needed libs
ARG DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y \
    wget \
    libglu1-mesa \
    libxcursor1 \
    libxinerama1 \
    libxft2 \
    libxi6 \
    libgl1 \
    xvfb \
    libosmesa6 \
    libegl1 \
    libxrandr2 \
    software-properties-common \
    && rm -rf /var/lib/apt/lists/*

# Install KiCad (needed for kicad-cli)
# Adding the official KiCad 10.0 release PPA. KiCad 10 is required for
# boards saved with KiCad 10 format (for example, version 20260206).
RUN add-apt-repository --yes ppa:kicad/kicad-10.0-releases \
    && apt-get update \
    && apt-get install -y --no-install-recommends kicad \
    && kicad-cli --version \
    && rm -rf /var/lib/apt/lists/*

# Python Dependencies
# Installing requirements from file
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Copy Codebase
# We assume the directory is mounting/copying the whole content
COPY . /home/boltzmann6/warp_thermal_solver
WORKDIR /home/boltzmann6/warp_thermal_solver


# Entry Point
CMD ["python", "main.py"]
