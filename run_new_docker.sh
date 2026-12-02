#!/bin/bash

echo "Building Docker image..."

# Build the image from the Dockerfile in the current directory
docker build -t docker_fatrop_implicit_image .

clear
echo "Starting docker container..."

# Start docker container
xhost +local:docker

docker run -it \
    -v ~/.ssh:/root/.ssh:ro \
    -v ~/fatrop-github/fatrop/:/home/u0143705/fatrop-github/fatrop \
    --name docker_fatrop_implicit \
    --env="DISPLAY=$DISPLAY" \
    --env="QT_X11_NO_MITSHM=1" \
    --net=host \
    --privileged \
    docker_fatrop_implicit_image \
    bash
