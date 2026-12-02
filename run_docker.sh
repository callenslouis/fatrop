#!/bin/bash

xhost +local:docker
docker start docker_fatrop_implicit
docker exec -it docker_fatrop_implicit bash
docker stop docker_fatrop_implicit
