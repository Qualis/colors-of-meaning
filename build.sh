#!/usr/bin/env bash

image=$1 &&
architecture=$2 &&

if [ -z "$architecture" ]; then
  docker run --rm -e PACKER_GITHUB_API_TOKEN -v "$(pwd)":/working-dir -v /var/run/docker.sock:/var/run/docker.sock --entrypoint ./bin/create-image svanosselaer/colors-of-meaning-builder:latest "${image}"
else
  docker run --rm -e PACKER_GITHUB_API_TOKEN -v "$(pwd)":/working-dir -v /var/run/docker.sock:/var/run/docker.sock --entrypoint ./bin/create-image "svanosselaer/colors-of-meaning-builder:${architecture}" "${image}" "${architecture}"
fi
