#!/usr/bin/env bash

image=$1
version=${2:-}
moving_tag=${3:-}

publish_manifest_list() {
  local manifest_list="svanosselaer/colors-of-meaning-${image}:$1"

  docker manifest rm "$manifest_list" 2>/dev/null || true

  docker manifest create \
    "$manifest_list" \
    --amend "svanosselaer/colors-of-meaning-${image}:${version}-amd64" \
    --amend "svanosselaer/colors-of-meaning-${image}:${version}-arm64" &&
  docker manifest push "$manifest_list"
}

if [ -n "$version" ]; then
  publish_manifest_list "$version" && { [ -z "$moving_tag" ] || publish_manifest_list "$moving_tag"; }
  exit
fi

docker manifest rm "svanosselaer/colors-of-meaning-${image}:latest" 2>/dev/null || true

docker manifest create \
  "svanosselaer/colors-of-meaning-${image}:latest" \
  --amend "svanosselaer/colors-of-meaning-${image}:amd64" \
  --amend "svanosselaer/colors-of-meaning-${image}:arm64" &&
docker manifest push "svanosselaer/colors-of-meaning-${image}:latest"
