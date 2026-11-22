#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="$repo_root/resources/so101"
mkdir -p "$out_dir"

# Keep this script explicit: upstream layout can change, and silent downloads are dangerous.
base="https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/main/Simulation/SO101"
for file in scene.xml; do
  curl --fail --location --silent --show-error "$base/$file" -o "$out_dir/$file"
done
printf 'Downloaded SO-101 resources to %s\n' "$out_dir"
printf 'Review upstream license and commit/version before using on hardware.\n'
