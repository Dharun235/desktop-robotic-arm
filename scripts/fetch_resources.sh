#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# SO-101 meshes the ParaFlex model uses (TheRobotStudio/SO-ARM100, Apache-2.0).
meshes=(
  base_motor_holder_so101_v1 base_so101_v2 motor_holder_so101_base_v1
  motor_holder_so101_wrist_v1 moving_jaw_so101_v1 rotation_pitch_so101_v1
  sts3215_03a_no_horn_v1 sts3215_03a_v1 under_arm_so101_v1 upper_arm_so101_v1
  waveshare_mounting_plate_so101_v2 wrist_roll_follower_so101_v1 wrist_roll_pitch_so101_v2
)

# ParaFlex parallel Fin Ray gripper on SO-101 (Apache-2.0), pinned.
pf_commit="1ab50db74763c2b00b6c58332df1f78316a91136"
pf_base="https://raw.githubusercontent.com/FrederikHasecke/paraflex-gripper/$pf_commit/simulation"
pf_dir="$repo_root/resources/paraflex"
mkdir -p "$pf_dir/assets/paraflex" "$pf_dir/assets/so101"
curl --fail --location --silent --show-error "$pf_base/so101_paraflex.xml" -o "$pf_dir/so101_paraflex.xml"
for mesh in body camera_mount finger_carrier pinion soft_fin_root; do
  curl --fail --location --silent --show-error "$pf_base/assets/paraflex/$mesh.stl" -o "$pf_dir/assets/paraflex/$mesh.stl"
done
for mesh in "${meshes[@]}" wrist_camera_so101_v1; do
  case "$mesh" in moving_jaw_so101_v1|wrist_roll_follower_so101_v1) continue ;; esac
  curl --fail --location --silent --show-error "$pf_base/assets/so101/$mesh.stl" -o "$pf_dir/assets/so101/$mesh.stl"
done
printf 'Downloaded ParaFlex model (commit %s) to %s\n' "$pf_commit" "$pf_dir"

# Robonine parallel gripper on SO-101 (CERN-OHL-P-2.0 hardware, Apache-2.0 code), pinned.
# Only the URDF and collision meshes; chess/gripper sims convert the URDF in MuJoCo.
rb_commit="42b4e72ffc3777820dc9d307787ade6a4e7b5bab"
rb_base="https://raw.githubusercontent.com/roboninecom/SO-ARM100-101-102-Parallel-Gripper/$rb_commit/simulation/so_arm_101_description"
rb_dir="$repo_root/resources/robonine"
mkdir -p "$rb_dir/meshes"
curl --fail --location --silent --show-error "$rb_base/urdf/so_101.urdf.xacro" -o "$rb_dir/so_101.urdf.xacro"
for mesh in base_link link1_1 link2_1 link3_1 link4_1 link5_1 clamp_1 clamp_2; do
  curl --fail --location --silent --show-error "$rb_base/meshes/collision/$mesh.stl" -o "$rb_dir/meshes/$mesh.stl"
done
printf 'Downloaded Robonine gripper model (commit %s) to %s\n' "$rb_commit" "$rb_dir"

# Google Scanned Objects as MuJoCo models (kevinzakka/mujoco_scanned_objects, MIT; the scans
# are CC-BY 4.0, Google). Sparse checkout, pinned, of every `asset` named in scenes/*.toml:
# add an object to a scene, re-run this, and it is fetched.
so_commit="6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"
so_dir="$repo_root/resources/scanned_objects"
so_models=($(sed -n 's/^asset *= *"\(.*\)".*/\1/p' "$repo_root"/scenes/*.toml | sort -u))
if [ ! -d "$so_dir/.git" ]; then
  git clone --quiet --filter=blob:none --no-checkout \
    https://github.com/kevinzakka/mujoco_scanned_objects.git "$so_dir"
fi
git -C "$so_dir" sparse-checkout set --no-cone LICENSE README.md \
  $(printf 'models/%s/ ' "${so_models[@]}")
git -C "$so_dir" checkout --quiet "$so_commit"
printf 'Downloaded scanned objects (commit %s) to %s\n' "$so_commit" "$so_dir"
printf 'Detector weights (YOLOE, AGPL-3.0) and models (GLiNER2, SigLIP2) download on first use.\n'
