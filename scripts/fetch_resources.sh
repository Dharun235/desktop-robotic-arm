#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
out_dir="$repo_root/resources/so101"
mkdir -p "$out_dir/assets"

# Keep this script explicit: upstream layout can change, and silent downloads are dangerous.
# Pinned to an upstream commit so the MJCF and meshes stay reproducible.
commit="141aea7bcac2744d92998e30268c413202a56f96"
base="https://raw.githubusercontent.com/TheRobotStudio/SO-ARM100/$commit/Simulation/SO101"
for file in scene.xml so101_new_calib.xml joints_properties.xml; do
  curl --fail --location --silent --show-error "$base/$file" -o "$out_dir/$file"
done
meshes=(
  base_motor_holder_so101_v1 base_so101_v2 motor_holder_so101_base_v1
  motor_holder_so101_wrist_v1 moving_jaw_so101_v1 rotation_pitch_so101_v1
  sts3215_03a_no_horn_v1 sts3215_03a_v1 under_arm_so101_v1 upper_arm_so101_v1
  waveshare_mounting_plate_so101_v2 wrist_roll_follower_so101_v1 wrist_roll_pitch_so101_v2
)
for mesh in "${meshes[@]}"; do
  curl --fail --location --silent --show-error "$base/assets/$mesh.stl" -o "$out_dir/assets/$mesh.stl"
done
printf 'Downloaded SO-101 resources (commit %s) to %s\n' "$commit" "$out_dir"
printf 'Review upstream license and commit/version before using on hardware.\n'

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
# are CC-BY 4.0, Google). Sparse checkout of the tabletop toys and dishes, pinned.
so_commit="6ff8d275cebfd5b47e49685e3cfbe64b20e49a3c"
so_dir="$repo_root/resources/scanned_objects"
so_models=(SCHOOL_BUS Nintendo_Mario_Action_Figure Schleich_Lion_Action_Figure
  Android_Figure_Orange Cole_Hardware_Saucer_Glazed_6 Ecoforms_Plant_Saucer_S14MOCHA)
if [ ! -d "$so_dir/.git" ]; then
  git clone --quiet --filter=blob:none --no-checkout \
    https://github.com/kevinzakka/mujoco_scanned_objects.git "$so_dir"
fi
git -C "$so_dir" sparse-checkout set --no-cone LICENSE README.md \
  $(printf 'models/%s/ ' "${so_models[@]}")
git -C "$so_dir" checkout --quiet "$so_commit"
printf 'Downloaded scanned objects (commit %s) to %s\n' "$so_commit" "$so_dir"
printf 'Detector weights (YOLOE, AGPL-3.0) and models (GLiNER2, SigLIP2) download on first use.\n'
