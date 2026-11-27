# IsaacSim Tactile Environment for FlexiTac

**Authors:**  
Binghao Huang¹, Yunzhu Li¹  
¹Columbia University

FlexiTac is an open-source, scalable tactile sensing platform designed to make touch sensing more accessible for robotics. It supports flexible sensor fabrication, real-time tactile readout, and integration into manipulation systems such as grippers, robot arms, and tactile skins. The broader FlexiTac project also includes hardware tutorials, simulation support, and system design examples for robotic applications.

**Project website:**  [https://flexitac.github.io/](https://flexitac.github.io/)


To build the tactile sensors, follow the hardware assembly tutorial below:
[**Hardware Assembly Tutorial**](https://docs.google.com/document/d/1bvz6AL7BUkhj4Dj7n9DFXTjnGIX4-ziN8-smiCKpVZU/edit?usp=sharing)

> [!NOTE]
> This branch runs on **Isaac Sim 6.2** and **Isaac Lab 3.0**. The previous version, for Isaac Sim 5.1 and
> Isaac Lab 2.3, is on the [`isaacsim-5.1`](https://github.com/binghao-huang/FlexiTac-IsaacSim-Simulation/tree/isaacsim-5.1) branch.


## Overview of This Repo

This repository contains tools for running FlexiTac in IsaacSim, including:

- **trajectory replay with tactile visualization**
- **a browser-based Viser interface for interactive control**

It is an [Isaac Lab](https://github.com/isaac-sim/IsaacLab) 3.0 tree with two additions: a FlexiTac tactile sensor
(`source/isaaclab/isaaclab/sensors/warp_sdf_tactile`) and an ALOHA environment whose four fingers each carry a 12 × 32
FlexiTac pad (`Isaacsim_tactile_env`).


![Demo](isaacsim.gif)

## 🛠️ Installation

**You need:** Linux x86_64 (Ubuntu 22.04 or newer), an NVIDIA RTX GPU, and an NVIDIA driver 580.65 or newer (the
CUDA 13 build of PyTorch requires it). Isaac Sim, PyTorch and Isaac Lab take about 30 GB of disk.

### 1. Clone this repository

```bash
git clone https://github.com/binghao-huang/FlexiTac-IsaacSim-Simulation.git
cd FlexiTac-IsaacSim-Simulation
```

### 2. Create a Python 3.12 environment

With [uv](https://docs.astral.sh/uv/) (recommended):

```bash
uv venv --python 3.12 --seed env_isaaclab
source env_isaaclab/bin/activate
```

Or with conda: `conda create -n tactile_isaaclab python=3.12 && conda activate tactile_isaaclab`, then use `pip`
wherever the commands below say `uv pip`.

### 3. Install Isaac Sim 6.2 and PyTorch

```bash
uv pip install "isaacsim[all,extscache]==6.2.0" --extra-index-url https://pypi.nvidia.com --index-strategy unsafe-best-match
uv pip install -U torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

The first launch asks you to accept the NVIDIA Omniverse EULA. To run without a prompt, set
`export OMNI_KIT_ACCEPT_EULA=YES`.

### 4. Install Isaac Lab (this repository)

```bash
sudo apt install cmake build-essential
./isaaclab.sh -i core               # Isaac Lab's core packages, including the FlexiTac sensor
./isaaclab.sh -i 'visualizer[kit]'  # the Isaac Sim window, for the replay viewer
```

`./isaaclab.sh -i` with no value also installs Isaac Lab's optional XR teleoperation package, which this repository
does not use and which may fail to build; `core` skips it.

### 5. Install the viewer dependencies

```bash
uv pip install viser opencv-python
```

## 🖥️ Replay a Recorded Trajectory

Launch the tactile replay viewer with a saved dataset episode:

```bash
./isaaclab.sh -p Isaacsim_tactile_env/reply_with_tactile.py \
    --dataset_npz Isaacsim_tactile_env/data/dataset_train.npz \
    --normalization_pth Isaacsim_tactile_env/data/dataset_normalizer.npz \
    --episode_idx 3 \
    --replay_key joint_states \
    --steps_per_frame 3
```

This opens the Isaac Sim window and a window with the four tactile heatmaps. Add `--headless` to run without the
Isaac Sim window.

**Tuning the pads.** Each taxel reads how far the object reaches past a plane just in front of the pad's face.
`--normal_offset` (on both scripts; `AlohaTactileEnvCfg.normal_offset`, default `0.0029` m from the pad's mid-plane,
1.4 mm in front of its 3 mm face) sets that plane: lower values give smaller contact patches and weaker readings.

## 🦾 Launch the Interactive Web Interface

Start the Viser-based teleoperation interface:

```bash
./isaaclab.sh -p Isaacsim_tactile_env/viser_interface.py \
    --headless \
    --enable_cameras
```

Then open the following in your browser:

```text
http://localhost:8080
```

![Demo](web_demo.gif)

## 🔄 Changes from the Isaac Sim 5.1 version

- **Base:** Isaac Lab 3.0 on Isaac Sim 6.2, Python 3.12 and PyTorch 2.11 (CUDA 13). `isaaclab.sh` still works; Isaac
  Lab marks it deprecated in favor of `uv run isaaclab`.
- **Quaternions are xyzw**, as everywhere in Isaac Lab 3.0. This includes `AlohaTactileEnvCfg.patch_offset_quat` and
  the quaternions of `WarpSdfTactileSensorCfg`. Recorded `plug_pose` and `socket_pose` keep their wxyz order, so new
  recordings match old ones.
- **Names:** Isaac Sim 6's URDF importer would encode names containing `/` (such as `left/waist`). The environment
  imports a copy of the robot URDF with `_` instead, so joints and links keep their names (`left_waist`, ...).
- **Looks:** the new importer reads the plug's and socket's mesh materials, so they show their own colors.
- **Camera:** `AlohaTactileEnvCfg.camera_data_types` selects what the camera records; add `"distance_to_image_plane"`
  for a depth image in `obs["depth"]`. `camera_focal_length` sets the lens.
- **Contact patches:** the taxel plane moved from 2.1 mm to 1.4 mm in front of the pad's face (`normal_offset`
  0.0036 → 0.0029), which narrows the contact patches; all four pads still register during the bundled insertions.
- **Command line:** `--headless` and `--enable_cameras` work as before. Isaac Lab 3.0's own launcher flags, such as
  `--viz kit` or `--device`, are available too.


# Acknowledgements

We thank Jimmy Wang, Yifan He, Xuihui Kang, Yuhao Zhou, Jie Xu, Iretiayo Akinola
, Yu-Wei Chao, Siyu Ma, and Chang Yu for their contribution, valueable feedback and suggestions on this simulation environment.
