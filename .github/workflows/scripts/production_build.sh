#!/bin/bash

set -ex

curl -LsSf https://astral.sh/uv/install.sh | sh
uv --version

# The temporary cache of uv and the virtual env are on distinct filesystems, which rules out hard links.
export UV_LINK_MODE=copy

uv venv --python '3.12' --clear /venv
source /venv/bin/activate
# Note: the version of cuda must tightly align with what is being installed
# in the Slurm container image, otherwise poorly packaged libraries, such as
# libuipc, may fail to import.
uv pip install torch --index-url https://download.pytorch.org/whl/cu129
uv pip install --upgrade pip setuptools wheel
uv pip install omniverse-kit --index-url https://pypi.nvidia.com/
uv pip install ".[dev,render,usd]" "pyuipc==0.0.7"
# Expose the isolated LuisaRender build from the container image to the venv
SITE_PACKAGES=$(python -c "import sysconfig; print(sysconfig.get_path('purelib'))")
echo "/opt/luisa_render/bin" > "${SITE_PACKAGES}/luisa_render.pth"
python -c "import LuisaRenderPy"
