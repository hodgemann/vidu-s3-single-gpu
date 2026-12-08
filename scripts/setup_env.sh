#!/usr/bin/env bash
set -euo pipefail

# The published attention wheels and the cu130 torch wheel have this exact ABI.
if [[ "$(uname -s)/$(uname -m)" != Linux/x86_64 ]]; then
    echo "The Vidu-S3 wheels require Linux x86-64 and CPython 3.14." >&2
    exit 1
fi
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
root=$(realpath -m -- "${VIDU_S3_ROOT:-${TRIAL_ROOT:-./vidu-s3-workspace}}")
if [[ "$root" == / ]]; then
    echo "Set VIDU_S3_ROOT to a workspace directory other than /." >&2
    exit 1
fi
repo="$root/Vidu-S3"
venv="$root/venv"
py="$venv/bin/python"
mkdir -p "$root/cache" "$root/tmp"
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache"
export UV_CACHE_DIR="$root/cache/uv" UV_PYTHON_INSTALL_DIR="$root/python" UV_PYTHON_BIN_DIR="$root/python/bin"
export CONDA_PKGS_DIRS="$root/cache/conda" CONDA_REGISTER_ENVS=false
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONHOME PYTHONPATH

if [[ ! -e "$repo" ]]; then
    git clone --depth 1 https://github.com/shengshu-ai/Vidu-S3.git "$repo"
fi
[[ -f "$repo/requirements.txt" && -f "$repo/engine/apps/validate_transformers.py" ]] || {
    echo "Expected a Vidu-S3 checkout in $repo" >&2; exit 1;
}

if [[ ! -e "$venv" ]]; then
    if uv_bin=$(command -v uv); then
        "$uv_bin" --no-config venv --python 3.14 --seed "$venv"
    elif conda_bin=$(command -v conda); then
        "$conda_bin" create --yes --prefix "$venv" python=3.14 pip
    else
        echo "Install uv or conda to create the Python 3.14 environment." >&2
        exit 1
    fi
fi
[[ -x "$py" && ( -f "$venv/pyvenv.cfg" || -d "$venv/conda-meta" ) ]] || {
    echo "Expected an isolated Python environment in $venv" >&2; exit 1;
}
"$py" -I -B -c 'import pathlib, sys; assert sys.version_info[:2] == (3, 14) and pathlib.Path(sys.prefix).resolve() == pathlib.Path(sys.argv[1]).resolve(), "wrong environment or Python ABI"' "$venv"

cd "$repo"  # requirements.txt contains an editable install of "."
"$py" -m pip --isolated --disable-pip-version-check --cache-dir "$root/cache/pip" install --no-user \
    -r requirements.txt 'huggingface_hub>=0.34,<1' requests safetensors
"$py" -m pip --isolated --disable-pip-version-check --cache-dir "$root/cache/pip" install --no-deps -e "$package_dir"
"$py" -m pip --isolated check
"$py" -B -c 'import torch, flash_attn, sageattention, vidu_s3_nvfp4; assert torch.__version__ == "2.11.0+cu130", torch.__version__; print("PyTorch", torch.__version__, "| CUDA build", torch.version.cuda)'
echo "Workspace Python: $py"
echo "Vidu-S3 revision: $(git -C "$repo" rev-parse HEAD)"
echo "Use this interpreter to run download_avatar_mini.py and run_avatar_mini.py."
