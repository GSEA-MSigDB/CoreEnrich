#!/usr/bin/env bash
# macOS release prep for build.py: creates a native universal2 python framework,
# resolves/merges x86_64 and arm64 pip dependencies into fat wheels,
# and builds llama-cpp-python native universal2 with Vulkan (MoltenVK) enabled.
set -euo pipefail

SKIP_PYINSTALLER=0
REFRESH_DEPS=0
REBUILD_LLAMA=0
NO_CLEAN_PYINSTALLER=0
VENV_PATH=""

usage() {
  cat <<'HELP'
Usage:
  ./build_scripts/build_release_macos.sh [--refresh-deps] [--rebuild-llama] [--skip-pyinstaller] [--no-clean-pyinstaller] [--venv PATH]
HELP
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --refresh-deps) REFRESH_DEPS=1; shift ;;
    --rebuild-llama) REBUILD_LLAMA=1; shift ;;
    --skip-pyinstaller) SKIP_PYINSTALLER=1; shift ;;
    --no-clean-pyinstaller) NO_CLEAN_PYINSTALLER=1; shift ;;
    --venv) VENV_PATH="${2:-}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1"; usage; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "${ROOT}"
if [[ -z "${VENV_PATH}" ]]; then
  VENV_PATH="${ROOT}/.venv-release"
fi

download_dir="${ROOT}/.build-tools/downloads"
bootstrap_root="${LEA_BOOTSTRAP_ROOT:-${ROOT}/.build-tools/macos-python-universal}"
bootstrap_python="${bootstrap_root}/bin/python3"

ensure_bootstrap_python_macos() {
  if [[ -x "${bootstrap_python}" ]]; then
    printf '%s\n' "${bootstrap_python}"
    return 0
  fi
  mkdir -p "${download_dir}" "${bootstrap_root}"
  
  local x86_url="https://github.com/astral-sh/python-build-standalone/releases/download/20240224/cpython-3.10.13+20240224-x86_64-apple-darwin-install_only.tar.gz"
  local arm_url="https://github.com/astral-sh/python-build-standalone/releases/download/20240224/cpython-3.10.13+20240224-aarch64-apple-darwin-install_only.tar.gz"
  
  if ! command -v curl >/dev/null 2>&1; then echo "curl is required"; return 1; fi

  echo "Downloading Python x86_64 standalone..." >&2
  [[ -s "${download_dir}/px86.tar.gz" ]] || curl -fL -o "${download_dir}/px86.tar.gz" "${x86_url}"
  echo "Downloading Python arm64 standalone..." >&2
  [[ -s "${download_dir}/parm.tar.gz" ]] || curl -fL -o "${download_dir}/parm.tar.gz" "${arm_url}"

  rm -rf "${download_dir}/py_x86" "${download_dir}/py_arm"
  mkdir -p "${download_dir}/py_x86" "${download_dir}/py_arm"
  
  echo "Extracting Python runtimes..." >&2
  tar -xf "${download_dir}/px86.tar.gz" -C "${download_dir}/py_x86"
  tar -xf "${download_dir}/parm.tar.gz" -C "${download_dir}/py_arm"

  echo "Merging x86_64 and arm64 slices into universal2 using lipo..." >&2
  cp -a "${download_dir}/py_x86/python/"* "${bootstrap_root}/"
  
  "${download_dir}/py_x86/python/bin/python3" - <<PYEOF
import os, subprocess, stat
from pathlib import Path
def is_macho(p):
    if not p.is_file() or p.is_symlink() or p.name.endswith(".a"): return False
    try:
        with open(p, 'rb') as f: return f.read(4) in (b'\xce\xfa\xed\xfe', b'\xcf\xfa\xed\xfe', b'\xca\xfe\xba\xbe')
    except: return False
base_x = Path('${download_dir}/py_x86/python')
base_a = Path('${download_dir}/py_arm/python')
base_ut = Path('${bootstrap_root}')
for root, _, files in os.walk(base_x):
    for f in files:
        px = Path(root) / f
        if is_macho(px):
            rel = px.relative_to(base_x)
            pa = base_a / rel
            put = base_ut / rel
            if pa.exists() and is_macho(pa):
                st = put.stat()
                put.chmod(st.st_mode | stat.S_IWUSR)
                try: subprocess.run(['lipo', '-create', str(px), str(pa), '-output', str(put)], check=True)
                except Exception as e: print(f"lipo fail {rel} {e}")
PYEOF

  printf '%s\n' "${bootstrap_python}"
}

PYTHON_BOOTSTRAP="$(ensure_bootstrap_python_macos)" || exit 1
echo "Using macOS universal python bootstrap: ${PYTHON_BOOTSTRAP}"

if [[ "${REFRESH_DEPS}" -eq 1 || ! -x "${VENV_PATH}/bin/python" ]]; then
  echo "Re-creating virtual environment: ${VENV_PATH}"
  rm -rf "${VENV_PATH}"
  "${PYTHON_BOOTSTRAP}" -m venv "${VENV_PATH}"
fi

source "${VENV_PATH}/bin/activate"
PYTHON_BIN="${VENV_PATH}/bin/python"

"${PYTHON_BIN}" -m pip install -U pip setuptools wheel delocate

echo "Resolving dependencies and fusing universal wheels..."
"${PYTHON_BIN}" - <<PYEOF
import subprocess, sys, shutil, json, os, urllib.request
from pathlib import Path

root = Path('${ROOT}')
downloads = Path('${download_dir}')
venvp = Path('${PYTHON_BIN}')
w_x86 = downloads / "w_x86"
w_arm = downloads / "w_arm"
w_fat = downloads / "w_fat"

for d in [w_x86, w_arm, w_fat]:
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)

import re
deps = []
with open(root / "pyproject.toml", "r") as f:
    in_deps = False
    for line in f:
        line = line.strip()
        if line.startswith("dependencies = ["): in_deps = True
        elif in_deps and line.startswith("]"): break
        elif in_deps and line and not line.startswith("#"):
            match = re.search(r'"([^"]+)"', line)
            if match:
                pkg = match.group(1)
                if not pkg.startswith("llama-cpp-python") and not pkg.startswith("hf_xet"):
                    deps.append(pkg)
reqs = downloads / "req.txt"
reqs.write_text("\n".join(deps))

print("Fetching x86_64 wheels...")
px = ["--platform", "macosx_10_9_x86_64", "--platform", "macosx_10_10_x86_64", "--platform", "macosx_11_0_x86_64"]
subprocess.run([str(venvp), "-m", "pip", "download", "-r", str(reqs), "--only-binary=:all:", "-d", str(w_x86)] + px, check=False)

print("Fetching arm64 wheels...")
pa = ["--platform", "macosx_11_0_arm64", "--platform", "macosx_12_0_arm64"]
subprocess.run([str(venvp), "-m", "pip", "download", "-r", str(reqs), "--only-binary=:all:", "-d", str(w_arm)] + pa, check=False)

print("Merging to universal2 via delocate...")
for xw in w_x86.glob("*.whl"):
    if "none-any.whl" in xw.name or "universal2" in xw.name:
        shutil.copy(xw, w_fat)
        continue
    pkg, ver = xw.name.split("-")[:2]
    am = list(w_arm.glob(f"{pkg}-{ver}-*.whl"))
    if am:
        aw = am[0]
        if "universal2" in aw.name:
            shutil.copy(aw, w_fat)
        elif aw.name == xw.name:
            shutil.copy(xw, w_fat)
        else:
            subprocess.run([str(venvp), "-m", "delocate.cmd.delocate_merge", str(xw), str(aw), "-w", str(w_fat)], check=False)
    else:
        shutil.copy(xw, w_fat)

whls = list(w_fat.glob("*.whl"))
if whls:
    cmd = [str(venvp), "-m", "pip", "install", "--no-deps", "--force-reinstall"] + [str(w) for w in whls]
    subprocess.run(cmd, check=True)
PYEOF

"${PYTHON_BIN}" -m pip install -U ".[build]"

if [[ "${REBUILD_LLAMA}" -eq 1 ]]; then
  echo "Uninstalling llama-cpp-python for a clean rebuild..."
  "${PYTHON_BIN}" -m pip uninstall -y llama-cpp-python || true
fi

llama_status="$("${PYTHON_BIN}" -c "import importlib.util; print('OK' if importlib.util.find_spec('llama_cpp') else 'MISSING')" 2>/dev/null || true)"

if [[ "${llama_status}" == "MISSING" || "${REBUILD_LLAMA}" -eq 1 ]]; then
  echo "Building independent architecture wheels for llama-cpp-python..."
  
  # 1. Erase Homebrew from the compiler's implicit search paths
  unset CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH
  unset LIBRARY_PATH LD_LIBRARY_PATH DYLD_LIBRARY_PATH DYLD_FALLBACK_LIBRARY_PATH
  unset PKG_CONFIG_PATH PKG_CONFIG_LIBDIR
  export LDFLAGS="" CPPFLAGS="" CFLAGS="" CXXFLAGS=""
  
  # 2. Lock to Xcode Sysroot
  export SDKROOT="$(xcrun --show-sdk-path)"
  export CMAKE_OSX_SYSROOT="${SDKROOT}"
  export FORCE_CMAKE=1

  # 3. Strip Homebrew from PATH purely for the wheel builds
  SAFE_PATH="$(echo "$PATH" | tr ':' '\n' | grep -v -E '^/usr/local|^/opt/homebrew' | paste -sd : -)"

  llama_tmp="${download_dir}/llama_wheels"
  rm -rf "${llama_tmp}"
  mkdir -p "${llama_tmp}/x86" "${llama_tmp}/arm" "${llama_tmp}/fat"

  # 4. Build x86_64 wheel
  echo "--> Compiling x86_64 slice..."
  export ARCHFLAGS="-arch x86_64"
  export CMAKE_ARGS="-DCMAKE_OSX_ARCHITECTURES=x86_64 -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_METAL=ON"
  PATH="${SAFE_PATH}" "${PYTHON_BIN}" -m pip wheel --no-deps --no-cache-dir --wheel-dir "${llama_tmp}/x86" llama-cpp-python

  # 5. Build arm64 wheel
  echo "--> Compiling arm64 slice..."
  export ARCHFLAGS="-arch arm64"
  export CMAKE_ARGS="-DCMAKE_OSX_ARCHITECTURES=arm64 -DLLAMA_SERVER_SSL=OFF -DLLAMA_CURL=OFF -DGGML_METAL=ON"
  PATH="${SAFE_PATH}" "${PYTHON_BIN}" -m pip wheel --no-deps --no-cache-dir --wheel-dir "${llama_tmp}/arm" llama-cpp-python

  # 6. Fuse wheels via delocate
  echo "--> Fusing wheels into universal2..."
  "${PYTHON_BIN}" -m delocate.cmd.delocate_merge "${llama_tmp}/x86"/*.whl "${llama_tmp}/arm"/*.whl -w "${llama_tmp}/fat"

  # 7. Install the fused wheel
  echo "--> Installing fused universal wheel..."
  "${PYTHON_BIN}" -m pip install -U --force-reinstall --no-deps "${llama_tmp}/fat"/*.whl
fi

if [[ "${SKIP_PYINSTALLER}" -eq 1 ]]; then
  echo "Skipping PyInstaller packaging (--skip-pyinstaller)."
else
  SPEC_PATH="${ROOT}/build_scripts/CoreEnrich.spec"
  if [[ "${NO_CLEAN_PYINSTALLER}" -eq 1 ]]; then
    "${PYTHON_BIN}" -m PyInstaller --noconfirm "${SPEC_PATH}"
  else
    "${PYTHON_BIN}" -m PyInstaller --noconfirm --clean "${SPEC_PATH}"
  fi
fi

echo "macOS release build complete. venv=${VENV_PATH}"