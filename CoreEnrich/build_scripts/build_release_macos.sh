#!/usr/bin/env bash
# macOS release: universal2 Python 3.11, pyproject wheels, llama (arm Metal + x86 build), PyInstaller.
set -euo pipefail

# python-build-standalone: https://github.com/astral-sh/python-build-standalone/releases
PBS_RELEASE="20260602"
PBS_VERSION="3.11.15"
PYTHON_MM="3.11"

# Metal wheels: arm64 only (https://abetlen.github.io/llama-cpp-python/whl/metal/llama-cpp-python/)
LLAMA_METAL_INDEX="https://abetlen.github.io/llama-cpp-python/whl/metal"
PLATFORMS_X86="macosx_12_0_x86_64"
PLATFORMS_ARM="macosx_12_0_arm64"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="${SCRIPT_DIR}"
while [[ "${ROOT}" != "/" && ! -f "${ROOT}/pyproject.toml" ]]; do
  ROOT="$(dirname "${ROOT}")"
done
[[ -f "${ROOT}/pyproject.toml" ]] || {
  echo "Could not find pyproject.toml (searched upward from ${SCRIPT_DIR})" >&2
  exit 1
}
cd "${ROOT}"

VENV="${ROOT}/.venv-release"
DOWNLOADS="${ROOT}/.build-tools/downloads"
SPEC="${SCRIPT_DIR}/CoreEnrich.spec"
CLEAN="${SCRIPT_DIR}/clean_build_artifacts.py"
PY_X86="${DOWNLOADS}/py_x86/python/bin/python3"

cleanup_build_artifacts() {
  echo "Cleaning build artifacts..."
  python3 "${CLEAN}" --project-root "${ROOT}"
}
trap cleanup_build_artifacts EXIT

install_universal2_python() {
  local base="https://github.com/astral-sh/python-build-standalone/releases/download/${PBS_RELEASE}"
  local x86_asset="cpython-${PBS_VERSION}+${PBS_RELEASE}-x86_64-apple-darwin-install_only.tar.gz"
  local arm_asset="cpython-${PBS_VERSION}+${PBS_RELEASE}-aarch64-apple-darwin-install_only.tar.gz"
  local x86_tgz="${DOWNLOADS}/${x86_asset}"
  local arm_tgz="${DOWNLOADS}/${arm_asset}"

  mkdir -p "${DOWNLOADS}"
  rm -rf "${VENV}"
  mkdir -p "${VENV}"

  command -v curl >/dev/null 2>&1 || { echo "curl is required" >&2; exit 1; }

  echo "Downloading standalone Python ${PBS_VERSION} (${PBS_RELEASE})..." >&2
  [[ -s "${x86_tgz}" ]] || curl -fL -o "${x86_tgz}" "${base}/${x86_asset}"
  [[ -s "${arm_tgz}" ]] || curl -fL -o "${arm_tgz}" "${base}/${arm_asset}"

  rm -rf "${DOWNLOADS}/py_x86" "${DOWNLOADS}/py_arm"
  mkdir -p "${DOWNLOADS}/py_x86" "${DOWNLOADS}/py_arm"
  tar -xf "${x86_tgz}" -C "${DOWNLOADS}/py_x86"
  tar -xf "${arm_tgz}" -C "${DOWNLOADS}/py_arm"

  echo "Installing universal2 Python into ${VENV}..." >&2
  cp -a "${DOWNLOADS}/py_x86/python/"* "${VENV}/"

  "${PY_X86}" - <<PYEOF
import os, stat, subprocess, sys
from pathlib import Path

def is_macho(path):
    if not path.is_file() or path.is_symlink() or path.name.endswith(".a"):
        return False
    try:
        with path.open("rb") as fh:
            return fh.read(4) in (b"\xce\xfa\xed\xfe", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe")
    except OSError:
        return False

def lipo_info(path):
    proc = subprocess.run(["lipo", "-info", str(path)], capture_output=True, text=True)
    return proc.stdout if proc.returncode == 0 else ""

base_x = Path("${DOWNLOADS}/py_x86/python")
base_a = Path("${DOWNLOADS}/py_arm/python")
merged = Path("${VENV}")
failures = []

for root, _, files in os.walk(base_x):
    for name in files:
        px = Path(root) / name
        if not is_macho(px):
            continue
        rel = px.relative_to(base_x)
        pa = base_a / rel
        out = merged / rel
        if not (pa.exists() and is_macho(pa)):
            failures.append(f"missing arm64 slice for {rel}")
            continue
        out.chmod(out.stat().st_mode | stat.S_IWUSR)
        subprocess.run(["lipo", "-create", str(px), str(pa), "-output", str(out)], check=True)
        info = lipo_info(out)
        if "x86_64" not in info or "arm64" not in info:
            failures.append(f"not universal2 after merge: {rel}")

for rel in ("bin/python${PYTHON_MM}", "lib/libpython${PYTHON_MM}.dylib"):
    path = merged / rel
    if not path.exists():
        failures.append(f"missing critical binary: {rel}")
        continue
    info = lipo_info(path)
    if "x86_64" not in info or "arm64" not in info:
        failures.append(f"critical binary is not universal2: {rel}")

if failures:
    print("Universal2 Python install failed:", file=sys.stderr)
    for msg in failures:
        print(f"  - {msg}", file=sys.stderr)
    sys.exit(1)
PYEOF
}

install_universal2_wheels() {
  local py="${1}"
  "${py}" "${SCRIPT_DIR}/universal2_wheels.py" \
    --project-root "${ROOT}" \
    --venv-python "${py}" \
    --x86-python "${PY_X86}" \
    --downloads "${DOWNLOADS}" \
    --sdkroot "${SDKROOT}" \
    --llama-metal-index "${LLAMA_METAL_INDEX}" \
    --platforms-x86 ${PLATFORMS_X86} \
    --platforms-arm ${PLATFORMS_ARM}
}

# --- main ---

echo "Project root: ${ROOT}"

echo "Removing leftover artifacts from previous builds..."
python3 "${CLEAN}" --project-root "${ROOT}"

install_universal2_python

PY="${VENV}/bin/python3"
[[ -x "${PY}" ]] || PY="${VENV}/bin/python"
"${PY}" -c "import sys; v=sys.version_info; assert v.major==3 and v.minor==11, f'expected Python 3.11, got {sys.version}'"
echo "Using release Python: ${PY} ($("${PY}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")'))"

"${PY}" -m pip install -U pip setuptools wheel delocate
export SDKROOT="$(xcrun --show-sdk-path)"
"${PY_X86}" -m pip install -q -U pip wheel scikit-build-core cmake ninja
install_universal2_wheels "${PY}"
"${PY}" -m pip install -U --no-cache-dir pyinstaller packaging setuptools wheel
"${PY}" -m pip install -U --no-deps .

DIST="${ROOT}/dist"
WORK="${ROOT}/build"
rm -rf "${DIST}"

echo "Running PyInstaller (dist=${DIST})..."
"${PY}" -m PyInstaller --noconfirm --clean \
  --distpath "${DIST}" \
  --workpath "${WORK}" \
  "${SPEC}"

APP="${DIST}/CoreEnrich.app"
ONEDIR="${DIST}/CoreEnrich"
if [[ -d "${APP}" ]]; then
  echo "macOS release build complete."
  echo "  App bundle: ${APP}"
elif [[ -e "${ONEDIR}/CoreEnrich" || -e "${ONEDIR}/CoreEnrich.exe" ]]; then
  echo "ERROR: PyInstaller created onedir at ${ONEDIR} but not ${APP}" >&2
  echo "Check CoreEnrich.spec BUNDLE configuration." >&2
  exit 1
else
  echo "ERROR: PyInstaller produced no bundle under ${DIST}" >&2
  ls -la "${DIST}" 2>/dev/null || true
  exit 1
fi
echo "  Output: ${DIST}"
