#!/usr/bin/env bash
# macOS release: universal2 Python 3.11, pyproject wheels, llama (arm Metal + x86 build), PyInstaller.
set -euo pipefail

PLATFORMS_X86="macosx_13_0_x86_64"
PLATFORMS_ARM="macosx_13_0_arm64"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PINS="${SCRIPT_DIR}/release_pins.json"
PBS_RELEASE="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python_standalone"]["release"])' "${PINS}")"
PBS_VERSION="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["python_standalone"]["version"])' "${PINS}")"
PYTHON_MM="${PBS_VERSION%.*}"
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
INTEGRITY="${SCRIPT_DIR}/release_integrity.py"
RELEASE_REQUIREMENTS="${SCRIPT_DIR}/requirements-release-no-llama.lock"
RUNTIME_REQUIREMENTS="${SCRIPT_DIR}/requirements-runtime-no-llama.lock"
LOCK_METADATA="${SCRIPT_DIR}/release-lock-metadata.json"
UV_LOCK="${ROOT}/uv.lock"
REPOSITORY_ROOT="$(dirname "${ROOT}")"
PY_X86="${DOWNLOADS}/py_x86/python/bin/python3"
PY_ARM="${DOWNLOADS}/py_arm/python/bin/python3"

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
  python3 "${INTEGRITY}" verify-python-asset --triple x86_64-apple-darwin --path "${x86_tgz}"
  python3 "${INTEGRITY}" verify-python-asset --triple aarch64-apple-darwin --path "${arm_tgz}"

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
    --arm-python "${PY_ARM}" \
    --x86-python "${PY_X86}" \
    --downloads "${DOWNLOADS}" \
    --requirements-lock "${RUNTIME_REQUIREMENTS}" \
    --pins "${PINS}" \
    --sdkroot "${SDKROOT}" \
    --platforms-x86 ${PLATFORMS_X86} \
    --platforms-arm ${PLATFORMS_ARM}
}

# --- main ---

echo "Project root: ${ROOT}"
python3 "${INTEGRITY}" verify-lock-metadata \
  --project-root "${ROOT}" \
  --metadata "${LOCK_METADATA}"

echo "Removing leftover artifacts from previous builds..."
python3 "${CLEAN}" --project-root "${ROOT}"

install_universal2_python

PY="${VENV}/bin/python3"
[[ -x "${PY}" ]] || PY="${VENV}/bin/python"
"${PY}" -c "import platform; assert platform.python_version() == '${PBS_VERSION}', platform.python_version()"
"${PY_ARM}" -c "import platform; assert platform.python_version() == '${PBS_VERSION}' and platform.machine() == 'arm64', (platform.python_version(), platform.machine())"
"${PY_X86}" -c "import platform; assert platform.python_version() == '${PBS_VERSION}' and platform.machine() == 'x86_64', (platform.python_version(), platform.machine())"
echo "Using release Python: ${PY} ($("${PY}" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")'))"

"${PY}" -m ensurepip --upgrade
"${PY_ARM}" -m ensurepip --upgrade
"${PY_X86}" -m ensurepip --upgrade
"${PY}" -m pip install --require-hashes --only-binary=:all: \
  --no-cache-dir -r "${RELEASE_REQUIREMENTS}"
"${PY_ARM}" -m pip install --require-hashes --only-binary=:all: \
  --no-cache-dir -r "${RELEASE_REQUIREMENTS}"
"${PY_X86}" -m pip install --require-hashes --only-binary=:all: \
  --no-cache-dir -r "${RELEASE_REQUIREMENTS}"
export SDKROOT="$(xcrun --show-sdk-path)"
install_universal2_wheels "${PY}"
"${PY}" -m pip install --no-deps --no-build-isolation .
"${PY}" -m pip check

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
SMOKE_EXE=""
if [[ -d "${APP}" ]]; then
  if [[ -x "${APP}/Contents/MacOS/CoreEnrich" ]]; then
    SMOKE_EXE="${APP}/Contents/MacOS/CoreEnrich"
  fi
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
if [[ -z "${SMOKE_EXE}" ]]; then
  echo "ERROR: Frozen executable not found for smoke test." >&2
  exit 1
fi
"${PY}" "${INTEGRITY}" verify-universal2 --root "${APP}"
for arch in arm64 x86_64; do
  "${PY}" "${INTEGRITY}" smoke-frozen \
    --exe "${SMOKE_EXE}" \
    --architecture "${arch}"
  "${PY}" "${INTEGRITY}" smoke-frozen-gui \
    --exe "${APP}/Contents/MacOS/CoreEnrich" \
    --architecture "${arch}"
done
for doc in readme.md INSTALL.md PRIVACY.md RELEASE.md THIRD-PARTY.md; do
  [[ -f "${REPOSITORY_ROOT}/${doc}" ]] || {
    echo "ERROR: Required release documentation is missing: ${REPOSITORY_ROOT}/${doc}" >&2
    exit 1
  }
  cp "${REPOSITORY_ROOT}/${doc}" "${DIST}/${doc}"
done
cp "${INTEGRITY}" "${DIST}/verify_release.py"
cp "${PINS}" "${DIST}/release_pins.json"
cp "${UV_LOCK}" "${DIST}/uv.lock"
cp "${RUNTIME_REQUIREMENTS}" "${DIST}/runtime-requirements.lock"
"${PY}" "${INTEGRITY}" write-freeze --python "${PY}" --out "${DIST}/pip-freeze.txt"
"${PY}" "${INTEGRITY}" write-sbom \
  --out "${DIST}/sbom.cdx.json" \
  --requirements "${RUNTIME_REQUIREMENTS}" \
  --lock "${UV_LOCK}" \
  --architecture arm64 \
  --architecture x86_64
"${PY}" "${INTEGRITY}" verify-sbom \
  --sbom "${DIST}/sbom.cdx.json" \
  --lock "${UV_LOCK}" \
  --requirements "${RUNTIME_REQUIREMENTS}" \
  --architecture arm64 \
  --architecture x86_64
"${PY}" "${INTEGRITY}" write-manifest --root "${DIST}" --out "${DIST}/release-manifest.json"
"${PY}" "${INTEGRITY}" verify-manifest --root "${DIST}" --manifest "${DIST}/release-manifest.json"
echo "  Output: ${DIST}"
