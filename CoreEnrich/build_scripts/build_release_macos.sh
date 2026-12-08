#!/usr/bin/env bash
# macOS release: universal2 Python 3.11, pyproject wheels, llama (arm Metal + x86 build), PyInstaller.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PINS="${SCRIPT_DIR}/release_pins.json"
read -r PBS_RELEASE PBS_VERSION <<EOF
$(python3 -c 'import json,sys; p=json.load(open(sys.argv[1]))["python_standalone"]; print(p["release"], p["version"])' "${PINS}")
EOF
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
PACKAGE_DIST="${COREENRICH_PACKAGE_DIST:-0}"
PRUNE_DIST_AFTER_PACKAGING="${COREENRICH_PRUNE_DIST_AFTER_PACKAGING:-0}"

if [[ "${PRUNE_DIST_AFTER_PACKAGING}" == "1" && "${PACKAGE_DIST}" != "1" ]]; then
  echo "ERROR: COREENRICH_PRUNE_DIST_AFTER_PACKAGING=1 requires COREENRICH_PACKAGE_DIST=1." >&2
  exit 1
fi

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

# --- main ---

echo "Project root: ${ROOT}"
command -v uv >/dev/null 2>&1 || { echo "uv is required for release builds. Install uv, then re-run." >&2; exit 1; }
python3 "${INTEGRITY}" refresh-lock-metadata \
  --project-root "${ROOT}" \
  --metadata "${LOCK_METADATA}" \
  --uv "$(command -v uv)"
python3 "${INTEGRITY}" verify-lock-metadata \
  --project-root "${ROOT}" \
  --metadata "${LOCK_METADATA}"

echo "Removing leftover artifacts from previous builds..."
python3 "${CLEAN}" --project-root "${ROOT}"

install_universal2_python

PY="${VENV}/bin/python3"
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
"${PY}" "${SCRIPT_DIR}/universal2_wheels.py" \
  --venv-python "${PY}" \
  --arm-python "${PY_ARM}" \
  --x86-python "${PY_X86}" \
  --downloads "${DOWNLOADS}" \
  --requirements-lock "${RUNTIME_REQUIREMENTS}" \
  --pins "${PINS}"
"${PY}" -m pip install --no-deps --no-build-isolation .
"${PY}" -m pip check

DIST="${ROOT}/dist"
META_DIR="${DIST}/release_meta"
WORK="${ROOT}/build"
rm -rf "${DIST}"

echo "Running PyInstaller (dist=${DIST})..."
"${PY}" -m PyInstaller --noconfirm --clean \
  --distpath "${DIST}" \
  --workpath "${WORK}" \
  "${SPEC}"

APP="${DIST}/CoreEnrich.app"
SMOKE_EXE="${APP}/Contents/MacOS/CoreEnrich"
if [[ ! -d "${APP}" || ! -x "${SMOKE_EXE}" ]]; then
  echo "ERROR: expected ${APP} with executable ${SMOKE_EXE}" >&2
  ls -la "${DIST}" 2>/dev/null || true
  exit 1
fi
echo "macOS release build complete."
echo "  App bundle: ${APP}"
"${PY}" "${INTEGRITY}" verify-universal2 --root "${APP}"
for arch in arm64 x86_64; do
  "${PY}" "${INTEGRITY}" smoke-frozen \
    --exe "${SMOKE_EXE}" \
    --architecture "${arch}"
  "${PY}" "${INTEGRITY}" smoke-frozen-gui \
    --exe "${SMOKE_EXE}" \
    --architecture "${arch}"
done
for doc in LICENSE readme.md INSTALL.md PRIVACY.md RELEASE.md THIRD-PARTY.md; do
  [[ -f "${REPOSITORY_ROOT}/${doc}" ]] || {
    echo "ERROR: Required release documentation is missing: ${REPOSITORY_ROOT}/${doc}" >&2
    exit 1
  }
  cp "${REPOSITORY_ROOT}/${doc}" "${DIST}/${doc}"
done
mkdir -p "${META_DIR}"
cp "${INTEGRITY}" "${DIST}/verify_release.py"
cp "${PINS}" "${META_DIR}/release_pins.json"
cp "${UV_LOCK}" "${META_DIR}/uv.lock"
cp "${RUNTIME_REQUIREMENTS}" "${META_DIR}/runtime-requirements.lock"
"${PY}" "${INTEGRITY}" write-freeze --python "${PY}" --out "${META_DIR}/pip-freeze.txt"
"${PY}" "${INTEGRITY}" write-sbom \
  --out "${META_DIR}/sbom.cdx.json" \
  --requirements "${RUNTIME_REQUIREMENTS}" \
  --lock "${UV_LOCK}" \
  --architecture arm64 \
  --architecture x86_64
"${PY}" "${INTEGRITY}" verify-sbom \
  --sbom "${META_DIR}/sbom.cdx.json" \
  --lock "${UV_LOCK}" \
  --requirements "${RUNTIME_REQUIREMENTS}" \
  --architecture arm64 \
  --architecture x86_64
NOTICES_DIR="${META_DIR}/third_party_notices"
"${PY}" "${INTEGRITY}" write-notices \
  --out "${NOTICES_DIR}" \
  --requirements "${RUNTIME_REQUIREMENTS}"
if [[ -n "${COREENRICH_RELEASE_SHA:-}" ]]; then
  [[ -n "${COREENRICH_RELEASE_TAG:-}" ]] || {
    echo "ERROR: COREENRICH_RELEASE_TAG is required when COREENRICH_RELEASE_SHA is set." >&2
    exit 1
  }
  "${PY}" "${INTEGRITY}" write-source-metadata \
    --out "${META_DIR}/release-source.json" \
    --commit-sha "${COREENRICH_RELEASE_SHA}" \
    --tag "${COREENRICH_RELEASE_TAG}"
fi
"${PY}" "${INTEGRITY}" write-manifest --root "${DIST}" --out "${META_DIR}/release-manifest.json"
"${PY}" "${INTEGRITY}" verify-manifest --root "${DIST}" --manifest "${META_DIR}/release-manifest.json"

if [[ "${PACKAGE_DIST}" == "1" ]]; then
  ARTIFACTS_DIR="${ROOT}/artifacts"
  mkdir -p "${ARTIFACTS_DIR}"
  ARCHIVE="${ARTIFACTS_DIR}/CoreEnrich-macos-unsigned.tar.gz"
  rm -f "${ARCHIVE}" "${ARCHIVE}.sha256"
  tar -C "${DIST}" -czf "${ARCHIVE}" .
  shasum -a 256 "${ARCHIVE}" | awk '{print $1 "  CoreEnrich-macos-unsigned.tar.gz"}' > "${ARCHIVE}.sha256"
  echo "Packaged archive: ${ARCHIVE}"
  if [[ "${PRUNE_DIST_AFTER_PACKAGING}" == "1" ]]; then
    rm -rf "${DIST}"
    echo "Pruned dist after packaging: ${DIST}"
  fi
fi

echo "  Output: ${DIST}"
