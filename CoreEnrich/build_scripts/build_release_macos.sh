#!/usr/bin/env bash
# macOS release: universal2 Python 3.11, pyproject wheels, llama (arm Metal + x86 build), PyInstaller.
set -euo pipefail

# python-build-standalone: https://github.com/astral-sh/python-build-standalone/releases
PBS_RELEASE="20260602"
PBS_VERSION="3.11.15"
PYTHON_MM="3.11"

# Metal wheels: arm64 only (https://abetlen.github.io/llama-cpp-python/whl/metal/llama-cpp-python/)
LLAMA_METAL_INDEX="https://abetlen.github.io/llama-cpp-python/whl/metal"
PLATFORMS_X86="macosx_10_9_x86_64 macosx_10_10_x86_64 macosx_11_0_x86_64"
PLATFORMS_ARM="macosx_11_0_arm64 macosx_12_0_arm64"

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
PY_X86="${DOWNLOADS}/py_x86/python/bin/python3"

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
  "${py}" - <<PYEOF
import os, re, shutil, subprocess, sys
from pathlib import Path

root = Path("${ROOT}")
downloads = Path("${DOWNLOADS}")
venvp = Path("${py}")
w_x86 = downloads / "w_x86"
w_arm = downloads / "w_arm"
w_fat = downloads / "w_fat"
metal_index = "${LLAMA_METAL_INDEX}"
platforms_x86 = "${PLATFORMS_X86}".split()
platforms_arm = "${PLATFORMS_ARM}".split()

for d in (w_x86, w_arm, w_fat):
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)

wheel_deps = []
llama_spec = None
bottleneck_spec = None
in_deps = False
with (root / "pyproject.toml").open(encoding="utf-8") as fh:
    for raw in fh:
        line = raw.strip()
        if line.startswith("dependencies = ["):
            in_deps = True
            continue
        if not in_deps:
            continue
        if line.startswith("]"):
            break
        if not line or line.startswith("#"):
            continue
        line = line.split("#", 1)[0].strip().rstrip(",")
        match = re.search(r'"([^"]+)"', line)
        if not match:
            continue
        spec = match.group(1)
        base = spec.split("[")[0].strip().lower()
        if base.startswith("llama-cpp-python"):
            llama_spec = spec
            continue
        if base.startswith("bottleneck"):
            bottleneck_spec = spec
            continue
        wheel_deps.append(spec)

reqs = downloads / "wheel_requirements.txt"
reqs_binary = downloads / "wheel_requirements_binary.txt"
all_specs = wheel_deps + ([bottleneck_spec] if bottleneck_spec else [])
reqs.write_text("\n".join(all_specs) + "\n")
reqs_binary.write_text("\n".join(wheel_deps) + "\n")

common = ["--only-binary=:all:", "--no-cache-dir", "--constraint", str(reqs)]
px = [arg for p in platforms_x86 for arg in ("--platform", p)]
pa = [arg for p in platforms_arm for arg in ("--platform", p)]

subprocess.run([str(venvp), "-m", "pip", "download", "-r", str(reqs_binary)] + common + ["-d", str(w_x86)] + px, check=True)
subprocess.run([str(venvp), "-m", "pip", "download", "-r", str(reqs_binary)] + common + ["-d", str(w_arm)] + pa, check=True)

if not llama_spec:
    print("ERROR: llama-cpp-python dependency not found in pyproject.toml", file=sys.stderr)
    sys.exit(1)

print(f"Downloading llama-cpp-python arm64 Metal wheel ({llama_spec})...")
llama_arm_cmd = (
    [str(venvp), "-m", "pip", "download", "--no-deps"]
    + common
    + ["--extra-index-url", metal_index, "-d", str(w_arm)]
    + pa
    + [llama_spec]
)
if subprocess.run(llama_arm_cmd).returncode:
    print("ERROR: No arm64 Metal wheel for llama-cpp-python.", file=sys.stderr)
    print(f"  Spec: {llama_spec}", file=sys.stderr)
    print(f"  Index: {metal_index}", file=sys.stderr)
    sys.exit(1)

py_x86 = Path("${PY_X86}")
sdkroot = "${SDKROOT}"
if not py_x86.exists():
    print(f"ERROR: x86_64 Python not found at {py_x86}", file=sys.stderr)
    sys.exit(1)
if subprocess.run([str(py_x86), "-c", "pass"]).returncode:
    print("ERROR: Cannot run x86_64 Python (required to build llama-cpp-python for Intel Macs).", file=sys.stderr)
    print("  Run this build on an Intel Mac or install Rosetta on Apple Silicon.", file=sys.stderr)
    sys.exit(1)

print(f"Building llama-cpp-python x86_64 wheel from source ({llama_spec})...")
llama_build_env = os.environ.copy()
llama_build_env["FORCE_CMAKE"] = "1"
llama_build_env["CMAKE_ARGS"] = f"-DCMAKE_OSX_SYSROOT={sdkroot} -DGGML_METAL=ON -DGGML_NATIVE=OFF"
subprocess.run(
    [
        str(py_x86), "-m", "pip", "wheel",
        "--no-deps", "--no-cache-dir", "--no-binary", "llama-cpp-python",
        "-w", str(w_x86), llama_spec,
    ],
    env=llama_build_env,
    check=True,
)

def find_wheels(directory, pkg_name):
    target = pkg_name.lower().replace("_", "-")
    return sorted(
        whl for whl in directory.glob("*.whl")
        if whl.name.split("-")[0].lower().replace("_", "-") == target
    )

if bottleneck_spec:
    print(f"Downloading bottleneck arm64 wheel ({bottleneck_spec})...")
    subprocess.run(
        [str(venvp), "-m", "pip", "download", "--no-deps"]
        + common
        + ["-d", str(w_arm)]
        + pa
        + [bottleneck_spec],
        check=True,
    )
    arm_bn = find_wheels(w_arm, "bottleneck")
    if not arm_bn:
        print("ERROR: bottleneck arm64 wheel missing.", file=sys.stderr)
        sys.exit(1)
    bn_ver = arm_bn[-1].name.split("-")[1]
    print(f"Building bottleneck {bn_ver} x86_64 wheel from source...")
    subprocess.run(
        [
            str(py_x86), "-m", "pip", "wheel",
            "--no-deps", "--no-cache-dir", "--no-binary", "bottleneck",
            "-w", str(w_x86), f"bottleneck=={bn_ver}",
        ],
        check=True,
    )

def merge_wheel_pair(xw, aw):
    pkg, ver = xw.name.split("-")[:2]
    if aw.name.split("-")[:2] != [pkg, ver]:
        raise SystemExit(f"Version mismatch: {xw.name} vs {aw.name}")
    if "universal2" in xw.name or "universal2" in aw.name or xw.name == aw.name:
        shutil.copy(aw if "universal2" in aw.name else xw, w_fat)
        return
    subprocess.run(
        [str(venvp), "-m", "delocate.cmd.delocate_merge", str(xw), str(aw), "-w", str(w_fat)],
        check=True,
    )

for xw in w_x86.glob("*.whl"):
    if xw.name.startswith("llama_cpp_python-"):
        continue
    if "none-any.whl" in xw.name or "universal2" in xw.name:
        shutil.copy(xw, w_fat)
        continue
    pkg, ver = xw.name.split("-")[:2]
    pkg_key = pkg.lower().replace("_", "-")
    arm_matches = [
        aw for aw in w_arm.glob("*.whl")
        if aw.name.split("-")[0].lower().replace("_", "-") == pkg_key
        and aw.name.split("-")[1] == ver
    ]
    if not arm_matches:
        print(
            f"ERROR: No matching arm64 wheel for {xw.name}; "
            "refusing to install a single-arch dependency into the universal build.",
            file=sys.stderr,
        )
        sys.exit(1)
    merge_wheel_pair(xw, arm_matches[0])

llama_x86 = sorted(w for w in w_x86.glob("llama_cpp_python-*.whl") if "none-any" not in w.name)
llama_arm = sorted(w for w in w_arm.glob("llama_cpp_python-*.whl") if "none-any" not in w.name)
if not llama_x86 or not llama_arm:
    print("ERROR: llama-cpp-python x86_64/arm64 wheels missing.", file=sys.stderr)
    sys.exit(1)
print(f"Merging llama-cpp-python: {llama_x86[0].name} + {llama_arm[0].name}")
merge_wheel_pair(llama_x86[0], llama_arm[0])

def wheel_pkg(name):
    return name.split("-")[0].lower().replace("_", "-")

by_pkg = {}
for whl in sorted(w_fat.glob("*.whl"), key=lambda p: p.name):
    pkg = wheel_pkg(whl.name)
    ver = whl.name.split("-")[1]
    prev = by_pkg.get(pkg)
    if prev and prev[1] != ver:
        print(
            f"ERROR: Conflicting wheels for {pkg}: {prev[0].name} vs {whl.name}",
            file=sys.stderr,
        )
        sys.exit(1)
    by_pkg[pkg] = (whl, ver)

whls = [entry[0] for entry in by_pkg.values()]
if not whls:
    print("ERROR: No wheels to install.", file=sys.stderr)
    sys.exit(1)

subprocess.run(
    [str(venvp), "-m", "pip", "install", "--no-deps", "--force-reinstall", *[str(w) for w in whls]],
    check=True,
)
PYEOF
}

# --- main ---

echo "Project root: ${ROOT}"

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
rm -rf "${WORK}" "${DIST}"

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
echo "  venv: ${VENV}"
