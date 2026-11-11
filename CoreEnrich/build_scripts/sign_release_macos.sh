#!/usr/bin/env bash
# Sign, notarize, staple, and verify a frozen CoreEnrich app bundle.
set -euo pipefail

APP="${1:-}"
IDENTITY="${COREENRICH_CODESIGN_IDENTITY:-}"
NOTARY_KEYCHAIN_PROFILE="${COREENRICH_NOTARY_KEYCHAIN_PROFILE:-}"

[[ -n "${APP}" && -d "${APP}" ]] || {
  echo "Usage: sign_release_macos.sh /path/to/CoreEnrich.app" >&2
  exit 2
}
[[ -n "${IDENTITY}" ]] || {
  echo "COREENRICH_CODESIGN_IDENTITY is required; refusing an unsigned release." >&2
  exit 1
}
[[ -n "${NOTARY_KEYCHAIN_PROFILE}" ]] || {
  echo "COREENRICH_NOTARY_KEYCHAIN_PROFILE is required for notarization." >&2
  echo "Store it once with: xcrun notarytool store-credentials <profile>" >&2
  exit 1
}

command -v codesign >/dev/null 2>&1 || {
  echo "codesign is required" >&2
  exit 1
}
command -v xcrun >/dev/null 2>&1 || {
  echo "xcrun is required" >&2
  exit 1
}
command -v file >/dev/null 2>&1 || {
  echo "file is required" >&2
  exit 1
}

sign_path() {
  codesign \
    --force \
    --options runtime \
    --timestamp \
    --sign "${IDENTITY}" \
    "$1"
}

is_bundle_dir() {
  local base
  [[ -d "$1" ]] || return 1
  base="$(basename "$1")"
  case "${base}" in
    *.framework|*.xpc|*.bundle|*.kext|*.app) return 0 ;;
    *) return 1 ;;
  esac
}

echo "Signing nested code in ${APP}..."
while IFS= read -r -d '' path; do
  if [[ "${path}" == "${APP}" ]]; then
    continue
  fi
  if is_bundle_dir "${path}"; then
    sign_path "${path}"
    continue
  fi
  if [[ -f "${path}" ]] && file -b "${path}" | grep -q "Mach-O"; then
    sign_path "${path}"
  fi
done < <(find "${APP}" -depth -print0)

echo "Signing ${APP} with hardened runtime..."
sign_path "${APP}"
codesign --verify --deep --strict --verbose=2 "${APP}"

NOTARY_BASE="$(mktemp -t coreenrich-notary)"
NOTARY_ZIP="${NOTARY_BASE}.zip"
trap 'rm -f "${NOTARY_BASE}" "${NOTARY_ZIP}"' EXIT
ditto -c -k --keepParent "${APP}" "${NOTARY_ZIP}"

echo "Submitting ${APP} for Apple notarization..."
xcrun notarytool submit "${NOTARY_ZIP}" \
  --keychain-profile "${NOTARY_KEYCHAIN_PROFILE}" \
  --wait

xcrun stapler staple "${APP}"
xcrun stapler validate "${APP}"
codesign --verify --deep --strict --verbose=2 "${APP}"
spctl --assess --type execute --verbose=2 "${APP}"
echo "macOS signing, notarization, and Gatekeeper verification passed."
