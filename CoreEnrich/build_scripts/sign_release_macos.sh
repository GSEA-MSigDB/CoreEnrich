#!/usr/bin/env bash
# Sign, notarize, staple, and verify a frozen CoreEnrich app bundle.
set -euo pipefail

APP="${1:-}"
IDENTITY="${COREENRICH_CODESIGN_IDENTITY:-}"
APPLE_ID="${APPLE_ID:-}"
APPLE_TEAM_ID="${APPLE_TEAM_ID:-}"
APPLE_APP_PASSWORD="${APPLE_APP_SPECIFIC_PASSWORD:-}"

[[ -n "${APP}" && -d "${APP}" ]] || {
  echo "Usage: sign_release_macos.sh /path/to/CoreEnrich.app" >&2
  exit 2
}
[[ -n "${IDENTITY}" ]] || {
  echo "COREENRICH_CODESIGN_IDENTITY is required; refusing an unsigned release." >&2
  exit 1
}
[[ -n "${APPLE_ID}" && -n "${APPLE_TEAM_ID}" && -n "${APPLE_APP_PASSWORD}" ]] || {
  echo "APPLE_ID, APPLE_TEAM_ID, and APPLE_APP_SPECIFIC_PASSWORD are required for notarization." >&2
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

echo "Signing ${APP} with hardened runtime..."
codesign \
  --force \
  --deep \
  --options runtime \
  --timestamp \
  --sign "${IDENTITY}" \
  "${APP}"
codesign --verify --deep --strict --verbose=2 "${APP}"

NOTARY_BASE="$(mktemp -t coreenrich-notary)"
NOTARY_ZIP="${NOTARY_BASE}.zip"
trap 'rm -f "${NOTARY_BASE}" "${NOTARY_ZIP}"' EXIT
ditto -c -k --keepParent "${APP}" "${NOTARY_ZIP}"

echo "Submitting ${APP} for Apple notarization..."
xcrun notarytool submit "${NOTARY_ZIP}" \
  --apple-id "${APPLE_ID}" \
  --team-id "${APPLE_TEAM_ID}" \
  --password "${APPLE_APP_PASSWORD}" \
  --wait

xcrun stapler staple "${APP}"
xcrun stapler validate "${APP}"
codesign --verify --deep --strict --verbose=2 "${APP}"
spctl --assess --type execute --verbose=2 "${APP}"
echo "macOS signing, notarization, and Gatekeeper verification passed."
