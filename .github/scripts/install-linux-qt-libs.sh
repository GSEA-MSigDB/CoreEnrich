#!/usr/bin/env bash
# PySide6.QtGui links libEGL/libOpenGL at import time even with
# QT_QPA_PLATFORM=offscreen. GitHub's Ubuntu runners do not ship them.
set -euo pipefail

sudo apt-get update
sudo apt-get install -y --no-install-recommends \
  libdbus-1-3 \
  libegl1 \
  libegl-mesa0 \
  libfontconfig1 \
  libgl1 \
  libgles2 \
  libglib2.0-0 \
  libopengl0 \
  libxcb-cursor0 \
  libxcb-icccm4 \
  libxcb-image0 \
  libxcb-keysyms1 \
  libxcb-randr0 \
  libxcb-render-util0 \
  libxcb-shape0 \
  libxcb-xinerama0 \
  libxcb-xinput0 \
  libxcb-xfixes0 \
  libxkbcommon0 \
  libxkbcommon-x11-0
sudo ldconfig
ldconfig -p | grep -F libEGL.so.1
test -e /usr/lib/x86_64-linux-gnu/libEGL.so.1
