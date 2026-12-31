#!/usr/bin/env bash
# Upstream code at the exact commits used (both MIT). AnomLLM supplies the synthetic generators imported by src/data.py.
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p third_party; cd third_party
[ -d AnomLLM ] || git clone -q https://github.com/Rose-STL-Lab/AnomLLM.git
git -C AnomLLM checkout -q bf7827dfd63e5cd134f5b2412efc54175e5aee72
[ -d ESA-ADB ] || git clone -q https://github.com/kplabs-pl/ESA-ADB.git
git -C ESA-ADB checkout -q 67194d389c4aa33a9a61fa0715ebdac3002b11b2
