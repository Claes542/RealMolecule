#!/bin/bash
# RealQM benchmark on a rented Linux GPU machine (NVIDIA), headless Chrome with WebGPU over Vulkan.
# 2026-12-15, untested on Linux: the first run is the test. Written for Ubuntu 22.04/24.04 (RunPod, Lambda, vast.ai, AWS).
#
#   bash run_cloud.sh            probe + formaldehyde + chignolin + villin   (about 45 min on a fast GPU)
#   bash run_cloud.sh probe      only check that WebGPU works and print the GPU limits (1 minute)
#   bash run_cloud.sh size       villin at 600^3 and 800^3 (large-memory GPUs)
#
# Results: results/<test>.log (raw console lines) and results/SUMMARY.txt. Send back the results folder.
#
# CONTAINERS (RunPod, vast.ai): the GPU must be exposed for graphics, not only CUDA, or Vulkan sees no GPU.
# Set the environment variable NVIDIA_DRIVER_CAPABILITIES=all in the pod/template BEFORE starting it.
set -u
cd "$(dirname "$0")"
MODE=${1:-all}
mkdir -p results
SUM=results/SUMMARY.txt
say() { echo "$@" | tee -a $SUM; }

# ---------- 0. the benchmark files (download them if this script was copied alone) ----------
if [ ! -f h2_beta.html ]; then
  echo "fetching realqm_bench.zip from the gallery"
  wget -q https://claes542.github.io/RealMolecule/realqm_bench.zip -O /tmp/realqm_bench.zip && unzip -oq /tmp/realqm_bench.zip -d /tmp/rb \
    && cp -r /tmp/rb/realqm_bench/* . 2>/dev/null || cp -r /tmp/rb/* .
fi
[ -f webgpu_probe.html ] || { echo "webgpu_probe.html missing"; exit 1; }

# ---------- 1. packages: Chrome, Vulkan loader, tools ----------
SUDO=""; [ "$(id -u)" != 0 ] && SUDO=sudo
if ! command -v google-chrome >/dev/null; then
  $SUDO apt-get update -qq
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq wget unzip python3 libvulkan1 vulkan-tools >/dev/null
  wget -q https://dl.google.com/linux/direct/google-chrome-stable_current_amd64.deb -O /tmp/chrome.deb
  $SUDO DEBIAN_FRONTEND=noninteractive apt-get install -y -qq /tmp/chrome.deb >/dev/null
fi
# NVIDIA Vulkan driver entry (often missing inside containers even when the driver library is mounted)
if ! ls /usr/share/vulkan/icd.d/nvidia_icd.json /etc/vulkan/icd.d/nvidia_icd.json >/dev/null 2>&1; then
  if ldconfig -p | grep -q libGLX_nvidia.so.0; then
    $SUDO mkdir -p /usr/share/vulkan/icd.d
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3"}}' | $SUDO tee /usr/share/vulkan/icd.d/nvidia_icd.json >/dev/null
    echo "wrote /usr/share/vulkan/icd.d/nvidia_icd.json"
  else
    echo "WARNING: libGLX_nvidia.so.0 not found: the container lacks the graphics part of the driver (set NVIDIA_DRIVER_CAPABILITIES=all)"
  fi
fi

say "==== $(date -u)  $(hostname)"
say "GPU: $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>/dev/null || echo 'nvidia-smi not available')"
say "Chrome: $(google-chrome --version 2>/dev/null)"
say "Vulkan: $(vulkaninfo --summary 2>/dev/null | grep -m1 -E 'deviceName' | sed 's/ *deviceName *= *//' || echo 'vulkaninfo failed')"

# ---------- 2. local web server ----------
PORT=8770
python3 -m http.server $PORT --bind 127.0.0.1 >/dev/null 2>&1 &
SRV=$!; trap 'kill $SRV 2>/dev/null' EXIT
sleep 1

# ---------- 3. headless Chrome runner ----------
# run <name> <page?query> <max_seconds> <stop_regex>
run() {
  local name=$1 url=$2 secs=$3 stop=$4 log=results/$1.log prof
  prof=$(mktemp -d)
  : > $log
  google-chrome --headless=new --no-sandbox --use-angle=vulkan --enable-features=Vulkan --disable-vulkan-surface \
    --enable-unsafe-webgpu --ignore-gpu-blocklist --disable-background-timer-throttling --disable-renderer-backgrounding \
    --enable-logging=stderr --v=0 --user-data-dir=$prof --window-size=1100,800 \
    "http://127.0.0.1:$PORT/$url" 2>&1 | grep --line-buffered -E 'CONSOLE|rror' >> $log &
  local t=0
  while [ $t -lt $secs ]; do
    sleep 5; t=$((t+5))
    grep -qE "$stop" $log && break
  done
  pkill -f -- "user-data-dir=$prof" 2>/dev/null; sleep 2; pkill -9 -f -- "user-data-dir=$prof" 2>/dev/null
  rm -rf $prof
  echo $t
}
# per-step time from 'Step N: ... (X ms/K steps)' lines, skipping the first 10 (setup and early box rebuilds)
steps() {
  local v; v=$(grep -oE 'Step [0-9]+:.*\(([0-9]+)ms/([0-9]+)steps\)' $1 | sed -E 's/.*\(([0-9]+)ms\/([0-9]+)steps\)/\1 \2/' |
    awk 'NR>10{print $1/$2}' | sort -n)
  [ -z "$v" ] && { echo "no step lines"; return; }
  echo "$v" | awk '{v[NR]=$1; s+=$1} END{printf "%d frames, per step: median %.0f ms, mean %.0f ms\n", NR, v[int((NR+1)/2)], s/NR}'
}
last() { grep -oE 'Step [0-9]+: E=[-0-9.]+' $1 | tail -1; }

B="mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&nmax=400&reset&beta=1&betaiso=1&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&pc=5&normint=1&mg=1"
LOC="blog=50&betasc=50&pot=local&locbox=1&locwall=1000"

# ---------- 4. tests ----------
t=$(run probe webgpu_probe.html 60 PROBE_DONE)
grep -oE 'PROBE [^"]*' results/probe.log | sed 's/^PROBE /  /' | tee -a $SUM
if ! grep -q 'PROBE_DONE ok' results/probe.log; then
  say "WebGPU did not start. Look at results/probe.log; check NVIDIA_DRIVER_CAPABILITIES=all and 'vulkaninfo --summary'."
  exit 1
fi
[ "$MODE" = probe ] && exit 0
NSB=$(grep -oE 'maxStorageBuffersPerShaderStage=[0-9]+' results/probe.log | head -1 | cut -d= -f2)
if [ -n "$NSB" ] && [ "$NSB" -lt 9 ]; then B="$B&coremask=0"; say "maxStorageBuffersPerShaderStage=$NSB < 9: running with coremask=0"; fi

if [ "$MODE" = all ]; then
  t=$(run formaldehyde "h2_beta.html?$B&blog=300&betasc=250&stopdrho=3e-5&h=0.1&box=16&mol=formaldehyde&pot=direct" 900 'CONVERGED|evice lost')
  say "formaldehyde (correctness; M4 laptop: CONVERGED at step 2250, <E>=-22.518502, 115 s): $t s"
  say "  $(grep -oE 'CONVERGED[^"]*' results/formaldehyde.log | tail -1)"
  say "  $(steps results/formaldehyde.log)"

  t=$(run chignolin "h2_beta.html?$B&$LOC&h=0.115&box=34.5&mol=chignolin" 600 'evice lost|DEVICE LOST')
  say "chignolin 300^3 (M4 laptop: 0.79 s/step mean, 0.66 median): $t s, last $(last results/chignolin.log)"
  say "  $(steps results/chignolin.log)"

  t=$(run villin "h2_beta.html?$B&$LOC&h=0.18&box=54&mol=villin" 1500 'evice lost|DEVICE LOST')
  say "villin 300^3 (M4 laptop: 3.41 s/step mean, 2.91 median): $t s, last $(last results/villin.log)"
  say "  $(steps results/villin.log)"
fi

if [ "$MODE" = size ] || [ "$MODE" = all ]; then
  for nh in "600 0.09" "800 0.0675"; do
    set -- $nh
    t=$(run villin_$1 "h2_beta.html?$B&$LOC&h=$2&box=54&mol=villin&nmax=$1" 1200 'evice lost|DEVICE LOST')
    say "villin $1^3: $t s, last $(last results/villin_$1.log)"
    say "  $(steps results/villin_$1.log)"
    say "  GPU memory at end: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader 2>/dev/null)"
  done
fi
say "==== done $(date -u)"
