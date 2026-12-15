# RealQM speed benchmark (molecule.js, commit b680751, 2026-12-15)

Serve this folder and open the three URLs in Chrome with WebGPU:

    cd realqm_bench && python3 -m http.server 8770

Chrome: on Mac and Windows WebGPU is on by default. On Linux with NVIDIA start Chrome with
`--enable-unsafe-webgpu --enable-features=Vulkan` (untested with this code). Keep the window visible and the
screen unlocked: WebGPU stalls behind a locked screen. The page loads p5.js from cdnjs, so it needs an internet connection.

Online, without downloading: the same tests run from the gallery,
https://claes542.github.io/RealMolecule/gallery.html#protein-speed

Read the browser console (View > Developer > JavaScript Console). Each `Step N: E=... (X ms/2steps)` line gives
the GPU time of one frame; time per step = X/2 ms. Record the median over the run. Also note the GPU, its memory,
and the Chrome version.

## 1. Correctness: formaldehyde, direct path (laptop: about 2 minutes)

    http://127.0.0.1:8770/h2_beta.html?mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=300&nmax=400&reset&beta=1&betaiso=1&betasc=250&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&stopdrho=3e-5&h=0.1&box=16&mol=formaldehyde&pc=5&normint=1&mg=1&pot=direct

Laptop reference (Apple M4): `CONVERGED ... at step 2250: <E>=-22.518502`, T=16.24652 V_eK=-87.97307
V_ee=31.59524 V_KK=17.61280, 115 s wall. Another GPU should agree to about 1e-5 Ha (float rounding differs);
the step count may differ by a few hundred.

## 2. Speed: whole chignolin, 138 atoms, 369 domains, 300^3 mesh (local path)

    http://127.0.0.1:8770/h2_beta.html?mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=50&nmax=400&reset&beta=1&betaiso=1&betasc=50&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&h=0.115&box=34.5&mol=chignolin&pot=local&locbox=1&locwall=1000&pc=5&normint=1&mg=1

Laptop: 0.79 s/step mean, 0.66 median. Run about 10 minutes. Setup (box layout, wall sum) takes about 1 minute
before the first step; the boxes are rebuilt a few times early on (about 30-60 s each).

## 3. Speed: villin headpiece HP36, 596 atoms, 1481 domains, 300^3 mesh (local path)

    http://127.0.0.1:8770/h2_beta.html?mode=gen&betanowall=1&rcC=0.684&rcN=0.549&rcO=0.453&inner=1&conv=0.00003&blog=50&nmax=400&reset&beta=1&betaiso=1&betasc=50&betamix=0.5&chg=250&freezeat=250&win=100000&dv=1.2&h=0.18&box=54&mol=villin&pot=local&locbox=1&locwall=1000&pc=5&normint=1&mg=1

Laptop: 3.41 s/step mean, 2.91 median; about 1 GB of local boxes; not converged in 434 steps (energy within
about +-15 Ha after the walls freeze at step 250). Run 20-30 minutes.

## 4. Size (bigger machines only)

Repeat 3 with a finer mesh: add `&nmax=600` and set `h=0.09` (600^3), or `&nmax=800` and `h=0.0675` (800^3); the box stays 54 bohr, so the
grid is box/h.
Note whether it starts, the memory used, the s/step, and any 'device lost' message. A single field at 800^3
is 2 GB; a GPU or browser buffer limit below that will refuse it.

## What these numbers mean

Speed and capacity only. Whole-protein runs on one mesh (the local path) are not yet validated: on formaldehyde
the local path sits 39 mHa above the direct path. The validated route is pieces checked against Hartree-Fock.

## 5. On a rented cloud GPU (Linux, NVIDIA): `run_cloud.sh`

    bash run_cloud.sh probe     # 1 minute: does WebGPU start, which GPU, which limits
    bash run_cloud.sh           # probe + tests 1-3 + the size test, about 1 hour; results in results/SUMMARY.txt

Installs Chrome and the Vulkan loader (apt, Ubuntu 22.04/24.04), serves this folder on 127.0.0.1:8770 and runs each
test in headless Chrome (`--headless=new --use-angle=vulkan --enable-features=Vulkan --enable-unsafe-webgpu`), reading
the console lines from Chrome's log. Untested on Linux so far; the probe page `webgpu_probe.html` was checked in
headless Chrome on the M4.

- In containers (RunPod, vast.ai) set `NVIDIA_DRIVER_CAPABILITIES=all` before the pod starts, or Vulkan sees no GPU.
- The solver binds 9 storage buffers in one kernel (the per-cell core mask). If the probe reports
  `maxStorageBuffersPerShaderStage` below 9, add `&coremask=0` to the URLs (slower whole-protein steps).
- Send back the `results` folder.
