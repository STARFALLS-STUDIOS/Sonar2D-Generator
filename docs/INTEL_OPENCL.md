# Intel integrated graphics detection and acceleration

Soñar2D distinguishes **an Intel display GPU being present** from **a usable GPU compute backend**. The PCI device may render the desktop while OpenCL and PyTorch XPU are unavailable.

## Intel HD Graphics 4400 / Haswell

The PCI identifier `8086:041e` maps to desktop Intel HD Graphics 4400 (Haswell / Gen7); `0a16` is a mobile HD 4400 identifier. Soñar2D reads the PCI ID, kernel driver and DRM render node from Linux sysfs. It can therefore report the graphics controller even when `/etc/OpenCL/vendors/` is absent and `clinfo -l` lists zero OpenCL platforms.

For this GPU generation, the expected Soñar2D status when no compatible OpenCL ICD is installed is:

- **GPU:** Intel HD Graphics 4400 detected.
- **Kernel driver:** normally `i915` (reported from the running system rather than assumed).
- **GPU compute:** limited; no supported PyTorch GPU backend.
- **PyTorch XPU:** unavailable for Haswell / Gen7; PyTorch XPU is not supported on this GPU generation.
- **OpenCL:** unavailable until a working Intel GPU OpenCL context is detected.
- **AI inference:** CPU.

The Settings list does not offer Intel OpenCL while a working Intel GPU context is unavailable. A PCI device or `/dev/dri/renderD128` node alone is not proof of OpenCL support.

## OpenCL legacy-driver situation

Intel HD Graphics 4400 is Gen7/Haswell. Intel's current PyTorch XPU validated-device list does not include this generation. Intel's current Compute Runtime does not target Haswell Gen7; the historical Beignet project lists Haswell, but it is an old driver stack and may not work with a modern Ubuntu kernel, LLVM, or Mesa installation. Soñar2D **does not install Beignet, replace i915, change kernel parameters, or add third-party PPAs**.

If you already have a trusted compatible ICD installed, check it with:

```bash
clinfo -l
```

A working Intel GPU path must list an Intel GPU platform/device and pass OpenCL context creation. If the result is `Number of platforms: 0`, keep Soñar2D on Auto/CPU. Do not install the Intel OpenCL Python binding as a substitute for the missing system driver; PyOpenCL is only a host binding.

## Optional video decode capability

Haswell hardware has historical VA-API decode support through the `i965` driver for supported codecs. This is separate from OpenCL and PyTorch. The current Soñar2D sprite and motion-capture pipelines do not treat VA-API availability as AI/GPU inference and do not claim hardware decoding unless the actual input decoder is configured to use it. Check system support with `vainfo` where available.

## Soñar2D behavior

| Capability | Intel HD Graphics 4400 |
|---|---|
| Desktop rendering through `i915` | Detected by the OS |
| PyTorch XPU / Diffusers inference | Not supported; use CPU |
| OpenCL image kernels | Only if a working Intel GPU ICD/context is present; otherwise hidden and unavailable |
| Motion capture / MediaPipe | CPU |
| Rigging and coordinate processing | CPU |
| Video decode | Do not assume acceleration; depends on the system decoder/VA-API configuration |

## Diagnostic commands

```bash
lspci -nnk | grep -A3 -Ei 'VGA|3D|Display'
ls -l /dev/dri/
ls -l /etc/OpenCL/vendors/ 2>/dev/null || true
clinfo -l
```

## References

- [Intel legacy GPU PCI ID list](https://dgpu-docs.intel.com/overview/supported-hardware/legacy-gpus.html) — identifies Haswell device IDs including `041e` as HD Graphics 4400.
- [Beignet supported targets](https://www.freedesktop.org/projects/beignet/) — historical Haswell OpenCL support; old driver project.
- [Intel Compute Runtime legacy FAQ](https://sources.debian.org/src/intel-compute-runtime/22.43.24595.41-1/FAQ.md) — platforms older than Gen8 are directed to Beignet.
- [PyTorch XPU hardware notes](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) — supported Intel GPU backend information.
- [Debian hardware video acceleration guide](https://wiki.debian.org/HardwareVideoAcceleration) — Intel `i965` VA-API support for older hardware.
