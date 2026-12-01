# Windows packaging roadmap

The first official binary installer targets Linux amd64 as a Debian/Ubuntu `.deb` package.
Windows packaging is deliberately separate because this application currently uses GTK4/libadwaita and PyGObject, which require a Windows GTK runtime and a Windows-specific Python environment.

Planned Windows deliverable:

- `Soñar2D-Generator-Setup-x64.exe` built on a Windows GitHub Actions runner.
- Native Windows GTK4 runtime distribution (MSYS2/MinGW GTK packages) or a future Windows-native UI port.
- Per-user virtual environment and model cache under `%LOCALAPPDATA%`.
- PyTorch setup choices for CPU and supported NVIDIA CUDA builds. AMD Windows GPU support is not promised by this Linux ROCm implementation; it needs a separately verified Windows backend.
- No AI model weights bundled in the installer; first-use downloads remain cached per user.

A Windows installer should only be published after the native GTK frontend, image dialogs, pointer drawing/paint canvas, Python-GI loader, and hardware detection are tested on clean Windows 10/11 systems. The Linux `.deb` must not be reused as a Windows executable.
