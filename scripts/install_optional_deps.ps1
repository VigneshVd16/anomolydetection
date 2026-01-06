# PowerShell helper to install optional heavy dependencies for full pipeline
# WARNING: PyTorch installation depends on your OS and CUDA availability. See https://pytorch.org/get-started/locally/

Write-Host "This script will attempt to install optional dependencies (CLIP, MediaPipe, PyTorch)."
Write-Host "If you need CUDA support, please visit: https://pytorch.org/get-started/locally/ and choose the correct command."

$useAuto = Read-Host "Proceed to install CPU-only versions automatically? (Y/N)"
if ($useAuto -ne 'Y' -and $useAuto -ne 'y') {
    Write-Host "Aborting automatic install. You can install manually using optional_requirements.txt."
    exit 0
}

# Install CPU-only PyTorch (safe default)
Write-Host "Installing CPU-only PyTorch..."
python -m pip install --upgrade pip
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Install CLIP from GitHub and MediaPipe
Write-Host "Installing CLIP and MediaPipe (may take a while)..."
python -m pip install --upgrade git+https://github.com/openai/CLIP.git
python -m pip install mediapipe

Write-Host "Installation completed. Note: If you require GPU (CUDA), follow PyTorch official instructions instead."