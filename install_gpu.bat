@echo off
echo ============================================
echo  Install PyTorch dengan CUDA Support
echo  Untuk: RTX 3050 / RTX 2050
echo ============================================
echo.

echo [1/3] Cek versi CUDA driver...
nvidia-smi
echo.

echo [2/3] Hapus PyTorch lama (CPU only)...
pip uninstall torch torchvision torchaudio -y
echo.

echo [3/3] Install PyTorch dengan CUDA 12.4 (support CUDA 12.5)...
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
echo.

echo ============================================
echo  Verifikasi instalasi...
echo ============================================
python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA tersedia:', torch.cuda.is_available()); print('Nama GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'TIDAK TERDETEKSI')"
echo.
echo Selesai! Silakan jalankan notebook.
pause
