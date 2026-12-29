@echo off
setlocal
cd /d "%~dp0"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
nvcc -O3 -std=c++20 -arch=sm_89 -Xcompiler "/O2 /EHsc /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS" train.cu -o train.exe
