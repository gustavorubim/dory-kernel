@echo off
rem Builds windows\build\dory.exe with Visual Studio 2022 and the CUDA toolkit.
setlocal
cd /d "%~dp0"
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul 2>nul
if not exist build mkdir build
nvcc -O3 -std=c++20 -arch=sm_89 -Xcompiler "/O2 /EHsc /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS" src\kernels.cu src\dory.cpp -o build\dory.exe
