@echo off
rem Builds and times the same kernels in CUDA and Direct3D 12. Needs nothing beyond Visual Studio, CUDA and the Windows SDK.
cd /d "%~dp0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0\bin;%PATH%"
if not exist build mkdir build
nvcc -O3 -std=c++20 -arch=sm_89 -Wno-deprecated-declarations cuda.cu -o build\cuda.exe || exit /b 1
for %%k in (gemv norm) do dxc -nologo -T cs_6_6 -HV 2021 -O3 -denorm preserve -E %%k d3d12.hlsl -Fo build\%%k.dxil || exit /b 1
cl /nologo /O2 /std:c++20 /EHsc /Fobuild\ d3d12.cpp /Fe:build\d3d12.exe d3d12.lib dxgi.lib || exit /b 1
build\cuda.exe
build\d3d12.exe
