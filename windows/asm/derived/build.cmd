@echo off
setlocal
cd /d "%~dp0..\.."
set "DST=asm\derived\build"
if not exist "%DST%" mkdir "%DST%"
set "TEMP=%CD%\%DST%"
set "TMP=%TEMP%"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
set "PATH=%CUDA_PATH%\bin;%PATH%"
if not defined ASM_PYTHON set "ASM_PYTHON=python"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
rem Recreate 055's host objects, registration stubs and named x64 listings.
nvcc.exe --keep --keep-dir %DST% -O3 -std=c++20 -arch=sm_89 -Xcompiler "/O2 /EHsc /W3 /utf-8 /D_CRT_SECURE_NO_WARNINGS /FA /Faasm\derived\build\\" src\kernels.cu src\dory.cpp -o %DST%\dory.exe || exit /b 1
"%ASM_PYTHON%" -B asm\derived\recover.py join || exit /b 1
rem Only the joined assembly supplies executable device code to the final link.
ptxas.exe -arch=sm_89 -m64 %DST%\assembled.ptx -o %DST%\assembled.cubin || exit /b 1
fatbinary.exe --create="%DST%\assembled.fatbin" -64 --cicc-cmdline="-ftz=0 -prec_div=1 -prec_sqrt=1 -fmad=1 " "--image3=kind=elf,sm=89,file=%DST%\assembled.cubin" "--image3=kind=ptx,sm=89,file=%DST%\assembled.ptx" --embedded-fatbin="%DST%\kernels.fatbin.c" || exit /b 1
cl.exe /std:c++20 -Fo"%DST%\kernels.obj" @%DST%\kernels.obj.res || exit /b 1
cl.exe -Fe"%DST%\dory.exe" @%DST%\dory.exe.res || exit /b 1
dumpbin.exe /nologo /disasm "%DST%\dory.exe" > "%DST%\host.disasm" || exit /b 1
cuobjdump.exe -sass "%DST%\assembled.cubin" > "%DST%\gpu.sass" || exit /b 1
cuobjdump.exe -res-usage "%DST%\assembled.cubin" > "%DST%\gpu.resources" || exit /b 1
"%ASM_PYTHON%" -B asm\derived\recover.py verify || exit /b 1
exit /b 0
