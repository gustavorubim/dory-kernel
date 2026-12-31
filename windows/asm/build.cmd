@echo off
setlocal
cd /d "%~dp0"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist build mkdir build
set "TEMP=%CD%\build"
set "TMP=%TEMP%"
if not defined ASM_PYTHON set "ASM_PYTHON=python"
"%ASM_PYTHON%" -B src\expand.py build\pipeline.ptx || exit /b 1
"%CUDA_PATH%\bin\ptxas.exe" -arch=sm_89 -v -o build\pipeline.cubin build\pipeline.ptx || exit /b 1
"%CUDA_PATH%\bin\ptxas.exe" -arch=sm_89 -v -o build\prepare.cubin src\gpu\prepare.ptx || exit /b 1
rem CUDA 13's cuda.lib adds a compiled driver loader. Use plain import thunks.
lib /nologo /machine:x64 /def:src\include\nvcuda.def /out:build\nvcuda.lib || exit /b 1
call :binary dory src\host\main.asm || exit /b 1
dumpbin /nologo /imports build\dory.exe > build\dory.imports || exit /b 1
if /i not "%~1"=="tests" exit /b 0

"%CUDA_PATH%\bin\ptxas.exe" -arch=sm_89 -v -o build\formats.cubin src\gpu\formats.ptx || exit /b 1
call :binary formats src\host\formats.asm || exit /b 1
dumpbin /nologo /imports build\formats.exe > build\formats.imports || exit /b 1
for %%T in (head prepare selection condition record trace generation) do (
  call :binary %%T tests\%%T.asm
  if errorlevel 1 exit /b 1
)
call :binary device_trace tests\trace.asm /DPTX_BODY || exit /b 1
call :binary steps tests\trace.asm /DPTX_BODY /DSTEP_TRACE || exit /b 1
call :binary replay tests\generation.asm /DPTX_VERIFY /Itests || exit /b 1
call :binary policy tests\generation.asm /DAUDIT /DPTX_BODY || exit /b 1
call :binary policy_bridge tests\generation.asm /DAUDIT || exit /b 1
call :binary diagnostic src\host\main.asm /DHOST_DIAGNOSTIC /Itests || exit /b 1
exit /b 0

:binary
ml64 /nologo /c /I src\include /I src\host %3 %4 /Fo"build\%1.obj" "%2" || exit /b 1
link /nologo /machine:x64 /subsystem:console /nodefaultlib /entry:start /dynamicbase /nxcompat /out:build\%1.exe build\%1.obj kernel32.lib build\nvcuda.lib || exit /b 1
exit /b 0
