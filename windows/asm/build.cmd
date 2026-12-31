@echo off
setlocal
cd /d "%~dp0"
if not defined CUDA_PATH set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul || exit /b 1
if not exist build mkdir build
set "TEMP=%CD%\build"
set "TMP=%TEMP%"
"%CUDA_PATH%\bin\ptxas.exe" -arch=sm_89 -v -o build\formats.cubin src\gpu\formats.ptx || exit /b 1
"%CUDA_PATH%\bin\ptxas.exe" -arch=sm_89 -v -o build\prepare.cubin src\gpu\prepare.ptx || exit /b 1
ml64 /nologo /c /I src\include /I src\host /Fo"build\formats.obj" src\host\formats.asm || exit /b 1
rem CUDA 13's cuda.lib adds a compiled driver loader. Use plain import thunks.
lib /nologo /machine:x64 /def:src\include\nvcuda.def /out:build\nvcuda.lib || exit /b 1
link /nologo /machine:x64 /subsystem:console /nodefaultlib /entry:start /dynamicbase /nxcompat /out:build\formats.exe build\formats.obj kernel32.lib build\nvcuda.lib || exit /b 1
dumpbin /nologo /imports build\formats.exe > build\formats.imports || exit /b 1
for %%T in (head prepare selection condition record trace generation) do (
  ml64 /nologo /c /I src\include /I src\host /Fo"build\%%T.obj" tests\%%T.asm || exit /b 1
  link /nologo /machine:x64 /subsystem:console /nodefaultlib /entry:start /dynamicbase /nxcompat /out:build\%%T.exe build\%%T.obj kernel32.lib build\nvcuda.lib || exit /b 1
)
ml64 /nologo /c /DHOST_DIAGNOSTIC /I tests /I src\include /I src\host /Fo"build\diagnostic.obj" src\host\main.asm || exit /b 1
link /nologo /machine:x64 /subsystem:console /nodefaultlib /entry:start /dynamicbase /nxcompat /out:build\diagnostic.exe build\diagnostic.obj kernel32.lib build\nvcuda.lib || exit /b 1
