@echo off
rem Builds the pinned llama.cpp fork with the flags NVIDIA documents for CUDA, only for this GPU. Get the source and the GGUF
rem first, as scripts/setup_baseline.sh does (same commit, revision and checksum).
cd /d "%~dp0..\.."
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.0"
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
set "PATH=%CUDA_PATH%\bin\x64;C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;%PATH%"
cmake -G Ninja -S third_party\llama.cpp-dory -B third_party\llama.cpp-dory\build-cuda -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DGGML_NATIVE=OFF -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_CUDA_COMPILER="%CUDA_PATH%\bin\nvcc.exe" -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_OPENSSL=OFF || exit /b 1
cmake --build third_party\llama.cpp-dory\build-cuda --target llama-server --parallel 14 || exit /b 1
third_party\llama.cpp-dory\build-cuda\bin\llama-server.exe --list-devices
