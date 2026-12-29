build/dory: src/dory.mm src/kernels.metal src/shared.h src/cpu.h
	mkdir -p build
	/usr/bin/clang++ -std=c++23 -O3 -mcpu=apple-m4 -fobjc-arc -Wall -Wno-c23-extensions src/dory.mm -framework Foundation -framework Metal -o $@
