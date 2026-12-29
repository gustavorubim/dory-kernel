build/dory: src/dory.mm src/kernels.metal src/shared.h src/guesser.h src/guesser.bin
	mkdir -p build
	/usr/bin/clang++ -std=c++23 -O3 -fobjc-arc -Wall -Wno-c23-extensions src/dory.mm -framework Foundation -framework Metal -o $@
