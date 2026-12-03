   build-essential cmake
   libglfw3-dev libgl1-mesa-dev libx11-dev
   openmpi-bin libopenmpi-dev

   make
   cd neurons/ggml
   cmake -S . -B build -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF
   cmake --build build --target gpt-2-backend -j
