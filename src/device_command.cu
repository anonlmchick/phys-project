#include "planetary/gravity.hpp"
#include <cuda_runtime_api.h>
#include <ostream>
#include <stdexcept>

namespace planetary {

void print_device(std::ostream &out) {
  int device_count = 0;
  cudaError_t err = cudaGetDeviceCount(&device_count);
  if (err != cudaSuccess) {
    throw std::runtime_error("CUDA unavailable: " + std::string(cudaGetErrorString(err)));
  }
  if (device_count == 0) {
    throw std::runtime_error("CUDA unavailable: no CUDA devices found");
  }

  cudaDeviceProp props = cuda_device();

  int driver_version = 0;
  err = cudaDriverGetVersion(&driver_version);
  if (err != cudaSuccess) {
    throw std::runtime_error("failed to get CUDA driver version: " +
                             std::string(cudaGetErrorString(err)));
  }

  int runtime_version = 0;
  err = cudaRuntimeGetVersion(&runtime_version);
  if (err != cudaSuccess) {
    throw std::runtime_error("failed to get CUDA runtime version: " +
                             std::string(cudaGetErrorString(err)));
  }

  out << "device: " << props.name << '\n'
      << "compute capability: " << props.major << '.' << props.minor << '\n'
      << "total global memory: " << props.totalGlobalMem << " bytes\n"
      << "driver version: " << driver_version << '\n'
      << "runtime version: " << runtime_version << '\n';
}

}
