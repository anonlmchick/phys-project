#pragma once

#include <planetary/gravity.hpp>

#include <cuda_runtime.h>

#include <memory>

namespace planetary {

struct GravityTreeOptions {

  double theta = 0.5;

  bool quadrupole = true;
};

class GravityTree {
public:
  explicit GravityTree(int count);
  ~GravityTree();

  GravityTree(const GravityTree &) = delete;
  GravityTree &operator=(const GravityTree &) = delete;
  GravityTree(GravityTree &&) = delete;
  GravityTree &operator=(GravityTree &&) = delete;

  void launch(const GravityBody *bodies, GravityField *fields, GravityTreeOptions options = {},
              cudaStream_t stream = nullptr);

private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}
