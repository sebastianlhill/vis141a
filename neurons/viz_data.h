#pragma once 
#include <vector>

struct VizFrame {
  std::vector<float> logits; 

  int64_t n_elements = 0;
};
