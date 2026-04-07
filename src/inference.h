#pragma once

#include "model.h"

#include <vector>

struct InferenceConfig {
  long logN = 13;
  long logQ = 360;
  long logp = 20;
  long slot_count = 128;
  int limit = 128;
  int max_trees = -1;
};

struct InferenceResult {
  DenseMatrix decrypted_scores;
  std::vector<int> predicted_labels;
  long resolved_logN = 0;
  long resolved_slots = 0;
  long trees_evaluated = 0;
};

InferenceResult run_encrypted_inference(
    const ModelBundle& bundle,
    const DenseMatrix& features,
    const std::vector<double>& coeffs,
    const InferenceConfig& config);
