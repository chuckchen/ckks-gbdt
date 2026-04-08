#include "inference.h"
#include "model.h"

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

double micro_f1(const std::vector<int>& truth, const std::vector<int>& pred) {
  long tp = 0;
  long fp = 0;
  long fn = 0;
  for (std::size_t i = 0; i < truth.size(); ++i) {
    if (truth[i] == pred[i]) {
      ++tp;
    } else {
      ++fp;
      ++fn;
    }
  }
  const double precision = tp == 0 ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fp);
  const double recall = tp == 0 ? 0.0 : static_cast<double>(tp) / static_cast<double>(tp + fn);
  if (precision + recall == 0.0) {
    return 0.0;
  }
  return 2.0 * precision * recall / (precision + recall);
}

std::vector<int> exact_predictions(const DenseMatrix& scores) {
  std::vector<int> pred(scores.rows.size(), 0);
  for (std::size_t row = 0; row < scores.rows.size(); ++row) {
    if (scores.rows[row].size() == 1) {
      pred[row] = scores.rows[row][0] >= 0.0 ? 1 : 0;
    } else {
      int best = 0;
      double best_score = scores.rows[row][0];
      for (std::size_t col = 1; col < scores.rows[row].size(); ++col) {
        if (scores.rows[row][col] > best_score) {
          best_score = scores.rows[row][col];
          best = static_cast<int>(col);
        }
      }
      pred[row] = best;
    }
  }
  return pred;
}

double mean_abs_gap(const DenseMatrix& lhs, const DenseMatrix& rhs) {
  double total = 0.0;
  long count = 0;
  const std::size_t row_count = std::min(lhs.rows.size(), rhs.rows.size());
  for (std::size_t i = 0; i < row_count; ++i) {
    const std::size_t col_count = std::min(lhs.rows[i].size(), rhs.rows[i].size());
    for (std::size_t j = 0; j < col_count; ++j) {
      total += std::abs(lhs.rows[i][j] - rhs.rows[i][j]);
      ++count;
    }
  }
  return count == 0 ? 0.0 : total / static_cast<double>(count);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::cerr << "usage: xiao2019_repro <model.txt> <features.csv> <labels.txt> <scores.csv> <coeffs.txt> [limit] [max_trees] [--limit N] [--max-trees N] [--logN N] [--logQ N] [--logp N] [--slots N] [--backend heaan|seal]\n";
    return 1;
  }

  try {
    auto bundle = load_model_bundle(argv[1]);
    auto features = load_feature_matrix(argv[2]);
    auto labels = load_labels(argv[3]);
    auto scores = load_score_matrix(argv[4]);
    auto coeffs = load_coefficients(argv[5]);

    InferenceConfig config;
    config.limit = std::min<int>(128, static_cast<int>(features.rows.size()));
    config.slot_count = config.limit;

    int positional_count = 0;
    for (int i = 6; i < argc; ++i) {
      const std::string arg = argv[i];
      if (arg == "--limit" || arg == "--max-trees" || arg == "--logN" || arg == "--logQ" || arg == "--logp" ||
          arg == "--slots" || arg == "--backend") {
        if (i + 1 >= argc) {
          throw std::runtime_error("Missing value for " + arg);
        }
        const std::string value = argv[++i];
        if (arg == "--limit") {
          config.limit = std::stoi(value);
        } else if (arg == "--max-trees") {
          config.max_trees = std::stoi(value);
        } else if (arg == "--logN") {
          config.logN = std::stol(value);
        } else if (arg == "--logQ") {
          config.logQ = std::stol(value);
        } else if (arg == "--logp") {
          config.logp = std::stol(value);
        } else if (arg == "--slots") {
          config.slot_count = std::stol(value);
        } else if (arg == "--backend") {
          config.backend = value;
        }
        continue;
      }

      if (arg.rfind("--", 0) == 0) {
        throw std::runtime_error("Unknown flag: " + arg);
      }

      if (positional_count == 0) {
        config.limit = std::stoi(arg);
        config.slot_count = config.limit;
      } else if (positional_count == 1) {
        config.max_trees = std::stoi(arg);
      } else {
        throw std::runtime_error("Too many positional arguments");
      }
      ++positional_count;
    }

    config.limit = std::min<int>(config.limit, static_cast<int>(features.rows.size()));
    config.limit = std::min<int>(config.limit, static_cast<int>(labels.size()));
    config.limit = std::min<int>(config.limit, static_cast<int>(scores.rows.size()));
    if (config.limit <= 0) {
      throw std::runtime_error("No samples available for the requested limit");
    }

    if (config.slot_count < config.limit) {
      config.slot_count = config.limit;
    }

    const auto exact_pred = exact_predictions(scores);
    const auto encrypted = run_encrypted_inference(bundle, features, coeffs, config);

    std::vector<int> truth(labels.begin(), labels.begin() + config.limit);
    std::vector<int> exact(exact_pred.begin(), exact_pred.begin() + config.limit);

    std::cout << "dataset: " << bundle.dataset << "\n";
    std::cout << "backend: " << encrypted.backend << "\n";
    std::cout << "samples: " << config.limit << "\n";
    std::cout << "he_logN: " << encrypted.resolved_logN << "\n";
    std::cout << "he_logQ: " << config.logQ << "\n";
    std::cout << "he_logp: " << config.logp << "\n";
    std::cout << "he_slots: " << encrypted.resolved_slots << "\n";
    std::cout << "trees_evaluated: " << encrypted.trees_evaluated << "\n";
    std::cout << "exact_micro_f1: " << micro_f1(truth, exact) << "\n";
    std::cout << "encrypted_micro_f1: " << micro_f1(truth, encrypted.predicted_labels) << "\n";
    if (config.max_trees > 0) {
      std::cout << "mean_abs_score_gap: n/a (exact scores are from the full model)\n";
    } else {
      std::cout << "mean_abs_score_gap: " << mean_abs_gap(scores, encrypted.decrypted_scores) << "\n";
    }
  } catch (const std::exception& ex) {
    std::cerr << ex.what() << "\n";
    return 1;
  }

  return 0;
}
