#include "inference.h"

#include "HEAAN.h"

#include <algorithm>
#include <complex>
#include <iostream>
#include <map>
#include <stdexcept>
#include <utility>

namespace {

struct SubtreeValue {
  bool is_constant = true;
  double constant = 0.0;
  Ciphertext cipher;
};

const Node& find_node(const Tree& tree, int id) {
  for (const auto& node : tree.nodes) {
    if (node.id == id) {
      return node;
    }
  }
  throw std::runtime_error("Tree node id not found");
}

Ciphertext align_to(Scheme& scheme, Ciphertext cipher, long logq) {
  if (cipher.logq > logq) {
    scheme.modDownToAndEqual(cipher, logq);
  }
  return cipher;
}

Ciphertext add_aligned(Scheme& scheme, Ciphertext lhs, Ciphertext rhs) {
  long target = std::min(lhs.logq, rhs.logq);
  lhs = align_to(scheme, lhs, target);
  rhs = align_to(scheme, rhs, target);
  scheme.addAndEqual(lhs, rhs);
  return lhs;
}

Ciphertext sub_aligned(Scheme& scheme, Ciphertext lhs, Ciphertext rhs) {
  long target = std::min(lhs.logq, rhs.logq);
  lhs = align_to(scheme, lhs, target);
  rhs = align_to(scheme, rhs, target);
  scheme.subAndEqual(lhs, rhs);
  return lhs;
}

Ciphertext eval_power_poly(
    Scheme& scheme,
    SchemeAlgo& algo,
    Ciphertext input,
    const std::vector<double>& coeffs,
    long logp) {
  if (coeffs.size() < 2) {
    throw std::runtime_error("Need at least degree-1 polynomial coefficients");
  }

  const long degree = static_cast<long>(coeffs.size()) - 1;
  auto* powers = algo.powerExtended(input, logp, degree);

  Ciphertext result = scheme.multByConst(powers[0], coeffs[1], logp);
  scheme.addConstAndEqual(result, coeffs[0], 2 * logp);

  for (long i = 1; i < degree; ++i) {
    if (std::abs(coeffs[i + 1]) < 1e-14) {
      continue;
    }
    Ciphertext term = scheme.multByConst(powers[i], coeffs[i + 1], logp);
    scheme.modDownToAndEqual(result, term.logq);
    scheme.addAndEqual(result, term);
  }
  scheme.reScaleByAndEqual(result, logp);
  delete[] powers;
  return result;
}

SubtreeValue evaluate_subtree(
    Scheme& scheme,
    const Tree& tree,
    int node_id,
    const std::map<int, Ciphertext>& node_decisions,
    std::map<int, SubtreeValue>& subtree_cache,
    long logp,
    long logq) {
  const auto subtree_it = subtree_cache.find(node_id);
  if (subtree_it != subtree_cache.end()) {
    return subtree_it->second;
  }

  const auto& node = find_node(tree, node_id);
  if (node.is_leaf) {
    SubtreeValue leaf;
    leaf.is_constant = true;
    leaf.constant = node.leaf_value;
    subtree_cache.emplace(node_id, leaf);
    return leaf;
  }

  SubtreeValue left = evaluate_subtree(
      scheme,
      tree,
      node.left,
      node_decisions,
      subtree_cache,
      logp,
      logq);
  SubtreeValue right = evaluate_subtree(
      scheme,
      tree,
      node.right,
      node_decisions,
      subtree_cache,
      logp,
      logq);
  Ciphertext decision = node_decisions.at(node.id);
  Ciphertext value;

  if (left.is_constant && right.is_constant) {
    value = scheme.multByConst(decision, left.constant - right.constant, logp);
    scheme.addConstAndEqual(value, right.constant, 2 * logp);
    scheme.reScaleByAndEqual(value, logp);
  } else if (left.is_constant) {
    Ciphertext diff = right.cipher;
    scheme.negateAndEqual(diff);
    scheme.addConstAndEqual(diff, left.constant, diff.logp);
    Ciphertext scaled_decision = align_to(scheme, decision, diff.logq);
    diff = align_to(scheme, diff, scaled_decision.logq);
    scheme.multAndEqual(diff, scaled_decision);
    scheme.reScaleByAndEqual(diff, logp);
    value = add_aligned(scheme, diff, right.cipher);
  } else if (right.is_constant) {
    Ciphertext diff = left.cipher;
    scheme.addConstAndEqual(diff, -right.constant, diff.logp);
    Ciphertext scaled_decision = align_to(scheme, decision, diff.logq);
    diff = align_to(scheme, diff, scaled_decision.logq);
    scheme.multAndEqual(diff, scaled_decision);
    scheme.reScaleByAndEqual(diff, logp);
    scheme.addConstAndEqual(diff, right.constant, diff.logp);
    value = diff;
  } else {
    Ciphertext diff = sub_aligned(scheme, left.cipher, right.cipher);
    Ciphertext scaled_decision = align_to(scheme, decision, diff.logq);
    diff = align_to(scheme, diff, scaled_decision.logq);
    scheme.multAndEqual(diff, scaled_decision);
    scheme.reScaleByAndEqual(diff, logp);
    value = add_aligned(scheme, diff, right.cipher);
  }

  value = align_to(scheme, value, logq);
  SubtreeValue cached;
  cached.is_constant = false;
  cached.cipher = value;
  subtree_cache.emplace(node_id, cached);
  return cached;
}

Ciphertext evaluate_tree(
    Scheme& scheme,
    SchemeAlgo& algo,
    const Tree& tree,
    const std::vector<Ciphertext>& feature_ciphers,
    const std::vector<double>& coeffs,
    long slots,
    long logp,
    long logq) {
  if (tree.nodes.size() == 1 && tree.nodes.front().is_leaf) {
    auto* values = new std::complex<double>[slots]();
    for (long i = 0; i < slots; ++i) {
      values[i] = std::complex<double>(tree.nodes.front().leaf_value, 0.0);
    }
    Ciphertext constant = scheme.encrypt(values, slots, logp, logq);
    delete[] values;
    return constant;
  }

  std::map<int, Ciphertext> node_decisions;
  for (const auto& node : tree.nodes) {
    if (node.is_leaf) {
      continue;
    }
    Ciphertext diff = feature_ciphers.at(node.feature);
    scheme.negateAndEqual(diff);
    scheme.addConstAndEqual(diff, node.threshold, logp);
    node_decisions.emplace(node.id, eval_power_poly(scheme, algo, diff, coeffs, logp));
  }

  std::map<int, SubtreeValue> subtree_cache;
  SubtreeValue result = evaluate_subtree(
      scheme,
      tree,
      tree.root_id,
      node_decisions,
      subtree_cache,
      logp,
      logq);
  if (result.is_constant) {
    auto* values = new std::complex<double>[slots]();
    for (long i = 0; i < slots; ++i) {
      values[i] = std::complex<double>(result.constant, 0.0);
    }
    Ciphertext constant = scheme.encrypt(values, slots, logp, logq);
    delete[] values;
    return constant;
  }
  return result.cipher;
}

std::vector<Ciphertext> encrypt_features(
    Scheme& scheme,
    const DenseMatrix& features,
    int rows,
    long slots,
    long logp,
    long logq,
    int n_features) {
  std::vector<Ciphertext> encrypted;
  encrypted.reserve(n_features);
  for (int feature = 0; feature < n_features; ++feature) {
    auto* values = new std::complex<double>[slots]();
    for (int row = 0; row < rows; ++row) {
      values[row] = std::complex<double>(features.rows.at(row).at(feature), 0.0);
    }
    encrypted.push_back(scheme.encrypt(values, slots, logp, logq));
    delete[] values;
  }
  return encrypted;
}

}  // namespace

InferenceResult run_encrypted_inference(
    const ModelBundle& bundle,
    const DenseMatrix& features,
    const std::vector<double>& coeffs,
    const InferenceConfig& config) {
  const int rows = std::min<int>(config.limit, static_cast<int>(features.rows.size()));
  const long slots = std::max<long>(config.slot_count, rows);
  long logN = config.logN;
  while ((1L << (logN - 1)) < slots) {
    ++logN;
  }
  Context context(logN, config.logQ);
  SecretKey secret_key(logN);
  Scheme scheme(secret_key, context);
  scheme.addMultKey(secret_key);
  SchemeAlgo algo(scheme);

  auto encrypted_features = encrypt_features(
      scheme,
      features,
      rows,
      slots,
      config.logp,
      config.logQ,
      bundle.n_features);

  std::vector<Ciphertext> encrypted_outputs;
  encrypted_outputs.reserve(bundle.n_outputs);
  for (int output = 0; output < bundle.n_outputs; ++output) {
    encrypted_outputs.push_back(scheme.encryptZeros(slots, config.logp, config.logQ));
  }

  long tree_index = 0;
  for (const auto& tree : bundle.trees) {
    if (config.max_trees > 0 && tree_index >= config.max_trees) {
      break;
    }
    Ciphertext tree_score = evaluate_tree(
        scheme,
        algo,
        tree,
        encrypted_features,
        coeffs,
        slots,
        config.logp,
        config.logQ);
    if (std::abs(tree.weight - 1.0) > 1e-12) {
      scheme.multByConstAndEqual(tree_score, tree.weight, config.logp);
      scheme.reScaleByAndEqual(tree_score, config.logp);
    }
    encrypted_outputs.at(tree.output_index) = add_aligned(
        scheme,
        encrypted_outputs.at(tree.output_index),
        tree_score);
    ++tree_index;
    if (tree_index % 10 == 0) {
      std::cout << "evaluated_trees=" << tree_index << std::endl;
    }
  }

  DenseMatrix decrypted_scores;
  decrypted_scores.rows.assign(rows, std::vector<double>(bundle.n_outputs, 0.0));
  for (int output = 0; output < bundle.n_outputs; ++output) {
    auto* decoded = scheme.decrypt(secret_key, encrypted_outputs.at(output));
    for (int row = 0; row < rows; ++row) {
      decrypted_scores.rows[row][output] = decoded[row].real();
    }
    delete[] decoded;
  }

  std::vector<int> labels(rows, 0);
  for (int row = 0; row < rows; ++row) {
    if (bundle.n_outputs == 1) {
      labels[row] = decrypted_scores.rows[row][0] >= 0.0 ? 1 : 0;
    } else {
      int best_idx = 0;
      double best_score = decrypted_scores.rows[row][0];
      for (int output = 1; output < bundle.n_outputs; ++output) {
        if (decrypted_scores.rows[row][output] > best_score) {
          best_score = decrypted_scores.rows[row][output];
          best_idx = output;
        }
      }
      labels[row] = best_idx;
    }
  }

  InferenceResult result;
  result.decrypted_scores = std::move(decrypted_scores);
  result.predicted_labels = std::move(labels);
  result.resolved_logN = logN;
  result.resolved_slots = slots;
  result.trees_evaluated = tree_index;
  return result;
}
