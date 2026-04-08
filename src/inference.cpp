#include "inference.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#if defined(CKKS_GBDT_ENABLE_HEAAN)
#include "HEAAN.h"

#include <complex>
#endif

#if defined(CKKS_GBDT_ENABLE_SEAL)
#include <seal/seal.h>
#endif

namespace {

std::string available_backends() {
  std::vector<std::string> names;
#if defined(CKKS_GBDT_ENABLE_SEAL)
  names.push_back("seal");
#endif
#if defined(CKKS_GBDT_ENABLE_HEAAN)
  names.push_back("heaan");
#endif

  std::string joined;
  for (std::size_t i = 0; i < names.size(); ++i) {
    if (i > 0) {
      joined += ", ";
    }
    joined += names[i];
  }
  return joined;
}

std::string default_backend_name() {
#if defined(CKKS_GBDT_ENABLE_SEAL)
  return "seal";
#elif defined(CKKS_GBDT_ENABLE_HEAAN)
  return "heaan";
#else
  throw std::runtime_error("No encrypted inference backend was compiled into this binary");
#endif
}

std::string canonical_backend_name(std::string backend) {
  std::transform(backend.begin(), backend.end(), backend.begin(), [](unsigned char ch) {
    return static_cast<char>(std::tolower(ch));
  });
  if (backend.empty() || backend == "default") {
    return default_backend_name();
  }
  if (backend == "heaan") {
    return "heaan";
  }
  if (backend == "seal" || backend == "microsoft-seal" || backend == "microsoft_seal") {
    return "seal";
  }
  throw std::runtime_error(
      "Unknown backend '" + backend + "'. Expected one of: heaan, seal, microsoft-seal. "
      "Compiled backends: " +
      available_backends());
}

#if defined(CKKS_GBDT_ENABLE_HEAAN)
namespace heaan_backend {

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

InferenceResult run(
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
  result.backend = "heaan";
  result.resolved_logN = logN;
  result.resolved_slots = slots;
  result.trees_evaluated = tree_index;
  return result;
}

}  // namespace heaan_backend
#endif

#if defined(CKKS_GBDT_ENABLE_SEAL)
namespace seal_backend {

using seal::Ciphertext;
using seal::CKKSEncoder;
using seal::CoeffModulus;
using seal::Decryptor;
using seal::EncryptionParameters;
using seal::Encryptor;
using seal::Evaluator;
using seal::KeyGenerator;
using seal::Plaintext;
using seal::PublicKey;
using seal::RelinKeys;
using seal::SEALContext;
using seal::SecretKey;
using seal::scheme_type;

struct SealRuntime {
  const SEALContext& context;
  CKKSEncoder& encoder;
  Encryptor& encryptor;
  Evaluator& evaluator;
  Decryptor& decryptor;
  const SecretKey& secret_key;
  const RelinKeys& relin_keys;
  double scale = 0.0;
  std::size_t slots = 0;
};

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

std::size_t chain_index(const SEALContext& context, const seal::parms_id_type& parms_id) {
  const auto* data = context.get_context_data(parms_id);
  if (data == nullptr) {
    throw std::runtime_error("Missing SEAL context data for parms_id");
  }
  return data->chain_index();
}

void normalize_scale(Ciphertext& cipher, double scale) {
  cipher.scale() = scale;
}

void mod_switch_to_match(Evaluator& evaluator, const SEALContext& context, Ciphertext& lhs, Ciphertext& rhs) {
  if (lhs.parms_id() == rhs.parms_id()) {
    return;
  }
  if (chain_index(context, lhs.parms_id()) > chain_index(context, rhs.parms_id())) {
    evaluator.mod_switch_to_inplace(lhs, rhs.parms_id());
  } else {
    evaluator.mod_switch_to_inplace(rhs, lhs.parms_id());
  }
}

Plaintext encode_constant(
    const SealRuntime& runtime,
    double value,
    const seal::parms_id_type& parms_id,
    double scale) {
  Plaintext plain;
  runtime.encoder.encode(std::vector<double>(runtime.slots, value), parms_id, scale, plain);
  return plain;
}

Ciphertext encrypt_constant(const SealRuntime& runtime, double value) {
  Plaintext plain;
  runtime.encoder.encode(std::vector<double>(runtime.slots, value), runtime.scale, plain);
  Ciphertext cipher;
  runtime.encryptor.encrypt(plain, cipher);
  normalize_scale(cipher, runtime.scale);
  return cipher;
}

Ciphertext add_aligned(const SealRuntime& runtime, Ciphertext lhs, Ciphertext rhs) {
  mod_switch_to_match(runtime.evaluator, runtime.context, lhs, rhs);
  normalize_scale(lhs, runtime.scale);
  normalize_scale(rhs, runtime.scale);
  runtime.evaluator.add_inplace(lhs, rhs);
  return lhs;
}

Ciphertext sub_aligned(const SealRuntime& runtime, Ciphertext lhs, Ciphertext rhs) {
  mod_switch_to_match(runtime.evaluator, runtime.context, lhs, rhs);
  normalize_scale(lhs, runtime.scale);
  normalize_scale(rhs, runtime.scale);
  runtime.evaluator.sub_inplace(lhs, rhs);
  return lhs;
}

Ciphertext multiply_rescale(const SealRuntime& runtime, Ciphertext lhs, Ciphertext rhs) {
  mod_switch_to_match(runtime.evaluator, runtime.context, lhs, rhs);
  normalize_scale(lhs, runtime.scale);
  normalize_scale(rhs, runtime.scale);
  Ciphertext out;
  runtime.evaluator.multiply(lhs, rhs, out);
  runtime.evaluator.relinearize_inplace(out, runtime.relin_keys);
  runtime.evaluator.rescale_to_next_inplace(out);
  normalize_scale(out, runtime.scale);
  return out;
}

Ciphertext multiply_by_constant(const SealRuntime& runtime, Ciphertext value, double constant) {
  Plaintext plain = encode_constant(runtime, constant, value.parms_id(), runtime.scale);
  Ciphertext out;
  runtime.evaluator.multiply_plain(value, plain, out);
  runtime.evaluator.rescale_to_next_inplace(out);
  normalize_scale(out, runtime.scale);
  return out;
}

void add_constant_inplace(const SealRuntime& runtime, Ciphertext& value, double constant) {
  Plaintext plain = encode_constant(runtime, constant, value.parms_id(), value.scale());
  runtime.evaluator.add_plain_inplace(value, plain);
}

Ciphertext eval_power_poly(const SealRuntime& runtime, Ciphertext input, const std::vector<double>& coeffs) {
  if (coeffs.size() < 2) {
    throw std::runtime_error("Need at least degree-1 polynomial coefficients");
  }

  std::map<int, Ciphertext> powers;
  powers.emplace(1, input);

  const auto power_for = [&](auto&& self, int exponent) -> Ciphertext {
    const auto it = powers.find(exponent);
    if (it != powers.end()) {
      return it->second;
    }
    const int left_exp = exponent / 2;
    const int right_exp = exponent - left_exp;
    Ciphertext value = multiply_rescale(runtime, self(self, left_exp), self(self, right_exp));
    powers.emplace(exponent, value);
    return value;
  };

  Ciphertext result = multiply_by_constant(runtime, power_for(power_for, 1), coeffs[1]);
  add_constant_inplace(runtime, result, coeffs[0]);

  for (int exponent = 2; exponent < static_cast<int>(coeffs.size()); ++exponent) {
    if (std::abs(coeffs[exponent]) < 1e-14) {
      continue;
    }
    Ciphertext term = multiply_by_constant(runtime, power_for(power_for, exponent), coeffs[exponent]);
    result = add_aligned(runtime, result, term);
  }

  return result;
}

SubtreeValue evaluate_subtree(
    const SealRuntime& runtime,
    const Tree& tree,
    int node_id,
    const std::map<int, Ciphertext>& node_decisions,
    std::map<int, SubtreeValue>& subtree_cache) {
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

  SubtreeValue left = evaluate_subtree(runtime, tree, node.left, node_decisions, subtree_cache);
  SubtreeValue right = evaluate_subtree(runtime, tree, node.right, node_decisions, subtree_cache);
  const Ciphertext& decision = node_decisions.at(node.id);
  Ciphertext value;

  if (left.is_constant && right.is_constant) {
    value = multiply_by_constant(runtime, decision, left.constant - right.constant);
    add_constant_inplace(runtime, value, right.constant);
  } else if (left.is_constant) {
    Ciphertext diff = right.cipher;
    runtime.evaluator.negate_inplace(diff);
    add_constant_inplace(runtime, diff, left.constant);
    value = multiply_rescale(runtime, diff, decision);
    value = add_aligned(runtime, value, right.cipher);
  } else if (right.is_constant) {
    Ciphertext diff = left.cipher;
    add_constant_inplace(runtime, diff, -right.constant);
    value = multiply_rescale(runtime, diff, decision);
    add_constant_inplace(runtime, value, right.constant);
  } else {
    Ciphertext diff = sub_aligned(runtime, left.cipher, right.cipher);
    value = multiply_rescale(runtime, diff, decision);
    value = add_aligned(runtime, value, right.cipher);
  }

  SubtreeValue cached;
  cached.is_constant = false;
  cached.cipher = value;
  subtree_cache.emplace(node_id, cached);
  return cached;
}

Ciphertext evaluate_tree(
    const SealRuntime& runtime,
    const Tree& tree,
    const std::vector<Ciphertext>& feature_ciphers,
    const std::vector<double>& coeffs) {
  if (tree.nodes.size() == 1 && tree.nodes.front().is_leaf) {
    return encrypt_constant(runtime, tree.nodes.front().leaf_value);
  }

  std::map<int, Ciphertext> node_decisions;
  for (const auto& node : tree.nodes) {
    if (node.is_leaf) {
      continue;
    }
    Ciphertext diff = feature_ciphers.at(node.feature);
    runtime.evaluator.negate_inplace(diff);
    add_constant_inplace(runtime, diff, node.threshold);
    node_decisions.emplace(node.id, eval_power_poly(runtime, diff, coeffs));
  }

  std::map<int, SubtreeValue> subtree_cache;
  SubtreeValue result = evaluate_subtree(runtime, tree, tree.root_id, node_decisions, subtree_cache);
  if (result.is_constant) {
    return encrypt_constant(runtime, result.constant);
  }
  return result.cipher;
}

std::vector<Ciphertext> encrypt_features(
    const SealRuntime& runtime,
    const DenseMatrix& features,
    int rows,
    int n_features) {
  std::vector<Ciphertext> encrypted;
  encrypted.reserve(n_features);
  for (int feature = 0; feature < n_features; ++feature) {
    Plaintext plain;
    std::vector<double> values(runtime.slots, 0.0);
    for (int row = 0; row < rows; ++row) {
      values[static_cast<std::size_t>(row)] = features.rows.at(row).at(feature);
    }
    runtime.encoder.encode(values, runtime.scale, plain);
    Ciphertext cipher;
    runtime.encryptor.encrypt(plain, cipher);
    normalize_scale(cipher, runtime.scale);
    encrypted.push_back(std::move(cipher));
  }
  return encrypted;
}

std::vector<int> coeff_modulus_bits(long poly_modulus_degree, const InferenceConfig& config) {
  if (config.logp <= 0 || config.logp >= 60) {
    throw std::runtime_error("Microsoft SEAL backend requires 0 < logp < 60");
  }
  const int max_total_bits = static_cast<int>(CoeffModulus::MaxBitCount(poly_modulus_degree));
  if (config.logQ > max_total_bits) {
    throw std::runtime_error(
        "Requested logQ=" + std::to_string(config.logQ) +
        " exceeds the Microsoft SEAL security bound for the selected logN");
  }
  if (config.logQ < 120 + config.logp) {
    throw std::runtime_error("Microsoft SEAL backend requires logQ >= 120 + logp");
  }

  std::vector<int> bits = {60};
  int used = 60;
  while (used + 60 + static_cast<int>(config.logp) <= config.logQ) {
    bits.push_back(static_cast<int>(config.logp));
    used += static_cast<int>(config.logp);
  }
  bits.push_back(60);
  return bits;
}

InferenceResult run(
    const ModelBundle& bundle,
    const DenseMatrix& features,
    const std::vector<double>& coeffs,
    const InferenceConfig& config) {
  const int rows = std::min<int>(config.limit, static_cast<int>(features.rows.size()));
  const long requested_slots = std::max<long>(config.slot_count, rows);

  long logN = std::max<long>(config.logN, 2);
  while ((1L << (logN - 1)) < requested_slots) {
    ++logN;
  }
  while (logN <= 15) {
    const long poly_modulus_degree = 1L << logN;
    if (static_cast<long>(CoeffModulus::MaxBitCount(poly_modulus_degree)) >= config.logQ) {
      break;
    }
    ++logN;
  }
  if (logN > 15) {
    throw std::runtime_error("Unable to satisfy requested slots/logQ with Microsoft SEAL");
  }

  const long poly_modulus_degree = 1L << logN;
  EncryptionParameters parms(scheme_type::ckks);
  parms.set_poly_modulus_degree(static_cast<std::size_t>(poly_modulus_degree));
  parms.set_coeff_modulus(CoeffModulus::Create(
      static_cast<std::size_t>(poly_modulus_degree),
      coeff_modulus_bits(poly_modulus_degree, config)));

  SEALContext context(parms);
  KeyGenerator keygen(context);
  SecretKey secret_key = keygen.secret_key();
  PublicKey public_key;
  keygen.create_public_key(public_key);
  RelinKeys relin_keys;
  keygen.create_relin_keys(relin_keys);

  CKKSEncoder encoder(context);
  Encryptor encryptor(context, public_key);
  Evaluator evaluator(context);
  Decryptor decryptor(context, secret_key);

  SealRuntime runtime{
      context,
      encoder,
      encryptor,
      evaluator,
      decryptor,
      secret_key,
      relin_keys,
      std::pow(2.0, static_cast<double>(config.logp)),
      encoder.slot_count(),
  };

  if (requested_slots > static_cast<long>(runtime.slots)) {
    throw std::runtime_error("Resolved Microsoft SEAL parameter set does not provide enough slots");
  }

  auto encrypted_features = encrypt_features(runtime, features, rows, bundle.n_features);

  std::vector<Ciphertext> encrypted_outputs;
  encrypted_outputs.reserve(bundle.n_outputs);
  for (int output = 0; output < bundle.n_outputs; ++output) {
    encrypted_outputs.push_back(encrypt_constant(runtime, 0.0));
  }

  long tree_index = 0;
  for (const auto& tree : bundle.trees) {
    if (config.max_trees > 0 && tree_index >= config.max_trees) {
      break;
    }
    Ciphertext tree_score = evaluate_tree(runtime, tree, encrypted_features, coeffs);
    if (std::abs(tree.weight - 1.0) > 1e-12) {
      tree_score = multiply_by_constant(runtime, tree_score, tree.weight);
    }
    encrypted_outputs.at(tree.output_index) = add_aligned(
        runtime,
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
    Plaintext plain;
    runtime.decryptor.decrypt(encrypted_outputs.at(output), plain);
    std::vector<double> decoded;
    runtime.encoder.decode(plain, decoded);
    for (int row = 0; row < rows; ++row) {
      decrypted_scores.rows[row][output] = decoded.at(static_cast<std::size_t>(row));
    }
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
  result.backend = "seal";
  result.resolved_logN = logN;
  result.resolved_slots = static_cast<long>(runtime.slots);
  result.trees_evaluated = tree_index;
  return result;
}

}  // namespace seal_backend
#endif

}  // namespace

InferenceResult run_encrypted_inference(
    const ModelBundle& bundle,
    const DenseMatrix& features,
    const std::vector<double>& coeffs,
    const InferenceConfig& config) {
  const std::string backend = canonical_backend_name(config.backend);
  if (backend == "seal") {
#if defined(CKKS_GBDT_ENABLE_SEAL)
    return seal_backend::run(bundle, features, coeffs, config);
#else
    throw std::runtime_error(
        "Microsoft SEAL backend requested, but it was not compiled into this binary. "
        "Reconfigure CMake with -DCKKS_GBDT_ENABLE_SEAL=ON. "
        "Compiled backends: " +
        available_backends());
#endif
  }
  if (backend == "heaan") {
#if defined(CKKS_GBDT_ENABLE_HEAAN)
    return heaan_backend::run(bundle, features, coeffs, config);
#else
    throw std::runtime_error(
        "HEAAN backend requested, but it was not compiled into this binary. "
        "Reconfigure CMake with -DCKKS_GBDT_ENABLE_HEAAN=ON. "
        "Compiled backends: " +
        available_backends());
#endif
  }
  throw std::runtime_error("Unsupported backend");
}
