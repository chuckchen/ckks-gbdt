#include "model.h"

#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {

std::vector<std::string> split(const std::string& line, char delim) {
  std::vector<std::string> parts;
  std::stringstream ss(line);
  std::string item;
  while (std::getline(ss, item, delim)) {
    parts.push_back(item);
  }
  return parts;
}

std::ifstream open_file(const std::string& path) {
  std::ifstream in(path);
  if (!in) {
    throw std::runtime_error("Failed to open file: " + path);
  }
  return in;
}

}  // namespace

ModelBundle load_model_bundle(const std::string& path) {
  auto in = open_file(path);
  ModelBundle bundle;
  Tree current_tree;
  bool in_tree = false;
  std::string line;

  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    auto parts = split(line, '\t');
    if (parts[0] == "dataset") {
      bundle.dataset = parts.at(1);
    } else if (parts[0] == "n_features") {
      bundle.n_features = std::stoi(parts.at(1));
    } else if (parts[0] == "n_outputs") {
      bundle.n_outputs = std::stoi(parts.at(1));
    } else if (parts[0] == "tree") {
      if (in_tree) {
        bundle.trees.push_back(current_tree);
      }
      current_tree = Tree();
      current_tree.output_index = std::stoi(parts.at(1));
      current_tree.weight = std::stod(parts.at(2));
      current_tree.root_id = std::stoi(parts.at(3));
      in_tree = true;
    } else if (parts[0] == "node") {
      Node node;
      node.id = std::stoi(parts.at(1));
      node.is_leaf = false;
      node.feature = std::stoi(parts.at(2));
      node.threshold = std::stod(parts.at(3));
      node.left = std::stoi(parts.at(4));
      node.right = std::stoi(parts.at(5));
      current_tree.nodes.push_back(node);
    } else if (parts[0] == "leaf") {
      Node node;
      node.id = std::stoi(parts.at(1));
      node.is_leaf = true;
      node.leaf_value = std::stod(parts.at(2));
      current_tree.nodes.push_back(node);
    } else if (parts[0] == "endtree") {
      if (in_tree) {
        bundle.trees.push_back(current_tree);
        current_tree = Tree();
        in_tree = false;
      }
    }
  }

  if (in_tree) {
    bundle.trees.push_back(current_tree);
  }
  return bundle;
}

DenseMatrix load_feature_matrix(const std::string& path) {
  auto in = open_file(path);
  DenseMatrix matrix;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) {
      continue;
    }
    auto parts = split(line, ',');
    std::vector<double> row;
    row.reserve(parts.size());
    for (const auto& part : parts) {
      row.push_back(std::stod(part));
    }
    matrix.rows.push_back(std::move(row));
  }
  return matrix;
}

std::vector<int> load_labels(const std::string& path) {
  auto in = open_file(path);
  std::vector<int> labels;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty()) {
      labels.push_back(std::stoi(line));
    }
  }
  return labels;
}

DenseMatrix load_score_matrix(const std::string& path) {
  return load_feature_matrix(path);
}

std::vector<double> load_coefficients(const std::string& path) {
  auto in = open_file(path);
  std::vector<double> coeffs;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty()) {
      coeffs.push_back(std::stod(line));
    }
  }
  return coeffs;
}
