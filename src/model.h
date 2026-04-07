#pragma once

#include <string>
#include <vector>

struct Node {
  int id = -1;
  bool is_leaf = false;
  int feature = -1;
  double threshold = 0.0;
  int left = -1;
  int right = -1;
  double leaf_value = 0.0;
};

struct Tree {
  int output_index = 0;
  double weight = 1.0;
  int root_id = 0;
  std::vector<Node> nodes;
};

struct ModelBundle {
  std::string dataset;
  int n_features = 0;
  int n_outputs = 0;
  std::vector<Tree> trees;
};

struct DenseMatrix {
  std::vector<std::vector<double>> rows;
};

ModelBundle load_model_bundle(const std::string& path);
DenseMatrix load_feature_matrix(const std::string& path);
std::vector<int> load_labels(const std::string& path);
DenseMatrix load_score_matrix(const std::string& path);
std::vector<double> load_coefficients(const std::string& path);
