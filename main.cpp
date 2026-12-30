#include <algorithm>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <iostream>
#include <cassert>
#include <memory>
#include <utility>
#include <unordered_set>

enum class Operation {
  leaf,
  add,
  subtract,
  multiply,
  divide,
  sum,
  matmul
};

struct TensorNode {
  std::vector<std::size_t> shape;
  std::vector<double> data;
  std::vector<double> grad;

  Operation operation = Operation::leaf;
  std::vector<std::shared_ptr<TensorNode>> parents;

  std::vector<std::size_t> left_strides;
  std::vector<std::size_t> right_strides;
};


class Tensor {
public:
  Tensor(
    std::vector<std::size_t> shape,
    std::vector<double> data
  ) : node_(std::make_shared<TensorNode>()) {
    node_->shape = std::move(shape);
    node_->data = std::move(data);
    std::size_t expected_elements;

    bool has_zero_dims = false;

    for (const std::size_t dimension: node_->shape) {
      if (dimension == 0) {
        has_zero_dims = true;
        expected_elements = 0;
        break;
      }
    }

    if (!has_zero_dims) {
      expected_elements = 1;
      for (const std::size_t dimension: node_->shape) {
        if (expected_elements > std::numeric_limits<std::size_t>::max() / dimension) {
          throw std::overflow_error("tensor element count overflows size_t");
        }

        expected_elements *= dimension;
      }
    }

    if (expected_elements != node_->data.size()) {
      throw std::invalid_argument("tensor shape does not match its data");
    }
    node_->grad.assign(numel(), 0.0);
  }
  
  [[nodiscard]] const std::vector<std::size_t>& shape() const noexcept {
    return node_->shape;
  }

  [[nodiscard]] const std::vector<double>& data() const noexcept {
    return node_->data;
  }

  [[nodiscard]] const std::vector<double>& grad() const noexcept {
    return node_->grad;
  }

  void zero_grad() {
    std::fill(node_->grad.begin(), node_->grad.end(), 0.0);
  }

  void backward() {
    if (rank() != 0) {
      throw std::invalid_argument("backward requires a scalar loss");
    }

    std::unordered_set<TensorNode*> visited;
    std::vector<TensorNode*> topology;
    build_topology(node_.get(), visited, topology);

    for (TensorNode* node: topology) {
      if (node->operation != Operation::leaf) {
        std::fill(node->grad.begin(), node->grad.end(), 0.0);
      }
    }

    node_->grad[0] = 1.0;

    for (auto it = topology.rbegin(); it != topology.rend(); ++it) {
      TensorNode* output = *it;
      switch (output->operation) {
        case Operation::leaf:
          break;

        case Operation::add:
          backward_elementwise(
            output,
            [](double, double) {
              return std::pair{1.0, 1.0};
            }
          );
          break;

        case Operation::subtract:
          backward_elementwise(
            output,
            [](double, double) {
              return std::pair{1.0, -1.0};
            }
          );
          break;

        case Operation::multiply:
          backward_elementwise(
            output,
            [](double left, double right) {
              return std::pair{right, left};
            }
          );
          break;

        case Operation::divide:
          backward_elementwise(
            output,
            [](double numerator, double denominator) {
              return std::pair{
                1.0 / denominator,
                -numerator / (denominator * denominator)
              };
            }
          );
          break;

        case Operation::matmul: {
          TensorNode* left = output->parents[0].get();
          TensorNode* right = output->parents[1].get();

          const std::size_t left_rows = left->shape[0];
          const std::size_t left_cols = left->shape[1];
          const std::size_t right_cols = right->shape[1];

          for (std::size_t row = 0; row < left_rows; ++row) {
            for (std::size_t col = 0; col < right_cols; ++col) {
              const std::size_t output_index = row * right_cols + col;

              for (std::size_t index = 0; index < left_cols; ++index) {
                const std::size_t left_index = row * left_cols + index;
                const std::size_t right_index = index * right_cols + col;

                left->grad[left_index] += output->grad[output_index] * right->data[right_index];

                right->grad[right_index] += output->grad[output_index] * left->data[left_index];
              }
            }
          }

          break;
        }

        case Operation::sum: {
          TensorNode* input = output->parents[0].get();
          for (double& gradient : input->grad) {
            gradient += output->grad[0];
          }

          break;
        }

        default:
          throw std::logic_error("backward rule not implemented yet");
      
      }
    }

  }

  [[nodiscard]] std::size_t rank() const noexcept {
    return node_->shape.size();
  }

  [[nodiscard]] std::size_t numel() const noexcept {
    return node_->data.size();
  }

  [[nodiscard]] std::size_t dimension(const std::size_t axis) const {
    if (axis >= rank()) {
      throw std::out_of_range("tensor axis is outside its rank");
    }
    return node_->shape[axis];
  }

  double& at(const std::vector<std::size_t>& idx) {
    return node_->data[flat_index(idx)];
  }

  [[nodiscard]] double at(const std::vector<std::size_t>& idx) const {
    return node_->data[flat_index(idx)];
  }

  [[nodiscard]] Tensor sum() const {
    double result = 0.0;
    for (const double value: node_->data) {
      result += value;
    }

    Tensor output({}, {result});

    output.node_->operation = Operation::sum;
    output.node_->parents = {node_};

    return output;
  }

  [[nodiscard]] Tensor mean() const {
    if (numel() == 0) {
      throw std::invalid_argument(
        "mean is undefined for an empty tensor"
      );
    }

    return sum() / Tensor({}, {static_cast<double>(numel())});
  }

  [[nodiscard]] Tensor dot(const Tensor& other) const {
    if (rank() != 1 || other.rank() != 1) {
      throw std::invalid_argument("dot requires two rank-one tensors");
    }

    if (node_->shape != other.node_->shape) {
      throw std::invalid_argument("dot requires vectors of equal length");
    }

    // TODO: (performance): Benchmark a fused dot-product kernel that avoids
    // allocating and traversing an intermediate product tensor.

    return (*this * other).sum();
  }

  [[nodiscard]] Tensor operator+(const Tensor& other) const {
    return elementwise_binary(
      other,
      Operation::add,
      [](const double left, const double right) {
        return left + right;
      }
    );
  }

  [[nodiscard]] Tensor operator-(const Tensor& other) const {
    return elementwise_binary(
      other,
      Operation::subtract,
      [](const double left, const double right) {
        return left - right;
      }
    );
  }

  [[nodiscard]] Tensor operator*(const Tensor& other) const {
    return elementwise_binary(
      other,
      Operation::multiply,
      [](const double left, const double right) {
        return left * right;
      }
    );
  }

  [[nodiscard]] Tensor operator/(const Tensor& other) const {
    return elementwise_binary(
      other,
      Operation::divide,
      [](const double left, const double right) {
        if (right == 0.0) {
          throw std::domain_error("division by zero");
        }
        return left / right;
      }
    );
  }

  [[nodiscard]] Tensor matmul(const Tensor& other) const {
    if (rank() != 2 || other.rank() != 2) {
      throw std::invalid_argument("matmul requires two rank-two tensors");
    }

    const std::size_t left_rows = node_->shape[0];
    const std::size_t left_cols = node_->shape[1];
    const std::size_t right_rows = other.node_->shape[0];
    const std::size_t right_cols = other.node_->shape[1];

    if (left_cols != right_rows) {
      throw std::invalid_argument("matmul inner dimensions must match");
    }

    const std::vector<std::size_t> result_shape{
      left_rows,
      right_cols
    };

    std::vector<double> result_data(
      left_rows * right_cols,
      0.0
    );

    for (std::size_t row = 0; row < left_rows; ++row) {
      for (std::size_t col = 0; col < right_cols; ++col) {
        double sum = 0.0;
        for (std::size_t index = 0; index < left_cols; ++index) {
          sum += 
            node_->data[row * left_cols + index] * 
            other.node_->data[index * right_cols + col];
        }
        result_data[row * right_cols + col] = sum;
      }
    }

    Tensor result(
      std::move(result_shape),
      std::move(result_data)
    );

    result.node_->operation = Operation::matmul;
    result.node_->parents = {node_, other.node_};

    return result;
  }


private:
  std::shared_ptr<TensorNode> node_;

  static void build_topology(
    TensorNode* node,
    std::unordered_set<TensorNode*>& visited,
    std::vector<TensorNode*>& topology
  ) {
    if (!visited.insert(node).second) {
      return;
    }

    for (const auto& parent : node->parents) {
      build_topology(parent.get(), visited, topology);
    }

    topology.push_back(node);
  }

  static void backward_elementwise(
    TensorNode* output,
    const auto& local_derivatives
  ) {
    TensorNode* left = output->parents[0].get();
    TensorNode* right = output->parents[1].get();

    std::vector<std::size_t> coordinate(output->shape.size(), 0);

    for (std::size_t flat = 0; flat < output->data.size(); ++flat) {
      const std::size_t left_index = stride_offset(coordinate, output->left_strides);
      const std::size_t right_index = stride_offset(coordinate, output->right_strides);

      const double gradient = output->grad[flat];

      const auto [left_derivative, right_derivative] = 
        local_derivatives(left->data[left_index], right->data[right_index]);

      left->grad[left_index] += gradient * left_derivative;
      right->grad[right_index] += gradient * right_derivative;
        
      advance_coordinate(coordinate, output->shape);


    }

  }


  [[nodiscard]] Tensor elementwise_binary(
    const Tensor& other,
    Operation kind,
    const auto& operation
  ) const {

    std::vector<std::size_t> result_shape = broadcast_shape(
      node_->shape, other.node_->shape
    );

    std::vector<std::size_t> left_strides = effective_strides(
      node_->shape, strides(), result_shape.size()
    );

    std::vector<std::size_t> right_strides = effective_strides(
      other.node_->shape, other.strides(), result_shape.size()
    );

    std::size_t result_numel = 1;
    for (const std::size_t dim: result_shape) {
      result_numel *= dim;
    }

    std::vector<double> result_data(result_numel);
    std::vector<std::size_t> coordinate(result_shape.size(), 0);

    for (std::size_t flat = 0; flat < result_numel; ++flat) {
      const std::size_t left_index = stride_offset(coordinate, left_strides);
      const std::size_t right_index = stride_offset(coordinate, right_strides);

      result_data[flat] = operation(node_->data[left_index], other.node_->data[right_index]);
      advance_coordinate(coordinate, result_shape);
    }

    Tensor result(std::move(result_shape), std::move(result_data));

    result.node_->operation = kind;
    result.node_->parents = {node_, other.node_};
    result.node_->left_strides = std::move(left_strides);
    result.node_->right_strides = std::move(right_strides);

    return result;
  }

  [[nodiscard]] static std::size_t stride_offset(
    const std::vector<std::size_t>& coordinate,
    const std::vector<std::size_t>& effective_strides
  ) {
    std::size_t index = 0;
    for (std::size_t axis = 0; axis < coordinate.size(); ++axis) {
      index += coordinate[axis] * effective_strides[axis];
    }
    return index;
  }

  static void advance_coordinate(
    std::vector<std::size_t>& coordinate,
    const std::vector<std::size_t>& shape
  ) {
    for (std::size_t axis = coordinate.size(); axis-- > 0;) {
      if (++coordinate[axis] < shape[axis]) {
        return;
      }
      coordinate[axis] = 0;
    }
  }

  [[nodiscard]] std::vector<std::size_t> strides() const {
    std::vector<std::size_t> result(node_->shape.size());
    std::size_t stride = 1;

    for (std::size_t axis = rank(); axis-- > 0;) {
      result[axis] = stride;
      stride *= node_->shape[axis];
    }

    return result;
  }

  [[nodiscard]] static std::vector<std::size_t> broadcast_shape(
    const std::vector<std::size_t>& left,
    const std::vector<std::size_t>& right
  ) {

    const std::size_t rank = std::max(left.size(), right.size());
    std::vector<std::size_t> result(rank);

    const std::size_t left_offset = rank - left.size();
    const std::size_t right_offset = rank - right.size();

    for (std::size_t axis = 0; axis < rank; ++axis) {
      const bool left_has_axis = axis >= left_offset;
      const bool right_has_axis = axis >= right_offset;

      std::size_t left_dim = 1;
      if (left_has_axis) {
        const std::size_t left_axis = axis - left_offset;
        left_dim = left[left_axis];
      }

      std::size_t right_dim = 1;
      if (right_has_axis) {
        const std::size_t right_axis = axis - right_offset;
        right_dim = right[right_axis];
      }

      const bool sizes_match = left_dim == right_dim;
      const bool left_can_stretch = left_dim == 1;
      const bool right_can_stretch = right_dim == 1;

      if (!sizes_match && !left_can_stretch && !right_can_stretch) {
        throw std::invalid_argument(
          "cannot broadcast - shape mismatch at dimension " + std::to_string(axis)
        );
      }
      result[axis] = std::max(left_dim, right_dim);
    }

    return result;
  }

  [[nodiscard]] static std::vector<std::size_t> effective_strides(
    const std::vector<std::size_t>& shape,
    const std::vector<std::size_t>& own_strides,
    const std::size_t target_rank
  ) {
    std::vector<std::size_t> result(target_rank, 0);
    const std::size_t offset = target_rank - shape.size();

    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      if (shape[axis] != 1) {
        result[offset + axis] = own_strides[axis];
      }
    }

    return result;
    
  }

  [[nodiscard]] std::size_t flat_index(const std::vector<std::size_t>& idx) const {
    if (idx.size() != rank()) {
      throw std::invalid_argument("number of indices must match tensor rank");
    }

    for (std::size_t axis = 0; axis < rank(); ++axis) {
      if (idx[axis] >= node_->shape[axis]) {
        throw std::out_of_range("tensor index is outside its dimension");
      }
    }

    std::size_t flat_index = 0;
    std::size_t stride = 1;

    for (std::size_t axis = rank(); axis > 0; --axis) {
      const std::size_t current_axis = axis - 1;
      flat_index += idx[current_axis] * stride;
      stride *= node_->shape[current_axis];
    }

    return flat_index;
  }

};

[[nodiscard]] Tensor mse_loss(
  const Tensor& prediction,
  const Tensor& target
) {
  if (prediction.shape() != target.shape()) {
    throw std::invalid_argument("mse loss requires equal shapes");
  }

  Tensor residual = prediction - target;
  return (residual * residual).mean();
}

[[nodiscard]] Tensor linear_forward(
  const Tensor& inputs,
  const Tensor& weights,
  const Tensor& bias
) {
  return inputs.matmul(weights) + bias;
}

void gradient_step(
  Tensor& weights,
  Tensor& bias,
  double learning_rate
) {
  // for every weight:
  //   weight -= learning_rate * its gradient
  // update the bias the same way

  // {feature, 0}

  for (std::size_t feature = 0; feature < weights.dimension(0); ++feature) {
    weights.at({feature, 0}) -= learning_rate * weights.grad()[feature];
  }

  bias.at({}) -= learning_rate * bias.grad()[0];
}

void train_linear_regression(
  const Tensor& inputs,
  const Tensor& targets,
  Tensor& weights,
  Tensor& bias,
  std::size_t steps,
  double learning_rate
) {
  for (std::size_t step = 0; step < steps; ++step) {
    weights.zero_grad();
    bias.zero_grad();

    const Tensor predictions = linear_forward(inputs, weights, bias);
    Tensor loss = mse_loss(predictions, targets);
    loss.backward();
    gradient_step(weights, bias, learning_rate);
  }
}

/*void train_line_1d() {
    // 10 filas, 1 feature (rank = 2)
    Tensor in({10, 1}, {
        -2.0, -1.5, -1.0, -0.5, 0.0,
         0.5,  1.0,  1.5,  2.0, 2.5
    });

    // 10 filas, 1 target (rank = 2) -> y = 2.5*x + 1.0
    Tensor target({10, 1}, {
        -4.00, -2.75, -1.50, -0.25, 1.00,
         2.25,  3.50,  4.75,  6.00, 7.25
    });

    // 1 fila, 1 columna (rank = 2) -> representa la pendiente 'm'
    Tensor W({1, 1}, {0.0});
    
    // 1 fila, 1 columna (rank = 2) -> representa la ordenada 'b'
    Tensor bias({}, {0.0});

    train_linear_regression(in, target, W, bias, 500, 0.05);

    std::cout << "m / Weight (esperado 2.5): " << W.at({0, 0}) << "\n";
    std::cout << "b / bias   (esperado 1.0): " << bias.at({}) << "\n";
}*/
void train_plane() {
    // 10 filas, 2 features (rank = 2)
    Tensor in({10, 2}, {
         1.0,  0.5,
         2.0, -1.0,
        -1.5,  2.0,
         0.5,  1.5,
        -2.0, -0.5,
         1.5,  0.0,
        -0.5, -1.5,
         2.5,  1.0,
        -1.0,  0.5,
         0.0, -2.0
    });

    // 10 filas, 1 target -> y = 3.0*x1 - 2.0*x2 + 1.5
    Tensor target({10, 1}, {
         3.5,  9.5, -7.0,  0.0, -3.5,
         6.0,  3.0,  7.0, -2.5,  5.5
    });

    Tensor W({2, 1}, {0.0, 0.0});
    Tensor bias({}, {0.0}); // rank 0

    train_linear_regression(in, target, W, bias, 1000, 0.05);

    std::cout << "--- PLANO (2D) ---\n";
    std::cout << "w1 (esperado 3.0):  " << W.at({0, 0}) << "\n";
    std::cout << "w2 (esperado -2.0): " << W.at({1, 0}) << "\n";
    std::cout << "b  (esperado 1.5):  " << bias.at({}) << "\n\n";
}


int main() {




  train_plane();

  std::cout << "Success!\n";
  return 0;
}