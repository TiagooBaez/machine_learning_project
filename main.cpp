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
#include <cmath>
#include <ios>
#include <iomanip>
#include <random>
#include "load_mnist.hpp"
enum class Operation {
  leaf,
  add,
  subtract,
  multiply,
  divide,
  sum,
  matmul,
  relu,
  sigmoid,
  tanh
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

  [[nodiscard]]  std::vector<double>& data() noexcept {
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
        case Operation::relu:{
          backward_unary(output,[](double input,double output){
            return input>0.0?1.0:0.0;
          });
          break;
        }
        case Operation::sigmoid:{
          backward_unary(output,[](double ,double output){
            return output*(1.0-output);
          });
          break;
        }
        case Operation::tanh:{
          backward_unary(output,[](double input,double output){
            return 1.0-output*output;
          });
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
  [[nodiscard]] Tensor relu()const {
    Tensor result = elementwise_unary(Operation::relu,[](double value){
      return std::max(0.0 ,value);});
    return elementwise_unary(Operation::relu,[](double value){
      return std::max(0.0 ,value);
    });
  }
  [[nodiscard]] Tensor sigmoid()const{
    return elementwise_unary(Operation::sigmoid, [](double value){
      return 1.0/(1.0 + std::exp(-value));
    });
  }
  [[nodiscard]] Tensor tanh()   const{
    return elementwise_unary(Operation::tanh, [](double value){return std::tanh(value);});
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
  static void backward_unary(TensorNode* output, const auto & local_derivate){
    TensorNode* input = output->parents[0].get();
    for(std::size_t ind =0; ind<output->data.size(); ++ind){
      input->grad[ind]+=output->grad[ind]*local_derivate(input->data[ind],output->data[ind]);
    }
  }
  [[nodiscard]] Tensor elementwise_unary  (
    Operation kind,
    const auto& operation
  )const {
    std::vector<double>result_data(numel());
    std::transform(node_->data.begin(),node_->data.end(),result_data.begin(),operation);
    Tensor result(node_->shape, std::move(result_data));
    result.node_->operation=kind;
    result.node_->parents={node_};
    return result;
  };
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
class Linear{
  public:
  Linear(
    std::size_t in_features,
    std::size_t out_features,
    std::mt19937& random
  ):weight_(random_weights(in_features,out_features,random)),bias_({out_features},std::vector<double>(out_features,0)){}
  [[nodiscard]] Tensor forward(const Tensor& inputs)const{
    return inputs.matmul(weight_)+ bias_;}
  [[nodiscard]]std::vector<Tensor>parameters()const{
    return {weight_,bias_};
  };
  private:
  [[nodiscard]] static Tensor random_weights(
    std::size_t in_features,
    std::size_t out_features,
    std::mt19937& random
  ){
    const double limit = 1.0/std::sqrt(static_cast<double>(in_features));
    std::uniform_real_distribution<double>distribution(-limit,limit);
    std::vector<double>values(in_features*out_features);
    for (double& value: values){
      value= distribution(random);

    }
    return Tensor({in_features,out_features},std::move(values));
  }
    Tensor weight_;
    Tensor bias_;
};
  struct Tanh{
    [[nodiscard]]  Tensor forward(const Tensor& inputs)const{
      return inputs.tanh();
    }
  };
  class  MLP{
    public:
    MLP(
      std::size_t in_features,
      std::size_t hidden_features,
      std::size_t out_features,
      std::mt19937& random
    ):hidden_(in_features,hidden_features,random),
      output_(hidden_features,out_features,random){}
    [[nodiscard]] Tensor forward(const Tensor& inputs)const{
      const Tensor hidden = activation_.forward(hidden_.forward(inputs));
      return output_.forward(hidden);
    }
    [[nodiscard]]std::vector<Tensor>parameters(){
      std::vector<Tensor>result=hidden_.parameters();
      const std::vector<Tensor>output=output_.parameters();
      result.insert(result.end(),output.begin(),output.end());
      return result; 
    }
    private:
    Linear hidden_;
    Tanh activation_;
    Linear output_;

  }; 
[[nodiscard]] Tensor linear_forward(
  const Tensor& inputs,
  const Tensor& weights,
  const Tensor& bias
) {
  return inputs.matmul(weights) + bias;
}

void gradient_step(
  std::vector<Tensor>& parameters,
  double learning_rate
) {for(Tensor& parameter:parameters){
  for(std::size_t index =0;index<parameter.numel();++index){
  parameter.data()[index]-=learning_rate * parameter.grad()[index];
  }
  }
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
    std::vector<Tensor>parameters{weights,bias};
    gradient_step(parameters, learning_rate);
  }
}
void train_xor(){
const Tensor inputs({4,2},
{//A    B
  0.0,  0.0,
  0.0, 1.0,
  1.1, 0.0,
  1.1, 1.1});
const Tensor target({4,1},{0.0,1.0,1.0,0.0});
std::mt19937 random(42);
MLP model(2,1,1,random);
std::vector<Tensor>Parameters=model.parameters();
const double initial_loss= mse_loss(model.forward(inputs),target).at({});
for(std::size_t step = 0;step<5000;++step){
  for(Tensor& Parameter :Parameters){
    Parameter.zero_grad();
  }
  const Tensor predictions = model.forward(inputs);
  Tensor loss = mse_loss(predictions,target);
  loss.backward();
  gradient_step(Parameters,0.1);
}
const Tensor predictions = model.forward(inputs);
std::cout<<std::fixed<<std::setprecision(3);
std::cout<<"Loss: "<<initial_loss<<" -> "
         <<mse_loss(predictions,target).at({})
         <<"\n";
std::cout<<"a b predicion target\n";
for (std::size_t row =0;row<inputs.dimension(0);++row){
  std::cout<<inputs.at({row,0})<<" "
           <<inputs.at({row,1})<<" "
           <<predictions.at({row,0})
           <<target.at({row,0})
           <<"\n";
}
};

void train_mnist(){
  std::string path_labels="C:/proyectos_cpp/estructura_de_datos/mnist_data/train-labels-idx1-ubyte";
  std::string path_images="C:/proyectos_cpp/estructura_de_datos/mnist_data/train-images-idx3-ubyte";
  MnistReader preview(path_images,path_labels);
  MnistBatch batch=preview.read_batch(1);
  const Tensor image({1,784},std::move(sample.pixels));
}
int main() {

  



  train_xor();
  std::cout << "Success!\n";
  return 0;
}