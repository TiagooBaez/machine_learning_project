#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>
#include <iostream>
#include <cassert>
#include <string>
#include <utility>
#include <algorithm>

class Tensor {
public:
	Tensor(
		std::vector<std::size_t> shape,
		std::vector<double> data
	) : shape_(std::move(shape)), data_(std::move(data)) {
		std::size_t expectedElement = 1;
		bool has_zero_dimension = false;

		for (const std::size_t dimension : shape_) {
			if (dimension == 0) {
				has_zero_dimension = true;
				expectedElement = 0;
				break;
			}
		}

		if (!has_zero_dimension) {
			expectedElement = 1;
			for (const std::size_t dimension : shape_) {
				if (dimension > std::numeric_limits<std::size_t>::max() / expectedElement) {
					throw std::overflow_error("Tensor shape is too large");
				}
				expectedElement *= dimension;
			}
		}

		if (expectedElement != data_.size()) {
			throw std::invalid_argument("Tensor shape does not match its data");
		}
	}

	[[nodiscard]] const std::vector<std::size_t>& shape() const noexcept { return shape_; }
	[[nodiscard]] const std::vector<double>& data() const noexcept { return data_; }
	[[nodiscard]] std::size_t rank() const noexcept { return shape_.size(); }
	[[nodiscard]] std::size_t numel() const noexcept { return data_.size(); }
	[[nodiscard]] std::size_t dimension(const std::size_t axis) const {
		if (axis >= rank())
		{
			throw std::out_of_range("tensor axis out of range");
		}
		
		return shape_[axis];
	}
	double& at(const std::vector<std::size_t>& idx){
		return data_[flat_index(idx)];
	}
	[[nodiscard]] double at(const std::vector<std::size_t>& idx) const {	
	return data_[flat_index(idx)];
	}
	//todo
	[[nodiscard]] Tensor sum()const {
		double result=0.0;
		for (const double value : data_)
		{
			result+=value;
		}
		
		return Tensor({},{result });
	}
	
	//optimizar
	[[nodiscard]] Tensor dot(const Tensor& other)const{
		if (this->rank() != 1 || other.rank()!=1 )
		{
			throw std::invalid_argument("dot product requires two rank-one tensor");
		}
		if (this->shape_ != other.shape_)
		{
			throw std::invalid_argument("dot product requires equal shapes in both tensor");
		}
		return (*this * other).sum() ;
	}
	[[nodiscard]] Tensor operator+(const Tensor& other)const {
	return elementwise_bin(other,
		[](const double left, const double right){
			return left + right;
		}
		);	
		
	}
	[[nodiscard]] Tensor operator-(const Tensor& other)const {
	return elementwise_bin(other,
		[](const double left, const double right){
			return left - right;
		}
		);	
		
	}
	[[nodiscard]] Tensor operator*(const Tensor& other)const {
		return elementwise_bin(other,
		[](const double left, const double right){
			return left * right;
		}
		);
		
	}
	[[nodiscard]] Tensor matmul(const Tensor& other) const {
	if (rank() != 2 || other.rank() != 2) {
		throw std::invalid_argument("matmul requires two rank-two tensors");
	}
	const std::size_t left_rows = shape_[0];
	const std::size_t left_cols = shape_[1];
	const std::size_t right_rows = other.shape_[0];
	const std::size_t right_cols = other.shape_[1];
	if (left_cols != right_rows) {
		throw std::invalid_argument("matmul inner dim must be match");
	}

	std::vector<std::size_t> result_shape{left_rows, right_cols};
	std::vector<double> result_data(left_rows * right_cols, 0.0);

	for (std::size_t row = 0; row < left_rows; ++row) {
		for (std::size_t index = 0; index < left_cols; ++index) {
			const double left_val = data_[row * left_cols + index];
			for (std::size_t col = 0; col < right_cols; ++col) {
				result_data[row * right_cols + col] += left_val * other.data_[index * right_cols + col];
			}
		}
	}

	return Tensor(std::move(result_shape), std::move(result_data));
}
private:
	std::vector<std::size_t> shape_;
	std::vector<double> data_;
	[[nodiscard]] Tensor elementwise_bin(
		const Tensor& other,
		const auto& operation)const{	
			 std::vector<std::size_t> result_shape = broadcast_shape(shape_ , other.shape_);
			const std::vector<std::size_t>left_strides = effective_strides(shape_,strides(),result_shape.size());		
			const std::vector<std::size_t>right_strides = effective_strides(other.shape_,other.strides(),result_shape.size());
			std::size_t result_numel=1;
			for(const std::size_t dim: result_shape){
				result_numel*=dim;
			}
			std::vector<double> result_data(result_numel);
			std::vector<std::size_t> coordinate(result_shape.size(),0);
			for(std::size_t flat=0; flat<result_numel; ++flat){
				const std::size_t left_index=stride_offset(coordinate,left_strides);
				const std::size_t right_index=stride_offset(coordinate,right_strides);
				result_data[flat]=operation(data_[left_index], other.data_[right_index]);
				advance_coord(coordinate, result_shape);
			}
			return Tensor(result_shape,std::move(result_data));
		}	
		[[nodiscard]] static std::size_t stride_offset(
			const std::vector<std::size_t>& coordinate,
			const std::vector<std::size_t>& effective_strides
		){
			std::size_t index=0;
			for(std::size_t axis=0; axis<coordinate.size();++axis){
				index += coordinate[axis]*effective_strides[axis];
			}
			return index;
		}
		static void advance_coord(
			std::vector<std::size_t>& coordinate,
			const std::vector<std::size_t>& shape
		){
			for(std::size_t axis = coordinate.size(); axis-- > 0;){
				if(++coordinate[axis]<shape[axis]){
					return;
				}
				coordinate[axis]=0;
			}
		}	
	std::size_t flat_index(const std::vector<std::size_t>& idx)const {
		if (idx.size() != rank()) {
			throw std::invalid_argument("Number of indices must match tensor rank");
		}
		for (std::size_t axis = 0; axis < rank(); ++axis) {
			if (idx[axis] >= shape_[axis]) {
				throw std::out_of_range("tensor is outside its dimension");
			}
		}

		std::size_t flat_index = 0;
		std::size_t stride = 1;
		for (std::size_t axis = rank(); axis-- > 0;) {
			const std::size_t current_axis = axis - 1;
			flat_index += idx[current_axis] * stride;
			stride *= shape_[current_axis];
		 }
		 return flat_index;
		
	}
	[[nodiscard]]std::vector<std::size_t>strides() const {
		std::vector<std::size_t>result(shape_.size());
		std::size_t stride =1;
		for (std::size_t axis = rank(); axis-- > 0;) {
			result[axis]=stride;
			stride *= shape_[axis];
			
		 }
		 return result;
		
	}
	[[nodiscard]]static std::vector<std::size_t>broadcast_shape(
		const std::vector<std::size_t>& left,
		const std::vector<std::size_t>& right
	){
		const std::size_t rank = std::max(left.size(), right.size());
		std::vector<std::size_t> result(rank);
		const std::size_t left_offset= rank - left.size();
		const std::size_t right_offset= rank - right.size();
		for (std::size_t axis = 0; axis < rank; ++axis)
		{
			const bool left_has_axis= axis >= left_offset;
			const bool right_has_axis= axis >= right_offset;
			std::size_t left_dim=1;
			if(left_has_axis){
				const std::size_t left_axis =axis - left_offset;
				left_dim=left[left_axis];
			}
			std::size_t right_dim=1;
			if(right_has_axis){
				const std::size_t right_axis =axis - right_offset;
				right_dim=right[right_axis];
			}
			const bool sizes_match = left_dim ==right_dim;
			const bool left_can_stretch= left_dim==1;
			const bool right_can_stretch= right_dim==1;
			if(!sizes_match && !left_can_stretch && !sizes_match && !right_can_stretch){
				throw std::invalid_argument("cannot broadcast -s shape mistmacth at dimension" + std::to_string(axis));
			}
			result[axis]= std::max(left_dim, right_dim);
			
		}
		return result;
		

	}
	[[nodiscard]] static std::vector<std::size_t>effective_strides(
		const std::vector<std::size_t>& shape,
		const std::vector<std::size_t>&own_stride,
		const std::size_t target_rank
	){
		std::vector<std::size_t> result(target_rank,0);
		const std::size_t offset = target_rank - shape.size();
		for(std::size_t axis=0; axis<shape.size();++axis){
			if(shape[axis]!=1){
				result[offset + axis]= own_stride[axis];
			}
			
		}
		return result;
	}
};
 
int main() {
/*std::vector<std::size_t> shape1{2, 3};
	std::vector<double> data1{0, 1, 2, 3, 4, 5};
	Tensor t(shape1, data1);

	std::cout << "Test 1\n";
	auto& actual_shape = t.shape();
	assert(actual_shape == shape1);

	std::cout << "Test 2\n";
	auto& actual_data = t.data();
	assert(actual_data == data1);

	std::cout << "Test 3\n";
	std::size_t actualrank1 = t.rank();
	assert(actualrank1 == 2);

	std::cout << "Test 4\n";
	std::size_t actual_numel = t.numel();
	assert(actual_numel == 6);

	std::cout << "Test 5\n";
	bool test_5_throw = false;
	try {
		Tensor({}, {});
	} catch (std::invalid_argument& error) {
		assert(std::string(error.what()) == "Tensor shape does not match its data");
		test_5_throw = true;
	}
	assert(test_5_throw);

	// Create a scalar obj
	Tensor scalar({}, {5});
	assert(scalar.rank() == 0);
	assert(scalar.numel() == 1);
	assert(scalar.shape() == std::vector<size_t>{});

	std::cout << "Test 6\n";
	Tensor empty_matrix({1, 0}, {});
	assert(empty_matrix.rank() == 2);
	assert(empty_matrix.numel() == 0);
	assert((empty_matrix.shape() == std::vector<std::size_t>{1, 0}));

	std::cout << "Test 7\n";
	bool test_7_throw = false;
	try {
		Tensor({2, 3}, {1, 2, 3});
	} catch (std::invalid_argument& error) {
		assert(std::string(error.what()) == "Tensor shape does not match its data");
		test_7_throw = true;
	}
	assert(test_7_throw);

	std::cout << "Test 8\n";
	double val = t.at({1, 1});
	assert(val == 4);

	std::cout << "Test 9\n";
	bool test_9_throw = false;
	try {
		double val_9 = t.at({1, 2, 3});
	} catch (std::invalid_argument& error) {
		assert(std::string(error.what()) == "Number of indices must match tensor rank");
		test_9_throw = true;
	}
	assert(test_9_throw);

	std::cout << "Test 10\n";
	bool test_10_threw = false;
	try {
		double val_10 = t.at({2, 3});
	} catch (std::out_of_range& error) {
		assert(std::string(error.what()) == "tensor is outside its dimension");
		test_10_threw = true;
	}
	assert(test_10_threw);

	std::cout << "Test 11\n";
	bool test_11_threw = false;
	try {
		Tensor overflow({std::numeric_limits<std::size_t>::max(), 2}, {});
	} catch (std::overflow_error& error) {
		assert(std::string(error.what()) == "Tensor shape is too large");
		test_11_threw = true;
	}
	assert(test_11_threw);

	std::cout << "Test 12\n";
	Tensor zero_and_max({0, std::numeric_limits<std::size_t>::max()}, {});
	assert(zero_and_max.rank() == 2);
	assert(zero_and_max.numel() == 0);

	std::cout << "Test 13\n";
	Tensor zero_and_zero3D({std::numeric_limits<std::size_t>::max(), 2, 0}, {});
	assert(zero_and_zero3D.rank() == 3);
	assert(zero_and_zero3D.numel() == 0);

	std::cout<<"Test 14\n";
	Tensor dim_test_tensor({2,0,3},{});
	assert(dim_test_tensor.dimension(0)==2);
	assert(dim_test_tensor.dimension(1) == 0);
	assert(dim_test_tensor.dimension(2) == 3);

	bool rejected_axis=false;
	try
	{
		auto d = dim_test_tensor.dimension(3);
	}
	catch(const std::out_of_range&)
	{
		rejected_axis=true;
	}
	assert(rejected_axis);

	std::cout<<"Test 15\n";
	Tensor mutation_tensor({2,3},{0,1,2,3,4,5});
	assert((mutation_tensor.at({0,0})==0));	
	mutation_tensor.at({0,0})= 5;
	assert((mutation_tensor.at({0,0})==5));	

	std::cout<<"Test 16\n";
	Tensor scalar_16({},{10});
	assert(10==scalar_16.at({}));

	std::cout<<"Test 17\n";
	Tensor t17_1({2,3},{0,1,2,3,4,5});
	Tensor t17_2({},{7.0});
	Tensor t17_3({1},{7.0});
	Tensor t17_4({0},{});
	Tensor t17_5({2,0,3},{});
	assert((t17_1.sum().at({})==15.00));
	assert((t17_2.sum().at({})==7.0));
	assert((t17_3.sum().at({})==7.0));
	assert((t17_4.sum().at({})==0.0));
	assert((t17_5.sum().at({})==0.0));
	
	std::cout<<"Test 18\n";
	const Tensor left({3},{1.0,2.0,3.0});
	const Tensor right({3},{10.0,20.0,30.0});
	const Tensor added= left + right;
	assert((added.shape()==std::vector<std::size_t>{3}));
	assert((added.data()==std::vector<double>{11.0,22.0,33.0}));
	assert((left.data()==std::vector<double>{1.0,2.0,3.0}));
	assert((right.data()==std::vector<double>{10.0,20.0,30.0}));

	const Tensor scalar_sum= Tensor({},{5.0}) + Tensor({},{10.0});
	assert((scalar_sum.rank()==0));
	assert((scalar_sum.at({})==15.0));*/
	
	const Tensor empty_sum= Tensor({0},{}) + Tensor({0},{});
	assert((empty_sum.shape()==std::vector<std::size_t>{0}));
	assert((empty_sum.numel()==0));
	std::cout<<"Test 19\n";
	bool rejected_shapes{};
	try
	{
		const auto invalid = Tensor({3},{1.0,2.0,3.0}) + Tensor({1,2},{1.0,2.0}) ;
	}
	catch(const std::invalid_argument& )
	{
		rejected_shapes=true;
	}
	assert(rejected_shapes);	
	std::cout<<"Test 20\n";

	const Tensor arithmetic_left({3},{1.0,2.0,3.0});
	const Tensor arithmetic_right({3},{3.0,2.0,1.0});
	const Tensor arithmetic_sum= arithmetic_left + arithmetic_right;
	const Tensor arithmetic_subt= arithmetic_left - arithmetic_right;
	const Tensor arithmetic_prod= arithmetic_left * arithmetic_right;
	assert((arithmetic_sum.data()==std::vector<double>{4.0,4.0,4.0}));
	assert((arithmetic_subt.data()==std::vector<double>{-2.0,0.0,2.0}));
	assert((arithmetic_prod.data()==std::vector<double>{3.0,4.0,3.0}));

	std::cout<<"Test 21\n";

	const Tensor dot_result=Tensor({3},{1.0,2.0,3.0}).dot(Tensor({3},{3.0,2.0,1.0}));
	assert((dot_result.rank()==0));
	assert((dot_result.at({})==10));
	const Tensor empty_dot_product= Tensor({0},{}).dot(Tensor({0},{}));
	assert((empty_dot_product.rank()==0));
	assert((empty_dot_product.at({})==0));
 
	std::cout<<"Test 22\n";
	const Tensor inputs({2,3},
		{1.0,2.0,3.0,
		4.0,5.0,6.0});
	const Tensor weights({3,1},
		{7.0,
		 8.0
		,9.0});
	const Tensor matmul_result= inputs.matmul(weights);
	assert((matmul_result.shape()==std::vector<std::size_t>{2,1}));
	assert((matmul_result.data()==std::vector<double>{50.0,122.0}));	
	//forms doesnt match, we need to add a broadcastable bias
	const Tensor expanded_bias({2,1},//this is horrible, we need to implement broadcasting
		{1.0,
		 2.0});
	const Tensor pred23= matmul_result + expanded_bias;

	//forms doesnt match, we need to add a broadcastable bias
	assert((pred23.shape()==std::vector<std::size_t>{2,1}));
	
	std::cout << "Succes\n";
	return 0;
}