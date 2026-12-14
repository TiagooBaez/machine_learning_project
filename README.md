# Machine Learning Project (C++17)

From-scratch implementation in **C++17** of multidimensional tensors (ranks $0$ to $N$) and foundational linear algebra primitives without external dependencies. The goal of this project is to understand contiguous memory management, cache locality, and the mathematical building blocks behind numerical computing and machine learning engines.

## Design Decisions

* **Contiguous Row-Major Storage:** Elements are stored in a single flat `std::vector<double>` to maximize CPU cache locality, paired with a shape descriptor (`shape_`).
* **Edge-Case Safety:** Explicit handling of rank-0 scalars (`shape = {}`), zero-sized dimensions (`0`), and integer overflow detection (`std::overflow_error`) when computing total element counts.
* **Strict Runtime Validation:** Rank, dimension, and index bounds are validated via standard exceptions (`std::invalid_argument`, `std::out_of_range`, `std::overflow_error`).

## Features

- [x] Construction with shape and capacity validation (`shape`, `data`, `rank`, `numel`, `dimension`)
- [x] Bounds-checked multidimensional indexing for read and write access (`at`)
- [x] Total reduction (`sum`) and 1D vector dot product (`dot`)
- [x] Element-wise arithmetic operators (`+`, `-`, `*`)
- [x] 2D matrix multiplication (`matmul`)
- [ ] Broadcasting support for binary operations (e.g., adding bias vectors)
- [ ] Precomputed and cached `strides_` in the constructor
- [ ] Shape manipulation (`reshape`, `transpose`)
- [ ] Automatic differentiation and basic neural network layers

## Build & Run

Requires a **C++17**-compatible compiler (`g++` or `clang++`). The source file includes an `assert`-based unit test suite.

```bash
g++ -std=c++17 -O2 -Wall -Wextra tensor.cpp -o tensor.exe
./tensor.exe