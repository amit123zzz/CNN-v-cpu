#pragma once

#include "Matrix3D.h"

class NeuralNet {
public:
    NeuralNet(ThreadPool& matHelper, const std::vector<std::size_t>& layer_structure, std::size_t input_size);

    [[nodiscard]] double batchLoss(const Matrix2D& input, const std::vector<std::size_t>& labels);

    Matrix2D batchBackward(const Matrix2D &input, const std::vector<std::size_t>& labels, double learning_rate);

private:
    std::vector<std::size_t> layers_;
    std::vector<Matrix2D> weights_;
    std::vector<Matrix2D> outputs_;
    std::vector<Matrix2D> biases_;
    ThreadPool& matHelper_;

private:
    void initialize_weights(ThreadPool& pool, std::size_t count);
};
