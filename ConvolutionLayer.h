#pragma once

#include"Matrix2D.h"
#include "Matrix3D.h"

class ConvolutionLayer {
public:
    ConvolutionLayer(ThreadPool& matOps, ThreadPool& convHelper, std::size_t filter_count, std::size_t stride,
        std::size_t padding, std::size_t input_channels, std::size_t kernel_row, std::size_t kernel_col);

    std::vector<Matrix3D> batchForward(std::span<const Matrix3D> inputBatch, bool applyRelu = true);
    std::vector<Matrix3D> batchBackward(std::span<const Matrix3D> inputBatch, const std::vector<Matrix3D>& dL_do, double learning_rate);
    [[nodiscard]] std::size_t stride() const {return stride_;}
    [[nodiscard]] double convOutput(std::size_t batch_no, std::size_t row_no, std::size_t col_no, std::size_t filter_no,
        bool applyRelu) const;

private:
    std::vector<Matrix3D> kernels_;
    std::vector<Matrix3D> batchNorms_;
    Matrix2D biases_;
    Matrix2D betas_;
    Matrix2D gammas_;
    Matrix2D means_;
    Matrix2D variances_;
    std::size_t stride_;
    std::size_t padding_;
    double epsilon_;
    ThreadPool& matOps_;
    ThreadPool& convHelper_;

private:
    void initConvLayer(std::size_t kernel_row, std::size_t kernel_col, std::size_t input_channels);
};
