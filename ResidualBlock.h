#pragma once
#include "ConvolutionLayer.h"

class ResidualBlock {
public:
    ResidualBlock(ThreadPool& convHelper, ThreadPool& matHelper, std::size_t convolution_count,
        std::size_t filter_count, std::size_t input_filter_count, std::size_t initial_stride, std::size_t initial_padding);

    std::vector<Matrix3D> batchForward(std::span<const Matrix3D> input);

    std::vector<Matrix3D> batchBackward(std::span<const Matrix3D> input, const std::vector<Matrix3D>& dL_do, double learning_rate);

    [[nodiscard]] const std::vector<Matrix3D>& output() const;

private:
    std::vector<ConvolutionLayer> blockLayers_;
    std::vector<std::vector<Matrix3D>> convOuts_;
    ConvolutionLayer shortcutLayer_;
    std::size_t filterCount_;
    ThreadPool& convHelper_;
    ThreadPool& matHelper_;
};