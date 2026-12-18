#pragma once

#include "ResidualBlock.h"

class ResidualStage {
public:
    ResidualStage(ThreadPool& matHelper, ThreadPool& convHelper, std::size_t block_count,
        std::size_t filter_count, std::size_t input_filter_count, std::size_t initial_stride, std::size_t initial_padding);

    std::vector<Matrix3D> batchForward(std::span<const Matrix3D> input);

    std::vector<Matrix3D> batchBackward(std::span<const Matrix3D> input,
        const std::vector<Matrix3D>& dL_do, double learning_rate);

private:
    std::vector<ResidualBlock> blocks_;
    std::size_t filterCount_;
    ThreadPool& conv_;
    ThreadPool& mat_;
};