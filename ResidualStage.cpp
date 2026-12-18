#include "ResidualStage.h"

ResidualStage::ResidualStage(ThreadPool &matHelper, ThreadPool &convHelper, const std::size_t block_count,
    std::size_t filter_count, std::size_t input_filter_count, std::size_t initial_stride, std::size_t initial_padding) :
    filterCount_(filter_count), conv_(convHelper), mat_(matHelper){
    blocks_.reserve(block_count);
    for (std::size_t i = 0; i < block_count; ++i) {
        blocks_.emplace_back(conv_, mat_, 2, filter_count,
            i == 0 ? input_filter_count : filter_count, i == 0 ? initial_stride : 1,
            i == 0 ? initial_padding : 1);
    }
}

std::vector<Matrix3D> ResidualStage::batchForward(const std::span<const Matrix3D> input) {
    std::vector<Matrix3D> output;
    for (std::size_t i = 0; i < blocks_.size(); ++i) {
        auto& block = blocks_[i];
        output = block.batchForward( i == 0 ? input : output);
    }
    return output;
}

std::vector<Matrix3D> ResidualStage::batchBackward(const std::span<const Matrix3D> input,
    const std::vector<Matrix3D> &dL_do, const double learning_rate) {
    std::vector<Matrix3D> output;
    for (int block = static_cast<int>(blocks_.size()) - 1; block >= 0; --block) {
        auto& b = blocks_[block];
        const auto in = block == 0 ? input : blocks_[block - 1].output();
        output = (block < blocks_.size() - 1) ? b.batchBackward(in, output, learning_rate) :
            b.batchBackward(in, dL_do, learning_rate);
    }
    return output;
}
