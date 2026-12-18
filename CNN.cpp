#include "CNN.h"

CNN::CNN(ThreadPool& mat, ThreadPool& conv, const std::size_t input_channels, std::size_t output_classes) :
    matPool_(mat), convPool_(conv), initialLayer_(matPool_, convPool_,
        32, 1, 1, input_channels, 3, 3), fullyConnected_(matPool_,
            {128, output_classes}, 256){
    stages_.reserve(4);
    std::size_t initial_filter_cnt = 32;
    std::size_t initial_input_filter_cnt = 32;
    for (std::size_t i = 0; i < 4; ++i) {
        stages_.emplace_back(
            matPool_, convPool_, 2, initial_filter_cnt, initial_input_filter_cnt,
            i == 0 ? 1 : 2, 1 );
        initial_input_filter_cnt = initial_filter_cnt;
        initial_filter_cnt *= 2;
    }
}

void CNN::train(const std::span<const Matrix3D> imageBatch, const std::vector<std::size_t>& labels) {
    // forward pass...
    using out_type = std::vector<Matrix3D>;
    const auto out = initialLayer_.batchForward(imageBatch);
    std::vector<out_type> stage_outs(4);
    for (std::size_t i = 0; i < 4; ++i) {
        auto& stage = stages_[i];
        stage_outs[i] = stage.batchForward(i == 0 ? out : stage_outs[i - 1]);
    }
    const auto fc_in = GAP::batchGet(matPool_, stage_outs.back());
    const auto loss = fullyConnected_.batchLoss(fc_in, labels);

    std::cout << "Batch Loss: " << loss << std::endl;

    // backward pass...
    constexpr auto learning_rate = 0.001;
    const auto gap_in_row = stage_outs.back()[0].row_count();
    const auto gap_in_col = stage_outs.back()[0].col_count();
    const auto fc_grad = fullyConnected_.batchBackward(fc_in, labels, learning_rate);
    auto grad = GAP::batchGrad(matPool_, fc_grad, gap_in_row, gap_in_col);
    for (int i = 3; i >= 0; --i) {
        auto& stage = stages_[i];
        const auto& in = i > 0 ? stage_outs[i - 1] : out;
        grad = stage.batchBackward(in, grad, learning_rate);
    }
    initialLayer_.batchBackward(imageBatch, grad, learning_rate);
}
