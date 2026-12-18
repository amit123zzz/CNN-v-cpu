#include "ResidualBlock.h"

ResidualBlock::ResidualBlock(ThreadPool& convHelper, ThreadPool& matHelper, const std::size_t convolution_count,
    const std::size_t filter_count, const std::size_t input_filter_count, const std::size_t initial_stride,
    const std::size_t initial_padding) :
    convOuts_(convolution_count), shortcutLayer_(matHelper, convHelper, filter_count, initial_stride, 0,
                                                 input_filter_count, 1, 1),filterCount_(filter_count),
    convHelper_(convHelper), matHelper_(matHelper){
    blockLayers_.reserve(convolution_count);
    for(std::size_t i=0;i<convolution_count;i++) {
        blockLayers_.emplace_back(
            matHelper_, convHelper_, filterCount_, i == 0 ? initial_stride : 1, i == 0 ? initial_padding : 1,
            i == 0 ? input_filter_count : filterCount_, 3, 3);
    }
}

std::vector<Matrix3D> ResidualBlock::batchForward(const std::span<const Matrix3D> input) {
    std::vector<Matrix3D> output;
    for (std::size_t i=0;i<blockLayers_.size();i++) {
        auto& convLayer = blockLayers_[i];
        output = convLayer.batchForward(i == 0 ? input : output, i < blockLayers_.size() - 1);
        convOuts_[i] = output;
    }
    const bool needsProjection = blockLayers_[0].stride() != 1 || input[0].depth() != filterCount_;
    const auto input_shortcut = needsProjection ? shortcutLayer_.batchForward(input, false) :
        std::vector(input.begin(), input.end());
    auto& output_conv = convOuts_.back();
    const auto batch_size = output.size();
    const auto workers_count = matHelper_.workers_size();
    const auto chunk_size = (batch_size + workers_count - 1) / workers_count;
    matHelper_.parallel_for(0, batch_size, chunk_size,
        [&](const std::size_t begin, const std::size_t end) {
            for (std::size_t i = begin; i < end; i++) {
                for (std::size_t j = 0; j < output[i].depth(); j++) {
                    auto& layer = output[i].at_depth(j);
                    auto& conv_layer = output_conv[i].at_depth(j);
                    const auto& inputShortcut = input_shortcut[i].at_depth(j);
                    const auto row_cnt = layer.row_count();
                    const auto col_cnt = layer.col_count();
                    for (std::size_t k = 0; k < row_cnt; k++) {
                        for (std::size_t l = 0; l < col_cnt; l++) {
                            const auto res = layer.at(k, l) + inputShortcut.at(k, l);
                            layer.at(k, l) = std::max(0.0, res);
                            conv_layer.at(k, l) = std::max(0.0, res);
                        }
                    }
                }
            }
        }
    );
    return output;
}

std::vector<Matrix3D> ResidualBlock::batchBackward(const std::span<const Matrix3D> input,
    const std::vector<Matrix3D> &dL_do, const double learning_rate) {
    std::vector<Matrix3D> output;
    for (int layer = static_cast<int>(blockLayers_.size() - 1); layer >= 0; layer--) {
        auto& blockLayer = blockLayers_[layer];
        const auto& inputLayer = (layer == 0) ? input : convOuts_[layer - 1];
        output = (layer < blockLayers_.size() - 1) ? blockLayer.batchBackward(inputLayer, output, learning_rate):
            blockLayers_[layer].batchBackward(inputLayer, dL_do, learning_rate);
    }


    const auto& last_layer = blockLayers_[blockLayers_.size() - 1];

    const bool needsProjection = blockLayers_[0].stride() != 1 || input[0].depth() != filterCount_;

    const auto dz_derivative = [&](const std::size_t b, const std::size_t i, const std::size_t j, const std::size_t c) {
        const auto shortcutOutput = needsProjection
            ? shortcutLayer_.convOutput(b, i, j, c, false)
            : input[b].at(i, j, c);
        const auto derivative = (last_layer.convOutput(b, i, j, c, false) +
                                shortcutOutput) > 0 ? 1.0 : 0.0;
        return derivative;
    };

    const std::size_t row_cnt = dL_do[0].row_count();
    const std::size_t col_cnt = dL_do[0].col_count();
    const std::size_t depth = dL_do[0].depth();
    std::vector<Matrix3D> Dz(input.size(), Matrix3D{matHelper_, row_cnt, col_cnt, depth});

    matHelper_.parallel_for(0, input.size(), 2,
        [&](const std::size_t begin, const std::size_t end) {
            for (std::size_t c = 0; c < depth; c++) {
                for (std::size_t b = begin; b < end; b++) {
                    auto* __restrict dz_ptr = Dz[b].at_depth(c).data_ptr();
                    auto* __restrict dl_ptr = dL_do[b].at_depth(c).data_ptr();
                    for (std::size_t row = 0; row < row_cnt; row++) {
                        for (std::size_t col = 0; col < col_cnt; col++) {
                            dz_ptr[row * col_cnt + col] = dz_derivative(b, row, col, c) *
                                dl_ptr[row * col_cnt + col];
                        }
                    }
                }
            }

        });

    auto ds = Dz;

    if (needsProjection) {
        ds = shortcutLayer_.batchBackward(input, Dz, learning_rate);
    }

    for (std::size_t b = 0; b < input.size(); b++) {
        auto& out_main = output[b];
        const auto& out_shortcut = ds[b];
        for (std::size_t d = 0; d < out_main.depth(); ++d) {
            auto& main_depth = out_main.at_depth(d);
            const auto& shortcut_depth = out_shortcut.at_depth(d);
            main_depth += shortcut_depth;
        }
    }

    return output;
}

const std::vector<Matrix3D>& ResidualBlock::output() const {
    return convOuts_.back();
}
