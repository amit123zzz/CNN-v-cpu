#pragma once

#include "Matrix3D.h"

class GAP {
public:
    static Matrix2D batchGet(ThreadPool& matHelper, const std::vector<Matrix3D>& filterBatches) {
        Matrix2D result(matHelper, filterBatches.size(), filterBatches[0].depth());
        const auto row_cnt = filterBatches[0].at_depth(0).row_count();
        const auto col_cnt = filterBatches[0].at_depth(0).col_count();
        const auto inv_dim = 1.0 / static_cast<double>(row_cnt * col_cnt);
        const auto data_size = filterBatches[0].at_depth(0).data().size();
        const auto depth = filterBatches[0].depth();
        auto* __restrict res_ptr = result.data_ptr();
        for (std::size_t i = 0; i < filterBatches.size(); ++i) {
            const auto& filter_collection = filterBatches[i];
            for (std::size_t channel = 0; channel < depth; channel++) {
                double channel_total = 0;
                auto* __restrict ptr = filter_collection.at_depth(channel).data_ptr();
                #pragma omp simd reduction(+:channel_total)
                for (std::size_t d = 0; d < data_size; ++d) {
                    channel_total += ptr[d];
                }
                res_ptr[i * depth + channel] = channel_total * inv_dim;
            }
        }
        return result;
    }

    static std::vector<Matrix3D> batchGrad(ThreadPool& matHelper, const Matrix2D& dL_do,
        const std::size_t row_cnt, const std::size_t col_cnt) {
        std::vector<Matrix3D> result;
        const auto filter_cnt = dL_do.col_count();
        const auto batch_size = dL_do.row_count();
        result.reserve(batch_size);
        const auto inv_dim = (1.0/ static_cast<double>(row_cnt * col_cnt));
        const auto* __restrict dl_ptr = dL_do.data_ptr();
        for (std::size_t batch = 0; batch < batch_size; ++batch) {
            Matrix3D out_grad{matHelper, row_cnt, col_cnt, filter_cnt};
            for (std::size_t channel = 0; channel < filter_cnt; ++channel) {
                const auto val = dl_ptr[batch * filter_cnt + channel] * inv_dim;
                out_grad.at_depth(channel).fill(val);
            }
            result.emplace_back(out_grad);
        }
        return result;
    }
};