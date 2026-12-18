#include "ConvolutionLayer.h"

#include <filesystem>
#include <random>
#include <ranges>
#include "PaddedView.h"

ConvolutionLayer::ConvolutionLayer(ThreadPool& matOps, ThreadPool& convHelper, const std::size_t filter_count,
    const std::size_t stride, const std::size_t padding, const std::size_t input_channels, std::size_t kernel_row, std::size_t kernel_col):
    biases_(matOps, 1, filter_count), betas_(matOps, 1, filter_count), gammas_(matOps, 1, filter_count, 1),
    means_(matOps, 1, filter_count), variances_(matOps, 1, filter_count), stride_(stride), padding_(padding), epsilon_(1e-9),
    matOps_(matOps), convHelper_(convHelper){
    kernels_.reserve(filter_count);
    for (std::size_t filter_index = 0; filter_index < filter_count; ++filter_index) {
        kernels_.emplace_back(matOps_, kernel_row, kernel_col, input_channels);
    }
    initConvLayer(kernel_row, kernel_col, input_channels);
}

std::vector<Matrix3D> ConvolutionLayer::batchForward(const std::span<const Matrix3D> inputBatch, const bool applyRelu) {
    const auto feature_rows = ((inputBatch[0].row_count() + 2 * padding_ - kernels_[0].row_count())/stride_) + 1;
    const auto feature_cols = ((inputBatch[0].col_count() + 2 * padding_ - kernels_[0].col_count())/stride_) + 1;
    std::vector<Matrix3D> output(inputBatch.size(), Matrix3D{matOps_, feature_rows, feature_cols, kernels_.size()});
    batchNorms_ = std::vector(inputBatch.size(), Matrix3D{matOps_, feature_rows, feature_cols, kernels_.size()});
    const auto kernel_size = kernels_.size();
    const auto batch_size = inputBatch.size();

    const auto inv_total = 1.0 / static_cast<double>(batch_size * feature_rows * feature_cols);

    const auto kernel_rows = kernels_[0].row_count();
    const auto kernel_cols = kernels_[0].col_count();

    const auto input_rows = inputBatch[0].row_count();
    const auto input_cols = inputBatch[0].col_count();
    const auto input_depth = inputBatch[0].depth();

    const std::size_t out_col_cnt =
    (inputBatch[0].col_count() + 2 * padding_ - kernel_cols) / stride_ + 1;

    const std::size_t out_row_cnt =
        (inputBatch[0].row_count() + 2 * padding_ - kernel_rows) / stride_ + 1;

    auto* __restrict mean_ptr = means_.data_ptr();
    auto* __restrict var_ptr = variances_.data_ptr();

    const std::size_t task_count = batch_size * kernel_size;
    const std::size_t worker_count = matOps_.workers_size();

    const std::size_t chunk_size =
        (task_count + worker_count - 1) / worker_count;

    matOps_.parallel_for(0, task_count, chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t task = begin; task < end; ++task) {
            const std::size_t k = task / batch_size;
            const std::size_t b = task % batch_size;
            auto* __restrict feature_ptr = output[b].at_depth(k).data_ptr();
            for (std::size_t q = 0; q < input_depth; ++q) {
                const auto* __restrict input_ptr = inputBatch[b].at_depth(q).data_ptr();
                const auto* __restrict kernel_ptr = kernels_[k].at_depth(q).data_ptr();
                for (std::size_t row = 0; row < out_row_cnt; ++row) {
                    for (std::size_t kr = 0; kr < kernel_rows; ++kr) {
                        const auto input_row = static_cast<int>(row * stride_ + kr) -
                            static_cast<int>(padding_);
                        if (input_row < 0 || input_row >= input_rows) {continue;}
                        for (std::size_t col = 0; col < out_col_cnt; ++col) {
                            for (std::size_t kc = 0; kc < kernel_cols; ++kc) {
                                const auto input_col = static_cast<int>(col * stride_ + kc) -
                                    static_cast<int>(padding_);
                                if (input_col < 0 || input_col >= input_cols) {continue;}
                                feature_ptr[row * feature_cols + col] += input_ptr[input_row * input_cols + input_col] *
                                    kernel_ptr[kr * kernel_cols + kc];
                            }
                        }
                    }
                }
            }
        }
    });

    matOps_.parallel_for(kernel_size, [&](const std::size_t k) {
        double f_mean = 0.0;
        double f_elemSq = 0.0;
        const auto gamma = gammas_.at(0, k);
        const auto beta = betas_.at(0, k);
        for (std::size_t b = 0; b < batch_size; ++b) {
            const auto* __restrict feature_ptr = output[b].at_depth(k).data_ptr();
            for (std::size_t row = 0; row < feature_rows; ++row) {
                for (std::size_t col = 0; col < feature_cols; ++col) {
                    const auto val = feature_ptr[row * feature_cols + col];
                    f_mean += val;
                    f_elemSq += val * val;
                }
            }
        }

        f_mean *= inv_total;
        const double variance = f_elemSq * inv_total - (f_mean * f_mean);
        mean_ptr[k] = f_mean;
        var_ptr[k] = variance;
        const auto inv_variance = 1.0/std::sqrt(variance + epsilon_);
        for (std::size_t b = 0; b < batch_size; ++b) {
            auto* __restrict bn_ptr = batchNorms_[b].at_depth(k).data_ptr();
            auto* __restrict out_ptr = output[b].at_depth(k).data_ptr();
            for (std::size_t row = 0; row < feature_rows; ++row) {
                for (std::size_t col = 0; col < feature_cols; ++col) {
                    const auto x_bar = (out_ptr[row * feature_cols + col] - f_mean) * inv_variance;
                    const auto res = x_bar * gamma + beta;
                    out_ptr[row * feature_cols + col] = applyRelu ? std::max(0.0, res) : res;
                    bn_ptr[row * feature_cols + col] = x_bar;
                }
            }
        }
    });

    return output;
}

std::vector<Matrix3D> ConvolutionLayer::batchBackward(const std::span<const Matrix3D> inputBatch, const std::vector<Matrix3D> &dL_do, const double learning_rate) {
    const auto batch_size = dL_do.size();
    const auto out_row_cnt = dL_do[0].row_count();
    const auto out_col_cnt = dL_do[0].col_count();
    const auto in_row_cnt = inputBatch[0].row_count();
    const auto in_col_cnt = inputBatch[0].col_count();
    const auto in_depth = inputBatch[0].depth();
    const auto c1 = 1.0/ static_cast<double>(out_row_cnt * out_col_cnt * batch_size);

    const auto dz = [&](const std::size_t b, const std::size_t i, const std::size_t j, const std::size_t c) {
        const auto val = batchNorms_[b].at(i, j, c) * gammas_.at(0, c) + betas_.at(0, c);
        return dL_do[b].at(i, j, c) * (val > 0 ? 1.0 : 0.0);
    };

    const auto dr = [&](const std::size_t b, const std::size_t i, const std::size_t j, const std::size_t c) {
        return dz(b, i, j, c) * gammas_.at(0, c);
    };

    std::vector<Matrix3D> Dy(batch_size, Matrix3D{matOps_, out_row_cnt, out_col_cnt, kernels_.size()});
    const auto worker_count = matOps_.workers_size();
    const auto filter_count = kernels_.size();
    const auto chunk_size = (filter_count + worker_count - 1) / worker_count;
    matOps_.parallel_for(0, filter_count, chunk_size,
        [&](const std::size_t begin, const std::size_t end) {
            for (std::size_t c = begin; c < end; ++c) {
                double sum_dr = 0.0;
                double sum_dr_x_hat = 0.0;
                const auto gamma = gammas_.at(0, c);
                const auto variance = variances_.at(0, c);

                for (std::size_t q = 0; q < batch_size; ++q) {
                    for (std::size_t row = 0; row < out_row_cnt; ++row) {
                        for (std::size_t col = 0; col < out_col_cnt; ++col) {
                            const auto grad = dz(q, row, col, c) * gamma;
                            const auto x_hat = batchNorms_[q].at(row, col, c);

                            sum_dr += grad;
                            sum_dr_x_hat += grad * x_hat;
                        }
                    }
                }

                const double inv_sc =
                    1.0 / std::sqrt(variance + epsilon_);

                for (std::size_t q = 0; q < batch_size; ++q) {
                    for (std::size_t row = 0; row < out_row_cnt; ++row) {
                        for (std::size_t col = 0; col < out_col_cnt; ++col) {
                            const auto grad = dr(q, row, col, c);
                            const auto x_hat = batchNorms_[q].at(row, col, c);

                            Dy[q].at(row, col, c) =
                                inv_sc * (grad - c1 * sum_dr
                                               - c1 * x_hat * sum_dr_x_hat);
                        }
                    }
                }
            }
        }
    );

    const auto dGamma_beta_bias = [&](const std::size_t c) {
        double grad_gamma = 0;
        double grad_beta = 0;
        double ret_bias = 0;
        for (std::size_t q = 0; q < batch_size; ++q) {
            auto& dy = Dy[q];
            for (std::size_t row = 0; row < out_row_cnt; ++row) {
                for (std::size_t col = 0; col < out_col_cnt; ++col) {
                    grad_gamma += dz(q, row, col, c) * batchNorms_[q].at(row, col, c);
                    grad_beta += dz(q, row, col, c);
                    const auto dy_val = dy.at(row, col, c);
                    ret_bias += dy_val;
                }
            }
        }
        return std::vector{grad_gamma, grad_beta, ret_bias};
    };

    std::vector<Matrix3D> dOut(batch_size, Matrix3D{matOps_, in_row_cnt, in_col_cnt, in_depth});

    const auto kernel_row = kernels_[0] .row_count();
    const auto kernel_col = kernels_[0].col_count();
    const auto kernel_depth = kernels_[0].depth();

    const auto total_count = in_row_cnt * in_col_cnt;

    matOps_.parallel_for(
        0,
        batch_size,
        1,
        [&](const std::size_t begin, const std::size_t end) {

            for (std::size_t b = begin; b < end; ++b) {

                auto& dOut_b = dOut.at(b);
                const auto& D_y_ref = Dy[b];

                for (std::size_t d = 0; d < kernel_depth; ++d) {

                    auto* __restrict dOut_ptr =
                        dOut_b.at_depth(d).data_ptr();

                    double dOut_info[in_row_cnt][in_col_cnt];

                    for (std::size_t i = 0; i < total_count; ++i) {
                        dOut_info[i/in_col_cnt][i%in_col_cnt] = 0.0;
                    }

                    for (std::size_t c = 0; c < kernels_.size(); ++c) {

                        const auto* __restrict k_ptr =
                            kernels_[c].at_depth(d).data_ptr();

                        const auto* __restrict dy_ptr =
                            D_y_ref.at_depth(c).data_ptr();

                        for (std::size_t row = 0;
                             row < out_row_cnt; ++row) {

                            const auto u_base =
                                static_cast<std::ptrdiff_t>(row * stride_) -
                                static_cast<std::ptrdiff_t>(padding_);

                            // Valid kernel row range.
                            const auto r_begin =
                                std::max<std::ptrdiff_t>(0, -u_base);

                            const auto r_end =
                                std::min(
                                    static_cast<std::ptrdiff_t>(kernel_row),
                                    static_cast<std::ptrdiff_t>(in_row_cnt) - u_base
                                );

                            for (std::size_t col = 0;
                                 col < out_col_cnt; ++col) {

                                const double d_y =
                                    dy_ptr[row * out_col_cnt + col];

                                const auto v_base =
                                    static_cast<std::ptrdiff_t>(col * stride_) -
                                    static_cast<std::ptrdiff_t>(padding_);

                                // Valid kernel column range.
                                const auto c_begin =
                                    std::max<std::ptrdiff_t>(0, -v_base);

                                const auto c_end =
                                    std::min(
                                        static_cast<std::ptrdiff_t>(kernel_col),
                                        static_cast<std::ptrdiff_t>(in_col_cnt) - v_base
                                    );

                                for (auto r = r_begin; r < r_end; ++r) {

                                    const auto u = u_base + r;

                                    const auto kernel_row_offset =
                                        static_cast<std::size_t>(r) * kernel_col;

                                    for (auto w = c_begin; w < c_end; ++w) {

                                        const auto v = v_base + w;
                                        dOut_info[u][v] += d_y * k_ptr[kernel_row_offset +
                                            static_cast<std::size_t>(w)];
                                    }
                                }
                            }
                        }
                    }
                    for (std::size_t i = 0; i < total_count; ++i) {
                        dOut_ptr[i] = dOut_info[i/in_col_cnt][i%in_col_cnt];
                    }
                }
            }
        }
    );

    matOps_.parallel_for(0, kernels_.size(), 1, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t filter = begin; filter < end; ++filter) {
            auto grad = dGamma_beta_bias(filter);
            gammas_.at(0, filter) -= grad[0] * learning_rate;
            betas_.at(0, filter) -= grad[1] * learning_rate;
            biases_.at(0, filter) -= grad[2] * learning_rate;
        }
    });

    const std::size_t kernel_size = kernel_row * kernel_col;

    matOps_.parallel_for(
        0, kernels_.size(), 1,
        [&](const std::size_t begin, const std::size_t end) {

            for (std::size_t filter = begin; filter < end; ++filter) {

                auto& kernel = kernels_[filter];

                for (std::size_t d = 0; d < kernel_depth; ++d) {

                    double grad_filter[kernel_row][kernel_col];

                    for (std::size_t i = 0; i < kernel_size; ++i) {
                        grad_filter[i / kernel_col][i % kernel_col] = 0.0;
                    }

                    for (std::size_t q = 0; q < batch_size; ++q) {

                        const auto* __restrict input_ptr =
                            inputBatch[q].at_depth(d).data_ptr();

                        const auto* __restrict dy_ptr =
                            Dy[q].at_depth(filter).data_ptr();

                        for (std::size_t row = 0; row < out_row_cnt; ++row) {

                            const auto u_base =
                                static_cast<std::ptrdiff_t>(row * stride_) -
                                static_cast<std::ptrdiff_t>(padding_);

                            const auto r_begin =
                                std::max<std::ptrdiff_t>(0, -u_base);

                            const auto r_end =
                                std::min(
                                    static_cast<std::ptrdiff_t>(kernel_row),
                                    static_cast<std::ptrdiff_t>(in_row_cnt) - u_base
                                );

                            for (std::size_t col = 0; col < out_col_cnt; ++col) {

                                const double dy_val =
                                    dy_ptr[row * out_col_cnt + col];

                                const auto v_base =
                                    static_cast<std::ptrdiff_t>(col * stride_) -
                                    static_cast<std::ptrdiff_t>(padding_);

                                const auto w_begin =
                                    std::max<std::ptrdiff_t>(0, -v_base);

                                const auto w_end =
                                    std::min(
                                        static_cast<std::ptrdiff_t>(kernel_col),
                                        static_cast<std::ptrdiff_t>(in_col_cnt) - v_base
                                    );

                                for (auto r = r_begin; r < r_end; ++r) {

                                    const auto input_row = static_cast<std::size_t>(u_base + r);

                                    const auto input_offset = input_row * in_col_cnt;
                                    for (auto w = w_begin; w < w_end; ++w) {

                                        const auto input_col = static_cast<std::size_t>(v_base + w);

                                        grad_filter[r][w] += dy_val * input_ptr[
                                            input_offset + input_col
                                        ];
                                    }
                                }
                            }
                        }
                    }

                    // Update this kernel channel.
                    auto* __restrict kernel_ptr = kernel.at_depth(d).data_ptr();

                    for (std::size_t i = 0; i < kernel_size; ++i) {
                        kernel_ptr[i] -= learning_rate * grad_filter[i / kernel_col][i % kernel_col];
                    }
                }
            }
        }
    );

    return dOut;
}

double ConvolutionLayer::convOutput(const std::size_t batch_no, const std::size_t row_no, const std::size_t col_no,
    const std::size_t filter_no, const bool applyRelu) const {
    const auto out =  batchNorms_[batch_no].at(row_no, col_no, filter_no) *
        gammas_.at(0, filter_no) + betas_.at(0, filter_no);
    return applyRelu ? std::max(out, 0.0) : out;
}

void ConvolutionLayer::initConvLayer(const std::size_t kernel_row, const std::size_t kernel_col, const std::size_t input_channels)
{
    std::random_device rd;
    std::mt19937 gen(rd());

    const auto fan_in =
        static_cast<double>(
            kernel_row * kernel_col * input_channels
        );

    const double std_dev = std::sqrt(2.0 / fan_in);

    std::normal_distribution<double> distribution(0.0, std_dev);

    for (auto& kernel : kernels_)
    {
        for (std::size_t p = 0; p < kernel.depth(); ++p)
        {
            for (std::size_t i = 0; i < kernel_row; ++i)
            {
                for (std::size_t j = 0; j < kernel_col; ++j)
                {
                    kernel.at(i, j, p) = distribution(gen);
                }
            }
        }
    }
}
