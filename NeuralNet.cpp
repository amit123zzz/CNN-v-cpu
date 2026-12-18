#include "NeuralNet.h"
#include <random>

NeuralNet::NeuralNet(ThreadPool& matHelper, const std::vector<std::size_t> &layer_structure, const std::size_t input_size) :
    layers_(layer_structure), matHelper_(matHelper){
    biases_.reserve(input_size);
    for (const auto neuron_count : layer_structure) {
        biases_.emplace_back(matHelper, 1, neuron_count);
    }
    initialize_weights(matHelper, input_size);
}

double NeuralNet::batchLoss(const Matrix2D &input, const std::vector<std::size_t>& labels) {
    outputs_.reserve(layers_.size());
    for (const auto& n_count : layers_) {
        outputs_.emplace_back(matHelper_, labels.size(), n_count);
    }

    double loss = 0.0;
    const auto row_cnt = input.row_count();
    for (std::size_t row = 0; row < row_cnt; ++row) {
        Matrix2D output = input.row_at(row);
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            output *= weights_[i].transpose();
            output += biases_[i];
            if (i < layers_.size() - 1) {
                output.applyFunction(std::function([](const double value) { return std::max(0.0, value); }));
                outputs_[i].replaceRow(row, output);
            }
        }
        output.applySoftMax();
        outputs_.back().replaceRow(row, output);
        loss += output.getCrossEntropyLoss(labels[row]);
    }

    return -loss/static_cast<double>(row_cnt);
}

Matrix2D NeuralNet::batchBackward(const Matrix2D &input, const std::vector<std::size_t> &labels, const double learning_rate) {
    Matrix2D delta = outputs_.back();

    const auto scale = 1.0 / static_cast<double>(layers_.size());
    for (int layer = static_cast<int>(layers_.size() - 1); layer >= 0; --layer) {
        if (layer  == layers_.size() - 1) {
            for (std::size_t p = 0; p < labels.size(); ++p) {
                delta.at(p, labels[p]) -= 1;
            }
        }else {
            delta *= weights_[layer + 1];

            auto& this_layer = outputs_[layer];
            delta.applyFunction(
                std::function([&](const std::size_t index) {
                return this_layer.flat_at(index) > 0 ? delta.flat_at(index) : 0.0;
            }));
        }
        auto& in = (layer == 0) ? input : outputs_[layer - 1];
        auto Dw = delta.transpose() * in;
        *Dw *= (learning_rate * scale);
        weights_[layer] -= *Dw;

        auto* __restrict layer_bias_ptr = biases_[layer].data_ptr();
        for (std::size_t k = 0; k < layers_[layer]; ++k) {
            const auto delta_sum = delta.row_at(k).elementSum();
            layer_bias_ptr[k] -= delta_sum * learning_rate * scale;
        }
    }
    delta *= weights_[0];
    return delta;
}

void NeuralNet::initialize_weights(
    ThreadPool& pool,
    const std::size_t count)
{
    weights_.reserve(layers_.size());

    std::random_device rd;
    std::mt19937 gen(rd());

    for (std::size_t i = 0; i < layers_.size(); ++i)
    {
        weights_.emplace_back(
            pool,
            layers_[i],
            i == 0 ? count : layers_[i - 1]
        );
    }

    for (auto& weight : weights_)
    {
        const auto row_cnt = weight.row_count();
        const auto col_cnt = weight.col_count();

        const double std_dev =
            std::sqrt(2.0 / static_cast<double>(col_cnt));

        std::normal_distribution<double> distribution(0.0, std_dev);

        for (std::size_t row = 0; row < row_cnt; ++row)
        {
            for (std::size_t col = 0; col < col_cnt; ++col)
            {
                weight.at(row, col) = distribution(gen);
            }
        }
    }
}
