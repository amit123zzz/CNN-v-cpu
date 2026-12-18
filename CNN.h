#pragma once

#include "ResidualStage.h"
#include "NeuralNet.h"
#include "GAP.h"

class CNN {
public:
    CNN(ThreadPool& mat, ThreadPool& conv, std::size_t input_channels, std::size_t output_classes);

    void train(std::span<const Matrix3D> imageBatch, const std::vector<std::size_t>& labels);

private:
    ThreadPool& matPool_;
    ThreadPool& convPool_;
    ConvolutionLayer initialLayer_;
    std::vector<ResidualStage> stages_;
    NeuralNet fullyConnected_;
};