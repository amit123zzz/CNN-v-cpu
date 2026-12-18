#include  <iostream>
#include "CNN.h"
#include "DataSet.h"

int main() {
    ThreadPool matPool{16};
    ThreadPool convPool{0};
    const DataSet trainingSet(
        matPool, convPool,
        "E:/ML_TRAINING/emnist-byclass-train-images-idx3-ubyte",
        "E:/ML_TRAINING/emnist-byclass-train-labels-idx1-ubyte"
    );

    CNN cnn(matPool, convPool, 1, 62);
    const auto training_data_count = trainingSet.dataPointCount();
    constexpr auto epoch = 50;


    std::cout << "Training started" << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    for (std::size_t e = 0; e < epoch; ++e) {
        constexpr auto batch_size = 128;
        std::cout << std::format("Epoch[{} / {}]", e + 1, epoch) << std::endl;
        for (std::size_t i = 0; i < training_data_count; i+=batch_size) {
            auto t1 = std::chrono::high_resolution_clock::now();
            const auto idx = i / batch_size;
            auto batch = trainingSet.getDataBatch(i, batch_size);
            auto batchLabel = trainingSet.getLabelBatch(i, batch_size);
            std::cout << std::format("Batch[{}] training...", idx + 1) << std::endl;
            cnn.train(batch, batchLabel);
            auto t2 = std::chrono::high_resolution_clock::now();
            auto d = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1);
            std::cout << std::format("Batch {} duration {}", idx + 1, d.count()) << std::endl;
        }
    }

    auto end = std::chrono::high_resolution_clock::now();
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Training time : " << duration.count() << std::endl;
}
