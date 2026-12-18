#include "DataSet.h"

#include <algorithm>
#include <fstream>
#include <filesystem>
#include <numeric>
#include <random>
#include <chrono>

/*
 *
    const auto start = std::chrono::high_resolution_clock::now();
    const auto end = std::chrono::high_resolution_clock::now();
    const auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    std::cout << "Loading time : " << duration.count() << " ms" << std::endl;
 */

DataSet::DataSet(ThreadPool& pool, ThreadPool& additional_helper, const std::string &dataset_path, const std::string &label_path) : mat_(pool) {

    readDataSet(additional_helper, dataset_path);
    readLabels(label_path);

    std::cout << "Data set size : " << dataSet_.size() << std::endl;
    std::cout << "Number of labels : " << labels_.size() << std::endl;
}

void DataSet::scrambleDataSet() {
    std::random_device _rd{};
    std::mt19937 _mt{ _rd() };
    std::ranges::shuffle(randomizedIdx_, _mt);
}

std::vector<Matrix3D> DataSet::getDataBatch(const std::size_t start_idx, const std::size_t batch_size) const {
    if (start_idx >= labels_.size()) return {};

    const auto count = std::min(batch_size, labels_.size() - start_idx);
    std::vector<Matrix3D> data_set(count, Matrix3D(mat_, imgRow_, imgCol_, 1));

    constexpr auto inv = 1.0 / 255.0;
    const auto imgSize = imgRow_ * imgCol_;

    const auto fill_buf = [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t g = begin; g < end; ++g) {
            const unsigned char* src = dataSet_.data() + g * imgSize;
            double* __restrict dst = data_set[g - start_idx].at_depth(0).data_ptr();
            for (std::size_t j = 0; j < imgSize; ++j)
                dst[j] = src[j] * inv;
        }
    };

    const auto worker_count = mat_.workers_size();
    const auto chunk_size = (count + worker_count - 1) / worker_count;
    mat_.parallel_for(start_idx, start_idx + count, chunk_size, fill_buf);
    return data_set;
}

std::vector<std::size_t> DataSet::getLabelBatch(const std::size_t start_idx, const std::size_t batch_size) const {
    if (start_idx >= labels_.size()) return {};

    const auto count = std::min(batch_size, labels_.size() - start_idx);
    return { labels_.begin() + static_cast<std::ptrdiff_t>(start_idx),
             labels_.begin() + static_cast<std::ptrdiff_t>(start_idx + count) };
}

int DataSet::reverseInt(const int num) {
    const unsigned char _c1 = num & 255;
    const unsigned char _c2 = (num >> 8) & 255;
    const unsigned char _c3 = (num >> 16) & 255;
    const unsigned char _c4 = (num >> 24) & 255;

    return (static_cast<std::int32_t>(_c1) << 24) + (static_cast<std::int32_t>(_c2) << 16) + (static_cast<std::int32_t>(_c3) << 8) +
        static_cast<std::int32_t>(_c4);
}

double DataSet::convertToDouble(const unsigned char c) {
    return static_cast<double>(c) / 255.0;
}

void DataSet::readDataSet(ThreadPool& helper, const std::string &dataset_path) {
    std::fstream _file{ dataset_path, std::ios::in | std::ios::binary };
    if (!_file) {
        std::cout << "Could not open file: " << dataset_path << std::endl;
        return;
    }

    int _arr[4]{};

    _file.read(reinterpret_cast<char*>(_arr), 4 * sizeof(int));

    if (const int _magicNumber = reverseInt(_arr[0]); _magicNumber != 2051) {
        std::cout << "MNIST ERROR: MagicNumber " <<_magicNumber << " is not 2051" << std::endl;
        return;
    }

    const int _numberOfImages = reverseInt(_arr[1]);
    imgRow_ = reverseInt(_arr[2]);
    imgCol_ = reverseInt(_arr[3]);

    const std::size_t _pixelAmount = static_cast<std::size_t>(_numberOfImages) * imgRow_ * imgCol_;

    dataSet_.resize(_pixelAmount);
    _file.read(reinterpret_cast<char*>(dataSet_.data()), static_cast<long long>(_pixelAmount));

    randomizedIdx_.resize(_numberOfImages, 0);
    std::iota(randomizedIdx_.begin(), randomizedIdx_.end(), 0);
}

void DataSet::readLabels(const std::string &label_path) {
    std::ifstream _file{ label_path, std::ios::in | std::ios::binary };
    if (!_file) {
        std::cout << "Could not open file: " << label_path << std::endl;
        return;
    }

    int _arr[2]{};
    _file.read(reinterpret_cast<char*>(_arr), 2 * sizeof(int));

    if (const int _magicNumber = reverseInt(_arr[0]); _magicNumber != 2049) {
        std::cout << "MNIST ERROR: MagicNumber " <<_magicNumber << " is not 2049" << std::endl;
        return;
    }

    const int _numOfItems = reverseInt(_arr[1]);

    labels_.resize(_numOfItems);
    _file.read(reinterpret_cast<char*>(labels_.data()), _numOfItems);
}
