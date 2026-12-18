#pragma once

#include "Matrix3D.h"
#include <string>

class DataSet {
public:
    DataSet(ThreadPool& pool, ThreadPool& additional_helper, const std::string& dataset_path, const std::string& label_path);

    void scrambleDataSet();

    [[nodiscard]] std::vector<Matrix3D> getDataBatch(std::size_t start_idx, std::size_t batch_size) const;

    [[nodiscard]] std::size_t dataPointCount() const{return labels_.size();}

    [[nodiscard]] std::vector<std::size_t> getLabelBatch(std::size_t start_idx, std::size_t batch_size) const;

private:
    ThreadPool& mat_;
    std::size_t imgRow_{};
    std::size_t imgCol_{};
    std::vector<unsigned char> dataSet_;
    std::vector<unsigned char> labels_;
    std::vector<std::size_t> randomizedIdx_;

private:
    static int reverseInt(int num);
    static double convertToDouble(unsigned char c);

    void readDataSet(ThreadPool& helper, const std::string& dataset_path);
    void readLabels(const std::string& label_path);
};