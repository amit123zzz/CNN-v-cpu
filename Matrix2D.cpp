#include "Matrix2D.h"
#include <algorithm>
#include <ranges>
#include <cmath>

Matrix2D::Matrix2D(ThreadPool& pool, const std::size_t rows, const std::size_t cols) : data_(rows * cols, 0.0), threadPool_(pool), rows_(rows), cols_(cols) {
}

Matrix2D::Matrix2D(ThreadPool& pool, const std::size_t rows, const std::size_t cols, const double value) : data_(rows * cols, value), threadPool_(pool), rows_(rows), cols_(cols) {
}

Matrix2D::Matrix2D(ThreadPool& pool, const std::size_t rows, const std::size_t cols, std::vector<double> values) : threadPool_(pool), rows_(rows), cols_(cols) {
    data_.swap(values);
}

Matrix2D::Matrix2D(ThreadPool &pool, std::vector<double> values) : threadPool_(pool), rows_(1), cols_(values.size()) {
    data_.swap(values);
}

Matrix2D::Matrix2D(ThreadPool& pool, const std::vector<std::vector<double>> &values): threadPool_(pool) {
    rows_ = values.size();
    cols_ = values[0].size();
    data_.reserve(rows_ * cols_);
    for (const auto& row : values) {
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

Matrix2D & Matrix2D::operator=(const Matrix2D &other) {
    if (this != &other) {
        this->rows_ = other.rows_;
        this->cols_ = other.cols_;
        this->data_ = other.data_;
    }
    return *this;
}

void Matrix2D::setData(const std::size_t row, const std::size_t col, std::vector<double> data) {
    rows_ = row;
    cols_ = col;
    data_.clear();
    data_.swap(data);
}

void Matrix2D::setData(const std::vector<std::vector<double>> &data) {
    rows_ = data.size();
    cols_ = data[0].size();
    data_.clear();
    data_.reserve(rows_ * cols_);
    for (const auto& row : data) {
        data_.insert(data_.end(), row.begin(), row.end());
    }
}

std::shared_ptr<Matrix2D> Matrix2D::operator+(const Matrix2D &rhs) {
    auto result = std::make_shared<Matrix2D>(threadPool_, rows_, cols_);
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            result->data_[i] = data_[i] + rhs.data_[i];
        }
    });
    return result;
}

std::shared_ptr<Matrix2D> Matrix2D::operator-(const Matrix2D &rhs) {
    auto result = std::make_shared<Matrix2D>(threadPool_, rows_, cols_);
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            result->data_[i] = data_[i] - rhs.data_[i];
        }
    });
    return result;
}

std::shared_ptr<Matrix2D> Matrix2D::operator*(const Matrix2D &rhs) {
    const auto worker_count = threadPool_.workers_size();
    if (this->rows_ == 1 && rhs.rows_ == 1) { // 1D * 1D
        auto result = std::make_shared<Matrix2D>(threadPool_, this->cols_, rhs.cols_);
        const auto chunk_size = (data_.size() + worker_count - 1) / worker_count;
        const auto mat2Size = rhs.cols_;
        threadPool_.parallel_for(0, data_.size(), chunk_size,
            [&, mat2Size](const std::size_t begin, const std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) {
                    const auto A_i = data_[i];
                    for (std::size_t j = 0; j < mat2Size; ++j) {
                        result->data_[i * mat2Size + j] = A_i * rhs.data_[j];
                    }
                }
            }
        );
        return result;
    }
    if (this->rows_ == 1 && rhs.rows_ > 1) { // 1D * 2D
        auto result = std::make_shared<Matrix2D>(threadPool_, 1, rhs.cols_);
        const auto total_count = rhs.cols_;
        const auto chunk_size = (total_count + worker_count - 1) / worker_count;
        const auto dot_count = data_.size();
        threadPool_.parallel_for(
            0, total_count, chunk_size,
            [&, dot_count, total_count](const std::size_t begin, const std::size_t end) {
                for (std::size_t i = begin; i < end; ++i) {
                    for (std::size_t j = 0; j < dot_count; ++j) {
                        result->data_[i] += data_[j] * rhs.data_[j * total_count + i];
                    }
                }
            }
        );
        return result;
    }
    if (this->rows_ > 1 && rhs.rows_ == 1 ) { // 2D * 1D
        auto result = std::make_shared<Matrix2D>(threadPool_, 1, rows_);
        const auto total_count = rows_;
        const auto dot_count = cols_;
        const auto chunk_size = (total_count + worker_count - 1) / worker_count;
        threadPool_.parallel_for(0, total_count, chunk_size,
                                 [&, dot_count](const std::size_t begin, const std::size_t end) {
                                     for (std::size_t i = begin; i < end; ++i) {
                                         for (std::size_t j = 0; j < dot_count; ++j) {
                                             result->data_[i] += data_[i * dot_count + j] * rhs.data_[j];
                                         }
                                     }
                                 });
        return result;
    }
    if (cols_ != rhs.rows_) {
        std::cout << "Invalid mul : " << cols_ << "x" << rhs.rows_ << std::endl;
        return{};
    }
    const auto result = std::make_shared<Matrix2D>(threadPool_, rows_, rhs.cols_);
    const auto row_count = rows_;
    const auto col_count = rhs.cols_;
    const auto common_count = cols_;
    auto* __restrict result_ptr = result->data_.data();
    const auto* __restrict mat1_data_ptr = data_.data();
    const auto* __restrict mat2_data_ptr = rhs.data_.data();
    threadPool_.parallel_for(row_count, [&](const std::size_t i) {
        for (std::size_t j = 0; j < col_count; ++j) {
            double elem = 0.0;
            #pragma omp simd reduction(+:elem)
            for ( std::size_t k = 0; k < common_count; ++k) {
                elem += mat1_data_ptr[i * common_count + k] * mat2_data_ptr[k * col_count + j];
            }
            result_ptr[i * col_count + j] = elem;
        }
    });

    return result;
}

std::shared_ptr<Matrix2D> Matrix2D::operator&(const Matrix2D &rhs) {
    auto result = std::make_shared<Matrix2D>(threadPool_, rows_, cols_);
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            result->data_[i] = data_[i] * rhs.data_[i];
        }
    });
    return result;
}

std::shared_ptr<Matrix2D> Matrix2D::operator/(const double value) {
    auto result = std::make_shared<Matrix2D>(threadPool_, rows_, cols_);
    const double invValue = 1.0 / value;
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            result->data_[i] = data_[i] * invValue;
        }
    });
    return result;
}

std::shared_ptr<Matrix2D> Matrix2D::operator*(const double value) {
    auto result = std::make_shared<Matrix2D>(threadPool_, rows_, cols_);
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            result->data_[i] = data_[i] * value;
        }
    });
    return result;
}

void Matrix2D::operator+=(const Matrix2D &rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        std::cout << "Dimension mismatch..." << std::endl;
        std::cout << "rows_: " << rows_ << " cols_: " << cols_ << std::endl;
        std::cout << "rhs rows_: " << rhs.rows_ << " rhs cols_: " << rhs.cols_ << std::endl;
        return;
    }
    if (const auto count = data_.size(); count <= 10000) {
        for (std::size_t i = 0; i < count; ++i) {
            data_[i] += rhs.data_[i];
        }
        return;
    }
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            data_[i] += rhs.data_[i];
        }
    });
}

void Matrix2D::operator-=(const Matrix2D &rhs) {
    if (rows_ != rhs.rows_ || cols_ != rhs.cols_) {
        std::cout << "Dimension mismatch..." << std::endl;
        std::cout << "rows_: " << rows_ << " cols_: " << cols_ << std::endl;
        std::cout << "rhs rows_: " << rhs.rows_ << " rhs cols_: " << rhs.cols_ << std::endl;
        return;
    }
    if (const auto count = data_.size(); count <= 10000) {
        for (std::size_t i = 0; i < count; ++i) {
            data_[i] -= rhs.data_[i];
        }
        return;
    }
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            data_[i] -= rhs.data_[i];
        }
    });
}

void Matrix2D::operator*=(const Matrix2D &rhs) {
    const auto newMat = *this * rhs;
    rows_ = newMat->rows_;
    cols_ = newMat->cols_;
    data_.swap(newMat->data_);
}

void Matrix2D::operator/=(const double value) {
    const double invValue = 1.0 / value;
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            data_[i] *= invValue;
        }
    });
}

void Matrix2D::operator*=(const double value) {
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            data_[i] *= value;
        }
    });
}

void Matrix2D::applyFunction(const std::function<double(double)>& func) {
    for (auto& data : data_) {
        data = func(data);
    }
}

void Matrix2D::applyFunction(const std::function<double(std::size_t idx)> &func) {
    for ( std::size_t i = 0; i < data_.size(); ++i) {
        data_[i] = func(i);
    }
}

void Matrix2D::applyFunction(const std::function<double()> &func) {
    for (double & i : data_) {
        i = func();
    }
}

void Matrix2D::applySoftMax() {
    const auto max_elem = *std::ranges::max_element(data_);
    double total = 0.0;
    for (const auto element : data_) {
        total += std::exp(element - max_elem);
    }
    const double invValue = 1.0 / total;
    applyFunction(
        std::function([invValue, max_elem](const double value) {
        return std::exp(value - max_elem) * invValue;
    }));
}

void Matrix2D::replaceRow(const std::size_t row, const Matrix2D &row_matrix) {
    // row matrix is just a row of numbers
    std::ranges::copy(row_matrix.data_, data_.begin() + row * cols_);
}

void Matrix2D::fill(const double value) {
    std::ranges::fill(data_, value);
}

void Matrix2D::swap(std::vector<double> &&data) {
    data_.swap(data);
}

double Matrix2D::elementSum() const {
    double sum = 0.0;
    if (const auto count = data_.size(); count < 10000) {
        for (const auto& element : data_) {
            sum += element;
        }
        return sum;
    }

    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    const auto num_chunks = (data_.size() + chunk_size - 1) / chunk_size;
    std::vector<double> partial_sum(num_chunks);

    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        double local_sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            local_sum += data_[i];
        }
        partial_sum[begin/chunk_size] = local_sum;
    });
    for (const auto chunk : partial_sum) {
        sum += chunk;
    }
    return sum;
}

double Matrix2D::dotProduct(const Matrix2D &rhs) const {
    double sum = 0.0;
    const auto workers = threadPool_.workers_size();
    const auto chunk_size = (data_.size() + workers - 1) / workers;
    const auto num_chunks = (data_.size() + chunk_size - 1) / chunk_size;
    std::vector<double> partial_sum(num_chunks);

    threadPool_.parallel_for(0, data_.size(), chunk_size, [&](const std::size_t begin, const std::size_t end) {
        double local_sum = 0.0;
        for (std::size_t i = begin; i < end; ++i) {
            local_sum += data_[i] * rhs.data_[i];
        }
        partial_sum[begin/chunk_size] = local_sum;
    });
    for (const auto chunk : partial_sum) {
        sum += chunk;
    }
    return sum;
}

double Matrix2D::getCrossEntropyLoss(const std::size_t prediction) const {
    // only for the last layer that is surely 1D
    return std::log(data_[prediction]);
}

double Matrix2D::at(const std::size_t row, const std::size_t col) const {
    return data_[row * cols_ + col];
}

double & Matrix2D::at(const std::size_t row, const std::size_t col) {
    return data_[row * cols_ + col];
}

Matrix2D Matrix2D::row_at(const std::size_t row) const {
    return Matrix2D{threadPool_, std::vector<double>{data_.begin() + row * cols_, data_.begin() + row * cols_ + cols_}};
}

Matrix2D Matrix2D::column_at(const std::size_t col) const {
    Matrix2D result(threadPool_, 1, rows_);

    for (std::size_t i = 0; i < rows_; ++i) {
        result.at(0, i) = at(i, col);
    }

    return result;
}

double Matrix2D::flat_at(const std::size_t index) const {
    return data_[index];
}

double & Matrix2D::flat_at(const std::size_t index) {
    return data_[index];
}

const std::vector<double> & Matrix2D::data() const {
    return data_;
}

const double * Matrix2D::data_ptr() const{
    return data_.data();
}

double * Matrix2D::data_ptr() {
    return data_.data();
}

Matrix2D Matrix2D::transpose() const { // TODO: fix needed late need a O(1) transpose....
    Matrix2D result(threadPool_, cols_, rows_);

    for (std::size_t i = 0; i < rows_; ++i) {
        for (std::size_t j = 0; j < cols_; ++j) {
            result.at(j, i) = at(i, j);
        }
    }

    return result;
}
