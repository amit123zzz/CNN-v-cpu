#include "Matrix3D.h"

#include <utility>

Matrix3D::Matrix3D(ThreadPool &matHelper, const std::size_t rows, const std::size_t columns, const std::size_t depth):
    matrix_(depth, Matrix2D(matHelper, rows, columns)), matHelper_(matHelper), depth_(depth) {
}

Matrix3D::Matrix3D(ThreadPool &matHelper, const std::size_t rows, const std::size_t columns, const std::size_t depth, const double value):
    matrix_(depth, Matrix2D{matHelper, rows, columns, value}), matHelper_(matHelper), depth_(depth) {
}

Matrix3D::Matrix3D(ThreadPool &matHelper, std::vector<double> values):
    matrix_(1, Matrix2D{matHelper, std::move(values)}), matHelper_(matHelper), depth_(1) {
}

Matrix3D::Matrix3D(ThreadPool &matHelper, std::vector<Matrix2D> values):
    matHelper_(matHelper), depth_(values.size()) {
    matrix_.swap(values);
}

Matrix3D::Matrix3D(ThreadPool &matHelper, const std::vector<std::vector<double>> &values):
    matrix_(1, Matrix2D{matHelper, values}), matHelper_(matHelper), depth_(1) {
}

Matrix3D::Matrix3D(ThreadPool &matHelper, const std::vector<std::vector<std::vector<double>>> &values) :
    matHelper_(matHelper), depth_(values.size()) {
    matrix_.reserve(depth_);
    for (const auto& value : values) {
        matrix_.emplace_back(matHelper_, value);
    }
}

Matrix3D & Matrix3D::operator=(const Matrix3D &other) {
    if (this != &other) {
        this->matrix_ = other.matrix_;
        this->depth_ = other.depth_;
    }
    return *this;
}

Matrix2D & Matrix3D::at_depth(const std::size_t depth) {
    return matrix_[depth];
}

const Matrix2D & Matrix3D::at_depth(const std::size_t depth) const {
    return matrix_[depth];
}

double & Matrix3D::at(const std::size_t row, const std::size_t column, const std::size_t depth) {
    return matrix_[depth].at(row, column);
}

double Matrix3D::at(const std::size_t row, const std::size_t column, const std::size_t depth) const {
    return matrix_[depth].at(row, column);
}
