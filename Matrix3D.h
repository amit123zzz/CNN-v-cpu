#pragma once

#include "Matrix2D.h"

class Matrix3D {
public:
    Matrix3D(ThreadPool& matHelper, std::size_t rows, std::size_t columns, std::size_t depth);
    Matrix3D(ThreadPool& matHelper, std::size_t rows, std::size_t columns, std::size_t depth, double value);
    Matrix3D(ThreadPool& matHelper, std::vector<double> values);
    Matrix3D(ThreadPool& matHelper, std::vector<Matrix2D> values);
    Matrix3D(ThreadPool& matHelper, const std::vector<std::vector<double>>& values);
    Matrix3D(ThreadPool& matHelper, const std::vector<std::vector<std::vector<double>>>& values);

    Matrix3D(const Matrix3D& other) = default;
    Matrix3D& operator=(const Matrix3D& other);

    Matrix2D& at_depth(std::size_t depth);
    [[nodiscard]] const Matrix2D& at_depth(std::size_t depth) const;
    double& at(std::size_t row, std::size_t column, std::size_t depth);
    [[nodiscard]] double at(std::size_t row, std::size_t column, std::size_t depth) const;

    [[nodiscard]] std::size_t row_count() const{return matrix_[0].row_count();}
    [[nodiscard]] std::size_t col_count() const{return matrix_[0].col_count();}
    [[nodiscard]] std::size_t depth() const{return depth_;}
private:
    std::vector<Matrix2D> matrix_;
    ThreadPool& matHelper_;
    std::size_t depth_;
};