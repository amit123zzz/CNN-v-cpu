#pragma once
#include <vector>
#include <cstddef>
#include <memory>
#include "ThreadPool.h"
#include <functional>

class Matrix2D {
public:
    explicit Matrix2D(ThreadPool& pool, std::size_t rows, std::size_t cols);
    explicit Matrix2D(ThreadPool& pool, std::size_t rows, std::size_t cols, double value);
    explicit Matrix2D(ThreadPool& pool, std::size_t rows, std::size_t cols, std::vector<double> values);
    explicit Matrix2D(ThreadPool& pool, std::vector<double> values);
    explicit Matrix2D(ThreadPool& pool, const std::vector<std::vector<double>>& values);

    Matrix2D(const Matrix2D& other) = default;
    Matrix2D& operator=(const Matrix2D& other);

    void setData(std::size_t row, std::size_t col, std::vector<double> data);
    void setData(const std::vector<std::vector<double>>& data);

    std::shared_ptr<Matrix2D> operator+(const Matrix2D& rhs);
    std::shared_ptr<Matrix2D> operator-(const Matrix2D& rhs);
    std::shared_ptr<Matrix2D> operator*(const Matrix2D& rhs); // mat mul
    std::shared_ptr<Matrix2D> operator&(const Matrix2D& rhs); // element-wise mul
    std::shared_ptr<Matrix2D> operator/(double value);
    std::shared_ptr<Matrix2D> operator*(double value);

    void operator+=(const Matrix2D& rhs);
    void operator-=(const Matrix2D& rhs);
    void operator*=(const Matrix2D& rhs);
    void operator/=(double value);
    void operator*=(double value);

    void applyFunction(const std::function<double(double)>& func);
    void applyFunction(const std::function<double(std::size_t idx)>& func);
    void applyFunction(const std::function<double()> & func);
    void applySoftMax();
    void replaceRow(std::size_t row, const Matrix2D& row_matrix);
    void fill(double value);
    void swap(std::vector<double>&& data);

    [[nodiscard]] double elementSum() const;
    [[nodiscard]] double dotProduct(const Matrix2D& rhs) const;
    [[nodiscard]] double getCrossEntropyLoss(std::size_t prediction) const;

    [[nodiscard]] double at(std::size_t row, std::size_t col) const;
    double& at(std::size_t row, std::size_t col);
    [[nodiscard]] Matrix2D row_at(std::size_t row) const;
    [[nodiscard]] Matrix2D column_at(std::size_t col) const;
    [[nodiscard]] double flat_at(std::size_t index) const;
    double& flat_at(std::size_t index);

    [[nodiscard]] const std::vector<double>& data() const;
    [[nodiscard]] const double* data_ptr() const;
    double* data_ptr();

    [[nodiscard]] std::size_t row_count() const{return rows_;}
    [[nodiscard]] std::size_t col_count() const{return cols_;}

    [[nodiscard]] Matrix2D transpose() const;

private:
    std::vector<double> data_;
    ThreadPool& threadPool_;
    std::size_t rows_;
    std::size_t cols_;
};
