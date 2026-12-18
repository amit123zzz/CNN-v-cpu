#pragma once

#include "Matrix2D.h"

class PaddedView {
public:
    PaddedView(const Matrix2D& matrix, const std::size_t padding, const double value = 0):
        matrix_(matrix), padding_(padding), value_(value) {}

    [[nodiscard]] double at(const std::size_t row, const std::size_t column) const {
        if (row < padding_ || column < padding_ || row >= matrix_.row_count() + padding_ || column >= matrix_.col_count() + padding_)
        { return value_; }
        return matrix_.at(row - padding_, column - padding_);
    }

    [[nodiscard]] std::size_t row_count() const {return matrix_.row_count() + 2 * padding_;}
    [[nodiscard]] std::size_t col_count() const {return matrix_.col_count() + 2 * padding_;}

private:
    const Matrix2D& matrix_;
    std::size_t padding_;
    double value_;
};