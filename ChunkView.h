#pragma once
#include <cstddef>

template<typename T> //  T = Matrix2D, PaddedView
class ChunkView {
public:
    explicit ChunkView(const T& matrix, const std::size_t row, const std::size_t column, const std::size_t idx_row, const std::size_t idx_column):
        matrix_(matrix), row_(row), column_(column), r_idx_(idx_row), c_idx_(idx_column) {}

    [[nodiscard]] double at(const std::size_t row, const std::size_t column) const {
        const auto r_idx = r_idx_ + row;
        const auto c_idx = c_idx_ + column;
        if (r_idx >= matrix_.row_count() || c_idx >= matrix_.col_count()) return -INT_MAX;
        return matrix_.at(r_idx_ + row, c_idx_ + column);
    }

private:
    const T& matrix_;
    std::size_t r_idx_;
    std::size_t c_idx_;
    std::size_t row_;
    std::size_t column_;
};
