#pragma once
#include <cstddef>
#include <thread>
#include <vector>
#include <functional>
#include <atomic>
#include <iostream>
#include <latch>
#include <ostream>

class ThreadPool {
public:
    explicit ThreadPool(const std::size_t num_threads):
        pendingWorkers_(static_cast<std::ptrdiff_t>(num_threads)){
        for (std::size_t i = 0; i < num_threads; ++i) {
            workers_.emplace_back([this](std::stop_token st) {
                worker(st);
            });
        }
        pendingWorkers_.wait();
    }

    ~ThreadPool() {
        for (auto& worker : workers_) {
            worker.request_stop();
        }

        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();

        workers_.clear();
    }

    void set_task_count(const std::size_t num_tasks) {
        if (!tasks_.empty()) {tasks_.clear();}
        tasks_.reserve(num_tasks);
    }

    void add_task(std::function<void()> task) {
        tasks_.emplace_back(std::move(task));
    }

    void execute_all() {
        if (tasks_.empty()) {return;}
        nextTask_.store(0, std::memory_order_relaxed);
        workingThreads_.store(workers_.size(), std::memory_order_relaxed);

        generation_.fetch_add(1, std::memory_order_release);
        generation_.notify_all();

        while (true) {
            const auto remaining = workingThreads_.load(std::memory_order_acquire);

            if (remaining == 0) break;

            workingThreads_.wait(
                remaining,
                std::memory_order_acquire
            );

        }

        tasks_.clear();
    }

    void parallel_for(const std::size_t begin, const std::size_t end, const std::size_t chunk_size,
        std::function<void(std::size_t, std::size_t)> fn) {
        if (chunk_size == 0) {
            std::cout << "[ThreadPool::parallel_for()]: chunk size is 0" << std::endl;
            return;
        }
        tasks_.clear();
        const std::size_t task_count = (end - begin + chunk_size - 1) / chunk_size;
        tasks_.reserve(task_count);
        for (std::size_t i = begin; i < end; i += chunk_size) {
            const auto chunk_begin = i;
            const auto chunk_end = std::min(i + chunk_size, end);
            tasks_.emplace_back([&fn, chunk_begin, chunk_end]() {
                fn(chunk_begin, chunk_end);
            });
        }
        execute_all();
    }

    void parallel_for(const std::size_t task_count, std::function<void(std::size_t)> fn) {
        if (task_count == 0) {
            std::cout << "[ThreadPool::parallel_for()]: chunk size is 0" << std::endl;
            return;
        }

        tasks_.clear();
        tasks_.reserve(task_count);
        for (std::size_t i = 0; i < task_count; ++i) {
            tasks_.emplace_back([&fn, i]() {
                fn(i);
            });
        }
        execute_all();
    }

    [[nodiscard]] std::size_t workers_size() const {return workers_.size();}

private:
    std::vector<std::jthread> workers_;
    std::vector<std::function<void()>> tasks_;
    std::atomic<std::size_t> nextTask_{0};
    std::atomic<std::size_t> workingThreads_{0};
    std::atomic<std::size_t> generation_{0};
    std::latch pendingWorkers_;

    void worker(std::stop_token st) {
        auto observed = generation_.load(std::memory_order_acquire);
        pendingWorkers_.count_down();
        while (!st.stop_requested()) {
            generation_.wait(observed, std::memory_order_acquire);
            if (st.stop_requested()) return;
            observed = generation_.load(std::memory_order_acquire);
            while (true) {
                const auto index = nextTask_.fetch_add(1, std::memory_order_relaxed);
                if (index >= tasks_.size()) {break;}
                tasks_[index]();
            }
            if (workingThreads_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                workingThreads_.notify_one();
            }
        }
    }
};
