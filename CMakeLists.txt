cmake_minimum_required(VERSION 4.4)
project(CNN)

set(CMAKE_CXX_STANDARD 23)

add_executable(CNN main.cpp
        ThreadPool.h
        Matrix2D.h
        Matrix2D.cpp
        ConvolutionLayer.h
        ConvolutionLayer.cpp
        PaddedView.h
        ChunkView.h
        Matrix3D.h
        Matrix3D.cpp
        ResidualBlock.h
        ResidualBlock.cpp
        ResidualStage.h
        ResidualStage.cpp
        GAP.h
        NeuralNet.h
        NeuralNet.cpp
        CNN.h
        CNN.cpp
        DataSet.h
        DataSet.cpp
)
