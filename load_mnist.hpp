#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <ios>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

struct MnistBatch {
    std::vector<double> pixels;
    std::vector<std::size_t> labels;
};

class MnistReader {
private:
    static constexpr std::size_t kImageRows = 28;
    static constexpr std::size_t kImageCols = 28;
    static constexpr std::size_t kPixelsPerImage = kImageRows * kImageCols;

    std::ifstream images_;
    std::ifstream labels_;
    std::size_t remaining_ = 0;

    [[nodiscard]] static std::uint32_t read_u32(std::ifstream& file) {
        std::uint8_t bytes[4]{};
        if (!file.read(reinterpret_cast<char*>(bytes), 4)) {
            throw std::runtime_error("Unexpected end of file while reading IDX header");
        }
        return (static_cast<std::uint32_t>(bytes[0]) << 24) |
               (static_cast<std::uint32_t>(bytes[1]) << 16) |
               (static_cast<std::uint32_t>(bytes[2]) << 8)  |
               static_cast<std::uint32_t>(bytes[3]);
    }

public:
    MnistReader(const std::string& path_labels, const std::string& path_pixels)
        : images_(path_pixels, std::ios::binary),
          labels_(path_labels, std::ios::binary) {
        if (!labels_.is_open() || !images_.is_open()) {
            throw std::runtime_error("File could not be opened");
        }

        const std::uint32_t magic_label = read_u32(labels_);
        const std::uint32_t num_labels = read_u32(labels_);

        const std::uint32_t magic_pixel = read_u32(images_);
        const std::uint32_t num_images = read_u32(images_);
        const std::uint32_t rows = read_u32(images_);
        const std::uint32_t cols = read_u32(images_);

        if (magic_label != 2049 || magic_pixel != 2051) {
            throw std::runtime_error("Invalid file format");
        }
        if (num_labels != num_images) {
            throw std::runtime_error("Label count does not match image count");
        }
        if (rows != kImageRows || cols != kImageCols) {
            throw std::runtime_error("Expected 28x28 MNIST images");
        }

        remaining_ = num_images;
    }

    [[nodiscard]] std::size_t remaining() const noexcept {
        return remaining_;
    }

    [[nodiscard]] MnistBatch read_batch(std::size_t batch_size) {
        if (batch_size == 0) {
            throw std::invalid_argument("batch size must be positive");
        }

        const std::size_t count = std::min(batch_size, remaining_);
        std::vector<std::uint8_t> raw_pixels(count * kPixelsPerImage);
        std::vector<std::uint8_t> raw_labels(count);

        if (count > 0 &&
            (!images_.read(reinterpret_cast<char*>(raw_pixels.data()),
                           static_cast<std::streamsize>(raw_pixels.size())) ||
             !labels_.read(reinterpret_cast<char*>(raw_labels.data()),
                           static_cast<std::streamsize>(raw_labels.size())))) {
            throw std::runtime_error("Incomplete MNIST records");
        }

        std::vector<double> values(raw_pixels.size());
        for (std::size_t index = 0; index < raw_pixels.size(); ++index) {
            values[index] = static_cast<double>(raw_pixels[index]) / 255.0;
        }

        std::vector<std::size_t> labels(raw_labels.begin(), raw_labels.end());
        for (const std::size_t label : labels) {
            if (label > 9) {
                throw std::runtime_error("Labels must be from 0 to 9");
            }
        }

        remaining_ -= count;
        return {std::move(values), std::move(labels)};
    }
};
