#pragma once

#include "io/io_error.hpp"

#include <opencv2/core.hpp>

#include <cstdint>
#include <expected>
#include <filesystem>
#include <vector>

namespace orb {

/// One synchronized stereo frame of an EuRoC sequence: where its images live. The images are not loaded.
struct StereoPairPaths final {
  std::int64_t timestamp_ns = 0;  ///< EuRoC timestamp in nanoseconds (the same for both cameras).
  std::filesystem::path left;     ///< <seq>/mav0/cam0/data/<file>
  std::filesystem::path right;    ///< <seq>/mav0/cam1/data/<file>
};

/// A loaded stereo frame: grayscale CV_8UC1 images.
struct StereoImages final {
  cv::Mat left;
  cv::Mat right;
};

/// Reads `<sequence_dir>/mav0/cam0/data.csv` and `cam1/data.csv` (ASL format) and pairs the images by timestamp.
///
/// - Lines that are empty or start with '#' (the header) are skipped.
/// - Each other line must be `<timestamp_ns>,<filename>`.
/// - Pairing is an inner join on exact timestamps (EuRoC cameras are hardware synchronized). Frames present in only
///   one camera are skipped (some sequences, e.g. V2_03, have such frames). Unmatched is returned only if no pair
///   results at all.
/// - The result is sorted by timestamp (ascending). Duplicate timestamps within one camera are an error.
/// - Image files are not opened here; a missing image shows up when it is loaded.
[[nodiscard]] std::expected<std::vector<StereoPairPaths>, IoError> load_euroc_pairs(
    const std::filesystem::path& sequence_dir);

/// Loads one image as grayscale (CV_8UC1) with cv::imread. Error if the file is missing or not decodable.
[[nodiscard]] std::expected<cv::Mat, IoError> load_gray_image(const std::filesystem::path& path);

/// Loads both images of a pair as grayscale. Call it per frame: the sequence is never held in memory.
[[nodiscard]] std::expected<StereoImages, IoError> load_stereo_images(const StereoPairPaths& pair);

}  // namespace orb
