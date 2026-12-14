#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace orb {

/// Settings for grid-based FAST detection. Defaults are the original ORB-SLAM2 values.
struct FastGridParams final {
  int cellSize = 30;      ///< Grid cell side [px] (original `W`).
  int iniThreshold = 20;  ///< First FAST threshold (`iniThFAST`).
  int minThreshold = 7;   ///< Fallback FAST threshold (`minThFAST`), used for a cell with too few corners.
  int minCorners = 1;     ///< A cell with fewer corners than this is detected again with `minThreshold`.
  int borderMargin = 19;  ///< No keypoints within this many pixels of the image edge (`EDGE_THRESHOLD`).
};

/// Detects FAST corners cell by cell. Each cell is searched with `iniThreshold`; if it yields fewer than `minCorners`
/// corners, it is searched again with `minThreshold`. Corners are kept only inside their own cell, so no corner is
/// reported twice, but detection sees 3 extra pixels (the FAST radius) around each cell so corners on a cell edge are
/// not lost. Preconditions: `image` is CV_8UC1 and non-empty, `cellSize` > 0, `borderMargin` >= 3 (the FAST radius),
/// `minThreshold` <= `iniThreshold`.
[[nodiscard]] std::vector<cv::KeyPoint> detectFastPerCell(const cv::Mat& image, const FastGridParams& params);

}  // namespace orb
