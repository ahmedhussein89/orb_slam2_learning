#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace orb {

/// Settings of the ORB extractor. Defaults are the original `EuRoC.yaml` values (roadmap section 6).
struct OrbExtractorParams final {
  int nFeatures = 1200;      ///< Total number of keypoints wanted over all levels.
  double scaleFactor = 1.2;  ///< Size ratio between two pyramid levels.
  int nLevels = 8;           ///< Number of pyramid levels.
  int iniThFast = 20;        ///< First FAST threshold.
  int minThFast = 7;         ///< Fallback FAST threshold for cells with no corner.
  int cellSize = 30;         ///< FAST grid cell side [px].
};

/// ORB feature extractor: Oriented FAST keypoints with rotated BRIEF descriptors, on a scale pyramid.
///
/// The pipeline for one image:
///   1. Build the image pyramid.
///   2. Per level: detect FAST corners cell by cell, then thin them with a quadtree to the level's share of
///      `nFeatures` (finer levels get more, following a geometric series with ratio 1 / scaleFactor).
///   3. Per level: compute each keypoint's orientation on the sharp image.
///   4. Per level: blur the image, then compute the 256-bit descriptors.
///   5. Scale the keypoint coordinates back to level 0 and set `octave` to the level.
///
/// The extractor is stateless after construction (only the per-level tables are stored), and `extract` is const and
/// deterministic: the same image always gives the same keypoints and descriptors.
class OrbExtractor final {
 public:
  explicit OrbExtractor(const OrbExtractorParams& params = {});

  /// Extracts features from a CV_8UC1 image. `keypoints` is cleared and filled with keypoints in level-0 pixel
  /// coordinates (`octave` = pyramid level, `size` = patch size at level 0, `angle` in degrees, `response` = FAST
  /// score). `descriptors` becomes a CV_8UC1 matrix of keypoints.size() x 32, row i belonging to keypoints[i].
  /// Keypoints are ordered by level, finest first.
  void extract(const cv::Mat& gray, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors) const;

  /// Builds the image pyramid with this extractor's scale factor and level count. Level 0 shares the pixels of `gray`.
  /// The pyramid is sharp (not blurred): stereo matching reads its SAD windows from it.
  [[nodiscard]] std::vector<cv::Mat> buildPyramid(const cv::Mat& gray) const;

  /// Same as the overload above, but on a pyramid that the caller built with buildPyramid(). Use it when the pyramid is
  /// needed afterwards too (stereo matching), so that it is built only once. The pyramid must have `nLevels` levels.
  void extract(const std::vector<cv::Mat>& pyramid, std::vector<cv::KeyPoint>& keypoints, cv::Mat& descriptors) const;

  [[nodiscard]] const OrbExtractorParams& params() const { return settings; }

  /// scaleFactor^level for each level.
  [[nodiscard]] const std::vector<float>& scaleFactors() const { return levelScales; }

  /// Keypoint budget of each level; the entries sum to `nFeatures`.
  [[nodiscard]] const std::vector<int>& featuresPerLevel() const { return levelBudgets; }

 private:
  OrbExtractorParams settings;
  std::vector<float> levelScales;
  std::vector<int> levelBudgets;
};

}  // namespace orb
