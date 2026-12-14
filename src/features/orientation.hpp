#pragma once

#include <opencv2/core.hpp>

#include <array>
#include <vector>

namespace orb {

/// Half side of the square patch used for orientation (the patch is 31 x 31 px; original `HALF_PATCH_SIZE`).
inline constexpr int kHalfPatchSize = 15;

/// Half width of the circular patch for each row offset v = 0..kHalfPatchSize: the patch holds the pixels with
/// |u| <= umax[|v|]. Built the same way as the original ORB-SLAM2, so the patch is symmetric under u <-> v.
[[nodiscard]] std::array<int, kHalfPatchSize + 1> circularPatchUmax();

/// Orientation [degrees, 0 <= angle < 360) of the keypoint at `pt`, from the intensity centroid of the circular patch
/// around it: angle = atan2(m01, m10), where m10 and m01 are the first moments of the patch. `pt` is rounded to the
/// nearest pixel. Preconditions: `image` is CV_8UC1, and the patch lies fully inside it.
[[nodiscard]] float intensityCentroidAngle(const cv::Mat& image, cv::Point2f pt);

/// Sets `angle` on every keypoint with intensityCentroidAngle. `image` must be the pyramid level the keypoints belong
/// to, because the keypoint coordinates are in that level's pixels.
void assignOrientations(const cv::Mat& image, std::vector<cv::KeyPoint>& keypoints);

}  // namespace orb
