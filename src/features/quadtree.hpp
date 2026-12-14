#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace orb {

/// Spreads keypoints evenly over `region` with a quadtree. Starts with about square root nodes across the region (empty
/// ones are dropped). While a full round of splits fits in the budget, every node that holds more than one keypoint is
/// split into its four quadrants. Then the remaining budget is filled one split at a time, most crowded nodes first
/// (ties keep list order), so no part of the image is favoured. Stops when the node count reaches `nFeatures` (never
/// above it, unless there are already more root nodes than that, then the strongest `nFeatures` are kept), or when no
/// node can split any further. Keeps the keypoint with the highest `response` in each node. Keypoints outside `region`
/// are ignored. The output order is deterministic for the same input order.
[[nodiscard]] std::vector<cv::KeyPoint> distributeQuadtree(const std::vector<cv::KeyPoint>& keypoints,
                                                           const cv::Rect& region, int nFeatures);

}  // namespace orb
