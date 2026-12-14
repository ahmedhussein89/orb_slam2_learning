#include "features/quadtree.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <utility>
#include <vector>

namespace orb {
namespace {

/// A rectangle of the quadtree and the indices (into the input) of the keypoints inside it.
struct Node final {
  float x0 = 0.0F;
  float y0 = 0.0F;
  float x1 = 0.0F;
  float y1 = 0.0F;
  std::vector<std::size_t> ids;
};

/// A node is worth splitting when it holds more than one keypoint and is more than about one pixel across.
bool isSplittable(const Node& node) {
  return node.ids.size() > 1 && (node.x1 - node.x0 > 1.0F || node.y1 - node.y0 > 1.0F);
}

/// Splits a node into its four quadrants (top-left, top-right, bottom-left, bottom-right). Empty quadrants are dropped.
std::vector<Node> splitNode(const Node& node, const std::vector<cv::KeyPoint>& keypoints) {
  const float midX = (node.x0 + node.x1) * 0.5F;
  const float midY = (node.y0 + node.y1) * 0.5F;
  std::vector<Node> children = {
      {.x0 = node.x0, .y0 = node.y0, .x1 = midX, .y1 = midY, .ids = {}},
      {.x0 = midX, .y0 = node.y0, .x1 = node.x1, .y1 = midY, .ids = {}},
      {.x0 = node.x0, .y0 = midY, .x1 = midX, .y1 = node.y1, .ids = {}},
      {.x0 = midX, .y0 = midY, .x1 = node.x1, .y1 = node.y1, .ids = {}},
  };
  for (const std::size_t id : node.ids) {
    const cv::Point2f& pt = keypoints[id].pt;
    const std::size_t quadrant = (pt.x < midX ? 0U : 1U) + (pt.y < midY ? 0U : 2U);
    children[quadrant].ids.push_back(id);
  }
  std::erase_if(children, [](const Node& child) { return child.ids.empty(); });
  return children;
}

/// Splits every splittable node (one round). Returns false when there was nothing to split.
bool splitAllNodes(std::vector<Node>& nodes, const std::vector<cv::KeyPoint>& keypoints) {
  std::vector<Node> next;
  next.reserve(nodes.size() * 2);
  bool split = false;
  for (Node& node : nodes) {
    if (!isSplittable(node)) {
      next.push_back(std::move(node));
      continue;
    }
    split = true;
    for (Node& child : splitNode(node, keypoints)) {
      next.push_back(std::move(child));
    }
  }
  nodes = std::move(next);
  return split;
}

/// One pass over the splittable nodes, the most crowded first (ties keep list order). A node is split only when the
/// split keeps the node count within `nFeatures`. Returns false when no node was split.
bool splitCrowdedNodes(std::vector<Node>& nodes, const std::vector<cv::KeyPoint>& keypoints, std::size_t nFeatures) {
  std::vector<std::size_t> candidates;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    if (isSplittable(nodes[i])) {
      candidates.push_back(i);
    }
  }
  std::ranges::stable_sort(candidates, std::greater<>{}, [&nodes](std::size_t i) { return nodes[i].ids.size(); });

  bool split = false;
  for (const std::size_t index : candidates) {
    if (nodes.size() >= nFeatures) {
      break;
    }
    std::vector<Node> children = splitNode(nodes[index], keypoints);
    if (nodes.size() + children.size() - 1 > nFeatures) {
      continue;
    }
    split = true;
    nodes[index] = std::move(children.front());
    for (std::size_t c = 1; c < children.size(); ++c) {
      nodes.push_back(std::move(children[c]));
    }
  }
  return split;
}

}  // namespace

std::vector<cv::KeyPoint> distributeQuadtree(const std::vector<cv::KeyPoint>& keypoints, const cv::Rect& region,
                                             int nFeatures) {
  assert(region.width > 0 && region.height > 0);
  assert(nFeatures > 0);

  std::vector<cv::KeyPoint> selected;
  if (nFeatures <= 0 || region.empty()) {
    return selected;
  }

  // Root nodes: about square cells across the region. Each keypoint inside the region goes into the root whose
  // x-range contains it.
  const int rootCount = std::max(1, cvRound(static_cast<double>(region.width) / region.height));
  const float rootWidth = static_cast<float>(region.width) / static_cast<float>(rootCount);
  const auto x0 = static_cast<float>(region.x);
  const auto y0 = static_cast<float>(region.y);
  const float x1 = x0 + static_cast<float>(region.width);
  const float y1 = y0 + static_cast<float>(region.height);

  std::vector<Node> nodes;
  nodes.reserve(static_cast<std::size_t>(rootCount));
  for (int i = 0; i < rootCount; ++i) {
    const float left = x0 + rootWidth * static_cast<float>(i);
    const float right = (i + 1 == rootCount) ? x1 : x0 + rootWidth * static_cast<float>(i + 1);
    nodes.push_back({.x0 = left, .y0 = y0, .x1 = right, .y1 = y1, .ids = {}});
  }
  for (std::size_t id = 0; id < keypoints.size(); ++id) {
    const cv::Point2f& pt = keypoints[id].pt;
    if (pt.x < x0 || pt.x >= x1 || pt.y < y0 || pt.y >= y1) {
      continue;
    }
    for (Node& node : nodes) {
      if (pt.x < node.x1) {
        node.ids.push_back(id);
        break;
      }
    }
  }

  // A root with no keypoints would only use up budget: drop it.
  std::erase_if(nodes, [](const Node& node) { return node.ids.empty(); });

  // Phase 1: full rounds. A round splits every node that can still split (more than one keypoint, more than about one
  // pixel across), so sparse and crowded regions get equally deep and no image region is favoured. A split adds at
  // most 3 nodes, so a round is safe while nodes + 3 * nToExpand <= nFeatures.
  const auto budget = static_cast<std::size_t>(nFeatures);
  while (nodes.size() < budget) {
    const auto nToExpand = static_cast<std::size_t>(std::ranges::count_if(nodes, isSplittable));
    if (nToExpand == 0 || nodes.size() + 3 * nToExpand > budget) {
      break;
    }
    splitAllNodes(nodes, keypoints);
  }

  // Phase 2: the last round does not fit. Fill the rest of the budget one split at a time, most crowded nodes first.
  // The order depends on the keypoint count only (stable sort), not on the position of the node, so there is no bias
  // towards the top-left of the image. Passes repeat until the budget is used or nothing more can split.
  while (nodes.size() < budget) {
    if (!splitCrowdedNodes(nodes, keypoints, budget)) {
      break;
    }
  }

  // One keypoint per node: the strongest. Ties go to the earlier input index.
  for (const Node& node : nodes) {
    std::size_t best = node.ids.front();
    for (const std::size_t id : node.ids) {
      if (keypoints[id].response > keypoints[best].response) {
        best = id;
      }
    }
    selected.push_back(keypoints[best]);
  }

  // Only when there are more root nodes than nFeatures: keep the strongest nFeatures.
  if (selected.size() > budget) {
    std::ranges::stable_sort(selected, std::greater<>{}, &cv::KeyPoint::response);
    selected.resize(budget);
  }
  return selected;
}

}  // namespace orb
