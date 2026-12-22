#include "mapping/triangulation.hpp"

#include "core/stereo_camera.hpp"
#include "features/hamming.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"

#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <Eigen/SVD>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <utility>
#include <vector>

namespace orb {
namespace {

constexpr std::uint32_t kNoMatch = UINT32_MAX;
constexpr double kMinHomogeneousW = 1e-9;  // DLT solutions with a smaller w are points at infinity
constexpr double kMinRayAngleCos = 0.0;    // two-ray triangulation needs the rays within 90 degrees
constexpr double kHalf = 0.5;
constexpr std::size_t kTopBins = 3;        // orientation histogram: bins that are kept
constexpr float kMinBinFraction = 0.1F;    // ... a second / third bin needs this share of the fullest one
constexpr double kDefaultScaleStep = 1.2;  // used when a keyframe has fewer than two pyramid levels

/// Pixel scale (sigma) of a keypoint of pyramid level `octave`: the scale factor of its level.
double levelScale(const KeyFrame& keyFrame, int octave) {
  if (octave < 0 || std::cmp_greater_equal(octave, keyFrame.scaleFactors.size())) {
    return 1.0;
  }
  return static_cast<double>(keyFrame.scaleFactors.at(static_cast<std::size_t>(octave)));
}

Eigen::Matrix3d intrinsics(const StereoCamera& camera) {
  Eigen::Matrix3d matrix = Eigen::Matrix3d::Identity();
  matrix(0, 0) = camera.fx;
  matrix(1, 1) = camera.fy;
  matrix(0, 2) = camera.cx;
  matrix(1, 2) = camera.cy;
  return matrix;
}

Eigen::Matrix3d skew(const Eigen::Vector3d& vec) {
  Eigen::Matrix3d matrix;
  matrix << 0.0, -vec.z(), vec.y(),  //
      vec.z(), 0.0, -vec.x(),        //
      -vec.y(), vec.x(), 0.0;
  return matrix;
}

bool hasDescriptorPerKeypoint(const KeyFrame& keyFrame) {
  return !keyFrame.keypoints.empty() && std::cmp_equal(keyFrame.descriptors.rows, keyFrame.keypoints.size());
}

bool isStereo(const KeyFrame& keyFrame, std::size_t keypoint) {
  return keypoint < keyFrame.uRight.size() && keyFrame.uRight.at(keypoint) >= 0.0F &&
         keyFrame.depth.at(keypoint) > 0.0F;
}

/// Epipolar geometry from keyframe 1 to keyframe 2: x2^T F x1 = 0 for pixels x1, x2 of the same scene point.
struct EpipolarGeometry final {
  Eigen::Matrix3d fundamental = Eigen::Matrix3d::Zero();
  std::optional<Eigen::Vector2d> epipole;  ///< Projection of camera 1's center into image 2 (if in front of camera 2).
};

EpipolarGeometry makeEpipolarGeometry(const KeyFrame& first, const KeyFrame& second) {
  const Sophus::SE3d t21 = second.tcw * first.tcw.inverse();
  const Eigen::Matrix3d essential = skew(t21.translation()) * t21.rotationMatrix();
  const Eigen::Matrix3d invFirst = intrinsics(first.camera).inverse();
  const Eigen::Matrix3d invSecond = intrinsics(second.camera).inverse();
  EpipolarGeometry geometry;
  geometry.fundamental = invSecond.transpose() * essential * invFirst;
  const Eigen::Vector3d centerInSecond = second.tcw * first.cameraCenter();
  if (centerInSecond.z() > 0.0) {
    geometry.epipole = second.camera.project(centerInSecond);
  }
  return geometry;
}

/// Epipolar line (a, b, c) in image 2 of a keypoint of image 1: a u + b v + c = 0.
struct EpipolarLine final {
  Eigen::Vector3d coefficients = Eigen::Vector3d::Zero();
  double norm2 = 0.0;  ///< a^2 + b^2
};

/// True if keypoint `second` lies on the epipolar line within its sigma, and (mono pairs only) not near the epipole.
bool lyingOnLine(const EpipolarLine& line, const EpipolarGeometry& geometry, bool anyStereo,
                 const cv::KeyPoint& keypoint, double scale, const TriangulationParams& params) {
  const auto pixelX = static_cast<double>(keypoint.pt.x);
  const auto pixelY = static_cast<double>(keypoint.pt.y);
  const double signedDistance =
      (line.coefficients.x() * pixelX) + (line.coefficients.y() * pixelY) + line.coefficients.z();
  if ((signedDistance * signedDistance) > params.epipolarChi2 * scale * scale * line.norm2) {
    return false;
  }
  if (geometry.epipole.has_value() && !anyStereo) {
    // Near the epipole the epipolar line says nothing about the depth.
    const double radius = params.epipoleRadius * scale;
    const double deltaX = geometry.epipole->x() - pixelX;
    const double deltaY = geometry.epipole->y() - pixelY;
    if (((deltaX * deltaX) + (deltaY * deltaY)) < radius * radius) {
      return false;
    }
  }
  return true;
}

/// Per keypoint of `first`: the keypoint of `second` with the smallest descriptor distance among those on its epipolar
/// line (kNoMatch if none within the limit), plus that distance.
struct BestPartners final {
  std::vector<std::uint32_t> partner;
  std::vector<int> distance;
};

BestPartners findBestPartners(const KeyFrame& first, const KeyFrame& second, const std::vector<bool>& firstUsed,
                              const TriangulationParams& params) {
  const EpipolarGeometry geometry = makeEpipolarGeometry(first, second);
  BestPartners best{.partner = std::vector<std::uint32_t>(first.keypoints.size(), kNoMatch),
                    .distance = std::vector<int>(first.keypoints.size(), INT_MAX)};
  for (std::size_t i = 0; i < first.keypoints.size(); ++i) {
    if (first.points.at(i).valid() || firstUsed.at(i)) {
      continue;
    }
    const cv::Point2f& pointA = first.keypoints.at(i).pt;
    EpipolarLine line;
    line.coefficients =
        geometry.fundamental * Eigen::Vector3d(static_cast<double>(pointA.x), static_cast<double>(pointA.y), 1.0);
    line.norm2 = line.coefficients.head<2>().squaredNorm();
    if (line.norm2 <= 0.0) {
      continue;
    }
    const bool stereoA = isStereo(first, i);
    const auto* descriptorA = first.descriptors.ptr<unsigned char>(static_cast<int>(i));
    for (std::size_t j = 0; j < second.keypoints.size(); ++j) {
      const cv::KeyPoint& keypointB = second.keypoints.at(j);
      if (second.points.at(j).valid() || !lyingOnLine(line, geometry, stereoA || isStereo(second, j), keypointB,
                                                      levelScale(second, keypointB.octave), params)) {
        continue;
      }
      const int distance = descriptorDistance(descriptorA, second.descriptors.ptr<unsigned char>(static_cast<int>(j)));
      if (distance <= params.maxDescriptorDistance && distance < best.distance.at(i)) {
        best.distance.at(i) = distance;
        best.partner.at(i) = static_cast<std::uint32_t>(j);
      }
    }
  }
  return best;
}

/// Keeps the pairs whose angle difference (first - second) lies in one of the three fullest of `bins` histogram bins;
/// the second and third bin count only with at least 10 % of the fullest one. Ties: the lower bin.
void filterByOrientation(std::vector<std::pair<std::uint32_t, std::uint32_t>>& pairs, const KeyFrame& first,
                         const KeyFrame& second, int bins) {
  if (pairs.empty() || bins <= 0) {
    return;
  }
  const auto binCount = static_cast<std::size_t>(bins);
  std::vector<std::size_t> binOf(pairs.size());
  std::vector<int> count(binCount, 0);
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    float rotation = first.keypoints.at(pairs.at(i).first).angle - second.keypoints.at(pairs.at(i).second).angle;
    rotation = std::fmod(rotation, 360.0F);
    if (rotation < 0.0F) {
      rotation += 360.0F;
    }
    binOf.at(i) = static_cast<std::size_t>(std::lround(rotation * static_cast<float>(bins) / 360.0F) % bins);
    ++count.at(binOf.at(i));
  }
  std::vector<std::size_t> order(binCount);
  for (std::size_t bin = 0; bin < binCount; ++bin) {
    order.at(bin) = bin;
  }
  const std::size_t top = std::min<std::size_t>(kTopBins, binCount);
  std::ranges::partial_sort(order.begin(), order.begin() + static_cast<std::ptrdiff_t>(top), order.end(),
                            [&](std::size_t lhs, std::size_t rhs) {
                              return count.at(lhs) != count.at(rhs) ? count.at(lhs) > count.at(rhs) : lhs < rhs;
                            });
  std::vector<bool> keepBin(binCount, false);
  const int maxCount = count.at(order.front());
  for (std::size_t rank = 0; rank < top; ++rank) {
    keepBin.at(order.at(rank)) =
        rank == 0 || static_cast<float>(count.at(order.at(rank))) >= kMinBinFraction * static_cast<float>(maxCount);
  }
  std::size_t kept = 0;
  for (std::size_t i = 0; i < pairs.size(); ++i) {
    if (keepBin.at(binOf.at(i))) {
      pairs.at(kept++) = pairs.at(i);
    }
  }
  pairs.resize(kept);
}

/// Pairs (keypoint of `first`, keypoint of `second`) of keypoints without a map point that lie on each other's
/// epipolar line and have similar descriptors. One pair per keypoint of `first` (smallest descriptor distance) and per
/// keypoint of `second` (the smaller distance wins a conflict, the lower index on ties).
std::vector<std::pair<std::uint32_t, std::uint32_t>> matchEpipolar(const KeyFrame& first, const KeyFrame& second,
                                                                   const std::vector<bool>& firstUsed,
                                                                   const TriangulationParams& params) {
  const BestPartners best = findBestPartners(first, second, firstUsed, params);
  std::vector<std::uint32_t> owner(second.keypoints.size(), kNoMatch);
  for (std::size_t i = 0; i < first.keypoints.size(); ++i) {
    if (best.partner.at(i) == kNoMatch) {
      continue;
    }
    std::uint32_t& current = owner.at(best.partner.at(i));
    if (current == kNoMatch || best.distance.at(i) < best.distance.at(current)) {
      current = static_cast<std::uint32_t>(i);
    }
  }
  std::vector<std::pair<std::uint32_t, std::uint32_t>> pairs;
  for (std::size_t i = 0; i < first.keypoints.size(); ++i) {
    if (best.partner.at(i) != kNoMatch && owner.at(best.partner.at(i)) == i) {
      pairs.emplace_back(static_cast<std::uint32_t>(i), best.partner.at(i));
    }
  }
  filterByOrientation(pairs, first, second, params.orientationBins);
  return pairs;
}

/// Ray of a keypoint in the world frame (not normalized).
Eigen::Vector3d rayWorld(const KeyFrame& keyFrame, const cv::Point2f& pixel) {
  const Eigen::Vector3d normalized((static_cast<double>(pixel.x) - keyFrame.camera.cx) / keyFrame.camera.fx,
                                   (static_cast<double>(pixel.y) - keyFrame.camera.cy) / keyFrame.camera.fy, 1.0);
  return keyFrame.tcw.inverse().so3() * normalized;
}

/// Linear (DLT) triangulation from the two normalized observations. Empty for a point at infinity.
std::optional<Eigen::Vector3d> triangulateLinear(const KeyFrame& first, const cv::Point2f& pixelA,
                                                 const KeyFrame& second, const cv::Point2f& pixelB) {
  const auto normalizedX = [](const KeyFrame& keyFrame, const cv::Point2f& pixel) {
    return (static_cast<double>(pixel.x) - keyFrame.camera.cx) / keyFrame.camera.fx;
  };
  const auto normalizedY = [](const KeyFrame& keyFrame, const cv::Point2f& pixel) {
    return (static_cast<double>(pixel.y) - keyFrame.camera.cy) / keyFrame.camera.fy;
  };
  const Eigen::Matrix<double, 3, 4> projA = first.tcw.matrix3x4();
  const Eigen::Matrix<double, 3, 4> projB = second.tcw.matrix3x4();
  Eigen::Matrix4d system;
  system.row(0) = (normalizedX(first, pixelA) * projA.row(2)) - projA.row(0);
  system.row(1) = (normalizedY(first, pixelA) * projA.row(2)) - projA.row(1);
  system.row(2) = (normalizedX(second, pixelB) * projB.row(2)) - projB.row(0);
  system.row(3) = (normalizedY(second, pixelB) * projB.row(2)) - projB.row(1);
  const Eigen::JacobiSVD<Eigen::Matrix4d> svd(system, Eigen::ComputeFullV);
  const Eigen::Vector4d homogeneous = svd.matrixV().col(3);
  if (std::abs(homogeneous(3)) < kMinHomogeneousW) {
    return std::nullopt;
  }
  const Eigen::Vector3d point = homogeneous.head<3>() / homogeneous(3);
  if (!point.allFinite()) {
    return std::nullopt;
  }
  return point;
}

/// Positive depth and reprojection error within chi2 (with the right image for a stereo keypoint).
bool reprojectsWell(const KeyFrame& keyFrame, const Eigen::Vector3d& pointW, std::size_t keypoint,
                    const TriangulationParams& params) {
  const Eigen::Vector3d pointCam = keyFrame.tcw * pointW;
  if (!(pointCam.z() > 0.0)) {
    return false;
  }
  const Eigen::Vector2d pixel = keyFrame.camera.project(pointCam);
  const cv::KeyPoint& observed = keyFrame.keypoints.at(keypoint);
  const double errorX = pixel.x() - static_cast<double>(observed.pt.x);
  const double errorY = pixel.y() - static_cast<double>(observed.pt.y);
  const double scale = levelScale(keyFrame, observed.octave);
  const double sigma2 = scale * scale;
  if (isStereo(keyFrame, keypoint)) {
    const double errorRight =
        (pixel.x() - (keyFrame.camera.bf / pointCam.z())) - static_cast<double>(keyFrame.uRight.at(keypoint));
    return ((errorX * errorX) + (errorY * errorY) + (errorRight * errorRight)) <= params.chi2Stereo * sigma2;
  }
  return ((errorX * errorX) + (errorY * errorY)) <= params.chi2Mono * sigma2;
}

/// cos of the angle under which the stereo baseline is seen from a stereo keypoint's depth.
double stereoParallaxCos(const KeyFrame& keyFrame, std::size_t keypoint) {
  const double halfAngle =
      std::atan2(kHalf * keyFrame.camera.baseline(), static_cast<double>(keyFrame.depth.at(keypoint)));
  return std::cos(halfAngle + halfAngle);
}

/// 3D point of a matched keypoint pair, or nullopt if any of the checks fails.
std::optional<Eigen::Vector3d> triangulatePair(const KeyFrame& first, std::size_t keypointA, const KeyFrame& second,
                                               std::size_t keypointB, const TriangulationParams& params) {
  const cv::KeyPoint& kpA = first.keypoints.at(keypointA);
  const cv::KeyPoint& kpB = second.keypoints.at(keypointB);
  const bool stereoA = isStereo(first, keypointA);
  const bool stereoB = isStereo(second, keypointB);

  const Eigen::Vector3d rayA = rayWorld(first, kpA.pt);
  const Eigen::Vector3d rayB = rayWorld(second, kpB.pt);
  const double cosRays = rayA.dot(rayB) / (rayA.norm() * rayB.norm());
  // Without a stereo keypoint, "cosRays + 1" never beats the rays (cosRays < cosStereo always holds).
  double cosStereo = cosRays + 1.0;
  if (stereoA) {
    cosStereo = std::min(cosStereo, stereoParallaxCos(first, keypointA));
  }
  if (stereoB) {
    cosStereo = std::min(cosStereo, stereoParallaxCos(second, keypointB));
  }

  std::optional<Eigen::Vector3d> pointW;
  if (cosRays < cosStereo && cosRays > kMinRayAngleCos && (stereoA || stereoB || cosRays < params.maxCosParallax)) {
    pointW = triangulateLinear(first, kpA.pt, second, kpB.pt);
  } else if (stereoA) {
    pointW = first.tcw.inverse() * first.camera.unproject(static_cast<double>(kpA.pt.x), static_cast<double>(kpA.pt.y),
                                                          static_cast<double>(first.depth.at(keypointA)));
  } else if (stereoB) {
    pointW =
        second.tcw.inverse() * second.camera.unproject(static_cast<double>(kpB.pt.x), static_cast<double>(kpB.pt.y),
                                                       static_cast<double>(second.depth.at(keypointB)));
  }
  if (!pointW.has_value() || !reprojectsWell(first, *pointW, keypointA, params) ||
      !reprojectsWell(second, *pointW, keypointB, params)) {
    return std::nullopt;
  }

  // Scale consistency: the ratio of the distances must match the ratio of the pyramid scales (within a slack).
  const double distanceA = (*pointW - first.cameraCenter()).norm();
  const double distanceB = (*pointW - second.cameraCenter()).norm();
  if (distanceA <= 0.0 || distanceB <= 0.0) {
    return std::nullopt;
  }
  const double scaleStep = first.scaleFactors.size() >= 2 ? static_cast<double>(first.scaleFactors.at(1)) /
                                                                static_cast<double>(first.scaleFactors.at(0))
                                                          : kDefaultScaleStep;
  const double ratioFactor = params.ratioFactor * scaleStep;
  const double ratioDistance = distanceB / distanceA;
  const double ratioScale = levelScale(first, kpA.octave) / levelScale(second, kpB.octave);
  if ((ratioDistance * ratioFactor) < ratioScale || ratioDistance > (ratioScale * ratioFactor)) {
    return std::nullopt;
  }
  return pointW;
}

}  // namespace

std::vector<NewPointCandidate> triangulateNewPoints(const Map& map, KeyFrameId current,
                                                    const TriangulationParams& params) {
  std::vector<NewPointCandidate> candidates;
  const KeyFrame* first = map.keyFrame(current);
  if (first == nullptr || first->keypoints.empty() || !hasDescriptorPerKeypoint(*first)) {
    return candidates;
  }
  const Eigen::Vector3d centerA = first->cameraCenter();
  const double minBaseline = first->camera.baseline();
  std::vector<bool> firstUsed(first->keypoints.size(), false);

  for (const KeyFrameId neighborId : map.bestCovisibleKeyFrames(current, params.numNeighbors)) {
    const KeyFrame* second = map.keyFrame(neighborId);
    if (second == nullptr || second->keypoints.empty() || !hasDescriptorPerKeypoint(*second)) {
      continue;
    }
    // Stereo: a neighbor closer than one stereo baseline gives too little parallax.
    if ((second->cameraCenter() - centerA).norm() < minBaseline) {
      continue;
    }
    for (const auto& [keypointA, keypointB] : matchEpipolar(*first, *second, firstUsed, params)) {
      const std::optional<Eigen::Vector3d> pointW = triangulatePair(*first, keypointA, *second, keypointB, params);
      if (!pointW.has_value()) {
        continue;
      }
      firstUsed.at(keypointA) = true;
      candidates.push_back({.positionW = *pointW,
                            .keyFrameA = current,
                            .keypointA = keypointA,
                            .keyFrameB = neighborId,
                            .keypointB = keypointB});
    }
  }
  return candidates;
}

TriangulationStats applyNewPoints(Map& map, KeyFrameId current, std::span<const NewPointCandidate> candidates) {
  TriangulationStats stats;
  std::set<KeyFrameId> touched;
  for (const NewPointCandidate& candidate : candidates) {
    const KeyFrame* second = map.keyFrame(candidate.keyFrameB);
    const bool freeB = second != nullptr && candidate.keypointB < second->points.size() &&
                       !second->points.at(candidate.keypointB).valid();
    if (!freeB) {
      ++stats.candidatesSkipped;
      continue;
    }
    const MapPointId point = map.addMapPoint(candidate.positionW, candidate.keyFrameA, candidate.keypointA);
    if (!point.valid()) {
      ++stats.candidatesSkipped;
      continue;
    }
    map.addObservation(point, candidate.keyFrameB, candidate.keypointB);
    map.updateMapPoint(point);
    touched.insert(candidate.keyFrameB);
    ++stats.pointsCreated;
  }
  if (stats.pointsCreated > 0) {
    map.updateCovisibility(current);
    for (const KeyFrameId handle : touched) {
      map.updateCovisibility(handle);
    }
  }
  return stats;
}

}  // namespace orb
