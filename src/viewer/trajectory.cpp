#include "viewer/trajectory.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <format>
#include <iterator>
#include <utility>

namespace orb::viewer {
namespace {

glviz::ColorVertex vertex(const Eigen::Vector3d& p, const theme::Rgba8& c) {
  return {static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z()), c[0], c[1], c[2], c[3]};
}

OrbitCamera::Vec3 toVec3(const Eigen::Vector3d& p) {
  return {static_cast<float>(p.x()), static_cast<float>(p.y()), static_cast<float>(p.z())};
}

/// Nearest ground-truth sample to `timestampNs`, or end() when none lies within `maxDtNs`.
std::vector<GroundTruthSample>::const_iterator nearestSample(const std::vector<GroundTruthSample>& groundTruth,
                                                             std::int64_t timestampNs, std::int64_t maxDtNs) {
  const auto next = std::ranges::lower_bound(groundTruth, timestampNs, {}, &GroundTruthSample::timestampNs);
  auto best = groundTruth.end();
  if (next != groundTruth.end()) best = next;
  if (next != groundTruth.begin()) {
    const auto prev = std::prev(next);
    if (best == groundTruth.end() || timestampNs - prev->timestampNs <= best->timestampNs - timestampNs) best = prev;
  }
  if (best == groundTruth.end() || std::abs(best->timestampNs - timestampNs) > maxDtNs) return groundTruth.end();
  return best;
}

}  // namespace

void TrajectoryView::setGroundTruth(std::vector<GroundTruthSample> groundTruth, const Sophus::SE3d& T_BS) {
  groundTruth_ = std::move(groundTruth);
  T_BS_ = T_BS;
  groundTruthLines_.clear();
  groundTruthXz_.clear();
  align_.reset();
  lastGt_.reset();
  gtCursor_ = 0;
  ate_.reset();
  posesAtLastAte_ = 0;
  rebuildBounds();
  if (!estimate_.empty()) {
    appendGroundTruth(estimate_.back().timestamp_ns);
    updateAte();
  }
  ++version_;
}

void TrajectoryView::clearEstimate() {
  estimate_.clear();
  estimatedLines_.clear();
  estimatedXz_.clear();
  groundTruthLines_.clear();
  groundTruthXz_.clear();
  latestPose_.reset();
  align_.reset();
  lastGt_.reset();
  gtCursor_ = 0;
  ate_.reset();
  posesAtLastAte_ = 0;
  rebuildBounds();
  ++version_;
}

void TrajectoryView::addEstimatedPose(std::int64_t timestampNs, const Sophus::SE3d& T_W_C) {
  if (!estimate_.empty()) {
    estimatedLines_.push_back(vertex(estimate_.back().pose.translation(), theme::kEstimate));
    estimatedLines_.push_back(vertex(T_W_C.translation(), theme::kEstimate));
  }
  estimate_.push_back({.timestamp_ns = timestampNs, .pose = T_W_C});
  estimatedXz_.push_back({.x = T_W_C.translation().x(), .z = T_W_C.translation().z()});
  latestPose_ = T_W_C;
  bounds_.extend(toVec3(T_W_C.translation()));
  appendGroundTruth(timestampNs);

  const std::size_t interval = std::max(options_.ateMinInterval, estimate_.size() / options_.ateIntervalDivisor);
  if (estimate_.size() - posesAtLastAte_ >= interval) updateAte();
  ++version_;
}

void TrajectoryView::appendGroundTruth(std::int64_t untilNs) {
  if (groundTruth_.empty()) return;
  if (!align_) {
    // Fix the alignment on the first estimated pose that has a ground-truth sample.
    for (const TimedPose& e : estimate_) {
      const auto it = nearestSample(groundTruth_, e.timestamp_ns, kDefaultAteMaxDtNs);
      if (it == groundTruth_.end()) continue;
      align_ = e.pose * (it->T_W_B * T_BS_).inverse();
      gtCursor_ = static_cast<std::size_t>(it - groundTruth_.begin());
      break;
    }
    if (!align_) return;
  }
  for (; gtCursor_ < groundTruth_.size() && groundTruth_[gtCursor_].timestampNs <= untilNs; ++gtCursor_) {
    const Eigen::Vector3d p = (*align_ * (groundTruth_[gtCursor_].T_W_B * T_BS_)).translation();
    if (lastGt_ && (p - *lastGt_).norm() < options_.groundTruthSpacing) continue;
    if (lastGt_) {
      groundTruthLines_.push_back(vertex(*lastGt_, theme::kGroundTruth));
      groundTruthLines_.push_back(vertex(p, theme::kGroundTruth));
    }
    groundTruthXz_.push_back({.x = p.x(), .z = p.z()});
    bounds_.extend(toVec3(p));
    lastGt_ = p;
  }
}

void TrajectoryView::rebuildBounds() {
  bounds_ = {};
  for (const TimedPose& e : estimate_) bounds_.extend(toVec3(e.pose.translation()));
}

void TrajectoryView::updateAte() {
  posesAtLastAte_ = estimate_.size();
  if (groundTruth_.empty()) return;
  ate_ = computeAte(estimate_, groundTruth_, T_BS_);
  ++ateRuns_;
}

std::string TrajectoryView::ateText() const {
  if (!ate_) return "n/a";
  return std::format("RMSE {:.3f} m, {} matched poses", ate_->rmse, ate_->matched);
}

}  // namespace orb::viewer
