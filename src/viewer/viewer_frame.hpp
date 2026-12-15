#pragma once

#include "viewer/overlay.hpp"

#include <glviz/texture.hpp>
#include <sophus/se3.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace orb::viewer {

/// Pixels owned by value (no OpenCV), so a frame can cross threads without sharing a buffer.
struct ViewerImage final {
  std::vector<std::uint8_t> pixels;
  int width = 0;
  int height = 0;
  std::size_t stride = 0;  ///< Bytes per row.
  bool color = false;      ///< BGR8 when true, gray8 otherwise.

  [[nodiscard]] glviz::ImageView view() const {
    return {.data = pixels.data(),
            .width = width,
            .height = height,
            .stride = stride,
            .format = color ? glviz::PixelFormat::kBgr8 : glviz::PixelFormat::kGray8};
  }
};

/// Everything the viewer shows for one processed frame. The worker builds it, publishes it through
/// `SnapshotBuffer<ViewerFrame>` and never touches it again; the viewer thread only reads it and uploads the pixels
/// to GL textures on its own thread.
struct ViewerFrame final {
  std::uint64_t version = 0;  ///< Set by SnapshotBuffer::publish.
  std::size_t index = 0;
  std::size_t count = 0;
  std::int64_t timestampNs = 0;
  ViewerImage before;  ///< Raw pair, left | right.
  ViewerImage after;   ///< Rectified pair, left | right.
  std::optional<TrackingOverlay> overlay;
};

/// One tracked camera pose T_W_C (cam0 frame) for the estimated polyline and the ATE. Poses go through an
/// `EventQueue` so that none is lost when the viewer skips frames.
struct EstimatedPose final {
  std::int64_t timestampNs = 0;
  Sophus::SE3d pose;
};

}  // namespace orb::viewer
