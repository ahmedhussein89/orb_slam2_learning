#include "io/map_file.hpp"

#include "core/bow_types.hpp"
#include "core/slot_map.hpp"
#include "core/stereo_camera.hpp"
#include "features/brief_pattern.hpp"
#include "io/io_error.hpp"
#include "map/keyframe.hpp"
#include "map/map.hpp"
#include "map/map_point.hpp"

#include <opencv2/core/hal/interface.h>
#include <opencv2/core/mat.hpp>
#include <opencv2/core/types.hpp>
#include <sophus/se3.hpp>

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace orb {
namespace {

static_assert(std::endian::native == std::endian::little, "the map file format is little-endian");

constexpr std::uint64_t kMagic = 0x31'50'41'4D'42'52'4F'00ULL;  // "\0ORBMAP1": the last digit is the format version
constexpr std::uint32_t kNoReference = std::numeric_limits<std::uint32_t>::max();
constexpr double kUnitQuaternionTolerance = 1e-6;

template <class T>
concept Number = std::is_arithmetic_v<T> && !std::is_same_v<T, bool>;

/// Appends numbers to a byte buffer.
class Writer final {
 public:
  template <Number T>
  void put(T value) {
    const auto raw = std::bit_cast<std::array<char, sizeof(T)>>(value);
    bytes.append(raw.data(), raw.size());
  }
  void putCount(std::size_t count) { put(static_cast<std::uint64_t>(count)); }
  template <Number T>
  void putAll(std::span<const T> values) {
    for (const T value : values) {
      put(value);
    }
  }
  /// Count, then the values.
  template <Number T>
  void putVector(const std::vector<T>& values) {
    putCount(values.size());
    putAll(std::span<const T>(values));
  }

  [[nodiscard]] const std::string& data() const { return bytes; }

 private:
  std::string bytes;
};

/// Reads the numbers back. After the first read past the end every value is zero and `good` stays false, so the callers
/// check once per object instead of once per number.
class Reader final {
 public:
  explicit Reader(std::string_view data) : rest(data) {}

  template <Number T>
  T get() {
    std::array<char, sizeof(T)> raw{};
    if (rest.size() < raw.size()) {
      fail();
      return T{};
    }
    std::ranges::copy(rest.substr(0, raw.size()), raw.begin());
    rest.remove_prefix(raw.size());
    return std::bit_cast<T>(raw);
  }
  /// A count of elements that take at least `elementBytes` each. Fails if they cannot fit in the rest of the file, so a
  /// damaged count never causes a huge allocation.
  std::size_t getCount(std::size_t elementBytes) {
    const auto count = get<std::uint64_t>();
    if (count > rest.size() / elementBytes) {
      fail();
      return 0;
    }
    return static_cast<std::size_t>(count);
  }
  template <Number T>
  std::vector<T> getValues(std::size_t count) {
    std::vector<T> values;
    values.reserve(count);
    for (std::size_t i = 0; i < count && good; ++i) {
      values.push_back(get<T>());
    }
    return values;
  }
  template <Number T>
  std::vector<T> getVector() {
    return getValues<T>(getCount(sizeof(T)));
  }

  void fail() { good = false; }
  [[nodiscard]] bool ok() const { return good; }
  [[nodiscard]] bool atEnd() const { return rest.empty(); }

 private:
  std::string_view rest;
  bool good = true;
};

/// Position of every live object in slot order: the reference used in the file instead of the ID.
template <class T>
std::map<SlotId<T>, std::uint32_t> positionsOf(const SlotMap<T>& arena) {
  std::map<SlotId<T>, std::uint32_t> positions;
  arena.forEach(
      [&](SlotId<T> handle, const T&) { positions.emplace(handle, static_cast<std::uint32_t>(positions.size())); });
  return positions;
}

template <class T>
std::uint32_t referenceOf(const std::map<SlotId<T>, std::uint32_t>& positions, SlotId<T> handle) {
  const auto found = positions.find(handle);
  return found != positions.end() ? found->second : kNoReference;
}

/// The ID that `Map::restore` gives to the object at position `reference`.
template <class Id>
Id getId(Reader& input) {
  const auto reference = input.get<std::uint32_t>();
  return reference == kNoReference ? Id{} : Id{.index = reference, .generation = 0};
}

void putVector3(Writer& out, const Eigen::Vector3d& vector) { out.putAll(std::span<const double>(vector.data(), 3)); }

Eigen::Vector3d getVector3(Reader& input) {
  Eigen::Vector3d vector;
  for (double& value : vector) {
    value = input.get<double>();
  }
  if (!vector.allFinite()) {
    input.fail();
  }
  return vector;
}

using PoseVector = Eigen::Matrix<double, Sophus::SE3d::num_parameters, 1>;  // qx qy qz qw tx ty tz

void putPose(Writer& out, const Sophus::SE3d& pose) {
  out.putAll(std::span<const double>(pose.data(), Sophus::SE3d::num_parameters));
}

Sophus::SE3d getPose(Reader& input) {
  PoseVector values;
  for (double& value : values) {
    value = input.get<double>();
  }
  Sophus::SE3d pose;
  if (!values.allFinite() || std::abs(values.head<4>().norm() - 1.0) > kUnitQuaternionTolerance) {
    input.fail();
    return pose;
  }
  Eigen::Map<PoseVector> target(pose.data());  // not through the constructor: it would normalize again
  target = values;
  return pose;
}

using KeyFramePositions = std::map<KeyFrameId, std::uint32_t>;
using MapPointPositions = std::map<MapPointId, std::uint32_t>;

void putKeyFrame(Writer& out, const KeyFrame& keyFrame, const KeyFramePositions& keyFrames,
                 const MapPointPositions& points) {
  out.put(keyFrame.serial);
  out.put(keyFrame.timestampNs);
  putPose(out, keyFrame.tcw);
  const StereoCamera& camera = keyFrame.camera;
  for (const double value : {camera.fx, camera.fy, camera.cx, camera.cy, camera.bf, keyFrame.thDepth}) {
    out.put(value);
  }
  out.putVector(keyFrame.scaleFactors);

  out.putCount(keyFrame.keypoints.size());
  for (std::size_t i = 0; i < keyFrame.keypoints.size(); ++i) {
    const cv::KeyPoint& keypoint = keyFrame.keypoints.at(i);
    for (const float value : {keypoint.pt.x, keypoint.pt.y, keypoint.size, keypoint.angle, keypoint.response,
                              keyFrame.uRight.at(i), keyFrame.depth.at(i)}) {
      out.put(value);
    }
    out.put(static_cast<std::int32_t>(keypoint.octave));
    out.put(static_cast<std::int32_t>(keypoint.class_id));
    out.put(referenceOf(points, keyFrame.points.at(i)));
    out.putAll(std::span<const std::uint8_t>(keyFrame.descriptors.ptr<std::uint8_t>(static_cast<int>(i)),
                                             static_cast<std::size_t>(kDescriptorBytes)));
  }

  out.putCount(keyFrame.covisibility.size());
  for (const CovisibilityEdge& edge : keyFrame.covisibility) {
    out.put(referenceOf(keyFrames, edge.keyFrame));
    out.put(edge.serial);
    out.put(static_cast<std::int32_t>(edge.weight));
  }
  out.put(referenceOf(keyFrames, keyFrame.parent));
  out.putCount(keyFrame.children.size());
  for (const KeyFrameId child : keyFrame.children) {
    out.put(referenceOf(keyFrames, child));
  }

  out.putCount(keyFrame.bow.size());
  for (const auto& [word, weight] : keyFrame.bow) {
    out.put(word);
    out.put(weight);
  }
  out.putCount(keyFrame.bowFeatures.size());
  for (const auto& [node, indices] : keyFrame.bowFeatures) {
    out.put(node);
    out.putVector(indices);
  }
}

constexpr std::size_t kKeypointBytes = (7 * sizeof(float)) + (3 * sizeof(std::uint32_t)) + kDescriptorBytes;
constexpr std::size_t kEdgeBytes = (2 * sizeof(std::uint32_t)) + sizeof(std::uint64_t);
constexpr std::size_t kWordBytes = sizeof(WordId) + sizeof(double);
constexpr std::size_t kNodeBytes = sizeof(NodeId) + sizeof(std::uint64_t);

void getKeypoints(Reader& input, KeyFrame& keyFrame) {
  const std::size_t count = input.getCount(kKeypointBytes);
  keyFrame.descriptors = cv::Mat(static_cast<int>(count), kDescriptorBytes, CV_8UC1);
  for (std::size_t i = 0; i < count && input.ok(); ++i) {
    cv::KeyPoint keypoint;
    keypoint.pt.x = input.get<float>();
    keypoint.pt.y = input.get<float>();
    keypoint.size = input.get<float>();
    keypoint.angle = input.get<float>();
    keypoint.response = input.get<float>();
    keyFrame.uRight.push_back(input.get<float>());
    keyFrame.depth.push_back(input.get<float>());
    keypoint.octave = input.get<std::int32_t>();
    keypoint.class_id = input.get<std::int32_t>();
    if (keypoint.octave < 0 || std::cmp_greater_equal(keypoint.octave, keyFrame.scaleFactors.size())) {
      input.fail();  // it indexes scaleFactors
    }
    keyFrame.keypoints.push_back(keypoint);
    keyFrame.points.push_back(getId<MapPointId>(input));
    std::ranges::copy(input.getValues<std::uint8_t>(kDescriptorBytes),
                      keyFrame.descriptors.ptr<std::uint8_t>(static_cast<int>(i)));
  }
}

KeyFrame getKeyFrame(Reader& input) {
  KeyFrame keyFrame;
  keyFrame.serial = input.get<std::uint64_t>();
  keyFrame.timestampNs = input.get<std::int64_t>();
  keyFrame.tcw = getPose(input);
  StereoCamera& camera = keyFrame.camera;
  for (double* value : {&camera.fx, &camera.fy, &camera.cx, &camera.cy, &camera.bf, &keyFrame.thDepth}) {
    *value = input.get<double>();
  }
  keyFrame.scaleFactors = input.getVector<float>();
  getKeypoints(input, keyFrame);

  const std::size_t edges = input.getCount(kEdgeBytes);
  for (std::size_t i = 0; i < edges && input.ok(); ++i) {
    CovisibilityEdge edge;
    edge.keyFrame = getId<KeyFrameId>(input);
    edge.serial = input.get<std::uint64_t>();
    edge.weight = input.get<std::int32_t>();
    keyFrame.covisibility.push_back(edge);
  }
  keyFrame.parent = getId<KeyFrameId>(input);
  const std::size_t children = input.getCount(sizeof(std::uint32_t));
  for (std::size_t i = 0; i < children && input.ok(); ++i) {
    keyFrame.children.push_back(getId<KeyFrameId>(input));
  }

  const std::size_t words = input.getCount(kWordBytes);
  for (std::size_t i = 0; i < words && input.ok(); ++i) {
    const auto word = input.get<WordId>();
    keyFrame.bow[word] = input.get<double>();
  }
  const std::size_t nodes = input.getCount(kNodeBytes);
  for (std::size_t i = 0; i < nodes && input.ok(); ++i) {
    const auto node = input.get<NodeId>();
    std::vector<std::uint32_t> indices = input.getVector<std::uint32_t>();
    if (std::ranges::any_of(indices, [&](std::uint32_t index) { return index >= keyFrame.keypoints.size(); })) {
      input.fail();
    }
    keyFrame.bowFeatures[node] = std::move(indices);
  }
  return keyFrame;
}

void putMapPoint(Writer& out, const MapPoint& point, const KeyFramePositions& keyFrames) {
  out.put(point.serial);
  putVector3(out, point.positionW);
  out.putAll(std::span<const std::uint8_t>(point.descriptor));
  putVector3(out, point.normal);
  out.put(point.minDistance);
  out.put(point.maxDistance);
  out.putCount(point.observations.size());
  for (const MapObservation& observation : point.observations) {
    out.put(referenceOf(keyFrames, observation.keyFrame));
    out.put(observation.keypoint);
  }
  out.put(referenceOf(keyFrames, point.referenceKeyFrame));
  out.put(static_cast<std::int32_t>(point.visible));
  out.put(static_cast<std::int32_t>(point.found));
}

MapPoint getMapPoint(Reader& input) {
  MapPoint point;
  point.serial = input.get<std::uint64_t>();
  point.positionW = getVector3(input);
  for (std::uint8_t& byte : point.descriptor) {
    byte = input.get<std::uint8_t>();
  }
  point.normal = getVector3(input);
  point.minDistance = input.get<double>();
  point.maxDistance = input.get<double>();
  const std::size_t observations = input.getCount(2 * sizeof(std::uint32_t));
  for (std::size_t i = 0; i < observations && input.ok(); ++i) {
    MapObservation observation;
    observation.keyFrame = getId<KeyFrameId>(input);
    observation.keypoint = input.get<std::uint32_t>();
    point.observations.push_back(observation);
  }
  point.referenceKeyFrame = getId<KeyFrameId>(input);
  point.visible = input.get<std::int32_t>();
  point.found = input.get<std::int32_t>();
  return point;
}

std::unexpected<IoError> failure(IoErrc code, const std::filesystem::path& path, std::string_view what) {
  return std::unexpected(IoError{.code = code, .message = std::format("map file '{}': {}", path.string(), what)});
}

}  // namespace

std::expected<void, IoError> saveMap(const std::filesystem::path& path, const Map& map) {
  const KeyFramePositions keyFrames = positionsOf(map.keyFrames());
  const MapPointPositions points = positionsOf(map.mapPoints());
  Writer out;
  out.put(kMagic);
  out.put(referenceOf(keyFrames, map.spanningTreeRoot()));
  out.putCount(keyFrames.size());
  map.keyFrames().forEach([&](KeyFrameId, const KeyFrame& keyFrame) { putKeyFrame(out, keyFrame, keyFrames, points); });
  out.putCount(points.size());
  map.mapPoints().forEach([&](MapPointId, const MapPoint& point) { putMapPoint(out, point, keyFrames); });

  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  if (!file.is_open()) {
    return failure(IoErrc::OpenFailed, path, "cannot open for writing");
  }
  file.write(out.data().data(), static_cast<std::streamsize>(out.data().size()));
  file.flush();
  if (!file) {
    return failure(IoErrc::OpenFailed, path, "write error");
  }
  return {};
}

std::expected<Map, IoError> loadMap(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file.is_open()) {
    return failure(IoErrc::NotFound, path, "cannot open");
  }
  const std::string bytes{std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
  Reader input(bytes);
  if (input.get<std::uint64_t>() != kMagic) {
    return failure(IoErrc::Malformed, path, "not a map file, or another format version");
  }
  const auto root = getId<KeyFrameId>(input);
  std::vector<KeyFrame> keyFrames;
  const std::size_t keyFrameCount = input.getCount(sizeof(std::uint64_t));
  for (std::size_t i = 0; i < keyFrameCount && input.ok(); ++i) {
    keyFrames.push_back(getKeyFrame(input));
  }
  std::vector<MapPoint> points;
  const std::size_t pointCount = input.getCount(sizeof(std::uint64_t));
  for (std::size_t i = 0; i < pointCount && input.ok(); ++i) {
    points.push_back(getMapPoint(input));
  }
  if (!input.ok() || !input.atEnd()) {
    return failure(IoErrc::Malformed, path, input.ok() ? "unexpected data at the end" : "truncated or bad value");
  }
  auto map = Map::restore(std::move(keyFrames), std::move(points), root);
  if (!map) {
    return failure(IoErrc::Malformed, path, map.error());
  }
  return std::move(*map);
}

}  // namespace orb
