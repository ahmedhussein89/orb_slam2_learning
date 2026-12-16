// Needs a display (use xvfb-run on a headless box). Tests skip when no Window can be created, unless
// GLVIZ_REQUIRE_DISPLAY is set (see glviz_test_util.hpp).
#include "glviz_test_util.hpp"

#include <glbinding/gl31/gl.h>
#include <glviz/gl_objects.hpp>
#include <glviz/scene_view.hpp>
#include <glviz/window.hpp>
#include <gtest/gtest.h>
#include <imgui.h>

#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr int kSize = 64;
// Pixel (48, 16) has its centre at (48.5, 16.5): in NDC that is (48.5 / 32 - 1, 16.5 / 32 - 1).
constexpr float kNdcX = 48.5F / 32.0F - 1.0F;
constexpr float kNdcY = 16.5F / 32.0F - 1.0F;

struct Rgba {
  std::uint8_t r = 0;
  std::uint8_t g = 0;
  std::uint8_t b = 0;
  std::uint8_t a = 0;
  bool operator==(const Rgba&) const = default;
};

Rgba pixelAt(const std::vector<std::uint8_t>& image, int x, int y) {
  const std::size_t i = (static_cast<std::size_t>(y) * kSize + static_cast<std::size_t>(x)) * 4;
  return {image[i], image[i + 1], image[i + 2], image[i + 3]};
}

// Collects GL errors and messages (Debug builds report every GL error through WindowOptions::log).
struct Fixture {
  std::vector<std::string> messages;

  glviz::WindowOptions options() {
    glviz::WindowOptions options;
    options.title = "glviz_scene_view_test";
    options.width = 128;
    options.height = 128;
    options.log = [this](std::string_view message) { messages.emplace_back(message); };
    return options;
  }
};

TEST(GlvizSceneView, FramebufferSizeScalesAndRounds) {
  const glviz::WindowSize plain = glviz::framebufferSize(300.0F, 200.0F, 1.0F, 1.0F);
  EXPECT_EQ(plain.width, 300);
  EXPECT_EQ(plain.height, 200);

  const glviz::WindowSize hidpi = glviz::framebufferSize(300.4F, 200.5F, 2.0F, 1.5F);
  EXPECT_EQ(hidpi.width, 601);
  EXPECT_EQ(hidpi.height, 301);

  const glviz::WindowSize tiny = glviz::framebufferSize(0.2F, 0.2F, 1.0F, 1.0F);
  EXPECT_EQ(tiny.width, 1);  // never a zero-size target for a visible panel
  EXPECT_EQ(tiny.height, 1);
}

TEST(GlvizSceneView, FramebufferSizeIsEmptyWithoutArea) {
  for (const auto& [w, h, sx, sy] : {std::array{0.0F, 100.0F, 1.0F, 1.0F}, std::array{100.0F, -1.0F, 1.0F, 1.0F},
                                     std::array{100.0F, 100.0F, 0.0F, 1.0F}, std::array{100.0F, 100.0F, 1.0F, 0.0F}}) {
    const glviz::WindowSize size = glviz::framebufferSize(w, h, sx, sy);
    EXPECT_EQ(size.width, 0);
    EXPECT_EQ(size.height, 0);
  }
}

TEST(GlvizGlObjects, EmptyWithoutWindow) {
  glviz::Buffer buffer;
  EXPECT_TRUE(buffer.empty());
  EXPECT_FALSE(buffer.create());  // no Window: no GL context
  glviz::Program program;
  EXPECT_FALSE(program.link("", "").has_value());
  EXPECT_TRUE(program.empty());
  glviz::SceneView view;
  EXPECT_FALSE(view.render({}, kSize, kSize));
}

TEST(GlvizGlObjects, MoveTransfersOwnershipAndWindowDeathMakesThemInert) {
  glviz::Buffer survivor;
  glviz::Framebuffer framebuffer;
  {
    Fixture fixture;
    auto window = glviz::Window::create(fixture.options());
    GLVIZ_REQUIRE_WINDOW(window);

    glviz::Buffer buffer;
    ASSERT_TRUE(buffer.create());
    EXPECT_FALSE(buffer.empty());
    const std::uint32_t id = buffer.id();

    glviz::Buffer moved{std::move(buffer)};
    EXPECT_TRUE(buffer.empty());  // NOLINT(bugprone-use-after-move): moved-from is empty by contract
    EXPECT_EQ(moved.id(), id);
    survivor = std::move(moved);
    EXPECT_TRUE(moved.empty());  // NOLINT(bugprone-use-after-move)

    ASSERT_TRUE(framebuffer.create());
    EXPECT_FALSE(framebuffer.empty());
    EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
  }
  // The Window is gone: the names are gone with it, and neither the destructors nor reset() touch GL.
  EXPECT_TRUE(survivor.empty());
  EXPECT_TRUE(framebuffer.empty());
  framebuffer.reset();
}

TEST(GlvizGlObjects, ProgramLinkReportsErrors) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  glviz::Program broken;
  const auto failed = broken.link("#version 140\nvoid main() { oops }\n", "#version 140\nvoid main() {}\n");
  ASSERT_FALSE(failed.has_value());
  EXPECT_NE(failed.error().message.find("vertex shader"), std::string::npos);
  EXPECT_TRUE(broken.empty());

  glviz::Program program;
  const auto linked =
      program.link("#version 140\nuniform mat4 uM;\nin vec3 aP;\nvoid main() { gl_Position = uM * vec4(aP, 1.0); }\n",
                   "#version 140\nout vec4 c;\nvoid main() { c = vec4(1.0); }\n");
  ASSERT_TRUE(linked.has_value()) << linked.error().message;
  EXPECT_GE(program.uniformLocation("uM"), 0);
  EXPECT_GE(program.attribLocation("aP"), 0);
  EXPECT_EQ(program.uniformLocation("missing"), -1);
}

TEST(GlvizSceneView, RendersKnownPointAtKnownPixel) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  const std::array<glviz::ColorVertex, 1> points{{{kNdcX, kNdcY, 0.0F, 200, 100, 50, 255}}};
  glviz::Scene scene;
  scene.points = points;
  scene.pointSize = 3.0F;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};

  gl31::glViewport(1, 2, 30, 40);
  gl31::glEnable(gl31::GL_DEPTH_TEST);
  const auto glInt = [](gl31::GLenum name) {
    gl31::GLint value = -1;
    gl31::glGetIntegerv(name, &value);
    return value;
  };
  const gl31::GLint programBefore = glInt(gl31::GL_CURRENT_PROGRAM);
  const gl31::GLint arrayBefore = glInt(gl31::GL_VERTEX_ARRAY_BINDING);
  const gl31::GLint bufferBefore = glInt(gl31::GL_ARRAY_BUFFER_BINDING);
  glviz::SceneView view;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(glInt(gl31::GL_CURRENT_PROGRAM), programBefore);
  EXPECT_EQ(glInt(gl31::GL_VERTEX_ARRAY_BINDING), arrayBefore);
  EXPECT_EQ(glInt(gl31::GL_ARRAY_BUFFER_BINDING), bufferBefore);
  EXPECT_EQ(gl31::glIsEnabled(gl31::GL_DEPTH_TEST), gl31::GL_TRUE);
  EXPECT_EQ(view.width(), kSize);
  EXPECT_EQ(view.height(), kSize);

  std::vector<std::uint8_t> image;
  ASSERT_TRUE(view.readPixels(image));
  ASSERT_EQ(image.size(), static_cast<std::size_t>(kSize) * kSize * 4);
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{200, 100, 50, 255}));
  EXPECT_EQ(pixelAt(image, 47, 17), (Rgba{200, 100, 50, 255}));  // the 3x3 point covers the neighbours
  EXPECT_EQ(pixelAt(image, 10, 10), (Rgba{0, 0, 0, 255}));
  EXPECT_EQ(pixelAt(image, 48, 20), (Rgba{0, 0, 0, 255}));
  EXPECT_EQ(pixelAt(image, 16, 48), (Rgba{0, 0, 0, 255}));  // mirrored position: row 16 is from the bottom

  // The default framebuffer is bound again and the viewport is restored.
  std::array<gl31::GLint, 4> viewport{};
  gl31::glGetIntegerv(gl31::GL_VIEWPORT, viewport.data());
  EXPECT_EQ(viewport, (std::array<gl31::GLint, 4>{1, 2, 30, 40}));
  gl31::GLint bound = -1;
  gl31::glGetIntegerv(gl31::GL_FRAMEBUFFER_BINDING, &bound);
  EXPECT_EQ(bound, 0);
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, ViewMatrixIsColumnMajorAndMovesThePoint) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  const std::array<glviz::ColorVertex, 1> points{{{0.0F, 0.0F, 0.0F, 10, 20, 30, 255}}};
  glviz::Scene scene;
  scene.points = points;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};
  scene.view.m[12] = kNdcX;  // translation sits in the last column
  scene.view.m[13] = kNdcY;

  glviz::SceneView view;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  std::vector<std::uint8_t> image;
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{10, 20, 30, 255}));
  EXPECT_EQ(pixelAt(image, 32, 32), (Rgba{0, 0, 0, 255}));
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, DrawsLinesAndNearerPointWins) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  // A horizontal line along row 16, and two points at the same pixel: the one with smaller z is in front
  // (drawn first, so it only wins with depth testing).
  const std::array<glviz::ColorVertex, 3> lines{{{-0.9F, kNdcY, 0.5F, 0, 255, 0, 255},
                                                 {0.9F, kNdcY, 0.5F, 0, 255, 0, 255},
                                                 {0.0F, 0.0F, 0.0F, 1, 1, 1, 1}}};  // odd vertex: ignored
  const std::array<glviz::ColorVertex, 2> points{
      {{kNdcX, 0.5F, -0.2F, 0, 0, 255, 255}, {kNdcX, 0.5F, 0.2F, 255, 0, 0, 255}}};  // nearer one first
  glviz::Scene scene;
  scene.points = points;
  scene.lines = lines;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};

  glviz::SceneView view;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  std::vector<std::uint8_t> image;
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 32, 16), (Rgba{0, 255, 0, 255}));
  EXPECT_EQ(pixelAt(image, 32, 20), (Rgba{0, 0, 0, 255}));    // lines are 1 pixel wide
  EXPECT_EQ(pixelAt(image, 48, 48), (Rgba{0, 0, 255, 255}));  // y = 0.5 is row 48 from the bottom
  EXPECT_EQ(pixelAt(image, 0, 0), (Rgba{0, 0, 0, 255}));
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, PointsAreUploadedOnlyWhenTheVersionChanges) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  const std::array<glviz::ColorVertex, 1> red{{{kNdcX, kNdcY, 0.0F, 255, 0, 0, 255}}};
  const std::array<glviz::ColorVertex, 1> blue{{{kNdcX, kNdcY, 0.0F, 0, 0, 255, 255}}};
  glviz::Scene scene;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};
  scene.points = red;
  scene.pointsVersion = 1;

  glviz::SceneView view;
  std::vector<std::uint8_t> image;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(view.uploadCount(), 1U);

  // Same version: no upload, the stored points are drawn (also when the caller passes none, or other data).
  scene.points = blue;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  scene.points = {};
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(view.uploadCount(), 1U);
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{255, 0, 0, 255}));

  scene.points = blue;
  scene.pointsVersion = 2;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(view.uploadCount(), 2U);
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{0, 0, 255, 255}));

  // Version 0 is not persistent: uploaded on every call.
  scene.pointsVersion = 0;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(view.uploadCount(), 4U);
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, PointBufferDoublesAndStillRendersAfterGrowth) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  glviz::SceneView view;
  glviz::Scene scene;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};
  scene.pointSize = 1.0F;

  // `count` points far outside the view (clipped) and one visible point last.
  const auto makePoints = [](std::size_t count, std::uint8_t green) {
    std::vector<glviz::ColorVertex> points(count, glviz::ColorVertex{5.0F, 5.0F, 0.0F, 1, 1, 1, 255});
    if (!points.empty()) {
      points.back() = {kNdcX, kNdcY, 0.0F, 0, green, 0, 255};
    }
    return points;
  };

  std::vector<std::uint8_t> image;
  std::size_t previous = 0;
  std::uint64_t version = 0;
  for (const std::size_t count : {std::size_t{10}, std::size_t{1000}, std::size_t{1025}, std::size_t{5000}}) {
    const auto points = makePoints(count, 200);
    scene.points = points;
    scene.pointsVersion = ++version;
    ASSERT_TRUE(view.render(scene, kSize, kSize));
    EXPECT_GE(view.pointCapacity(), count);
    EXPECT_GE(view.pointCapacity(), previous);  // never shrinks
    EXPECT_EQ(view.pointCapacity() & (view.pointCapacity() - 1), 0U) << "a power of two (doubling)";
    previous = view.pointCapacity();
    ASSERT_TRUE(view.readPixels(image));
    EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{0, 200, 0, 255})) << count << " points";
  }
  EXPECT_EQ(view.pointCapacity(), 8192U);

  // A smaller upload keeps the capacity.
  const auto few = makePoints(3, 100);
  scene.points = few;
  scene.pointsVersion = ++version;
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  EXPECT_EQ(view.pointCapacity(), 8192U);
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{0, 100, 0, 255}));
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

// Prints (and only loosely bounds, llvmpipe and Debug builds check GL errors) the CPU time of 50k points per frame with
// a re-upload every frame versus the persistent buffer (same version).
TEST(GlvizSceneView, Prints50kPointTimings) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  std::vector<glviz::ColorVertex> points(50000);
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto t = static_cast<float>(i) / static_cast<float>(points.size());
    points[i] = {2.0F * t - 1.0F, std::sin(40.0F * t) * 0.8F, 0.0F, 200, 200, 200, 255};
  }
  glviz::Scene scene;
  scene.points = points;
  glviz::SceneView view;
  constexpr int kFrames = 50;
  const auto run = [&](bool bumpVersion) {
    std::uint64_t version = 1;
    ASSERT_TRUE(view.render(scene, 512, 512));  // warm up (resources, first upload)
    const auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < kFrames; ++i) {
      if (bumpVersion) scene.pointsVersion = ++version;
      ASSERT_TRUE(view.render(scene, 512, 512));
    }
    const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
    std::vector<std::uint8_t> image;
    ASSERT_TRUE(view.readPixels(image));  // forces the GPU work to finish
    const double perFrame = elapsed.count() / kFrames;
    std::cout << "50k points, " << (bumpVersion ? "upload every frame" : "persistent buffer") << ": " << perFrame
              << " ms/frame (render call, CPU)\n";
    EXPECT_LT(perFrame, 250.0) << "generous bound: even software GL renders 50k points far faster than this";
  };
  scene.pointsVersion = 1;
  run(false);
  run(true);
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, ResizesAndShowsInAPanel) {
  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);

  glviz::SceneView view;
  const std::array<glviz::ColorVertex, 1> points{{{0.0F, 0.0F, 0.0F}}};
  glviz::Scene scene;
  scene.points = points;
  ASSERT_TRUE(view.render(scene, 32, 16));
  ASSERT_TRUE(view.render(scene, 48, 40));
  EXPECT_EQ(view.width(), 48);
  EXPECT_EQ(view.height(), 40);
  EXPECT_FALSE(view.render(scene, 0, 10));

  float aspect = 0.0F;
  for (int frame = 0; frame < 2; ++frame) {  // the second frame has the panel's real size
    ASSERT_TRUE(window->beginFrame());
    const glviz::PanelInfo info = view.draw("Map", scene, [&aspect](float a) {
      aspect = a;
      return glviz::Mat4{};
    });
    window->endFrame();
    if (frame == 1) {
      EXPECT_TRUE(info.drawn);
      EXPECT_GT(info.size.x, 0.0F);
      EXPECT_GT(aspect, 0.0F);
      EXPECT_NE(view.textureId(), ImTextureID{0});
    }
  }
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

TEST(GlvizSceneView, OutlivesItsWindowAndRebuildsForTheNextOne) {
  glviz::SceneView view;
  const std::array<glviz::ColorVertex, 1> points{{{kNdcX, kNdcY, 0.0F, 9, 8, 7, 255}}};
  glviz::Scene scene;
  scene.points = points;
  scene.background = {0.0F, 0.0F, 0.0F, 1.0F};
  {
    Fixture fixture;
    auto window = glviz::Window::create(fixture.options());
    GLVIZ_REQUIRE_WINDOW(window);
    ASSERT_TRUE(view.render(scene, kSize, kSize));
  }
  EXPECT_FALSE(view.render(scene, kSize, kSize));  // no Window
  EXPECT_EQ(view.textureId(), ImTextureID{0});

  Fixture fixture;
  auto window = glviz::Window::create(fixture.options());
  GLVIZ_REQUIRE_WINDOW(window);
  ASSERT_TRUE(view.render(scene, kSize, kSize));
  std::vector<std::uint8_t> image;
  ASSERT_TRUE(view.readPixels(image));
  EXPECT_EQ(pixelAt(image, 48, 16), (Rgba{9, 8, 7, 255}));
  EXPECT_TRUE(fixture.messages.empty()) << fixture.messages.front();
}

}  // namespace
