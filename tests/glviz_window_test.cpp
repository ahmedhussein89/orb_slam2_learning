// Needs a display (use xvfb-run on a headless box). Tests skip when no Window can be created.
#include <glbinding/gl31/gl.h>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace {

glviz::WindowOptions testOptions() {
  glviz::WindowOptions options;
  options.title = "glviz_window_test";
  options.width = 64;
  options.height = 64;
  options.iniFile = "";
  return options;
}

TEST(GlvizWindow, SecondCreateFailsWhileOneExists) {
  auto first = glviz::Window::create(testOptions());
  if (!first) GTEST_SKIP() << "no display: " << first.error().message;

  auto second = glviz::Window::create(testOptions());
  EXPECT_FALSE(second.has_value());

  // The failed attempt must not have torn down the live window.
  EXPECT_TRUE(first->beginFrame());
  first->endFrame();
}

TEST(GlvizWindow, CanCreateAgainAfterDestroy) {
  {
    auto first = glviz::Window::create(testOptions());
    if (!first) GTEST_SKIP() << "no display: " << first.error().message;
  }
  auto again = glviz::Window::create(testOptions());
  EXPECT_TRUE(again.has_value());
}

TEST(GlvizWindow, MoveKeepsWindowAliveAndBlocksCreate) {
  auto created = glviz::Window::create(testOptions());
  if (!created) GTEST_SKIP() << "no display: " << created.error().message;

  glviz::Window moved{std::move(*created)};
  EXPECT_FALSE(glviz::Window::create(testOptions()).has_value());
  EXPECT_TRUE(moved.beginFrame());
  moved.endFrame();

  // Move-assign into the moved-from object: must not terminate GLFW under the live window.
  *created = std::move(moved);
  EXPECT_FALSE(glviz::Window::create(testOptions()).has_value());
  EXPECT_TRUE(created->beginFrame());
  created->endFrame();
}

TEST(GlvizTextureLifetime, UploadWithoutWindowReturnsFalse) {
  const std::uint8_t pixel = 1;
  glviz::Texture texture;
  EXPECT_FALSE(texture.upload({.data = &pixel, .width = 1, .height = 1}));
}

TEST(GlvizTextureLifetime, TextureOutlivesWindow) {
  const std::uint8_t pixels[4] = {1, 2, 3, 4};
  const glviz::ImageView view{.data = pixels, .width = 2, .height = 2};
  glviz::Texture texture;
  {
    auto window = glviz::Window::create(testOptions());
    if (!window) GTEST_SKIP() << "no display: " << window.error().message;
    ASSERT_TRUE(texture.upload(view));
    EXPECT_FALSE(texture.empty());
  }
  // Window gone: destruction must skip glDeleteTextures, and upload must fail cleanly.
  EXPECT_FALSE(texture.upload(view));
  glviz::Texture moved{std::move(texture)};
  EXPECT_FALSE(moved.upload(view));

  // A new Window is a new context: the stale name is dropped, not reused.
  auto again = glviz::Window::create(testOptions());
  ASSERT_TRUE(again.has_value());
  EXPECT_TRUE(moved.upload(view));
}

#ifndef NDEBUG
TEST(GlvizWindowDeathTest, CallOffCreatingThreadAsserts) {
  {
    auto probe = glviz::Window::create(testOptions());
    if (!probe) GTEST_SKIP() << "no display: " << probe.error().message;
  }
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_DEATH(
      {
        auto window = glviz::Window::create(testOptions());
        if (!window) std::_Exit(0);
        std::thread worker([&] { window->requestClose(); });
        worker.join();
      },
      "off the creating thread");
}
#endif

#ifndef NDEBUG
TEST(GlvizWindow, ForcedGlErrorIsLogged) {
  std::string messages;
  auto options = testOptions();
  options.log = [&messages](std::string_view message) { messages.append(message).append("\n"); };
  auto window = glviz::Window::create(std::move(options));
  if (!window) GTEST_SKIP() << "no display: " << window.error().message;

  gl31::glBindTexture(static_cast<gl31::GLenum>(0xFFFF), 0);  // invalid target
  EXPECT_NE(messages.find("GL_INVALID_ENUM"), std::string::npos) << messages;
}
#endif

}  // namespace
