// Needs a display (use xvfb-run on a headless box). Tests skip when no Window can be created, unless
// GLVIZ_REQUIRE_DISPLAY is set (see glviz_test_util.hpp).
#include "glviz_test_util.hpp"

#include <GLFW/glfw3.h>
#include <glbinding/gl31/gl.h>
#include <glviz/texture.hpp>
#include <glviz/window.hpp>
#include <gtest/gtest.h>
#include <imgui.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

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
  GLVIZ_REQUIRE_WINDOW(first);

  auto second = glviz::Window::create(testOptions());
  EXPECT_FALSE(second.has_value());

  // The failed attempt must not have torn down the live window.
  EXPECT_TRUE(first->beginFrame());
  first->endFrame();
}

TEST(GlvizWindow, CanCreateAgainAfterDestroy) {
  {
    auto first = glviz::Window::create(testOptions());
    GLVIZ_REQUIRE_WINDOW(first);
  }
  auto again = glviz::Window::create(testOptions());
  EXPECT_TRUE(again.has_value());
}

TEST(GlvizWindow, MoveKeepsWindowAliveAndBlocksCreate) {
  auto created = glviz::Window::create(testOptions());
  GLVIZ_REQUIRE_WINDOW(created);

  glviz::Window moved{std::move(*created)};
  EXPECT_EQ(created->glVersion(), "unknown");  // moved-from
  EXPECT_NE(moved.glVersion(), "unknown");
  EXPECT_FALSE(glviz::Window::create(testOptions()).has_value());
  EXPECT_TRUE(moved.beginFrame());
  moved.endFrame();

  // Move-assign into the moved-from object: must not terminate GLFW under the live window.
  *created = std::move(moved);
  // The assignment swaps: the target holds the live window, the source holds the (empty) old state.
  EXPECT_NE(created->glVersion(), "unknown");
  EXPECT_EQ(moved.glVersion(), "unknown");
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
    GLVIZ_REQUIRE_WINDOW(window);
    ASSERT_TRUE(texture.upload(view));
    EXPECT_FALSE(texture.empty());
  }
  // Window gone: the texture reads as empty, destruction must skip glDeleteTextures, and upload must fail cleanly.
  EXPECT_TRUE(texture.empty());
  EXPECT_FALSE(texture.upload(view));
  glviz::Texture moved{std::move(texture)};
  EXPECT_FALSE(moved.upload(view));

  // A new Window is a new context. A fresh context hands out the same small names again: after one frame, ImGui's
  // font texture holds the name the old texture had. The stale texture must still read as empty, and uploading to it
  // must not delete (or bind) the font texture.
  auto again = glviz::Window::create(testOptions());
  ASSERT_TRUE(again.has_value());
  ASSERT_TRUE(again->beginFrame());
  again->endFrame();
  const auto fontId = static_cast<gl31::GLuint>(ImGui::GetIO().Fonts->TexRef.GetTexID());
  ASSERT_NE(fontId, 0U);
  EXPECT_TRUE(moved.empty());
  EXPECT_EQ(moved.id(), ImTextureID{0});
  ASSERT_TRUE(moved.upload(view));
  EXPECT_FALSE(moved.empty());
  EXPECT_NE(moved.id(), static_cast<ImTextureID>(fontId));
  EXPECT_EQ(gl31::glIsTexture(fontId), gl31::GL_TRUE);
}

TEST(GlvizTextureLifetime, UploadRejectsInvalidViewsAndKeepsTexture) {
  auto window = glviz::Window::create(testOptions());
  GLVIZ_REQUIRE_WINDOW(window);

  const std::uint8_t pixels[4] = {1, 2, 3, 4};
  glviz::Texture texture;
  const std::vector<std::uint8_t> rgb(4 * 2 * 3, 7);
  const glviz::ImageView badStride{
      .data = rgb.data(), .width = 4, .height = 2, .stride = 11, .format = glviz::PixelFormat::kRgb8};
  EXPECT_FALSE(texture.upload(badStride));  // nothing uploaded yet: stays empty
  EXPECT_TRUE(texture.empty());

  ASSERT_TRUE(texture.upload({.data = pixels, .width = 2, .height = 2}));
  const ImTextureID id = texture.id();
  EXPECT_FALSE(texture.upload(badStride));
  EXPECT_FALSE(texture.upload({.data = nullptr, .width = 2, .height = 2}));
  EXPECT_FALSE(texture.upload({.data = pixels, .width = 0, .height = 2}));
  EXPECT_EQ(texture.id(), id);  // unchanged
  EXPECT_EQ(texture.width(), 2);
  EXPECT_EQ(texture.height(), 2);
}

#ifndef NDEBUG
TEST(GlvizWindowDeathTest, CallOffCreatingThreadAsserts) {
  {
    auto probe = glviz::Window::create(testOptions());
    GLVIZ_REQUIRE_WINDOW(probe);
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
  GLVIZ_REQUIRE_WINDOW(window);

  gl31::glBindTexture(static_cast<gl31::GLenum>(0xFFFF), 0);  // invalid target
  EXPECT_NE(messages.find("GL_INVALID_ENUM"), std::string::npos) << messages;
}
#endif

TEST(GlvizWindow, GlfwErrorIsLogged) {
  std::string messages;
  auto options = testOptions();
  options.log = [&messages](std::string_view message) { messages.append(message).append("\n"); };
  auto window = glviz::Window::create(std::move(options));
  GLVIZ_REQUIRE_WINDOW(window);

  glfwGetKey(glfwGetCurrentContext(), -2);  // invalid key: GLFW_INVALID_ENUM
  EXPECT_NE(messages.find("GLFW error"), std::string::npos) << messages;
}

}  // namespace
