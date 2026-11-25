#include "core/version.hpp"

#include <gtest/gtest.h>

TEST(Core, VersionIsSet) { EXPECT_FALSE(orb::version().empty()); }
