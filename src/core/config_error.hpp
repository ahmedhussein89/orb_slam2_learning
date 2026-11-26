#pragma once

#include <string>

namespace orb {

enum class ConfigErrorKind {
  FileNotOpen,   ///< The file does not exist or is not a readable regular file.
  ParseError,    ///< The file exists but is not valid OpenCV YAML / Kalibr YAML.
  MissingKey,    ///< A required key is absent.
  InvalidValue,  ///< A key is present but has the wrong type, shape or an out-of-range value.
};

/// Error returned by the config loaders (std::expected, no exceptions).
struct ConfigError {
  ConfigErrorKind kind = ConfigErrorKind::ParseError;
  std::string key;      ///< Offending key, empty if the error is not tied to one key.
  std::string message;  ///< Human-readable text, includes the file path and the key.
};

}  // namespace orb
