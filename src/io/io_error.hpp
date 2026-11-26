#pragma once

#include <string>

namespace orb {

/// Category of an I/O failure. The human-readable details are in IoError::message.
enum class IoErrc {
  NotFound,    ///< A required file or directory does not exist.
  OpenFailed,  ///< A file exists (or should be created) but cannot be opened or written.
  Malformed,   ///< File content does not follow the expected format.
  Unmatched,   ///< Left/right timestamps do not pair up.
  ImageRead,   ///< An image file cannot be decoded.
};

/// Error type used by every `std::expected` in the io module. No exceptions are thrown for I/O failures.
struct IoError {
  IoErrc code;
  std::string message;
};

}  // namespace orb
