# orb_slam2_bow: bag-of-words vocabulary (ORBvoc.txt text + binary loader, transform, L1 score). Uses features for the
# Hamming distance; the plain types (BowVector, FeatureVector) are in core/bow_types.hpp.
add_library(orb_slam2_bow STATIC
  vocabulary.cpp
)
add_library(orb_slam2::bow ALIAS orb_slam2_bow)
target_include_directories(orb_slam2_bow PUBLIC ${PROJECT_SOURCE_DIR}/src)
target_link_libraries(orb_slam2_bow
  PUBLIC orb_slam2::core orb_slam2::features
  PRIVATE orb_slam2::warnings
)

# vocab_convert: ORBvoc.txt -> binary (loads about 10x faster).
add_executable(vocab_convert vocab_convert.cpp)
target_link_libraries(vocab_convert PRIVATE orb_slam2::bow orb_slam2::warnings)
