#include "optim/global_ba.hpp"

#include "optim/local_ba.hpp"
#include "optim/pose_optimizer.hpp"

#include <cmath>
#include <cstddef>
#include <stop_token>
#include <utility>

namespace orb::optim {

LocalBaResult globalBundleAdjustment(const LocalBaProblem& problem, const PinholeStereo& cam,
                                     const GlobalBaParams& params, std::stop_token stopToken) {
  LocalBaProblem all = problem;
  for (std::size_t i = 0; i < all.keyFrames.size(); ++i) {
    all.keyFrames.at(i).fixed = (i == 0);
  }
  LocalBaParams localParams;
  localParams.iterationsRobust = params.iterations;
  localParams.iterationsFinal = params.refineInliers ? params.iterations : 0;
  localParams.chi2Stereo = params.chi2Stereo;
  localParams.chi2Mono = params.chi2Mono;
  localParams.huberDeltaStereo = std::sqrt(params.chi2Stereo);
  localParams.huberDeltaMono = std::sqrt(params.chi2Mono);
  localParams.numThreads = params.numThreads;
  localParams.sparseSchur = true;
  localParams.robustFirstRound = params.robust;
  return localBundleAdjustment(all, cam, localParams, std::move(stopToken));
}

}  // namespace orb::optim
