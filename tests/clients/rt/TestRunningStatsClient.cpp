#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>
#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/rt/RunningStatsClient.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <cmath>
#include <limits>
#include <vector>

namespace {

using fluid::FluidTensorView;
using fluid::client::FluidContext;
using fluid::client::RunningStatsClient;

using Frame = std::vector<double>;

FluidTensorView<double, 1> view(Frame& v)
{
  return {v.data(), 0, static_cast<fluid::index>(v.size())};
}

// Drives the client the way hosts do: one list in, then the mean and the
// standard deviation lists out, each as long as the list that came in
class RunningStatsHarness
{
public:
  explicit RunningStatsHarness(fluid::index history)
      : mParams{RunningStatsClient::getParameterDescriptors(),
                fluid::FluidDefaultAllocator()},
        mClient{mParams, FluidContext()}
  {
    mParams.keepConstrained(true); // as hosts do
    setHistory(history);
  }

  RunningStatsHarness(const RunningStatsHarness&) = delete;
  RunningStatsHarness& operator=(const RunningStatsHarness&) = delete;

  void setHistory(fluid::index history)
  {
    mParams.template set<0>(std::move(history), nullptr);
  }

  void clear() { mClient.template invoke<0>(mClient); }

  // returns {mean, standard deviation}
  std::pair<Frame, Frame> process(Frame input)
  {
    Frame mean(input.size()), sd(input.size());
    std::vector<FluidTensorView<double, 1>> ins{view(input)};
    std::vector<FluidTensorView<double, 1>> outs{view(mean), view(sd)};
    mClient.process(ins, outs, mContext);
    return {mean, sd};
  }

  const RunningStatsClient& client() const { return mClient; }

private:
  RunningStatsClient::ParamSetType mParams;
  RunningStatsClient               mClient;
  FluidContext                     mContext;
};

// straightforward two-pass statistics, to check the running ones against
std::pair<double, double> meanAndSampleSD(const std::vector<double>& x)
{
  double mean = 0;
  for (double v : x) mean += v;
  mean /= static_cast<double>(x.size());
  if (x.size() < 2) return {mean, 0};
  double sumSq = 0;
  for (double v : x) sumSq += (v - mean) * (v - mean);
  return {mean, std::sqrt(sumSq / static_cast<double>(x.size() - 1))};
}

} // namespace

TEST_CASE("RunningStats has one control input, and two outputs that follow "
          "its size",
          "[RunningStats]")
{
  RunningStatsHarness stats(2);
  CHECK(stats.client().controlChannelsIn() == 1);
  CHECK(stats.client().controlChannelsOut().count == 2);
  CHECK(stats.client().controlChannelsOut().size == -1);
  CHECK(fluid::client::isControlOutFollowsIn<RunningStatsClient::Client>);
}

TEST_CASE("RunningStats gives the mean and sample standard deviation of each "
          "element over the last history frames",
          "[RunningStats]")
{
  RunningStatsHarness stats(3);

  stats.process({1, 10});
  stats.process({2, 0});
  auto [mean, sd] = stats.process({3, 10}); // window {1,2,3} and {10,0,10}

  CHECK(mean[0] == Catch::Approx(2));
  CHECK(sd[0] == Catch::Approx(1));
  CHECK(mean[1] == Catch::Approx(20.0 / 3));
  CHECK(sd[1] == Catch::Approx(std::sqrt(100.0 / 3)));

  std::tie(mean, sd) = stats.process({5, 0}); // oldest frame drops out
  CHECK(mean[0] == Catch::Approx(10.0 / 3));  // {2,3,5}
  CHECK(sd[0] == Catch::Approx(std::sqrt(7.0 / 3)));
  CHECK(mean[1] == Catch::Approx(10.0 / 3)); // {0,10,0}
  CHECK(sd[1] == Catch::Approx(std::sqrt(100.0 / 3)));
}

TEST_CASE("RunningStats matches a direct computation over a long stream",
          "[RunningStats]")
{
  fluid::index        history = GENERATE(2, 5, 16);
  RunningStatsHarness stats(history);

  std::vector<Frame> received;
  for (int t = 0; t < 200; ++t)
  {
    // a few different shapes, with negative values and varying spread
    Frame in{std::sin(t * 0.3) * 4, (t % 7) - 3.0, t * 0.25,
             (t % 2) ? -100.0 : 100.0};
    received.push_back(in);
    auto [mean, sd] = stats.process(in);

    auto first = received.size() > static_cast<size_t>(history)
                     ? received.end() - history
                     : received.begin();
    for (size_t i = 0; i < in.size(); ++i)
    {
      std::vector<double> window;
      for (auto f = first; f != received.end(); ++f) window.push_back((*f)[i]);
      auto [expectedMean, expectedSD] = meanAndSampleSD(window);
      INFO("frame " << t << ", element " << i);
      CHECK(mean[i] == Catch::Approx(expectedMean).margin(1e-9));
      CHECK(sd[i] == Catch::Approx(expectedSD).margin(1e-6));
    }
  }
}

TEST_CASE("RunningStats uses the frames received so far until history is "
          "full",
          "[RunningStats]")
{
  RunningStatsHarness stats(4);

  auto [mean, sd] = stats.process({6});
  CHECK(mean[0] == Catch::Approx(6));
  CHECK(sd[0] == 0);

  std::tie(mean, sd) = stats.process({8});
  CHECK(mean[0] == Catch::Approx(7));
  CHECK(sd[0] == Catch::Approx(std::sqrt(2.0)));
}

TEST_CASE("RunningStats starts again when the input size changes",
          "[RunningStats]")
{
  RunningStatsHarness stats(3);
  stats.process({1, 2, 3});
  stats.process({4, 5, 6});

  auto [mean, sd] = stats.process({10, 20});
  REQUIRE(mean.size() == 2);
  CHECK(mean[0] == Catch::Approx(10));
  CHECK(mean[1] == Catch::Approx(20));
  CHECK(sd[0] == 0);
  CHECK(sd[1] == 0);
}

TEST_CASE("RunningStats starts again when history changes", "[RunningStats]")
{
  RunningStatsHarness stats(3);
  stats.process({1});
  stats.process({2});

  stats.setHistory(5);
  auto [mean, sd] = stats.process({9});
  CHECK(mean[0] == Catch::Approx(9));
  CHECK(sd[0] == 0);
}

TEST_CASE("RunningStats starts again after clear", "[RunningStats]")
{
  RunningStatsHarness stats(3);
  stats.process({1});
  stats.process({2});

  stats.clear();
  auto [mean, sd] = stats.process({9});
  CHECK(mean[0] == Catch::Approx(9));
  CHECK(sd[0] == 0);
}

TEST_CASE("RunningStats counts NaN input elements as zero", "[RunningStats]")
{
  RunningStatsHarness stats(2);
  stats.process({4});
  auto [mean, sd] = stats.process({std::numeric_limits<double>::quiet_NaN()});
  CHECK(mean[0] == Catch::Approx(2)); // {4, 0}
  CHECK(sd[0] == Catch::Approx(std::sqrt(8.0)));
}
