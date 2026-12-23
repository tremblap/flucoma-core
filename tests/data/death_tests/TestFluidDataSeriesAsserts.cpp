#undef NDEBUG

#include <catch2/catch_all.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <flucoma/data/FluidDataSeries.hpp>

#include <string>

// Each test case here must abort: they are registered with WILL_FAIL

using DataSeries = fluid::FluidDataSeries<std::string, double, 1>;
using fluid::FluidTensor;
using fluid::FluidTensorView;

TEST_CASE("FluidDataSeries addFrames with a frame of the wrong size","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 1> frame{0, 1};
  d.addFrames("a", frame);
}

TEST_CASE("FluidDataSeries constructed from different numbers of ids and series","[FluidDataSeries]"){
  FluidTensor<std::string, 1> ids{"a", "b"};
  FluidTensor<double, 2> a{{0, 1, 2}};
  fluid::rt::vector<FluidTensorView<const double, 2>> series;
  series.emplace_back(a);
  DataSeries d(ids, series);
}

TEST_CASE("FluidDataSeries constructed with a series that has no frames","[FluidDataSeries]"){
  FluidTensor<std::string, 1> ids{"a", "b"};
  FluidTensor<double, 2> a{{0, 1, 2}};
  FluidTensor<double, 2> none(0, 3);
  fluid::rt::vector<FluidTensorView<const double, 2>> series;
  series.emplace_back(a);
  series.emplace_back(none);
  DataSeries d(ids, series);
}

TEST_CASE("FluidDataSeries constructed from series of different widths","[FluidDataSeries]"){
  FluidTensor<std::string, 1> ids{"a", "b"};
  FluidTensor<double, 2> a{{0, 1, 2}};
  FluidTensor<double, 2> b{{0, 1}};
  fluid::rt::vector<FluidTensorView<const double, 2>> series;
  series.emplace_back(a);
  series.emplace_back(b);
  DataSeries d(ids, series);
}

TEST_CASE("FluidDataSeries addSeries with a series of the wrong width","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 2> a{{0, 1}};
  d.addSeries("a", a);
}

TEST_CASE("FluidDataSeries updateSeries with a series of the wrong width","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 2> a{{0, 1, 2}};
  FluidTensor<double, 2> narrower{{0, 1}};
  d.addSeries("a", a);
  d.updateSeries("a", narrower);
}

TEST_CASE("FluidDataSeries updateFrames with a frame of the wrong size","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 2> a{{0, 1, 2}};
  FluidTensor<double, 1> frame{0, 1};
  d.addSeries("a", a);
  d.updateFrames("a", 0, frame);
}

TEST_CASE("FluidDataSeries getFrames with a time past the end","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
  d.addSeries("a", a);
  DataSeries const& cd = d;
  auto frame = cd.getFrames("a", 2, 1);
  (void) frame;
}

TEST_CASE("FluidDataSeries getFrames with a time before the start","[FluidDataSeries]"){
  DataSeries d(3);
  FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
  d.addSeries("a", a);
  DataSeries const& cd = d;
  auto frame = cd.getFrames("a", -3, 1);
  (void) frame;
}
