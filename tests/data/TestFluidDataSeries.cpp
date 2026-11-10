#include <catch2/catch_all.hpp>
#include <flucoma/data/FluidDataSeries.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <string>
#include <type_traits>

namespace fluid {

using Series = FluidDataSeries<std::string, double, 1>;

TEST_CASE("FluidDataSeries: getData() on a non-const series gives one view "
          "per series, onto the stored frames",
          "[FluidDataSeries]")
{
  Series                s(2);
  FluidTensor<double, 2> a{{1, 2}, {3, 4}};
  FluidTensor<double, 2> b{{5, 6}};
  REQUIRE(s.addSeries("a", a));
  REQUIRE(s.addSeries("b", b));

  auto views = s.getData();
  REQUIRE(views.size() == 2); // used to be ill-formed, and would have been 4
  CHECK(views[0].rows() == 2);
  CHECK(views[1].rows() == 1);
  views[1](0, 1) = 60; // a view, not a copy
  CHECK(s.getSeries("b")(0, 1) == 60);

  Series const& constSeries = s;
  CHECK(constSeries.getData().size() == 2);
  Series empty(2);
  CHECK(empty.getData().empty());
}

TEST_CASE("FluidDataSeries: moving moves the frames, copying copies them",
          "[FluidDataSeries]")
{
  // the declared destructor used to suppress the move operations, so a
  // std::move silently copied every frame
  static_assert(std::is_nothrow_move_constructible_v<Series>);
  static_assert(std::is_nothrow_move_assignable_v<Series>);

  Series                 original(2);
  FluidTensor<double, 2> frames{{1, 2}, {3, 4}, {5, 6}};
  REQUIRE(original.addSeries("s", frames));
  const double* where = original.getSeries("s").data();

  Series copied(original);
  CHECK(copied.getSeries("s").data() != where); // an independent copy
  CHECK(copied.getSeries("s")(2, 1) == 6);

  Series moved(std::move(original));
  CHECK(moved.getSeries("s").data() == where); // same storage, no copy
  CHECK(moved.size() == 1);

  Series assigned;
  assigned = std::move(moved);
  CHECK(assigned.getSeries("s").data() == where);
  CHECK(assigned.dims() == 2);
}

} // namespace fluid
