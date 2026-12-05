#define APPROVALS_CATCH2_V3
#include <ApprovalTests.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <flucoma/data/FluidMeta.hpp>
#include <flucoma/data/FluidDataSeries.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <catch2/catch_all.hpp>

#include <iomanip>
#include <numeric>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

using DataSeries = fluid::FluidDataSeries<std::string, double, 1>;
using fluid::FluidTensor;
using fluid::FluidTensorView;

//use a subdir for approval test results
auto directoryDisposer =
    ApprovalTests::Approvals::useApprovalsSubdirectory("approval_tests");

TEST_CASE("FluidDataSeries can be default constructed","[FluidDataSeries]")
{
    DataSeries d;
    CHECK(d.initialized() == false);
    CHECK(d.size() == 0);
    CHECK(d.dims() == 0);
    CHECK(d.getIds().size() == 0);
    CHECK(d.getData().size() == 0);
}

TEST_CASE("FluidDataSeries can be resized while empty","[FluidDataSeries]")
{
    DataSeries d;
    CHECK(d.resize(3) == true);
    CHECK(d.dims() == 3);

    FluidTensor<double, 2> a{{0, 1, 2}};
    d.addSeries("a", a);
    CHECK(d.resize(4) == false);
    CHECK(d.dims() == 3);
}

TEST_CASE("FluidDataSeries getData returns one view per series, aliasing the stored tensors","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
    FluidTensor<double, 2> b{{6, 7, 8}};

    DataSeries d(3);
    REQUIRE(d.addSeries("a", a));
    REQUIRE(d.addSeries("b", b));

    SECTION("Non-const")
    {
        auto views = d.getData();
        static_assert(std::is_same<decltype(views),
                          fluid::rt::vector<FluidTensorView<double, 2>>>::value,
                      "non-const getData() gives mutable views");

        REQUIRE(views.size() == 2);
        CHECK(views[0].data() == d.getSeries("a").data());
        CHECK(views[1].data() == d.getSeries("b").data());
        CHECK(views[0].rows() == 2);
        CHECK(views[1].rows() == 1);
        REQUIRE_THAT(views[0], Catch::Matchers::RangeEquals(a));
        REQUIRE_THAT(views[1], Catch::Matchers::RangeEquals(b));

        views[1](0, 0) = 42; // writes through to the stored series
        CHECK(d.getSeries("b")(0, 0) == 42);
    }

    SECTION("Const")
    {
        DataSeries const& cd = d;
        auto views = cd.getData();
        static_assert(std::is_same<decltype(views),
                          fluid::rt::vector<FluidTensorView<const double, 2>>>::value,
                      "const getData() gives const views");

        REQUIRE(views.size() == 2);
        CHECK(views[0].data() == cd.getSeries("a").data());
        CHECK(views[1].data() == cd.getSeries("b").data());
        REQUIRE_THAT(views[0], Catch::Matchers::RangeEquals(a));
        REQUIRE_THAT(views[1], Catch::Matchers::RangeEquals(b));
    }

    SECTION("Empty")
    {
        DataSeries empty(3);
        DataSeries const& cempty = empty;
        CHECK(empty.getData().size() == 0);
        CHECK(cempty.getData().size() == 0);
    }
}

TEST_CASE("FluidDataSeries can be constructed from ids and series","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
    FluidTensor<double, 2> b{{6, 7, 8}};
    FluidTensor<std::string, 1> ids{"a", "b"};

    SECTION("Non-converting")
    {
        fluid::rt::vector<FluidTensorView<const double, 2>> series;
        series.emplace_back(a);
        series.emplace_back(b);

        DataSeries d(ids, series);
        CHECK(d.initialized() == true);
        CHECK(d.size() == 2);
        CHECK(d.dims() == 3);
        CHECK(d.getIndex("b") == 1);
        CHECK(d.getNumFrames("a") == 2);
        CHECK(d.getNumFrames("b") == 1);
        REQUIRE_THAT(d.getIds(), Catch::Matchers::RangeEquals(ids));
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));
        REQUIRE_THAT(d.getSeries("b"), Catch::Matchers::RangeEquals(b));

        // the series are deep copies of the source tensors
        CHECK(d.getSeries("a").data() != a.data());
        a(0, 0) = 99;
        CHECK(d.getSeries("a")(0, 0) == 0);
    }

    SECTION("Converting")
    {
        FluidTensor<float, 2> fa{{0, 1, 2}, {3, 4, 5}};
        FluidTensor<float, 2> fb{{6, 7, 8}};
        fluid::rt::vector<FluidTensorView<const float, 2>> series;
        series.emplace_back(fa);
        series.emplace_back(fb);

        DataSeries d(ids, series);
        CHECK(d.size() == 2);
        CHECK(d.dims() == 3);
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));
        REQUIRE_THAT(d.getSeries("b"), Catch::Matchers::RangeEquals(b));
    }

    SECTION("Empty")
    {
        FluidTensor<std::string, 1> noIds;
        fluid::rt::vector<FluidTensorView<const double, 2>> noSeries;

        DataSeries d(noIds, noSeries);
        CHECK(d.initialized() == false);
        CHECK(d.size() == 0);
        CHECK(d.dims() == 0);
        CHECK(d.getData().size() == 0);
    }
}

TEST_CASE("FluidDataSeries can have series and frames added","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
    FluidTensor<double, 2> b{{6, 7, 8}};
    DataSeries d(3);

    SECTION("Series")
    {
        CHECK(d.addSeries("a", a) == true);
        CHECK(d.size() == 1);
        CHECK(d.initialized() == true);
        CHECK(d.addSeries("a", b) == false); // ids are unique
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));

        CHECK(d.addSeries("b", b) == true);
        CHECK(d.size() == 2);
        CHECK(d.getIndex("b") == 1);
        REQUIRE_THAT(d.getIds(),
                     Catch::Matchers::RangeEquals(std::vector<std::string>{"a", "b"}));
    }

    SECTION("Frames")
    {
        CHECK(d.addFrame("a", a.row(0)) == true); // a new id starts a series
        CHECK(d.size() == 1);
        CHECK(d.getNumFrames("a") == 1);

        CHECK(d.addFrame("a", a.row(1)) == true); // an existing id gets a frame appended
        CHECK(d.size() == 1);
        CHECK(d.getNumFrames("a") == 2);
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));
    }
}

TEST_CASE("FluidDataSeries can have frames and series retrieved","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
    DataSeries d(3);
    d.addSeries("a", a);

    SECTION("Series")
    {
        FluidTensor<double, 2> out(2, 3);
        CHECK(d.getSeries("a", out) == true);
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a));

        out.fill(-1);
        CHECK(d.getSeries("z", out) == false);
        //output should be unchanged
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(std::vector<double>(6, -1)));

        auto missing = d.getSeries("z");
        CHECK(missing.data() == nullptr);
        CHECK(missing.size() == 0);
    }

    SECTION("Frames")
    {
        FluidTensor<double, 1> out(3);
        CHECK(d.getFrame("a", 1, out) == true);
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(1)));
        CHECK(d.getFrame("a", -2, out) == true); // negative times count from the end
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(0)));

        CHECK(d.getFrame("a", 2, out) == false);
        CHECK(d.getFrame("a", -3, out) == false);
        CHECK(d.getFrame("z", 0, out) == false);
        //output should be unchanged
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(0)));

        REQUIRE_THAT(d.getFrame("a", -1), Catch::Matchers::RangeEquals(a.row(1)));
        auto missing = d.getFrame("z", 0);
        CHECK(missing.data() == nullptr);
        CHECK(missing.size() == 0);
    }
}

TEST_CASE("FluidDataSeries can have frames and series updated","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}};
    FluidTensor<double, 1> frame{9, 9, 9};
    DataSeries d(3);
    d.addSeries("a", a);

    SECTION("Frames")
    {
        CHECK(d.updateFrame("a", 0, frame) == true);
        CHECK(d.updateFrame("a", -1, frame) == true); // negative times count from the end
        REQUIRE_THAT(d.getSeries("a"),
                     Catch::Matchers::RangeEquals(std::vector<double>(6, 9)));

        CHECK(d.updateFrame("a", 2, frame) == false);
        CHECK(d.updateFrame("a", -3, frame) == false);
        CHECK(d.updateFrame("z", 0, frame) == false);
    }

    SECTION("Series")
    {
        FluidTensor<double, 2> longer{{1, 1, 1}, {2, 2, 2}, {3, 3, 3}};
        CHECK(d.updateSeries("a", longer) == true);
        CHECK(d.getNumFrames("a") == 3);
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(longer));

        FluidTensor<double, 2> shorter{{7, 7, 7}};
        CHECK(d.updateSeries("a", shorter) == true);
        CHECK(d.getNumFrames("a") == 1);
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(shorter));

        CHECK(d.updateSeries("z", shorter) == false);
    }
}

TEST_CASE("FluidDataSeries can have frames and series removed","[FluidDataSeries]")
{
    FluidTensor<double, 2> a{{0, 1, 2}, {3, 4, 5}, {6, 7, 8}};
    FluidTensor<double, 2> b{{10, 11, 12}};
    FluidTensor<double, 2> c{{20, 21, 22}, {23, 24, 25}};

    DataSeries d(3);
    d.addSeries("a", a);
    d.addSeries("b", b);
    d.addSeries("c", c);

    SECTION("Frames")
    {
        CHECK(d.removeFrame("a", 1) == true); // middle frame
        CHECK(d.getNumFrames("a") == 2);
        REQUIRE_THAT(d.getSeries("a"),
                     Catch::Matchers::RangeEquals(std::vector<double>{0, 1, 2, 6, 7, 8}));

        CHECK(d.removeFrame("a", -1) == true); // negative times count from the end
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a.row(0)));

        CHECK(d.removeFrame("a", 1) == false); // out of range
        CHECK(d.removeFrame("a", -2) == false);
        CHECK(d.removeFrame("z", 0) == false); // missing id

        CHECK(d.removeFrame("b", 0) == true); // the only frame: removes the series
        CHECK(d.size() == 2);
        CHECK(d.getIndex("b") == -1);
        CHECK(d.getIndex("c") == 1);
        REQUIRE_THAT(d.getSeries("c"), Catch::Matchers::RangeEquals(c));
    }

    SECTION("Series")
    {
        CHECK(d.removeSeries("b") == true);
        CHECK(d.removeSeries("b") == false);
        CHECK(d.size() == 2);
        CHECK(d.getIndex("a") == 0);
        CHECK(d.getIndex("c") == 1); // later series move down
        CHECK(d.getNumFrames("b") == -1);
        REQUIRE_THAT(d.getIds(),
                     Catch::Matchers::RangeEquals(std::vector<std::string>{"a", "c"}));
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));
        REQUIRE_THAT(d.getSeries("c"), Catch::Matchers::RangeEquals(c));

        FluidTensor<double, 2> out(1, 3);
        CHECK(d.getSeries("b", out) == false);
        CHECK(d.updateSeries("b", b) == false);

        CHECK(d.addSeries("b", b) == true); // a removed id can be added again
        CHECK(d.getIndex("b") == 2);
        REQUIRE_THAT(d.getSeries("b"), Catch::Matchers::RangeEquals(b));

        CHECK(d.removeSeries("a") == true);
        CHECK(d.removeSeries("c") == true);
        CHECK(d.removeSeries("b") == true);
        CHECK(d.initialized() == false);
        CHECK(d.size() == 0);
        CHECK(d.dims() == 3); // as with FluidDataSet, dims survive emptying
        CHECK(d.getIds().size() == 0);
        CHECK(d.getData().size() == 0);
    }
}

TEST_CASE("FluidDataSeries survives a round trip through JSON","[FluidDataSeries]")
{
    // lengths either side of the points where frame keys gain a digit
    auto frames = GENERATE(1, 2, 10, 11, 101);
    CAPTURE(frames);

    FluidTensor<double, 2> s(frames, 2);
    std::iota(s.begin(), s.end(), 0); // every frame differs, so order matters
    FluidTensor<double, 2> t{{-1, -2}};

    DataSeries src(2);
    src.addSeries("s", s);
    src.addSeries("t", t);

    nlohmann::json j = src;
    CHECK(fluid::check_json(j, src));
    CHECK_FALSE(fluid::check_json(nlohmann::json{{"cols", 2}}, src));

    DataSeries dst;
    j.get_to(dst);
    CHECK(dst.size() == 2);
    CHECK(dst.dims() == 2);
    CHECK(dst.getNumFrames("s") == frames);
    REQUIRE_THAT(dst.getSeries("s"), Catch::Matchers::RangeEquals(s));
    REQUIRE_THAT(dst.getSeries("t"), Catch::Matchers::RangeEquals(t));
}

// the keys of a series' frames, each padded with zeros to width digits
static std::vector<std::string> frameKeys(fluid::index frames, int width)
{
    std::vector<std::string> keys;
    for (fluid::index t = 0; t < frames; t++)
    {
        std::ostringstream key;
        key << std::setw(width) << std::setfill('0') << t;
        keys.push_back(key.str());
    }
    return keys;
}

TEST_CASE("FluidDataSeries loads frames in time order whatever their keys' padding","[FluidDataSeries]")
{
    // nlohmann::json keeps keys in lexicographic order, which isn't time order
    // for any of these
    auto keys = GENERATE(
        frameKeys(11, 1),  // as to_json padded them before it was fixed,
        frameKeys(101, 2), // one digit short for 11, 101, 1001... frames
        frameKeys(12, 1),  // not padded at all
        std::vector<std::string>({"0", "1", "002"})); // padded unevenly
    CAPTURE(keys.size(), keys.back());

    nlohmann::json j;
    j["cols"] = 1;
    for (auto const& key : keys) // each frame holds its time
        j["data"]["s"][key] = std::vector<double>{std::stod(key)};

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, DataSeries()));
    auto d = j.get<DataSeries>();

    std::vector<double> times(keys.size());
    std::iota(times.begin(), times.end(), 0);
    CHECK(d.getNumFrames("s") == fluid::asSigned(keys.size()));
    REQUIRE_THAT(d.getSeries("s"), Catch::Matchers::RangeEquals(times));
}

TEST_CASE("FluidDataSeries prints consistent summaries for approval","[FluidDataSeries]")
{
    using namespace ApprovalTests;

    SECTION("small")
    {
        FluidTensor<double, 2> zero{{0, 1, 2}, {3, 4, 5}};
        FluidTensor<double, 2> one{{6, 7, 8}};
        DataSeries d(3);
        d.addSeries("zero", zero);
        d.addSeries("one", one);

        Approvals::verify(d.print());
    }

    SECTION("bigger")
    {
        // more series, frames and columns than print() shows, to cover all
        // three ways it shortens its output
        DataSeries d(10);
        for (int i = 0; i < 10; i++)
        {
            FluidTensor<double, 2> series(10, 10);
            std::iota(series.begin(), series.end(), i * 100);
            d.addSeries(std::to_string(i), series);
        }

        Approvals::verify(d.print());
    }
}
