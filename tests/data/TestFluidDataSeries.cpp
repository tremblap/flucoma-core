#define APPROVALS_CATCH2_V3
#include <ApprovalTests.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <flucoma/data/FluidMeta.hpp>
#include <flucoma/data/FluidDataSeries.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <catch2/catch_all.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <numeric>
#include <random>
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

    SECTION("Series without frames")
    {
        FluidTensor<double, 2> none(0, 3);
        CHECK(d.addSeries("a", none) == false); // a series needs a frame
        CHECK(d.size() == 0);
        CHECK(d.getIndex("a") == -1);

        CHECK(d.addSeries("a", a) == true); // so the id is still free
        CHECK(d.size() == 1);
    }

    SECTION("Frames")
    {
        CHECK(d.addFrames("a", a.row(0)) == true); // a new id starts a series
        CHECK(d.size() == 1);
        CHECK(d.getNumFrames("a") == 1);

        CHECK(d.addFrames("a", a.row(1)) == true); // an existing id gets a frame appended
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
        FluidTensor<double, 2> out(3, 1);
        CHECK(d.getFrames("a", 1, 1, out) == true);
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(1)));
        CHECK(d.getFrames("a", -2, 1, out) == true); // negative times count from the end
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(0)));

        CHECK(d.getFrames("a", 2, 1, out) == false);
        CHECK(d.getFrames("a", -3, 1, out) == false);
        CHECK(d.getFrames("z", 0, 1, out) == false);
        //output should be unchanged
        REQUIRE_THAT(out, Catch::Matchers::RangeEquals(a.row(0)));

        REQUIRE_THAT(d.getFrames("a", -1, 1), Catch::Matchers::RangeEquals(a.row(1)));
        auto missing = d.getFrames("z", 0, 1);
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
        CHECK(d.updateFrames("a", 0, frame) == true);
        CHECK(d.updateFrames("a", -1, frame) == true); // negative times count from the end
        REQUIRE_THAT(d.getSeries("a"),
                     Catch::Matchers::RangeEquals(std::vector<double>(6, 9)));

        CHECK(d.updateFrames("a", 2, frame) == false);
        CHECK(d.updateFrames("a", -3, frame) == false);
        CHECK(d.updateFrames("z", 0, frame) == false);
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

    SECTION("Series without frames")
    {
        FluidTensor<double, 2> none(0, 3);
        CHECK(d.updateSeries("a", none) == false); // a series needs a frame,
        CHECK(d.size() == 1);                      // so "a" keeps its own
        REQUIRE_THAT(d.getSeries("a"), Catch::Matchers::RangeEquals(a));

        CHECK(d.updateSeries("z", none) == false);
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

    DataSeries dst;
    j.get_to(dst);
    CHECK(dst.size() == 2);
    CHECK(dst.dims() == 2);
    CHECK(dst.getNumFrames("s") == frames);
    REQUIRE_THAT(dst.getSeries("s"), Catch::Matchers::RangeEquals(s));
    REQUIRE_THAT(dst.getSeries("t"), Catch::Matchers::RangeEquals(t));
}

TEST_CASE("FluidDataSeries survives a round trip through JSON when empty","[FluidDataSeries]")
{
    DataSeries src(3);
    nlohmann::json j = src;

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, src));
    auto dst = j.get<DataSeries>();
    CHECK(dst.size() == 0);
    CHECK(dst.dims() == 3);
}

TEST_CASE("FluidDataSeries reads NaN and infinities back as NaN","[FluidDataSeries]")
{
    // nlohmann::json writes them as null: from_json read a frame holding one
    // as the previous frame's values
    constexpr double nan = std::numeric_limits<double>::quiet_NaN();
    constexpr double inf = std::numeric_limits<double>::infinity();
    FluidTensor<double, 2> s{{1, 2}, {nan, inf}, {-inf, 3}};
    DataSeries src(2);
    src.addSeries("s", s);

    // through text, as DataClient's write() and read() go
    auto j = nlohmann::json::parse(nlohmann::json(src).dump());
    REQUIRE(fluid::check_json(j, DataSeries()));
    auto dst = j.get<DataSeries>();

    REQUIRE(dst.getNumFrames("s") == 3);
    auto frames = dst.getSeries("s");
    CHECK(frames(0, 0) == 1);
    CHECK(frames(0, 1) == 2);
    CHECK(std::isnan(frames(1, 0)));
    CHECK(std::isnan(frames(1, 1)));
    CHECK(std::isnan(frames(2, 0)));
    CHECK(frames(2, 1) == 3);
}

TEST_CASE("FluidDataSeries loads JSON without \"data\" as empty","[FluidDataSeries]")
{
    // as to_json wrote a DataSeries with no series before it always wrote "data"
    nlohmann::json j{{"cols", 3}};

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, DataSeries()));
    auto d = j.get<DataSeries>();
    CHECK(d.size() == 0);
    CHECK(d.dims() == 3);
}

TEST_CASE("FluidDataSeries refuses JSON without numeric \"cols\" or with \"data\" that isn't an object","[FluidDataSeries]")
{
    using json = nlohmann::json;
    auto j = GENERATE(json{{"data", json::object()}},
                      json{{"cols", "3"}, {"data", json::object()}},
                      json{{"cols", 3}, {"data", json::array()}},
                      json{{"cols", 3}, {"data", nullptr}},
                      json::array(), json(3));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSeries()));
}

TEST_CASE("FluidDataSeries refuses JSON without series whose \"cols\" isn't a whole number from 0 to 16777216","[FluidDataSeries]")
{
    using json = nlohmann::json;
    // negative, fractional, past 2^24, past what an index holds: as signed,
    // unsigned and floating-point JSON numbers
    auto cols = GENERATE(json(-1), json(-0.5), json(3.5), json((1 << 24) + 1),
                         json::parse("16777217"), json(1e300),
                         json(std::numeric_limits<std::uint64_t>::max()));
    auto withData = GENERATE(false, true);
    json j{{"cols", cols}};
    if (withData) j["data"] = json::object();
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSeries()));
}

TEST_CASE("FluidDataSeries loads JSON without series whose \"cols\" is a whole number from 0 to 16777216","[FluidDataSeries]")
{
    using json = nlohmann::json;
    auto cols = GENERATE(json(0), json(3.0), json::parse("16777216"));
    auto withData = GENERATE(false, true);
    json j{{"cols", cols}};
    if (withData) j["data"] = json::object();
    CAPTURE(j.dump());

    // as DataClient::read() and load() do
    REQUIRE(fluid::check_json(j, DataSeries()));
    auto d = j.get<DataSeries>();
    CHECK(d.size() == 0);
    CHECK(d.dims() == cols.get<fluid::index>());
}

TEST_CASE("FluidDataSeries JSON with series may be wider than 16777216","[FluidDataSeries]")
{
    // as a set made from buffers of more than 2^24 channels is written: its
    // frames hold the values "cols" says, so the file itself holds them. With
    // the largest "cols" of a set without series lowered to 2, a set of
    // 3-value frames passes, and sets of width 3 without series still don't.
    using json = nlohmann::json;
    auto withSeries = json::parse(R"({"cols":3,"data":{"s":{"0":[1,2,3]}}})");
    CHECK(fluid::impl::checkDataJSON(withSeries, 2));
    CHECK_FALSE(fluid::impl::checkDataJSON(json::parse(R"({"cols":3,"data":{}})"), 2));
    CHECK_FALSE(fluid::impl::checkDataJSON(json::parse(R"({"cols":3})"), 2));
    CHECK(fluid::impl::checkDataJSON(json::parse(R"({"cols":2,"data":{}})"), 2));

    // its "cols" is still a whole number an index holds
    auto cols = GENERATE(json(-1), json(3.5), json(1e300),
                         json(std::numeric_limits<std::uint64_t>::max()));
    withSeries["cols"] = cols;
    CAPTURE(withSeries.dump());
    CHECK_FALSE(fluid::impl::checkDataJSON(withSeries, 2));
}

TEST_CASE("FluidDataSeries refuses JSON with a frame that isn't \"cols\" values","[FluidDataSeries]")
{
    // a frame is an array of "cols" numbers (or nulls, for NaN), as to_json
    // writes it: from_json read any other short, or not at all, leaving it
    // the previous frame's values (here frame 0's)
    using json = nlohmann::json;
    auto frame = GENERATE(as<std::string>{}, "[1]", "[]", "[1,2,3]",
                          R"(["a","b"])", R"([1,"b"])", "null", "true",
                          R"({"k":1})", "5", "[[1,2]]");
    json j{{"cols", 2}};
    j["data"]["s"]["0"] = {1, 2};
    j["data"]["s"]["1"] = json::parse(frame);
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSeries()));
}

TEST_CASE("FluidDataSeries takes null for NaN in frames of floating-point values only","[FluidDataSeries]")
{
    // as nlohmann::json writes NaN in an array; a bare null, which from_json
    // reads as no value, isn't a frame
    using Ints = fluid::FluidDataSeries<std::string, int, 1>;
    using json = nlohmann::json;
    auto j = json::parse(R"({"cols":2,"data":{"s":{"0":[1,null]}}})");
    CHECK(fluid::check_json(j, DataSeries()));
    CHECK_FALSE(fluid::check_json(j, Ints()));
    CHECK(fluid::check_json(json::parse(R"({"cols":1,"data":{"s":{"0":[null]}}})"),
                            DataSeries()));
    CHECK_FALSE(fluid::check_json(
        json::parse(R"({"cols":1,"data":{"s":{"0":null}}})"), DataSeries()));
}

TEST_CASE("FluidDataSeries refuses JSON with a series that isn't an object of frames","[FluidDataSeries]")
{
    // a series is an object of one or more frames, as to_json writes it:
    // from_json dropped one of none, and read any other as frames it isn't
    using json = nlohmann::json;
    auto series = GENERATE(as<std::string>{}, "{}", "5", "[[1,2]]", "null",
                           R"("s")");
    json j{{"cols", 2}};
    j["data"]["s"]["0"] = {1, 2};
    j["data"]["t"] = json::parse(series);
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::check_json(j, DataSeries()));
}

TEST_CASE("FluidDataSeries loads JSON with frames of \"cols\" values (or for one value the value itself)","[FluidDataSeries]")
{
    using json = nlohmann::json;

    // as DataClient::read() and load() do
    SECTION("numbers")
    {
        auto j = json::parse(R"({"cols":1,"data":{"s":{"0":5,"1":[6]}}})");
        REQUIRE(fluid::check_json(j, DataSeries()));
        auto d = j.get<DataSeries>();
        REQUIRE_THAT(d.getSeries("s"),
                     Catch::Matchers::RangeEquals(std::vector<double>{5, 6}));
    }

    SECTION("no values")
    {
        auto j = json::parse(R"({"cols":0,"data":{"s":{"0":[],"1":[]}}})");
        REQUIRE(fluid::check_json(j, DataSeries()));
        auto d = j.get<DataSeries>();
        CHECK(d.size() == 1);
        CHECK(d.getNumFrames("s") == 2);
    }
}

TEST_CASE("FluidDataSeries refuses JSON with a frame given as an object (and from_json doesn't throw on it)","[FluidDataSeries]")
{
    // check_json refuses such a file, but from_json, called directly, mustn't
    // throw on it, whatever the width
    auto cols = GENERATE(0, 1, 2);
    CAPTURE(cols);
    const std::vector<double> sevens(static_cast<std::size_t>(cols), 7);
    nlohmann::json j{{"cols", cols}};
    j["data"]["s"]["0"] = sevens;
    j["data"]["t"]["0"] = {{"k", 1}};

    CHECK_FALSE(fluid::check_json(j, DataSeries()));
    DataSeries d;
    REQUIRE_NOTHROW(j.get_to(d));
    REQUIRE_THAT(d.getSeries("s"), Catch::Matchers::RangeEquals(sevens));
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

TEST_CASE("FluidDataSeries agrees with a model of it through random edits","[FluidDataSeries]")
{
    // Makes the same random edits to a FluidDataSeries and to a model of it
    // (the ids in the order they were added, and each one's frames), checks
    // that they agree after every edit, and that the series survives a round
    // trip through JSON every 100 edits. Ids come from a small pool, so edits
    // often find an existing series; times go one past either end; and every
    // frame holds different values, so a misplaced frame shows. To repeat a
    // failing run, pass the seed it printed to --rng-seed.
    using Frame = std::vector<double>;
    constexpr fluid::index cols = 2;
    const std::vector<std::string> pool{"a", "b", "c", "d", "e", "f"};

    std::mt19937 rng(Catch::getSeed());
    auto uniform = [&rng](fluid::index lo, fluid::index hi) {
        return std::uniform_int_distribution<fluid::index>(lo, hi)(rng);
    };

    double next = 0;
    auto newFrame = [&next, cols] {
        Frame frame(fluid::asUnsigned(cols));
        for (auto& x : frame) x = next++;
        return frame;
    };
    auto newSeries = [&] { // sometimes without frames, which is refused
        std::vector<Frame> frames(fluid::asUnsigned(uniform(0, 12)));
        for (auto& frame : frames) frame = newFrame();
        return frames;
    };
    auto tensor = [cols](std::vector<Frame> const& frames) {
        FluidTensor<double, 2> result(fluid::asSigned(frames.size()), cols);
        for (fluid::index f = 0; f < result.rows(); f++)
        {
            auto row = result.row(f);
            auto const& frame = frames[fluid::asUnsigned(f)];
            std::copy(frame.begin(), frame.end(), row.begin());
        }
        return result;
    };
    auto flat = [](std::vector<Frame> const& frames) {
        Frame values;
        for (auto const& frame : frames)
            values.insert(values.end(), frame.begin(), frame.end());
        return values;
    };

    DataSeries d(cols);
    std::vector<std::string> ids;           // the model: the ids, in the order
    std::vector<std::vector<Frame>> series; // they were added, and their frames

    const char* edits[] = {"addFrames",     "addSeries",   "updateFrames",
                           "updateSeries", "removeFrames", "removeSeries",
                           "getFrames"};

    for (int step = 0; step < 1000; step++)
    {
        auto const& id =
            pool[fluid::asUnsigned(uniform(0, fluid::asSigned(pool.size()) - 1))];
        auto i = static_cast<std::size_t>(
            std::find(ids.begin(), ids.end(), id) - ids.begin());
        bool exists = i < ids.size();
        fluid::index frames = exists ? fluid::asSigned(series[i].size()) : 0;
        fluid::index time = uniform(-frames - 1, frames); // one past either end
        // the frame that time picks (counting from the end if it's negative)
        fluid::index t = time < -frames || time >= frames ? -1
                         : time < 0                        ? time + frames
                                                           : time;
        auto edit = uniform(0, 6);
        INFO("edit " << step << ": " << edits[edit] << " of " << id << " ("
                     << frames << " frames) at time " << time);

        switch (edit)
        {
        case 0: {
            auto frame = newFrame();
            auto in = tensor({frame});
            REQUIRE(d.addFrames(id, in.row(0)));
            if (exists) series[i].push_back(frame);
            else
            {
                ids.push_back(id);
                series.push_back({frame});
            }
            break;
        }
        case 1: {
            auto added = newSeries();
            auto in = tensor(added);
            CAPTURE(added.size());
            bool ok = !exists && !added.empty();
            REQUIRE(d.addSeries(id, in) == ok);
            if (ok)
            {
                ids.push_back(id);
                series.push_back(added);
            }
            break;
        }
        case 2: {
            auto frame = newFrame();
            auto in = tensor({frame});
            REQUIRE(d.updateFrames(id, time, in.row(0)) == (t >= 0));
            if (t >= 0) series[i][fluid::asUnsigned(t)] = frame;
            break;
        }
        case 3: {
            auto updated = newSeries();
            auto in = tensor(updated);
            CAPTURE(updated.size());
            bool ok = exists && !updated.empty();
            REQUIRE(d.updateSeries(id, in) == ok);
            if (ok) series[i] = updated;
            break;
        }
        case 4: {
            REQUIRE(d.removeFrame(id, time) == (t >= 0));
            if (t >= 0)
            {
                series[i].erase(series[i].begin() + t);
                if (series[i].empty()) // its last frame: the series goes too
                {
                    ids.erase(ids.begin() + fluid::asSigned(i));
                    series.erase(series.begin() + fluid::asSigned(i));
                }
            }
            break;
        }
        case 5: {
            REQUIRE(d.removeSeries(id) == exists);
            if (exists)
            {
                ids.erase(ids.begin() + fluid::asSigned(i));
                series.erase(series.begin() + fluid::asSigned(i));
            }
            break;
        }
        default: {
            FluidTensor<double, 2> out(cols, 1);
            out.fill(-1);
            REQUIRE(d.getFrames(id, time, 1, out) == (t >= 0));
            REQUIRE_THAT(out, Catch::Matchers::RangeEquals(
                                  t >= 0 ? series[i][fluid::asUnsigned(t)]
                                         : Frame(fluid::asUnsigned(cols), -1)));
            if (t >= 0)
                REQUIRE_THAT(d.getFrames(id, time, 1),
                             Catch::Matchers::RangeEquals(
                                 series[i][fluid::asUnsigned(t)]));
        }
        }

        // the series holds what the model does, in the same order
        std::vector<std::string> heldIds;
        std::vector<std::vector<Frame>> heldSeries;
        for (auto const& heldId : d.getIds())
        {
            heldIds.push_back(heldId);
            auto held = d.getSeries(heldId);
            std::vector<Frame> heldFrames;
            for (fluid::index f = 0; f < held.rows(); f++)
            {
                auto row = held.row(f);
                heldFrames.emplace_back(row.begin(), row.end());
            }
            heldSeries.push_back(heldFrames);
        }
        REQUIRE(heldIds == ids);
        REQUIRE(heldSeries == series);

        // its index agrees, for every id it holds or doesn't
        std::vector<fluid::index> heldIndices, heldCounts, indices, counts;
        for (auto const& poolId : pool)
        {
            auto at = std::find(ids.begin(), ids.end(), poolId);
            bool held = at != ids.end();
            heldIndices.push_back(d.getIndex(poolId));
            heldCounts.push_back(d.getNumFrames(poolId));
            indices.push_back(held ? at - ids.begin() : -1);
            counts.push_back(
                held ? fluid::asSigned(
                           series[static_cast<std::size_t>(at - ids.begin())].size())
                     : -1);
        }
        REQUIRE(heldIndices == indices);
        REQUIRE(heldCounts == counts);

        // and getData() gives a view of each series, in the same order
        std::vector<const double*> viewed, stored;
        for (auto const& view : d.getData()) viewed.push_back(view.data());
        for (auto const& heldId : ids) stored.push_back(d.getSeries(heldId).data());
        REQUIRE(viewed == stored);

        if (step % 100 == 99)
        {
            nlohmann::json j = d;
            REQUIRE(fluid::check_json(j, d));
            auto loaded = j.get<DataSeries>();
            REQUIRE(loaded.size() == d.size());
            for (std::size_t k = 0; k < ids.size(); k++)
                REQUIRE_THAT(loaded.getSeries(ids[k]),
                             Catch::Matchers::RangeEquals(flat(series[k])));
        }
    }
}
