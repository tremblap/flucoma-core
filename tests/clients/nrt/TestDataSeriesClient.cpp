#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/DataSeriesClient.hpp>
#include <ClientTestUtils.hpp>

#include <string>
#include <vector>

using fluid::client::dataseries::DataSeriesClient;
using namespace fluid::testing;

// The values of a stored series, frame by frame
static std::vector<double> stored(DataSeriesClient const& c, std::string id)
{
    auto series = c.algorithm().getSeries(id);
    return {series.begin(), series.end()};
}

TEST_CASE("DataSeriesClient updates and sets series","[DataSeriesClient]")
{
    TestClient<DataSeriesClient> t;
    auto& c = t.client;

    // with no series, there is none to update, and setting one adds it
    CHECK(c.updateSeries("a", buffer(2, 3)).message() == fluid::client::PointNotFound);
    CHECK(c.setSeries("a", buffer(2, 3)).ok());
    CHECK(c.algorithm().dims() == 2);
    CHECK(stored(c, "a") == values(2, 3));

    CHECK(c.updateSeries("a", buffer(2, 4, 100)).ok());
    CHECK(stored(c, "a") == values(2, 4, 100));
    CHECK(c.setSeries("a", buffer(2, 5, 200)).ok());
    CHECK(stored(c, "a") == values(2, 5, 200));
    CHECK(c.setSeries("b", buffer(2, 1, 300)).ok()); // a new id is added
    CHECK(stored(c, "b") == values(2, 1, 300));
}

TEST_CASE("DataSeriesClient refuses series of the wrong width in updateSeries and setSeries","[DataSeriesClient]")
{
    TestClient<DataSeriesClient> t;
    auto& c = t.client;
    REQUIRE(c.addSeries("a", buffer(2, 3)).ok());

    auto chans = GENERATE(1, 3);
    CAPTURE(chans);
    auto in = buffer(chans, 3, 100);

    CHECK(c.updateSeries("a", in).message() == fluid::client::WrongPointSize);
    CHECK(c.setSeries("a", in).message() == fluid::client::WrongPointSize);
    CHECK(stored(c, "a") == values(2, 3));
}

TEST_CASE("DataSeriesClient updates and sets frames from buffers at least a frame long","[DataSeriesClient]")
{
    TestClient<DataSeriesClient> t;
    auto& c = t.client;
    REQUIRE(c.addSeries("a", buffer(2, 3)).ok());

    // a frame's values come from the frames of a buffer's first channel
    CHECK(c.updateFrames("a", 1, buffer(1, 2, 100)).ok());
    CHECK(c.updateFrames("a", 2, buffer(1, 3, 200)).ok()); // its first 2 values
    CHECK(c.setFrames("a", 0, buffer(1, 4, 300)).ok());
    auto updated = std::vector<double>{300, 301, 100, 101, 200, 201};
    CHECK(stored(c, "a") == updated);

    CHECK(c.updateFrames("a", 0, buffer(1, 1, 400)).message() == fluid::client::WrongPointSize);
    CHECK(c.setFrames("a", 0, buffer(1, 1, 400)).message() == fluid::client::WrongPointSize);
    CHECK(stored(c, "a") == updated);
}

TEST_CASE("DataSeriesClient refuses query buffers it can't use in kNearest and kNearestDist","[DataSeriesClient]")
{
    TestClient<DataSeriesClient> t;
    auto& c = t.client;
    REQUIRE(c.addSeries("a", buffer(2, 3)).ok());
    REQUIRE(c.addSeries("b", buffer(2, 3, 100)).ok());

    for (auto& [query, error] : unusableSeriesQueries(2))
    {
        INFO("expecting " << error);
        CHECK(c.kNearest(query, 1).message() == error);
        CHECK(c.kNearestDist(query, 1).message() == error);
    }

    auto nearest = c.kNearest(buffer(2, 3, 100), 1);
    REQUIRE(nearest.ok());
    CHECK(nearest.value()(0) == "b");
    auto distance = c.kNearestDist(buffer(2, 3, 100), 1);
    REQUIRE(distance.ok());
    CHECK(distance.value()(0) == 0);
}
