#include <catch2/catch_all.hpp>
#include <flucoma/clients/common/MemoryBufferAdaptor.hpp>
#include <flucoma/clients/nrt/DataSeriesClient.hpp>

#include <memory>
#include <numeric>
#include <string>
#include <vector>

using fluid::client::MemoryBufferAdaptor;
using fluid::client::dataseries::DataSeriesClient;

// A DataSeriesClient, with the parameters it keeps a reference to
struct TestClient
{
    fluid::client::ParameterSet<DataSeriesClient::ParamDescType> params{
        DataSeriesClient::getParameterDescriptors(),
        fluid::FluidDefaultAllocator()};
    fluid::client::FluidContext context;
    DataSeriesClient            client{params, context};
};

// A buffer of chans channels and frames frames, holding first, first + 1...
// frame by frame
static std::shared_ptr<MemoryBufferAdaptor>
buffer(fluid::index chans, fluid::index frames, float first = 0)
{
    auto result = std::make_shared<MemoryBufferAdaptor>(chans, frames, 44100.0);
    auto samples = result->allFrames(); // a row per channel
    for (fluid::index f = 0; f < frames; f++)
        for (fluid::index c = 0; c < chans; c++)
            samples(c, f) = first + static_cast<float>(f * chans + c);
    return result;
}

// The values of such a buffer, frame by frame, as a series holds them
static std::vector<double> values(fluid::index chans, fluid::index frames,
                                  double first = 0)
{
    std::vector<double> result(fluid::asUnsigned(chans * frames));
    std::iota(result.begin(), result.end(), first);
    return result;
}

// The values of a stored series, frame by frame
static std::vector<double> stored(DataSeriesClient const& c, std::string id)
{
    auto series = c.algorithm().getSeries(id);
    return {series.begin(), series.end()};
}

TEST_CASE("DataSeriesClient updates and sets series","[DataSeriesClient]")
{
    TestClient t;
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
    TestClient t;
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
    TestClient t;
    auto& c = t.client;
    REQUIRE(c.addSeries("a", buffer(2, 3)).ok());

    // a frame's values come from the frames of a buffer's first channel
    CHECK(c.updateFrame("a", 1, buffer(1, 2, 100)).ok());
    CHECK(c.updateFrame("a", 2, buffer(1, 3, 200)).ok()); // its first 2 values
    CHECK(c.setFrame("a", 0, buffer(1, 4, 300)).ok());
    auto updated = std::vector<double>{300, 301, 100, 101, 200, 201};
    CHECK(stored(c, "a") == updated);

    CHECK(c.updateFrame("a", 0, buffer(1, 1, 400)).message() == fluid::client::WrongPointSize);
    CHECK(c.setFrame("a", 0, buffer(1, 1, 400)).message() == fluid::client::WrongPointSize);
    CHECK(stored(c, "a") == updated);
}
