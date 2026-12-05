#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/DTWClassifierClient.hpp>
#include <flucoma/clients/nrt/DTWRegressorClient.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <ClientTestUtils.hpp>

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

using fluid::FluidTensor;
using fluid::client::dtwclassifier::DTWClassifierClient;
using fluid::client::dtwclassifier::DTWRegressorClient;
using namespace fluid::testing;

using Series = fluid::FluidDataSeries<std::string, double, 1>;
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;
using DataSet = fluid::FluidDataSet<std::string, double, 1>;

static const std::vector<std::string> ids{"a", "b", "c"};

// Series a, b and c, of 3 frames of 2 values, as buffer(2, 3, 0),
// buffer(2, 3, 100) and buffer(2, 3, 200) hold them
static Series threeSeries()
{
    Series series(2);
    FluidTensor<double, 2> frames(3, 2);
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        auto v = values(2, 3, 100.0 * static_cast<double>(i));
        std::copy(v.begin(), v.end(), frames.begin());
        series.addSeries(ids[i], frames);
    }
    return series;
}

// A trained classifier's JSON: a, b and c labelled x, y and z
static nlohmann::json classifierJSON()
{
    LabelSet labels(1);
    FluidTensor<std::string, 1> label(1);
    const std::vector<std::string> names{"x", "y", "z"};
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        label(0) = names[i];
        labels.add(ids[i], label);
    }
    nlohmann::json j;
    j["series"] = threeSeries();
    j["labels"] = labels;
    return j;
}

// A trained regressor's JSON: a, b and c mapped to {1, 10}, {2, 20}, {3, 30}
static nlohmann::json regressorJSON()
{
    DataSet mappings(2);
    FluidTensor<double, 1> mapping(2);
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        mapping(0) = static_cast<double>(i + 1);
        mapping(1) = 10.0 * static_cast<double>(i + 1);
        mappings.add(ids[i], mapping);
    }
    nlohmann::json j;
    j["series"] = threeSeries();
    j["mappings"] = mappings;
    return j;
}

// A trained classifier's JSON: a series "only", of a frame {0, 1}, labelled w
static nlohmann::json oneSeriesClassifierJSON()
{
    Series series(2);
    FluidTensor<double, 2> frame{{0, 1}};
    series.addSeries("only", frame);
    LabelSet labels(1);
    FluidTensor<std::string, 1> label{"w"};
    labels.add("only", label);
    nlohmann::json j;
    j["series"] = series;
    j["labels"] = labels;
    return j;
}

// A trained regressor's JSON: a series "only", of a frame {0, 1}, mapped to
// {5, 50}
static nlohmann::json oneSeriesRegressorJSON()
{
    Series series(2);
    FluidTensor<double, 2> frame{{0, 1}};
    series.addSeries("only", frame);
    DataSet mappings(2);
    FluidTensor<double, 1> mapping{5, 50};
    mappings.add("only", mapping);
    nlohmann::json j;
    j["series"] = series;
    j["mappings"] = mappings;
    return j;
}

using json = nlohmann::json;
using BrokenFiles = std::vector<std::pair<std::string, json>>;

// Loads each file, which must be refused, without throwing or changing the
// model loaded before
template <typename Client>
static void checkRefused(Client& client, BrokenFiles const& files)
{
    auto before = client.dump().value();
    for (auto& [what, j] : files)
    {
        INFO(what);
        fluid::client::MessageResult<void> loaded;
        CHECK_NOTHROW(loaded = client.load(j.dump()));
        CHECK(loaded.message() == "Invalid JSON format");
        CHECK(client.dump().value() == before);
    }
}

TEST_CASE("DTWClassifierClient refuses malformed JSON without throwing","[DTWClassifierClient]")
{
    BrokenFiles files;
    auto add = [&files](std::string what, auto breakIt) {
        json j = classifierJSON(); // a, b and c labelled x, y and z
        breakIt(j);
        files.emplace_back(what, j);
    };
    add("series without cols", [](json& j) { j["series"].erase("cols"); });
    add("series whose data isn't an object",
        [](json& j) { j["series"]["data"] = json::array({1, 2}); });
    add("labels without cols", [](json& j) { j["labels"].erase("cols"); });
    add("labels whose data isn't an object",
        [](json& j) { j["labels"]["data"] = json::array({"x", "y", "z"}); });
    add("labels missing a series' id",
        [](json& j) { j["labels"]["data"].erase("c"); });
    add("labels for an id with no series",
        [](json& j) { j["labels"]["data"]["d"] = {"w"}; });
    add("labels of no columns", [](json& j) { j["labels"]["cols"] = 0; });
    add("labels of two columns", [](json& j) {
        j["labels"]["cols"] = 2;
        for (auto& label : j["labels"]["data"]) label.push_back("w");
    });
    add("a series with a frame of the wrong width",
        [](json& j) { j["series"]["data"]["b"]["1"] = {1, 2, 3}; });
    add("a label that isn't a string",
        [](json& j) { j["labels"]["data"]["b"] = {5}; });

    TestClient<DTWClassifierClient> t;
    REQUIRE(t.client.load(oneSeriesClassifierJSON().dump()).ok());
    checkRefused(t.client, files);
}

TEST_CASE("DTWRegressorClient refuses malformed JSON without throwing","[DTWRegressorClient]")
{
    BrokenFiles files;
    auto add = [&files](std::string what, auto breakIt) {
        json j = regressorJSON(); // a, b and c mapped to {1, 10}, {2, 20}, {3, 30}
        breakIt(j);
        files.emplace_back(what, j);
    };
    add("series without cols", [](json& j) { j["series"].erase("cols"); });
    add("series whose data isn't an object",
        [](json& j) { j["series"]["data"] = json::array({1, 2}); });
    add("mappings without cols", [](json& j) { j["mappings"].erase("cols"); });
    add("mappings whose data isn't an object", [](json& j) {
        j["mappings"]["data"] = json::array({json::array({1, 10})});
    });
    add("mappings missing a series' id",
        [](json& j) { j["mappings"]["data"].erase("c"); });
    add("mappings for an id with no series",
        [](json& j) { j["mappings"]["data"]["d"] = {4, 40}; });
    add("a series with a frame of the wrong width",
        [](json& j) { j["series"]["data"]["b"]["1"] = {1}; });
    add("a mapping of the wrong width",
        [](json& j) { j["mappings"]["data"]["b"] = {2}; });

    TestClient<DTWRegressorClient> t;
    REQUIRE(t.client.load(oneSeriesRegressorJSON().dump()).ok());
    checkRefused(t.client, files);
}

TEST_CASE("DTWClassifierClient refuses query buffers it can't use","[DTWClassifierClient]")
{
    TestClient<DTWClassifierClient> t;
    REQUIRE(t.client.load(classifierJSON().dump()).ok());

    for (auto& [query, error] : unusableSeriesQueries(2))
    {
        INFO("expecting " << error);
        CHECK(t.client.predictSeries(query).message() == error);
    }

    auto label = t.client.predictSeries(buffer(2, 3, 100)); // as b
    REQUIRE(label.ok());
    CHECK(label.value() == "y");
}

TEST_CASE("DTWClassifierClient predicts nothing before it is fitted","[DTWClassifierClient]")
{
    TestClient<DTWClassifierClient> t;
    CHECK(t.client.predictSeries(buffer(2, 3)).message() == fluid::client::NoDataFitted);
    CHECK(t.client.predictSeries(nullptr).message() == fluid::client::NoDataFitted);
}

TEST_CASE("DTW clients load untrained models saved before \"data\" was always written","[DTWClassifierClient][DTWRegressorClient]")
{
    // as each saved an untrained model then: "data" was left out of its parts
    TestClient<DTWClassifierClient> classifier;
    REQUIRE(classifier.client.load(R"({"labels":{"cols":1},"series":{"cols":0}})").ok());
    CHECK(classifier.client.size().value() == 0);
    CHECK(classifier.client.predictSeries(buffer(2, 3)).message() == fluid::client::NoDataFitted);

    TestClient<DTWRegressorClient> regressor;
    REQUIRE(regressor.client.load(R"({"mappings":{"cols":0},"series":{"cols":0}})").ok());
    CHECK(regressor.client.size().value() == 0);
    auto out = buffer(1, 1);
    CHECK(regressor.client.predictSeries(buffer(2, 3), out).message() == fluid::client::NoDataFitted);
}

TEST_CASE("DTWRegressorClient refuses query buffers it can't use","[DTWRegressorClient]")
{
    TestClient<DTWRegressorClient> t;
    REQUIRE(t.client.load(regressorJSON().dump()).ok());
    auto out = buffer(1, 1);

    for (auto& [query, error] : unusableSeriesQueries(2))
    {
        INFO("expecting " << error);
        CHECK(t.client.predictSeries(query, out).message() == error);
    }

    REQUIRE(t.client.predictSeries(buffer(2, 3, 100), out).ok()); // as b
    auto mapping = out->samps(0);
    REQUIRE(mapping.size() == 2);
    CHECK_THAT(mapping(0), Catch::Matchers::WithinRel(2.0f));
    CHECK_THAT(mapping(1), Catch::Matchers::WithinRel(20.0f));
}

TEST_CASE("DTWRegressorClient predicts nothing before it is fitted","[DTWRegressorClient]")
{
    TestClient<DTWRegressorClient> t;
    auto out = buffer(1, 1);
    CHECK(t.client.predictSeries(buffer(2, 3), out).message() == fluid::client::NoDataFitted);
    CHECK(t.client.predictSeries(nullptr, out).message() == fluid::client::NoDataFitted);
}

// A classifier and a regressor whose model can be set as fit() sets it: to a
// DataSeries and a LabelSet or DataSet, each kept in its own order
struct SettableClassifier : DTWClassifierClient
{
    using DTWClassifierClient::DTWClassifierClient;
    void set(Series const& series, LabelSet const& labels)
    {
        mAlgorithm.series = series;
        mAlgorithm.labels = labels;
    }
};

struct SettableRegressor : DTWRegressorClient
{
    using DTWRegressorClient::DTWRegressorClient;
    void set(Series const& series, DataSet const& mappings)
    {
        mAlgorithm.series = series;
        mAlgorithm.mappings = mappings;
    }
};

// The query for series i of threeSeries(): the series itself
static auto query(std::size_t i)
{
    return buffer(2, 3, 100.0f * static_cast<float>(i));
}

TEST_CASE("DTWClassifierClient gives each series the label with its id","[DTWClassifierClient]")
{
    // a, b and c labelled x, y and z, but stored in the order c, b, a, as
    // fit() keeps a LabelSet whose labels were added in that order
    const std::vector<std::string> names{"x", "y", "z"};
    LabelSet labels(1);
    FluidTensor<std::string, 1> label(1);
    for (std::size_t i = ids.size(); i-- > 0;)
    {
        label(0) = names[i];
        labels.add(ids[i], label);
    }

    auto check = [&names](auto& client, std::string const& context) {
        for (std::size_t i = 0; i < ids.size(); i++)
        {
            INFO(ids[i] << context);
            auto predicted = client.predictSeries(query(i));
            REQUIRE(predicted.ok());
            CHECK(predicted.value() == names[i]);
        }
    };

    TestClient<SettableClassifier> t;
    t.client.set(threeSeries(), labels);
    check(t.client, "");

    // and alike after a round trip through JSON, which sorts both by id
    TestClient<DTWClassifierClient> reloaded;
    REQUIRE(reloaded.client.load(t.client.dump().value()).ok());
    check(reloaded.client, ", reloaded");
}

TEST_CASE("DTWRegressorClient gives each series the mapping with its id","[DTWRegressorClient]")
{
    // a, b and c mapped to {1, 10}, {2, 20} and {3, 30}, but stored in the
    // order c, b, a, as fit() keeps a DataSet whose points were added in that
    // order
    DataSet mappings(2);
    FluidTensor<double, 1> mapping(2);
    for (std::size_t i = ids.size(); i-- > 0;)
    {
        mapping(0) = static_cast<double>(i + 1);
        mapping(1) = 10.0 * static_cast<double>(i + 1);
        mappings.add(ids[i], mapping);
    }

    auto check = [](auto& client, std::string const& context) {
        for (std::size_t i = 0; i < ids.size(); i++)
        {
            INFO(ids[i] << context);
            auto out = buffer(1, 1);
            REQUIRE(client.predictSeries(query(i), out).ok());
            auto predicted = out->samps(0);
            REQUIRE(predicted.size() == 2);
            CHECK_THAT(predicted(0), Catch::Matchers::WithinRel(static_cast<float>(i + 1)));
            CHECK_THAT(predicted(1), Catch::Matchers::WithinRel(10.0f * static_cast<float>(i + 1)));
        }
    };

    TestClient<SettableRegressor> t;
    t.client.set(threeSeries(), mappings);
    check(t.client, "");

    // and alike after a round trip through JSON, which sorts both by id
    TestClient<DTWRegressorClient> reloaded;
    REQUIRE(reloaded.client.load(t.client.dump().value()).ok());
    check(reloaded.client, ", reloaded");
}

TEST_CASE("DTW clients name the kind of destination that doesn't exist","[DTWClassifierClient][DTWRegressorClient]")
{
    // their source DataSeries exists: the classifier predicts into a LabelSet
    // and the regressor into a DataSet
    NamedClient<fluid::client::dataseries::DataSeriesClient> source("dtwPredictSource");
    const fluid::client::InputDataSeriesClientRef sourceRef("dtwPredictSource");

    TestClient<DTWClassifierClient> classifier;
    CHECK(classifier.client
              .predict(sourceRef, fluid::client::LabelSetClientRef("dtwNoSuchLabelSet"))
              .message() == fluid::client::NoLabelSet);

    TestClient<DTWRegressorClient> regressor;
    CHECK(regressor.client
              .predict(sourceRef, fluid::client::DataSetClientRef("dtwNoSuchDataSet"))
              .message() == fluid::client::NoDataSet);
}
