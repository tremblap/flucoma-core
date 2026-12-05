#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/KNNClassifierClient.hpp>
#include <flucoma/clients/nrt/KNNRegressorClient.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <ClientTestUtils.hpp>

#include <cstddef>
#include <string>
#include <vector>

using fluid::FluidTensor;
using fluid::algorithm::KDTree;
using fluid::client::knnclassifier::KNNClassifierClient;
using fluid::client::knnclassifier::KNNClassifierData;
using fluid::client::knnregressor::KNNRegressorClient;
using fluid::client::knnregressor::KNNRegressorData;
using namespace fluid::testing;

using DataSet = fluid::FluidDataSet<std::string, double, 1>;
using LabelSet = fluid::FluidDataSet<std::string, std::string, 1>;

static const std::vector<std::string> ids{"a", "b", "c"};

// Points a, b and c of 2 values: {0, 1}, {2, 3} and {4, 5}
static DataSet threePoints()
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        point(0) = 2.0 * static_cast<double>(i);
        point(1) = 2.0 * static_cast<double>(i) + 1;
        points.add(ids[i], point);
    }
    return points;
}

// a, b and c labelled x, y and z
static LabelSet threeLabels()
{
    LabelSet labels(1);
    FluidTensor<std::string, 1> label(1);
    const std::vector<std::string> names{"x", "y", "z"};
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        label(0) = names[i];
        labels.add(ids[i], label);
    }
    return labels;
}

// a, b and c mapped to 10, 20 and 30
static DataSet threeTargets()
{
    DataSet targets(1);
    FluidTensor<double, 1> target(1);
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        target(0) = 10.0 * static_cast<double>(i + 1);
        targets.add(ids[i], target);
    }
    return targets;
}

TEST_CASE("KNN clients load the JSON of an unfitted or cleared model as unfitted","[KNNClassifierClient][KNNRegressorClient]")
{
    // as write() saves them: their trees have no points, and write "tree" and
    // "data" as null
    KNNClassifierData classifier;
    KNNRegressorData  regressor;
    auto cleared = GENERATE(false, true);
    if (cleared)
    {
        classifier.tree = KDTree(threePoints());
        classifier.labels = threeLabels();
        classifier.clear();
        regressor.tree = KDTree(threePoints());
        regressor.target = threeTargets();
        regressor.clear();
    }
    CAPTURE(cleared);

    TestClient<KNNClassifierClient> c;
    auto loadedClassifier = c.client.load(nlohmann::json(classifier).dump());
    INFO(loadedClassifier.message());
    CHECK(loadedClassifier.ok());
    CHECK_FALSE(c.client.initialized());
    CHECK(c.client.size().value() == 0);

    TestClient<KNNRegressorClient> r;
    auto loadedRegressor = r.client.load(nlohmann::json(regressor).dump());
    INFO(loadedRegressor.message());
    CHECK(loadedRegressor.ok());
    CHECK_FALSE(r.client.initialized());
    CHECK(r.client.size().value() == 0);
}
