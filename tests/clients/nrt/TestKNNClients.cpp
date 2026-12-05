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

// A fitted classifier's JSON: points a, b and c labelled x, y and z
static nlohmann::json classifierJSON()
{
    KNNClassifierData data;
    data.tree = KDTree(threePoints());
    data.labels = threeLabels();
    return nlohmann::json::parse(nlohmann::json(data).dump());
}

// A fitted regressor's JSON: points a, b and c mapped to 10, 20 and 30
static nlohmann::json regressorJSON()
{
    KNNRegressorData data;
    data.tree = KDTree(threePoints());
    data.target = threeTargets();
    return nlohmann::json::parse(nlohmann::json(data).dump());
}

TEST_CASE("KNN clients load the JSON of a fitted model","[KNNClassifierClient][KNNRegressorClient]")
{
    TestClient<KNNClassifierClient> c;
    auto loadedClassifier = c.client.load(classifierJSON().dump());
    INFO(loadedClassifier.message());
    CHECK(loadedClassifier.ok());
    CHECK(c.client.size().value() == 3);

    TestClient<KNNRegressorClient> r;
    auto loadedRegressor = r.client.load(regressorJSON().dump());
    INFO(loadedRegressor.message());
    CHECK(loadedRegressor.ok());
    CHECK(r.client.size().value() == 3);
}

TEST_CASE("KNN clients refuse JSON whose tree and labels or targets have different ids","[KNNClassifierClient][KNNRegressorClient]")
{
    // predicting looks up the label or target of each neighbour the tree
    // finds by its id: for one that has none it dereferenced null, or read the
    // target before the first
    auto c = classifierJSON();
    auto r = regressorJSON();
    auto edit = GENERATE(as<std::string>{}, "renamed", "dropped", "added",
                         "short", "not a string");
    CAPTURE(edit);
    if (edit == "renamed") // a tree id with no label or target
    {
        c["tree"]["ids"][0] = "q";
        r["tree"]["ids"][0] = "q";
    }
    else if (edit == "dropped") // likewise
    {
        c["labels"]["data"].erase("c");
        r["target"]["data"].erase("c");
    }
    else if (edit == "added") // a label or target with no point
    {
        c["labels"]["data"]["d"] = nlohmann::json::array({"w"});
        r["target"]["data"]["d"] = nlohmann::json::array({40});
    }
    else if (edit == "short") // the last point's id is read as ""
    {
        c["tree"]["ids"].erase(2);
        r["tree"]["ids"].erase(2);
    }
    else // all ids are read as ""
    {
        c["tree"]["ids"][0] = 5;
        r["tree"]["ids"][0] = 5;
    }

    CHECK_FALSE(check_json(c, KNNClassifierData()));
    CHECK_FALSE(check_json(r, KNNRegressorData()));

    TestClient<KNNClassifierClient> classifier;
    CHECK(classifier.client.load(c.dump()).message() == "Invalid JSON format");
    TestClient<KNNRegressorClient> regressor;
    CHECK(regressor.client.load(r.dump()).message() == "Invalid JSON format");
}

TEST_CASE("KNN clients fit points whose labels or targets have the same ids in any order","[KNNClassifierClient][KNNRegressorClient]")
{
    NamedClient<fluid::client::dataset::DataSetClient> points("knnFitPoints");
    points.client().setDataSet(threePoints());

    // added in the order c, b, a
    LabelSet labels(1);
    DataSet  targets(1);
    const std::vector<std::string> names{"x", "y", "z"};
    for (std::size_t i = ids.size(); i-- > 0;)
    {
        labels.add(ids[i], FluidTensor<std::string, 1>{names[i]});
        targets.add(ids[i], FluidTensor<double, 1>{10.0 * static_cast<double>(i + 1)});
    }
    NamedClient<fluid::client::labelset::LabelSetClient> labelSet("knnFitLabels");
    labelSet.client().setLabelSet(labels);
    NamedClient<fluid::client::dataset::DataSetClient> targetSet("knnFitTargets");
    targetSet.client().setDataSet(targets);

    TestClient<KNNClassifierClient> classifier;
    auto fittedClassifier = classifier.client.fit(
        fluid::client::InputDataSetClientRef("knnFitPoints"),
        fluid::client::InputLabelSetClientRef("knnFitLabels"));
    INFO(fittedClassifier.message());
    CHECK(fittedClassifier.ok());
    CHECK(classifier.client.size().value() == 3);

    TestClient<KNNRegressorClient> regressor;
    auto fittedRegressor = regressor.client.fit(
        fluid::client::InputDataSetClientRef("knnFitPoints"),
        fluid::client::InputDataSetClientRef("knnFitTargets"));
    INFO(fittedRegressor.message());
    CHECK(fittedRegressor.ok());
    CHECK(regressor.client.size().value() == 3);
}

TEST_CASE("KNN clients refuse to fit points without labels or targets","[KNNClassifierClient][KNNRegressorClient]")
{
    // predicting would look up the label or target of each neighbour the tree
    // finds
    NamedClient<fluid::client::dataset::DataSetClient> points("knnMissingPoints");
    points.client().setDataSet(threePoints());

    // a and b labelled or mapped, and d instead of c
    LabelSet labels(1);
    DataSet  targets(1);
    const std::vector<std::string> otherIds{"a", "b", "d"};
    for (auto& id : otherIds)
    {
        labels.add(id, FluidTensor<std::string, 1>{std::string("w")});
        targets.add(id, FluidTensor<double, 1>{1.0});
    }
    NamedClient<fluid::client::labelset::LabelSetClient> labelSet("knnMissingLabels");
    labelSet.client().setLabelSet(labels);
    NamedClient<fluid::client::dataset::DataSetClient> targetSet("knnMissingTargets");
    targetSet.client().setDataSet(targets);

    const std::string missing =
        "Can't train because these IDs are missing from the output data: c";

    TestClient<KNNClassifierClient> classifier;
    auto fittedClassifier = classifier.client.fit(
        fluid::client::InputDataSetClientRef("knnMissingPoints"),
        fluid::client::InputLabelSetClientRef("knnMissingLabels"));
    CHECK_FALSE(fittedClassifier.ok());
    CHECK(fittedClassifier.message() == missing);
    CHECK_FALSE(classifier.client.initialized());

    TestClient<KNNRegressorClient> regressor;
    auto fittedRegressor = regressor.client.fit(
        fluid::client::InputDataSetClientRef("knnMissingPoints"),
        fluid::client::InputDataSetClientRef("knnMissingTargets"));
    CHECK_FALSE(fittedRegressor.ok());
    CHECK(fittedRegressor.message() == missing);
    CHECK_FALSE(regressor.client.initialized());
}
