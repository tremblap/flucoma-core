#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/KDTree.hpp>
#include <flucoma/algorithms/public/UMAP.hpp>
#include <flucoma/data/FluidDataSet.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>

#include <cstddef>
#include <string>
#include <vector>

using json = nlohmann::json;
using fluid::FluidTensor;
using fluid::algorithm::KDTree;
using fluid::algorithm::UMAP;
using DataSet = fluid::FluidDataSet<std::string, double, 1>;

// Points a, b and c of 2 values: {0, 1}, {2, 3} and {4, 5}
static DataSet threePoints()
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    const std::vector<std::string> ids{"a", "b", "c"};
    for (std::size_t i = 0; i < ids.size(); i++)
    {
        point(0) = 2.0 * static_cast<double>(i);
        point(1) = 2.0 * static_cast<double>(i) + 1;
        points.add(ids[i], point);
    }
    return points;
}

// j through text, as DataClient::write() and read() take it
static json throughText(const json& j) { return json::parse(j.dump()); }

TEST_CASE("KDTree JSON of a fitted tree loads the same tree","[KDTree]")
{
    json j = throughText(json(KDTree(threePoints())));
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK(loaded.initialized());
    CHECK(loaded.size() == 3);
    CHECK(loaded.dims() == 2);
    CHECK(json(loaded) == j);
}

TEST_CASE("KDTree JSON of an unfitted or cleared tree loads as an unfitted tree","[KDTree]")
{
    // KDTree() and clear() leave a tree of no points, whose "tree" and "data"
    // are written as null
    KDTree cleared(threePoints());
    cleared.clear();
    auto j = throughText(GENERATE_COPY(json(KDTree()), json(cleared)));
    CAPTURE(j.dump());
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK_FALSE(loaded.initialized());
    CHECK(loaded.size() == 0);
    CHECK(loaded.dims() == 0);
}

TEST_CASE("KDTree JSON of no points given as empty arrays loads as an unfitted tree","[KDTree]")
{
    // from_json read it as a tree whose root is past the end of its data
    auto j = json::parse(R"({"rows":0,"cols":0,"tree":[],"data":[],"ids":[]})");
    REQUIRE(fluid::algorithm::check_json(j, KDTree()));
    auto loaded = j.get<KDTree>();
    CHECK_FALSE(loaded.initialized());
    CHECK(loaded.size() == 0);
}

TEST_CASE("KDTree JSON of no points refuses points in it","[KDTree]")
{
    auto j = GENERATE(
        json::parse(R"({"rows":0,"cols":2,"tree":[[-1,-1]],"data":[[1,2]],"ids":["a"]})"),
        json::parse(R"({"rows":0,"cols":2,"tree":null,"data":[[1,2]],"ids":[]})"),
        json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null,"ids":["a"]})"),
        json::parse(R"({"rows":0,"cols":0,"tree":null,"data":null})"));
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

TEST_CASE("KDTree JSON refuses rows and cols that aren't whole numbers","[KDTree]")
{
    json j = throughText(json(KDTree(threePoints())));
    auto key = GENERATE(as<std::string>{}, "rows", "cols");
    auto value = GENERATE(json(-1), json(0.5), json(1e300), json("3"));
    j[key] = value;
    CAPTURE(j.dump());
    CHECK_FALSE(fluid::algorithm::check_json(j, KDTree()));
}

// A UMAP of 3 points into 2 dimensions, with a and b as given: its tree holds
// the points it was fitted to, whose ids are their rows in the embedding
static UMAP threePointUMAP(double a, double b)
{
    DataSet points(2);
    FluidTensor<double, 1> point(2);
    fluid::RealMatrix embedding(3, 2);
    for (fluid::index i = 0; i < 3; i++)
    {
        point(0) = static_cast<double>(i);
        point(1) = static_cast<double>(i * i);
        points.add(std::to_string(i), point);
        embedding(i, 0) = 0.5 * static_cast<double>(i);
        embedding(i, 1) = -0.25 * static_cast<double>(i);
    }
    UMAP umap;
    umap.init(embedding, KDTree(points), 2, a, b);
    return umap;
}

TEST_CASE("UMAP JSON keeps a and b","[UMAP]")
{
    // they were read as whole numbers: 1.5 and 0.75 came back as 1 and 0
    json j = throughText(json(threePointUMAP(1.5, 0.75)));
    REQUIRE(fluid::algorithm::check_json(j, UMAP()));
    auto loaded = j.get<UMAP>();
    CHECK(loaded.getA() == 1.5);
    CHECK(loaded.getB() == 0.75);
    CHECK(json(loaded) == j);
}
