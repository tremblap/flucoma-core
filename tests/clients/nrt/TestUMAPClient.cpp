#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/UMAPClient.hpp>
#include <ClientTestUtils.hpp>

#include <string>

using fluid::client::DataSetClientRef;
using fluid::client::InputDataSetClientRef;
using fluid::client::dataset::DataSetClient;
using fluid::client::umap::UMAPClient;
using namespace fluid::testing;

// Adds n points of 2 values, p0, p1...: {0, 1}, {1, 2}, {4, 5}...
static void addPoints(DataSetClient& points, fluid::index n)
{
    for (fluid::index i = 0; i < n; i++)
        points.addPoint("p" + std::to_string(i),
                        buffer(1, 2, static_cast<float>(i * i)));
}

TEST_CASE("UMAPClient fit and fitTransform refuse as many neighbours as points","[UMAPClient]")
{
    // each point's neighbours are found among the others: fit() allowed as
    // many as there are points, then read past the neighbours it found
    NamedClient<DataSetClient> points("umapNeighboursPoints");
    NamedClient<DataSetClient> embedding("umapNeighboursEmbedding");
    addPoints(points.client(), 10);
    const InputDataSetClientRef pointsRef("umapNeighboursPoints");
    const DataSetClientRef      embeddingRef("umapNeighboursEmbedding");
    const std::string           tooMany =
        "Number of Neighbours is greater or equal to the size of the dataset";

    TestClient<UMAPClient> u;
    u.params.template set<2>(fluid::index(10), nullptr); // numNeighbours
    auto fitted = u.client.fit(pointsRef);
    CHECK_FALSE(fitted.ok());
    CHECK(fitted.message() == tooMany);
    CHECK_FALSE(u.client.initialized());
    auto fitTransformed = u.client.fitTransform(pointsRef, embeddingRef);
    CHECK_FALSE(fitTransformed.ok());
    CHECK(fitTransformed.message() == tooMany);
    CHECK_FALSE(u.client.initialized());

    u.params.template set<2>(fluid::index(9), nullptr);
    auto refitted = u.client.fit(pointsRef);
    INFO(refitted.message());
    CHECK(refitted.ok());
    CHECK(u.client.size().value() == 10);
}
