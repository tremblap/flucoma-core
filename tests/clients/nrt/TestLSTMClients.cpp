#include <catch2/catch_all.hpp>
#include <flucoma/clients/nrt/DataSeriesClient.hpp>
#include <flucoma/clients/nrt/LSTMForecasterClient.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <ClientTestUtils.hpp>

#include <string>

using fluid::FluidTensor;
using fluid::client::lstmforecaster::LSTMForecasterClient;
using namespace fluid::testing;

using LSTM = fluid::algorithm::Recur<fluid::algorithm::LSTMCell>;

// The JSON of a fitted LSTM of 2 inputs and 1 output, as an LSTMRegressor
// fitted to series of frames of 2 values and points of 1 writes it
static std::string regressorModel()
{
    FluidTensor<fluid::index, 1> sizes(2);
    sizes(0) = 2;
    sizes(1) = 1;
    LSTM lstm;
    lstm.init(sizes);
    lstm.setTrained();
    return nlohmann::json(lstm).dump();
}

// Series a, of 3 frames of 2 values, in a DataSeries of the given name
static void addSeriesTo(NamedClient<fluid::client::dataseries::DataSeriesClient>& client)
{
    REQUIRE(client.client().addSeries("a", buffer(2, 3)).ok());
}

TEST_CASE("LSTMForecaster refuses to predict with a model of more or fewer outputs than inputs","[LSTMForecasterClient]")
{
    // it feeds each output back as the next input: predict() asserted, in
    // debug builds only, and predictSeries() didn't check
    NamedClient<fluid::client::dataseries::DataSeriesClient> source("lstmPredictSource");
    NamedClient<fluid::client::dataseries::DataSeriesClient> target("lstmPredictTarget");
    addSeriesTo(source);
    const fluid::client::InputDataSeriesClientRef sourceRef("lstmPredictSource");
    const fluid::client::DataSeriesClientRef targetRef("lstmPredictTarget");

    TestClient<LSTMForecasterClient> forecaster;
    REQUIRE(forecaster.client.load(regressorModel()).ok());
    CHECK(forecaster.client.predict(sourceRef, targetRef).message() ==
          fluid::client::DimensionsDontMatch);
    CHECK(forecaster.client.predictSeries(buffer(2, 3), buffer(2, 3)).message() ==
          fluid::client::DimensionsDontMatch);
}

TEST_CASE("LSTMForecaster fits a new model in place of one of more or fewer outputs than inputs","[LSTMForecasterClient]")
{
    // fit() trained the model it had unless its parameters had changed since
    // it last fitted one, feeding each output back as the next input
    NamedClient<fluid::client::dataseries::DataSeriesClient> source("lstmFitSource");
    addSeriesTo(source);
    const fluid::client::InputDataSeriesClientRef sourceRef("lstmFitSource");

    TestClient<LSTMForecasterClient> forecaster;
    REQUIRE(forecaster.client.fit(sourceRef).ok());
    REQUIRE(forecaster.client.load(regressorModel()).ok());
    REQUIRE(forecaster.client.algorithm().outputDims() == 1);
    REQUIRE(forecaster.client.fit(sourceRef).ok());
    CHECK(forecaster.client.algorithm().inputDims() == 2);
    CHECK(forecaster.client.algorithm().outputDims() == 2);
}
