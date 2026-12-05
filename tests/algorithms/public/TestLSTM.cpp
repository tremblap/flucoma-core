#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/LSTM.hpp>
#include <flucoma/algorithms/public/Recur.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <flucoma/data/FluidTensor.hpp>

#include <cstring>
#include <new>
#include <utility>

using LSTM = fluid::algorithm::Recur<fluid::algorithm::LSTMCell>;

// Fits lstm, with random weights, to 2 inputs, a layer of 3 outputs and a
// layer of 1: 2 layers
static void fit(LSTM& lstm, bool trained = true)
{
    fluid::FluidTensor<fluid::index, 1> sizes{2, 3, 1};
    lstm.init(sizes);
    lstm.setTrained(trained);
}

// Fits lstm, with random weights, to 4 inputs and a layer of 1 output
static void fitOther(LSTM& lstm)
{
    fluid::FluidTensor<fluid::index, 1> sizes{4, 1};
    lstm.init(sizes);
}

static void checkUnfitted(const LSTM& lstm)
{
    CHECK_FALSE(lstm.initialized());
    CHECK_FALSE(lstm.trained());
    CHECK(lstm.size() == 0);
    CHECK(lstm.dims() == 0);
}

TEST_CASE("Recur copies and moves an unfitted LSTM as unfitted","[Recur]")
{
    // they gave it a layer fewer than its sizes, of which it has none, and
    // threw resizing its layers to -1
    LSTM unfitted;
    SECTION("copy-constructed")
    {
        LSTM copy(unfitted);
        checkUnfitted(copy);
        checkUnfitted(unfitted);
    }
    SECTION("move-constructed")
    {
        LSTM moved(std::move(unfitted));
        checkUnfitted(moved);
    }
}

TEST_CASE("Recur assigns an unfitted LSTM as unfitted","[Recur]")
{
    auto fittedBefore = GENERATE(false, true);
    CAPTURE(fittedBefore);
    LSTM unfitted;
    LSTM lstm;
    if (fittedBefore) fit(lstm);
    SECTION("copy-assigned")
    {
        lstm = unfitted;
        checkUnfitted(unfitted);
    }
    SECTION("move-assigned") { lstm = std::move(unfitted); }
    checkUnfitted(lstm);
}

TEST_CASE("Recur copies and moves a fitted LSTM with its sizes and weights and whether it is trained","[Recur]")
{
    auto trained = GENERATE(false, true);
    CAPTURE(trained);
    LSTM lstm;
    fit(lstm, trained);
    const nlohmann::json fitted = lstm; // its sizes and weights

    auto check = [&](const LSTM& copy) {
        CHECK(copy.initialized());
        CHECK(copy.trained() == trained);
        CHECK(copy.size() == 2);
        CHECK(copy.dims() == 2);
        CHECK(nlohmann::json(copy) == fitted);
    };
    SECTION("copy-constructed")
    {
        LSTM copy(lstm);
        check(copy);
        check(lstm);
    }
    SECTION("move-constructed")
    {
        LSTM moved(std::move(lstm));
        check(moved);
    }
    SECTION("copy-assigned")
    {
        auto fittedBefore = GENERATE(false, true);
        CAPTURE(fittedBefore);
        LSTM copy;
        if (fittedBefore) fitOther(copy);
        copy = lstm;
        check(copy);
        check(lstm);
    }
    SECTION("move-assigned")
    {
        auto fittedBefore = GENERATE(false, true);
        CAPTURE(fittedBefore);
        LSTM moved;
        if (fittedBefore) fitOther(moved);
        moved = std::move(lstm);
        check(moved);
    }
}

TEST_CASE("Recur clears and resets a new LSTM as unfitted","[Recur]")
{
    // its number of layers had no initial value, so clear() and reset()
    // looped over as many layers as its memory happened to say, reading past
    // its sizes and layers, of which it has none
    alignas(LSTM) unsigned char memory[sizeof(LSTM)];
    std::memset(memory, 0x5a, sizeof(memory));
    auto lstm = new (memory) LSTM;
    SECTION("cleared") { lstm->clear(); }
    SECTION("reset") { lstm->reset(); }
    checkUnfitted(*lstm);
    lstm->~LSTM();
}
