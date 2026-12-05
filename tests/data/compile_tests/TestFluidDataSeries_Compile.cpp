#include <flucoma/data/FluidDataSeries.hpp>
#include <flucoma/data/FluidTensor.hpp>

#include <string>

// add_compile_tests builds this file once for each block below, with the
// block's name defined: a FAIL_ block must not compile, and a CONFIRM_ block
// must.
int main()
{
    using DataSeries = fluid::FluidDataSeries<std::string, double, 1>;
    using fluid::FluidTensor;
    using fluid::FluidTensorView;

    // a size for each of a frame's N dimensions (here N = 1), no more

    #ifdef CONFIRM_DATASERIES_RIGHT_DIM_COUNT
        DataSeries d(3);
    #endif

    #ifdef FAIL_DATASERIES_WRONG_DIM_COUNT
        DataSeries d(3, 4);
    #endif

    #ifdef CONFIRM_DATASERIES_RESIZE_RIGHT_DIM_COUNT
        DataSeries d(3);
        d.resize(4);
    #endif

    #ifdef FAIL_DATASERIES_RESIZE_WRONG_DIM_COUNT
        DataSeries d(3);
        d.resize(4, 5);
    #endif

    // series of another element type are converted, if that type converts

    #ifdef CONFIRM_DATASERIES_CONSTRUCT_CONVERT
        FluidTensor<std::string, 1> ids{"a"};
        FluidTensor<float, 2> a(1, 3);
        fluid::rt::vector<FluidTensorView<const float, 2>> series;
        series.emplace_back(a);
        DataSeries d(ids, series);
    #endif

    #ifdef FAIL_DATASERIES_CONSTRUCT_CANT_CONVERT
        struct No{};
        FluidTensor<std::string, 1> ids{"a"};
        FluidTensor<No, 2> a(1, 3);
        fluid::rt::vector<FluidTensorView<const No, 2>> series;
        series.emplace_back(a);
        DataSeries d(ids, series);
    #endif

    // getData() gives views that can write to the series only if it isn't const

    #ifdef CONFIRM_DATASERIES_BIND_CONST_DATA_REF
        // as the LSTM clients do: auto& can only bind to the temporary because
        // the const overload returns a const vector
        const DataSeries d(3);
        auto& data = d.getData();
        (void) data;
    #endif

    #ifdef CONFIRM_DATASERIES_CONST_VIEWS_FROM_CONST
        const DataSeries d(3);
        fluid::rt::vector<FluidTensorView<const double, 2>> data = d.getData();
    #endif

    #ifdef FAIL_DATASERIES_MUTABLE_VIEWS_FROM_CONST
        const DataSeries d(3);
        fluid::rt::vector<FluidTensorView<double, 2>> data = d.getData();
    #endif

    #ifdef CONFIRM_DATASERIES_MUTABLE_VIEWS_FROM_MUTABLE
        DataSeries d(3);
        fluid::rt::vector<FluidTensorView<double, 2>> data = d.getData();
    #endif

    #ifdef CONFIRM_DATASERIES_WRITE_THROUGH_DATA
        DataSeries d(3);
        FluidTensor<double, 2> a(1, 3);
        d.addSeries("a", a);
        d.getData()[0](0, 0) = 1;
    #endif

    #ifdef FAIL_DATASERIES_WRITE_THROUGH_CONST_DATA
        DataSeries d(3);
        FluidTensor<double, 2> a(1, 3);
        d.addSeries("a", a);
        DataSeries const& cd = d;
        cd.getData()[0](0, 0) = 1;
    #endif
}
