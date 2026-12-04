/*
Part of the Fluid Corpus Manipulation Project (http://www.flucoma.org/)
Copyright University of Huddersfield.
Licensed under the BSD-3 License.
See license.md file in the project root for full license information.
This project has received funding from the European Research Council (ERC)
under the European Union’s Horizon 2020 research and innovation programme
(grant agreement No 725899).
*/

#pragma once

#include "FluidDataRef.hpp"
#include "NRTClient.hpp"
#include "../../algorithms/public/Normalization.hpp"

namespace fluid {
namespace client {
namespace normalize {

constexpr auto NormalizeParams = defineParameters(
    StringParam<Fixed<true>>("name", "Name"),
    FloatParam("min", "Minimum Value", 0.0),
    FloatParam("max", "Maximum Value", 1.0),
    LongParam("axis", "Normalizing Axis", 0, Min(-1), Max(0)));

class NormalizeClient : public FluidBaseClient,
                        OfflineIn,
                        OfflineOut,
                        ModelObject,
                        public DataClient<algorithm::Normalization>
{
  enum { kName, kMin, kMax, kAxis };

public:
  using string = std::string;
  using BufferPtr = std::shared_ptr<BufferAdaptor>;
  using InputBufferPtr = std::shared_ptr<const BufferAdaptor>;
  using StringVector = FluidTensor<string, 1>;

  using ParamDescType = decltype(NormalizeParams);

  using ParamSetViewType = ParameterSetView<ParamDescType>;
  std::reference_wrapper<ParamSetViewType> mParams;

  void setParams(ParamSetViewType& p) { mParams = p; }

  template <size_t N>
  auto& get() const
  {
    return mParams.get().template get<N>();
  }

  static constexpr auto& getParameterDescriptors() { return NormalizeParams; }

  NormalizeClient(ParamSetViewType& p, FluidContext&) : mParams(p) {}

  template <typename T>
  Result process(FluidContext&)
  {
    return {};
  }

  // Works on a DataSet or a DataSeries. The "axis" parameter says what is
  // measured: each column separately (the default), or one min and max across
  // everything (-1). For a series the frames of every series are pooled. Fitting
  // happens on a scratch copy, so a failed fit leaves the previous fit alone.
  MessageResult<void> fit(InputFluidDataRef sourceClient)
  {
    auto source = DataSnapshot::of(sourceClient);
    if (!source.ok()) return Error(source.error());
    algorithm::Normalization fitted; // OWEN: before we didn't do that (and the BlockTransfer pretends to be thread safe because of it)
    auto                     result = fitTo(source, fitted);
    if (!result.ok()) return result;
    mAlgorithm = fitted;
    return OK();
  }

  MessageResult<void> transform(InputFluidDataRef sourceClient,
                                FluidDataRef      destClient)
  {
    return _transform(sourceClient, destClient, false);
  }

  MessageResult<void> fitTransform(InputFluidDataRef sourceClient,
                                   FluidDataRef      destClient)
  {
    // one copy of the source serves both the fit and the transform, and the
    // transform uses exactly the model that was just fitted
    auto xfer = BlockTransfer::make(sourceClient, destClient);
    if (!xfer.ok()) return Error(xfer.error());
    algorithm::Normalization fitted;
    auto                     result = fitTo(xfer.source(), fitted);
    if (!result.ok()) return result;
    mAlgorithm = fitted;
    return apply(xfer, fitted.model(), false);
  }

  MessageResult<void> transformPoint(InputBufferPtr in, BufferPtr out)
  {
    return _transformPoint(in, out, false);
  }

  MessageResult<void> inverseTransform(InputFluidDataRef sourceClient,
                                       FluidDataRef      destClient)
  {
    return _transform(sourceClient, destClient, true);
  }

  MessageResult<void> inverseTransformPoint(InputBufferPtr in, BufferPtr out)
  {
    return _transformPoint(in, out, true);
  }

  static auto getMessageDescriptors()
  {
    return defineMessages(
        makeMessage("fit", &NormalizeClient::fit),
        makeMessage("fitTransform", &NormalizeClient::fitTransform),
        makeMessage("transform", &NormalizeClient::transform),
        makeMessage("transformPoint", &NormalizeClient::transformPoint),
        makeMessage("inverseTransform", &NormalizeClient::inverseTransform),
        makeMessage("inverseTransformPoint",
                    &NormalizeClient::inverseTransformPoint),
        makeMessage("cols", &NormalizeClient::dims),
        makeMessage("clear", &NormalizeClient::clear),
        makeMessage("size", &NormalizeClient::size),
        makeMessage("load", &NormalizeClient::load),
        makeMessage("dump", &NormalizeClient::dump),
        makeMessage("read", &NormalizeClient::read),
        makeMessage("write", &NormalizeClient::write));
  }

private:
  // Fit `fitted` (a scratch object) to a snapshot, block by block
  MessageResult<void> fitTo(DataSnapshot const&        source,
                            algorithm::Normalization& fitted) const
  {
    if (source.size() == 0) return Error(source.emptyMessage());
    fitted.beginFit(get<kMin>(), get<kMax>(),
                    static_cast<algorithm::NormalizationAxis>(get<kAxis>()));
    bool consistent = true;
    source.forEachBlock([&](InputRealMatrixView block) {
      consistent = consistent && fitted.accumulate(block);
    });
    if (!consistent) return Error(WrongPointSize);
    if (!fitted.endFit()) return Error(source.emptyMessage());
    return OK();
  }

  // Apply one model to a source/destination pair. Everything is checked
  // against the model passed in, which can't change under us.
  static MessageResult<void> apply(BlockTransfer const&                  xfer,
                                   algorithm::Normalization::ModelPtr    model,
                                   bool                                  invert)
  {
    auto const& source = xfer.source();
    if (source.size() == 0) return Error(source.emptyMessage());
    if (!model->initialized()) return Error(NoDataFitted);
    if (source.dims() != model->dims()) return Error(WrongPointSize);
    bool done = xfer.map(model->dims(),
                         [&](InputRealMatrixView in, RealMatrixView out) {
                           return model->process(in, out, invert);
                         });
    return done ? OK() : Error(WrongPointSize);
  }

  MessageResult<void> _transform(InputFluidDataRef sourceClient,
                                 FluidDataRef destClient, bool invert)
  {
    auto xfer = BlockTransfer::make(sourceClient, destClient);
    if (!xfer.ok()) return Error(xfer.error());
    return apply(xfer, mAlgorithm.model(), invert);
  }

  MessageResult<void> _transformPoint(InputBufferPtr in, BufferPtr out,
                                      bool invert)
  {
    auto model = mAlgorithm.model(); // one model for the whole call
    if (!model->initialized()) return Error(NoDataFitted);
    InOutBuffersCheck bufCheck(model->dims());
    if (!bufCheck.checkInputs(in.get(), out.get()))
      return Error(bufCheck.error());
    BufferAdaptor::Access outBuf(out.get());
    Result                resizeResult =
        outBuf.resize(model->dims(), 1, outBuf.sampleRate());
    if (!resizeResult.ok()) return Error(BufferAlloc);
    RealVector src(model->dims());
    RealVector dest(model->dims());
    src <<= BufferAdaptor::ReadAccess(in.get()).samps(0, model->dims(), 0);
    if (!model->processFrame(src, dest, invert)) return Error(WrongPointSize);
    outBuf.samps(0, model->dims(), 0) <<= dest;
    return OK();
  }
};

using NormalizeRef = SharedClientRef<const NormalizeClient>;

constexpr auto NormalizeQueryParams = defineParameters(
    NormalizeRef::makeParam("model", "Source Model"),
    FloatParam("min", "Minimum Value", 0.0),
    FloatParam("max", "Maximum Value", 1.0),
    EnumParam("invert", "Inverse Transform", 0, "False", "True"),
    InputBufferParam("inputPointBuffer", "Input Point Buffer"),
    BufferParam("predictionBuffer", "Prediction Buffer"));

class NormalizeQuery : public FluidBaseClient, ControlIn, ControlOut
{
  enum { kModel, kMin, kMax, kInvert, kInputBuffer, kOutputBuffer };

public:
  using ParamDescType = decltype(NormalizeQueryParams);

  using ParamSetViewType = ParameterSetView<ParamDescType>;
  std::reference_wrapper<ParamSetViewType> mParams;

  void setParams(ParamSetViewType& p) { mParams = p; }

  template <size_t N>
  auto& get() const
  {
    return mParams.get().template get<N>();
  }

  static constexpr auto& getParameterDescriptors()
  {
    return NormalizeQueryParams;
  }

  NormalizeQuery(ParamSetViewType& p, FluidContext&) : mParams(p)
  {
    controlChannelsIn(1);
    controlChannelsOut({1, 1});
  }


  template <typename T>
  void process(std::vector<FluidTensorView<T, 1>>& input,
               std::vector<FluidTensorView<T, 1>>& output, FluidContext&)
  {
    output[0](0) = 0;
    if (input[0](0) > 0)
    {
      auto normPtr = get<kModel>().get().lock();
      if (!normPtr)
      {
        // report error?
        return;
      }
      // One model for the whole query. A fit, load or clear on another thread
      // publishes a new model but can't change or free this one.
      auto model = normPtr->algorithm().model();
      if (!model->initialized()) return;
      InOutBuffersCheck bufCheck(model->dims());
      if (!bufCheck.checkInputs(get<kInputBuffer>().get(),
                                get<kOutputBuffer>().get()))
        return;
      auto outBuf = BufferAdaptor::Access(get<kOutputBuffer>().get());
      if (outBuf.samps(0).size() < model->dims()) return;
      RealVector src(model->dims());
      RealVector dest(model->dims());
      src <<= BufferAdaptor::ReadAccess(get<kInputBuffer>().get())
                .samps(0, model->dims(), 0);
      if (!model->processFrame(src, dest, get<kInvert>() == 1)) return;
      outBuf.samps(0, model->dims(), 0) <<= dest;
      output[0](0) = 1;
    }
  }

  index latency() const { return 0; }
};


} // namespace normalize

using NRTThreadedNormalizeClient =
    NRTThreadingAdaptor<typename normalize::NormalizeRef::SharedType>;


using RTNormalizeQueryClient = ClientWrapper<normalize::NormalizeQuery>;

} // namespace client
} // namespace fluid
