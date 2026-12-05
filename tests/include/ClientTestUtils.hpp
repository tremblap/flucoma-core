#pragma once

#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/common/MemoryBufferAdaptor.hpp>
#include <flucoma/clients/common/ParameterSet.hpp>
#include <flucoma/clients/nrt/CommonResults.hpp>
#include <flucoma/data/FluidIndex.hpp>
#include <flucoma/data/FluidMemory.hpp>

#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace fluid {
namespace testing {

// A client of type Client, with the parameters it keeps a reference to
template <typename Client>
struct TestClient
{
  client::ParameterSet<typename Client::ParamDescType> params{
      Client::getParameterDescriptors(), FluidDefaultAllocator()};
  client::FluidContext context;
  Client               client{params, context};
};

// A buffer of chans channels and frames frames, holding first, first + 1...
// frame by frame
inline std::shared_ptr<client::MemoryBufferAdaptor>
buffer(index chans, index frames, float first = 0)
{
  auto result =
      std::make_shared<client::MemoryBufferAdaptor>(chans, frames, 44100.0);
  auto samples = result->allFrames(); // a row per channel
  for (index f = 0; f < frames; f++)
    for (index c = 0; c < chans; c++)
      samples(c, f) = first + static_cast<float>(f * chans + c);
  return result;
}

// The values of such a buffer, frame by frame, as a series holds them
inline std::vector<double> values(index chans, index frames, double first = 0)
{
  std::vector<double> result(asUnsigned(chans * frames));
  std::iota(result.begin(), result.end(), first);
  return result;
}

// A buffer that names one the host doesn't have
struct MissingBuffer : client::MemoryBufferAdaptor
{
  MissingBuffer() : client::MemoryBufferAdaptor(2, 3, 44100.0) {}
  bool exists() const override { return false; }
};

// Buffers that can't be queried against series of frames of frameSize values,
// with the errors they should get
inline std::vector<
    std::pair<std::shared_ptr<const client::BufferAdaptor>, std::string>>
unusableSeriesQueries(index frameSize)
{
  return {{nullptr, client::NoBuffer},
          {std::make_shared<MissingBuffer>(), client::InvalidBuffer},
          {buffer(frameSize, 0), client::EmptyBuffer},
          {buffer(frameSize - 1, 3), client::WrongPointSize},
          {buffer(frameSize + 1, 3), client::WrongPointSize}};
}

} // namespace testing
} // namespace fluid
