#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>
#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/common/MemoryBufferAdaptor.hpp>
#include <flucoma/clients/rt/AudioTransportClient.hpp>
#include <flucoma/clients/rt/LoudnessClient.hpp>
#include <flucoma/clients/rt/VoiceAllocatorClient.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using fluid::FluidTensorView;
using fluid::client::BufferT;
using fluid::client::FluidContext;
using fluid::client::InputBufferT;
using fluid::client::LongRuntimeMaxParam;
using fluid::client::MemoryBufferAdaptor;
using fluid::client::NRTThreadedVoiceAllocator;
using fluid::client::NRTVoiceAllocator;
using fluid::client::NRTVoiceAllocatorParams;
using fluid::client::Result;
using fluid::client::VoiceAllocatorClient;
namespace va = fluid::client::voiceallocator;

// BufVoiceAllocator parameters: two inputs and the range they share, three
// outputs, then the real-time client's own parameters
constexpr size_t kFreqIn = 0, kMagIn = 1, kStartFrame = 2, kNumFrames = 3,
                 kStartChan = 4, kNumChans = 5;
constexpr size_t kFreqOut = 6, kMagOut = 7, kStateOut = 8;
template <size_t N>
constexpr size_t RT = NRTVoiceAllocator::ParamOffset + N;

constexpr double kFree = 0, kAttack = 1, kSustain = 2, kRelease = 3;

// the control rate of a BufSineFeature analysis with a hop of 512
constexpr double kSampleRate = 44100.0 / 512;

struct Peak
{
  float freq;
  float mag;
};

// peaks per frame, as BufSineFeature would find them
using Score = std::vector<std::vector<Peak>>;

// one vector of values over time per channel
using Channels = std::vector<std::vector<float>>;

struct Voices
{ Channels freqs, mags, states; };

using Buffer = std::shared_ptr<MemoryBufferAdaptor>;

Buffer makeBuffer(fluid::index frames, fluid::index chans,
                  double sampleRate = kSampleRate)
{
  auto b = std::make_shared<MemoryBufferAdaptor>(chans, frames, sampleRate);
  b->resize(frames, chans, sampleRate); // the constructor ignores sampleRate
  return b;
}

// Peak buffers laid out as BufSineFeature writes them: one frame per analysis
// frame, one channel per peak, unused peaks as zeros
std::pair<Buffer, Buffer> toBuffers(const Score& score, fluid::index nChans)
{
  auto frames = static_cast<fluid::index>(score.size());
  auto freqs = makeBuffer(frames, nChans), mags = makeBuffer(frames, nChans);
  for (fluid::index t = 0; t < frames; ++t)
    for (size_t i = 0; i < score[t].size(); ++i)
    {
      auto chan = static_cast<fluid::index>(i);
      freqs->samps(chan)(t) = score[t][i].freq;
      mags->samps(chan)(t) = score[t][i].mag;
    }
  return {freqs, mags};
}

Channels channels(const MemoryBufferAdaptor& b)
{
  Channels result;
  for (fluid::index c = 0; c < b.numChans(); ++c)
  {
    auto samps = b.samps(c);
    result.emplace_back(samps.begin(), samps.end());
  }
  return result;
}

struct Settings
{
  fluid::index numVoices = 3;
  fluid::index prioritised = 0;
  fluid::index minTrackLen = 1;
};

// The client as a host object holds it: built once from default parameters,
// then given one job per process call with that job's own parameters
class BufVoiceAllocatorHarness
{
public:
  using ParamSetType = NRTThreadedVoiceAllocator::ParamSetType;

  BufVoiceAllocatorHarness()
      : mDefaults{NRTVoiceAllocatorParams, fluid::FluidDefaultAllocator()},
        mJob{NRTVoiceAllocatorParams, fluid::FluidDefaultAllocator()},
        mClient{mDefaults, FluidContext()}
  {
    mJob.keepConstrained(true); // as hosts do
    mClient.setSynchronous(true);
    useOutputs(true, true, true);
  }

  BufVoiceAllocatorHarness(const BufVoiceAllocatorHarness&) = delete;
  BufVoiceAllocatorHarness& operator=(const BufVoiceAllocatorHarness&) = delete;

  template <size_t N, typename T>
  void set(T value)
  { mJob.template set<N>(std::move(value), nullptr); }

  void configure(const Settings& s)
  {
    set<RT<va::kNVoices>>(LongRuntimeMaxParam(s.numVoices, s.numVoices));
    set<RT<va::kPrioritisedVoices>>(s.prioritised);
    set<RT<va::kMinTrackLen>>(s.minTrackLen);
  }

  void setInputs(const std::pair<Buffer, Buffer>& peaks)
  {
    set<kFreqIn>(InputBufferT::type(peaks.first));
    set<kMagIn>(InputBufferT::type(peaks.second));
  }

  void useOutputs(bool freqs, bool mags, bool states)
  {
    set<kFreqOut>(freqs ? BufferT::type(mFreqOut) : nullptr);
    set<kMagOut>(mags ? BufferT::type(mMagOut) : nullptr);
    set<kStateOut>(states ? BufferT::type(mStateOut) : nullptr);
  }

  Result process()
  {
    mClient.enqueue(mJob);
    return mClient.process();
  }

  Voices voices() const
  { return {channels(*mFreqOut), channels(*mMagOut), channels(*mStateOut)}; }

  const MemoryBufferAdaptor& freqOut() const { return *mFreqOut; }
  const MemoryBufferAdaptor& stateOut() const { return *mStateOut; }

private:
  ParamSetType              mDefaults;
  ParamSetType              mJob;
  NRTThreadedVoiceAllocator mClient;
  Buffer                    mFreqOut{makeBuffer(1, 1)};
  Buffer                    mMagOut{makeBuffer(1, 1)};
  Buffer                    mStateOut{makeBuffer(1, 1)};
};

// The same score through the real-time client, one list per frame, in float
// like the buffers
Voices realTime(const Score& score, fluid::index nChans, const Settings& s)
{
  VoiceAllocatorClient::ParamSetType params{
      VoiceAllocatorClient::getParameterDescriptors(),
      fluid::FluidDefaultAllocator()};
  params.template set<va::kNVoices>(
      LongRuntimeMaxParam(s.numVoices, s.numVoices), nullptr);
  params.template set<va::kPrioritisedVoices>(fluid::index{s.prioritised},
                                              nullptr);
  params.template set<va::kMinTrackLen>(fluid::index{s.minTrackLen}, nullptr);
  VoiceAllocatorClient client{params, FluidContext()};
  FluidContext         context;

  auto   n = static_cast<size_t>(s.numVoices);
  Voices result{Channels(n), Channels(n), Channels(n)};
  for (auto& frame : score)
  {
    std::vector<float> freqs(static_cast<size_t>(nChans), 0),
        mags(static_cast<size_t>(nChans), 0), outFreqs(n), outMags(n),
        outStates(n);
    for (size_t i = 0; i < frame.size(); ++i)
    {
      freqs[i] = frame[i].freq;
      mags[i] = frame[i].mag;
    }
    auto view = [](std::vector<float>& v) {
      return FluidTensorView<float, 1>{v.data(), 0,
                                       static_cast<fluid::index>(v.size())};
    };
    std::vector<FluidTensorView<float, 1>> ins{view(freqs), view(mags)};
    std::vector<FluidTensorView<float, 1>> outs{view(outFreqs), view(outMags),
                                                view(outStates)};
    client.process(ins, outs, context);
    for (size_t v = 0; v < n; ++v)
    {
      result.freqs[v].push_back(outFreqs[v]);
      result.mags[v].push_back(outMags[v]);
      result.states[v].push_back(outStates[v]);
    }
  }
  return result;
}

// Each channel from the given frame on
Voices fromFrame(Voices v, size_t first)
{
  for (Channels* c : {&v.freqs, &v.mags, &v.states})
    for (auto& values : *c)
      values.erase(values.begin(),
                   values.begin() + static_cast<std::ptrdiff_t>(first));
  return v;
}

// Partials that start, stop, glide, outnumber three voices for a while, and
// one ending in the frame another starts. Channel order isn't frequency order.
Score busyScore()
{
  Score score(48);
  for (size_t t = 0; t < score.size(); ++t)
  {
    auto& frame = score[t];
    if (t <= 12) frame.push_back({3000, 0.2f});
    if (t >= 26) frame.push_back({5000, 0.4f});
    frame.push_back({200.0f + 3 * t, 0.5f});
    if (t >= 5 && t <= 25) frame.push_back({700, 0.3f});
    if (t == 30 || t == 31) frame.push_back({4000, 0.5f}); // a short blip
    if (t >= 10) frame.push_back({1500, 0.6f});
  }
  return score;
}

constexpr fluid::index kBusyChans = 5;

template <typename Desc, size_t... Is>
std::vector<std::string> namesImpl(const Desc& d, std::index_sequence<Is...>)
{ return {d.template get<Is>().name...}; }

template <typename Desc>
std::vector<std::string> paramNames(const Desc& d)
{
  return namesImpl(
      d, std::make_index_sequence<
             std::tuple_size<typename Desc::DescriptorType>::value>());
}

bool contains(const std::vector<std::string>& names, const std::string& name)
{ return std::find(names.begin(), names.end(), name) != names.end(); }

} // namespace

TEST_CASE("BufVoiceAllocator takes two input buffers with one range for both, "
          "three output buffers, and no padding",
          "[BufVoiceAllocator]")
{
  auto names = paramNames(NRTVoiceAllocatorParams);
  REQUIRE(names.size() == 17);
  CHECK(names[kFreqIn] == "freqIn");
  CHECK(names[kMagIn] == "magIn");
  CHECK(names[kStartFrame] == "startFrame");
  CHECK(names[kNumFrames] == "numFrames");
  CHECK(names[kStartChan] == "startChan");
  CHECK(names[kNumChans] == "numChans");
  CHECK(names[kFreqOut] == "freqOut");
  CHECK(names[kMagOut] == "magOut");
  CHECK(names[kStateOut] == "voiceState");
  CHECK(names[RT<va::kNVoices>] == "numVoices");
  CHECK(names[RT<va::kTrackProb>] == "trackProb");
  CHECK_FALSE(contains(names, "padding"));

  // control in means no analysis window, and so nothing to pad, but BufLoudness
  // (audio in, control out, no FFT) still pads
  CHECK(contains(paramNames(fluid::client::NRTLoudnessParams), "padding"));
  // and inputs that aren't control rate keep a range each
  auto transportNames = paramNames(fluid::client::NRTAudioTransportParams);
  CHECK(contains(transportNames, "startFrameA"));
  CHECK(contains(transportNames, "startFrameB"));
}

TEST_CASE("BufVoiceAllocator writes one frame per input frame and one channel "
          "per voice, at the input's sample rate",
          "[BufVoiceAllocator]")
{
  Score                    score(6, {{440, 0.25f}, {220, 0.5f}});
  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure({4});
  bufVoices.setInputs(toBuffers(score, 3));

  Result r = bufVoices.process();
  REQUIRE(r.ok());

  CHECK(bufVoices.freqOut().numFrames() == 6);
  CHECK(bufVoices.freqOut().numChans() == 4);
  CHECK(bufVoices.freqOut().sampleRate() == kSampleRate);

  auto voices = bufVoices.voices();
  CHECK(voices.freqs[0] == std::vector<float>(6, 220));
  CHECK(voices.freqs[1] == std::vector<float>(6, 440));
  CHECK(voices.mags[0][0] == Catch::Approx(0.5));
  CHECK(voices.mags[1][0] == Catch::Approx(0.25));
  std::vector<float> attackThenSustain{kAttack,  kSustain, kSustain,
                                       kSustain, kSustain, kSustain};
  CHECK(voices.states[0] == attackThenSustain);
  CHECK(voices.states[1] == attackThenSustain);
  CHECK(voices.states[2] == std::vector<float>(6, kFree));
  CHECK(voices.states[3] == std::vector<float>(6, kFree));
}

TEST_CASE("BufVoiceAllocator gives the real-time client's voices, without its "
          "minTrackLen - 1 frame delay",
          "[BufVoiceAllocator]")
{
  Settings s;
  s.numVoices = 3;
  s.prioritised = GENERATE(0, 1);
  s.minTrackLen = GENERATE(1, 3);
  INFO("prioritisedVoices " << s.prioritised << ", minTrackLen "
                            << s.minTrackLen);

  Score                    score = busyScore();
  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure(s);
  bufVoices.setInputs(toBuffers(score, kBusyChans));
  REQUIRE(bufVoices.process().ok());

  // the real-time client voices each partial minTrackLen - 1 frames late, so
  // it gets that many empty frames past the end, and is read from that many
  // frames in
  auto  delay = static_cast<size_t>(s.minTrackLen - 1);
  Score flushed = score;
  flushed.resize(score.size() + delay);
  auto expected = fromFrame(realTime(flushed, kBusyChans, s), delay);
  auto actual = bufVoices.voices();
  CHECK(actual.freqs == expected.freqs);
  CHECK(actual.mags == expected.mags);
  CHECK(actual.states == expected.states);

  // and the score is busy enough to need all of the voices
  for (auto& voiceStates : actual.states)
    CHECK(std::count(voiceStates.begin(), voiceStates.end(), kAttack) > 0);
}

TEST_CASE("BufVoiceAllocator voices each partial from its first frame to its "
          "last, whatever minTrackLen",
          "[BufVoiceAllocator]")
{
  // 220 Hz throughout, 440 Hz in frames 3 to 6, and 1000 Hz and 3000 Hz in
  // one frame each, the second in the last frame
  Score score(10);
  for (size_t t = 0; t < score.size(); ++t)
  {
    score[t].push_back({220, 0.5f});
    if (t >= 3 && t <= 6) score[t].push_back({440, 0.5f});
    if (t == 5) score[t].push_back({1000, 0.5f});
    if (t == 9) score[t].push_back({3000, 0.5f});
  }

  Settings s;
  s.numVoices = 3;
  s.minTrackLen = GENERATE(2, 3, 4);
  INFO("minTrackLen " << s.minTrackLen);

  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure(s);
  bufVoices.setInputs(toBuffers(score, 3));
  REQUIRE(bufVoices.process().ok());
  auto voices = bufVoices.voices();

  std::vector<float> wholeBuffer(10, kSustain), frames3To6(10, kFree);
  wholeBuffer[0] = kAttack;
  frames3To6[3] = kAttack;
  frames3To6[4] = frames3To6[5] = frames3To6[6] = kSustain;
  frames3To6[7] = kRelease;
  CHECK(voices.states[0] == wholeBuffer);
  CHECK(voices.freqs[0] == std::vector<float>(10, 220));
  CHECK(voices.states[1] == frames3To6);
  CHECK(voices.freqs[1][3] == 440);
  CHECK(voices.freqs[1][6] == 440);
  // a single frame is shorter than minTrackLen, so it gets no voice, and the
  // frames past the end of the buffer don't make the last one any longer
  CHECK(voices.states[2] == std::vector<float>(10, kFree));
}

TEST_CASE("BufVoiceAllocator only reads the selected frames and channels",
          "[BufVoiceAllocator]")
{
  Score    score = busyScore();
  Settings s;

  BufVoiceAllocatorHarness plain;
  plain.configure(s);
  plain.setInputs(toBuffers(score, kBusyChans));
  REQUIRE(plain.process().ok());

  // the same peaks in the middle of bigger buffers, surrounded by loud
  // partials that would take voices if they were read
  fluid::index before = 3, after = 2, chansBefore = 1, chansAfter = 2;
  auto         frames = static_cast<fluid::index>(score.size());
  auto [freqs, mags] =
      toBuffers(Score(static_cast<size_t>(before + frames + after),
                      std::vector<Peak>(chansBefore + kBusyChans + chansAfter,
                                        Peak{100, 1})),
                chansBefore + kBusyChans + chansAfter);
  for (fluid::index t = 0; t < frames; ++t)
    for (fluid::index c = 0; c < kBusyChans; ++c)
    {
      auto i = static_cast<size_t>(c);
      bool used = i < score[static_cast<size_t>(t)].size();
      Peak p = used ? score[static_cast<size_t>(t)][i] : Peak{0, 0};
      freqs->samps(chansBefore + c)(before + t) = p.freq;
      mags->samps(chansBefore + c)(before + t) = p.mag;
    }

  BufVoiceAllocatorHarness region;
  region.configure(s);
  region.setInputs({freqs, mags});
  region.set<kStartFrame>(before);
  region.set<kNumFrames>(frames);
  region.set<kStartChan>(chansBefore);
  region.set<kNumChans>(kBusyChans);
  REQUIRE(region.process().ok());

  CHECK(region.voices().freqs == plain.voices().freqs);
  CHECK(region.voices().mags == plain.voices().mags);
  CHECK(region.voices().states == plain.voices().states);
}

TEST_CASE("BufVoiceAllocator applies its one range to both input buffers",
          "[BufVoiceAllocator]")
{
  // a partial gliding up in channel 1 as its magnitude rises, and another
  // partial in channel 0, so that a buffer read from the wrong frame or
  // channel would show
  auto freqs = makeBuffer(4, 2), mags = makeBuffer(4, 2);
  for (fluid::index t = 0; t < 4; ++t)
  {
    freqs->samps(0)(t) = 440;
    freqs->samps(1)(t) = 220.0f + 10 * t;
    mags->samps(0)(t) = 0.1f;
    mags->samps(1)(t) = 0.5f + 0.1f * t;
  }
  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure({1});

  SECTION("startFrame and startChan")
  {
    bufVoices.setInputs({freqs, mags});
    bufVoices.set<kStartFrame>(1);
    bufVoices.set<kStartChan>(1);
    REQUIRE(bufVoices.process().ok());
    auto voices = bufVoices.voices();
    CHECK(voices.freqs[0] == std::vector<float>{230, 240, 250});
    CHECK(voices.mags[0][0] == Catch::Approx(0.6));
    CHECK(voices.mags[0][2] == Catch::Approx(0.8));
  }

  SECTION("numFrames and numChans, which both buffers must have")
  {
    auto small = makeBuffer(3, 1);
    for (auto smallOne : {kFreqIn, kMagIn})
    {
      INFO("the small buffer is input " << smallOne);
      bufVoices.setInputs(smallOne == kFreqIn ? std::pair{small, mags}
                                              : std::pair{freqs, small});
      bufVoices.set<kNumFrames>(4);
      bufVoices.set<kNumChans>(-1);
      CHECK_FALSE(bufVoices.process().ok());
      bufVoices.set<kNumFrames>(-1);
      bufVoices.set<kNumChans>(2);
      CHECK_FALSE(bufVoices.process().ok());
    }
  }
}

TEST_CASE("BufVoiceAllocator takes the number of voices from each job",
          "[BufVoiceAllocator]")
{
  Score                    score(4, {{220, 0.5f}, {440, 0.5f}});
  BufVoiceAllocatorHarness bufVoices; // built with the default, one voice
  bufVoices.setInputs(toBuffers(score, 2));

  bufVoices.configure({2});
  REQUIRE(bufVoices.process().ok());
  CHECK(bufVoices.stateOut().numChans() == 2);
  CHECK(bufVoices.voices().freqs ==
        Channels{std::vector<float>(4, 220), std::vector<float>(4, 440)});

  bufVoices.configure({5});
  REQUIRE(bufVoices.process().ok());
  CHECK(bufVoices.stateOut().numChans() == 5);
  auto voices = bufVoices.voices();
  CHECK(voices.freqs[0] == std::vector<float>(4, 220));
  CHECK(voices.freqs[1] == std::vector<float>(4, 440));
  for (size_t v = 2; v < 5; ++v)
    CHECK(voices.states[v] == std::vector<float>(4, kFree));
}

TEST_CASE("BufVoiceAllocator gives the same result each time it processes the "
          "same job",
          "[BufVoiceAllocator]")
{
  Settings s;
  s.minTrackLen = 3;
  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure(s);
  bufVoices.setInputs(toBuffers(busyScore(), kBusyChans));

  REQUIRE(bufVoices.process().ok());
  auto first = bufVoices.voices();

  REQUIRE(bufVoices.process().ok());
  CHECK(bufVoices.voices().freqs == first.freqs);
  CHECK(bufVoices.voices().states == first.states);

  // nothing carries over from a different job either
  bufVoices.setInputs(toBuffers(Score(10, {{1234, 0.7f}}), 1));
  REQUIRE(bufVoices.process().ok());
  bufVoices.setInputs(toBuffers(busyScore(), kBusyChans));
  REQUIRE(bufVoices.process().ok());
  CHECK(bufVoices.voices().freqs == first.freqs);
  CHECK(bufVoices.voices().states == first.states);
}

TEST_CASE("BufVoiceAllocator only writes the outputs it is given",
          "[BufVoiceAllocator]")
{
  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure({2});
  bufVoices.setInputs(toBuffers(Score(3, {{220, 0.5f}}), 1));

  bufVoices.useOutputs(false, false, true);
  REQUIRE(bufVoices.process().ok());
  CHECK(bufVoices.voices().states ==
        Channels{{kAttack, kSustain, kSustain}, std::vector<float>(3, kFree)});
  CHECK(bufVoices.freqOut().numFrames() == 1); // untouched

  bufVoices.useOutputs(false, false, false);
  CHECK_FALSE(bufVoices.process().ok());
}

TEST_CASE("BufVoiceAllocator uses the frames and channels both inputs have",
          "[BufVoiceAllocator]")
{
  // a third peak and two more frames in the frequency buffer only
  auto freqs = makeBuffer(10, 3), mags = makeBuffer(8, 2);
  for (fluid::index t = 0; t < 10; ++t)
  {
    freqs->samps(0)(t) = 220;
    freqs->samps(1)(t) = 440;
    freqs->samps(2)(t) = 880;
  }
  for (fluid::index t = 0; t < 8; ++t)
  {
    mags->samps(0)(t) = 0.5;
    mags->samps(1)(t) = 0.5;
  }

  BufVoiceAllocatorHarness bufVoices;
  bufVoices.configure({3});
  bufVoices.setInputs({freqs, mags});
  REQUIRE(bufVoices.process().ok());

  CHECK(bufVoices.freqOut().numFrames() == 8);
  auto voices = bufVoices.voices();
  CHECK(voices.freqs[0] == std::vector<float>(8, 220));
  CHECK(voices.freqs[1] == std::vector<float>(8, 440));
  CHECK(voices.states[2] == std::vector<float>(8, kFree));
}
