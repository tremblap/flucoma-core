#define CATCH_CONFIG_MAIN
#include <catch2/catch_all.hpp>
#include <flucoma/clients/common/FluidContext.hpp>
#include <flucoma/clients/rt/VoiceAllocatorClient.hpp>
#include <flucoma/data/FluidTensor.hpp>
#include <vector>

namespace {

using fluid::FluidTensorView;
using fluid::algorithm::VoiceState;
using fluid::client::FluidContext;
using fluid::client::LongRuntimeMaxParam;
using fluid::client::VoiceAllocatorClient;
namespace va = fluid::client::voiceallocator;

// the voice state output values
constexpr double kFree = 0, kAttack = 1, kSustain = 2, kRelease = 3,
                 kStolen = 4;
static_assert(static_cast<int>(VoiceState::kFreeState) == kFree &&
              static_cast<int>(VoiceState::kAttackState) == kAttack &&
              static_cast<int>(VoiceState::kSustainState) == kSustain &&
              static_cast<int>(VoiceState::kReleaseState) == kRelease &&
              static_cast<int>(VoiceState::kStolenState) == kStolen);

struct Peak
{
  double freq;
  double mag; // linear amplitude
};

struct Voices
{ std::vector<double> freqs, mags, states; };

using Frame = std::vector<double>;

FluidTensorView<double, 1> view(Frame& v)
{ return {v.data(), 0, static_cast<fluid::index>(v.size())}; }

// Drives the client the way hosts do: a frequency list and a magnitude list
// in, padded with zeros to a fixed size, then frequency, magnitude and state
// lists out, sized by the maximum number of voices
class VoiceAllocatorHarness
{
public:
  // like an object box argument, numVoices also sets the maximum, unless given
  explicit VoiceAllocatorHarness(fluid::index numVoices,
                                 fluid::index maxVoices = -1)
      : mMaxVoices{maxVoices < 0 ? numVoices : maxVoices},
        mParams{VoiceAllocatorClient::getParameterDescriptors(),
                fluid::FluidDefaultAllocator()},
        mClient{initParams(numVoices), FluidContext()}
  {}

  VoiceAllocatorHarness(const VoiceAllocatorHarness&) = delete;
  VoiceAllocatorHarness& operator=(const VoiceAllocatorHarness&) = delete;

  template <size_t N, typename T>
  void set(T value)
  { mParams.template set<N>(std::move(value), nullptr); }

  template <size_t N>
  auto get() const
  { return mParams.template get<N>(); }

  void setNumVoices(fluid::index n)
  { set<va::kNVoices>(LongRuntimeMaxParam(n, mMaxVoices)); }

  void clear() { mClient.template invoke<0>(mClient); }

  Voices process(const std::vector<Peak>& peaks)
  {
    REQUIRE(peaks.size() <= kListSize);
    Frame freqs(kListSize, 0), mags(kListSize, 0);
    for (size_t i = 0; i < peaks.size(); ++i)
    {
      freqs[i] = peaks[i].freq;
      mags[i] = peaks[i].mag;
    }
    auto  nMax = static_cast<size_t>(mMaxVoices);
    Frame outFreqs(nMax), outMags(nMax), outStates(nMax);
    std::vector<FluidTensorView<double, 1>> ins{view(freqs), view(mags)};
    std::vector<FluidTensorView<double, 1>> outs{view(outFreqs), view(outMags),
                                                 view(outStates)};
    mClient.process(ins, outs, mContext);

    auto nVoices = static_cast<size_t>(mClient.controlChannelsOut().size);
    REQUIRE(nVoices <= nMax);
    outFreqs.resize(nVoices);
    outMags.resize(nVoices);
    outStates.resize(nVoices);
    return {outFreqs, outMags, outStates};
  }

  const VoiceAllocatorClient& client() const { return mClient; }

private:
  static constexpr size_t kListSize = 8;

  // as a host object does: arguments first, then constrain from then on,
  // all before the client is built
  VoiceAllocatorClient::ParamSetType& initParams(fluid::index numVoices)
  {
    mParams.template set<va::kNVoices>(
        LongRuntimeMaxParam(numVoices, mMaxVoices), nullptr);
    mParams.keepConstrained(true);
    return mParams;
  }

  fluid::index                       mMaxVoices;
  VoiceAllocatorClient::ParamSetType mParams;
  VoiceAllocatorClient               mClient;
  FluidContext                       mContext;
};

} // namespace

TEST_CASE("VoiceAllocator takes frequency and magnitude lists, and outputs "
          "frequency, magnitude and state per voice",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(3, 6);
  CHECK(voices.client().controlChannelsIn() == 2);
  CHECK(voices.client().controlChannelsOut().count == 3);
  CHECK(voices.client().controlChannelsOut().size == 3);
  CHECK(voices.client().maxControlChannelsOut() == 6);
}

TEST_CASE("VoiceAllocator gives new partials free voices, lowest frequency "
          "first, then sustains them",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(4);

  auto out = voices.process({{440, 0.25}, {220, 0.5}});
  CHECK(out.states == Frame{kAttack, kAttack, kFree, kFree});
  CHECK(out.freqs == Frame{220, 440, 0, 0});
  CHECK(out.mags[0] == Catch::Approx(0.5));
  CHECK(out.mags[1] == Catch::Approx(0.25));

  for (int frame = 1; frame < 4; ++frame)
  {
    out = voices.process({{440, 0.25}, {220, 0.5}});
    INFO("frame " << frame);
    CHECK(out.states == Frame{kSustain, kSustain, kFree, kFree});
    CHECK(out.freqs == Frame{220, 440, 0, 0});
    CHECK(out.mags[0] == Catch::Approx(0.5));
    CHECK(out.mags[1] == Catch::Approx(0.25));
  }
}

TEST_CASE("VoiceAllocator ignores list entries with zero frequency or "
          "magnitude",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(3);
  auto                  out = voices.process({{330, 0}, {0, 0.5}, {550, 0.5}});
  CHECK(out.states == Frame{kAttack, kFree, kFree});
  CHECK(out.freqs[0] == 550);
}

TEST_CASE("VoiceAllocator releases a voice for one frame when its partial "
          "ends, then frees it",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2);
  for (int frame = 0; frame < 3; ++frame) voices.process({{300, 0.5}});

  auto out = voices.process({});
  CHECK(out.states == Frame{kRelease, kFree});
  // a release still carries the last frequency and magnitude
  CHECK(out.freqs[0] == 300);
  CHECK(out.mags[0] == Catch::Approx(0.5));

  out = voices.process({});
  CHECK(out.states == Frame{kFree, kFree});
}

TEST_CASE("VoiceAllocator keeps a gliding partial on the same voice",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2);
  for (int frame = 0; frame < 10; ++frame)
  {
    double freq = 400 + 5 * frame;
    auto   out = voices.process({{freq, 0.5}});
    INFO("frame " << frame);
    CHECK(out.states == Frame{frame ? kSustain : kAttack, kFree});
    CHECK(out.freqs[0] == freq);
  }
}

TEST_CASE("VoiceAllocator checks voice inclusion tolerances",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(3);
  voices.set<va::kBirthLowThreshold>(-90);
  voices.set<va::kBirthHighTreshold>(-90);
  voices.set<va::kTrackMagRange>(10);
  voices.set<va::kTrackFreqRange>(10);

  SECTION("one voice glides within freq, the other out of freq")
  {
    for (int frame = 0; frame < 10; ++frame)
    {
      double freq = 400 + 9 * frame;
      double freq2 = 500 + 11 * frame;
      auto   out = voices.process({{freq, 0.5}, {freq2, 0.5}});
      INFO("frame " << frame);
      CHECK(out.freqs[0] == freq);
      CHECK(out.freqs[frame % 2 + 1] == freq2);
      if (frame > 0)
      {
        CHECK(out.states ==
              Frame{frame ? kSustain : kAttack,
                    (frame % 2) ? kRelease : kAttack,
                    (frame % 2) ? kAttack : (frame == 0 ? 1 : kRelease)});
      }
    }
  }

  voices.clear();

  SECTION("one voice glides within amp, the other out of amp")
  {
    for (int frame = 0; frame < 10; ++frame)
    {
      double amp = pow(10, ((-9 / 20.0) * frame));   // 9dB per steop
      double amp2 = pow(10, ((-11 / 20.0) * frame)); // 11dB per step
      auto   out = voices.process({{444, amp}, {555, amp2}});
      INFO("frame " << frame);
      CHECK(out.mags[0] == Catch::Approx(amp));
      CHECK(out.mags[frame % 2 + 1] == Catch::Approx(amp2));
      if (frame > 0)
      {
        CHECK(out.states ==
              Frame{kSustain, (frame % 2) ? kRelease : kAttack,
                    (frame % 2) ? kAttack : (frame == 0 ? 1 : kRelease)});
      }
    }
  }
}

TEST_CASE("VoiceAllocator gives the voices to the prioritised partials when "
          "there are more partials than voices",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2);
  std::vector<Peak>     peaks{{300, 0.8}, {100, 0.1}, {200, 0.4}};

  SECTION("lowest frequencies")
  {
    voices.set<va::kPrioritisedVoices>(0);
    auto out = voices.process(peaks);
    CHECK(out.freqs == Frame{100, 200});
    CHECK(out.states == Frame{kAttack, kAttack});
  }

  SECTION("loudest magnitudes")
  {
    voices.set<va::kPrioritisedVoices>(1);
    auto out = voices.process(peaks);
    CHECK(out.freqs == Frame{300, 200});
    CHECK(out.states == Frame{kAttack, kAttack});
  }
}

TEST_CASE("VoiceAllocator only steals a voice released in the same frame when "
          "no other voice is free",
          "[VoiceAllocator]")
{
  SECTION("one voice: the new partial steals it")
  {
    VoiceAllocatorHarness voices(1);
    for (int frame = 0; frame < 3; ++frame) voices.process({{300, 0.5}});

    // the 300Hz partial ends as an unrelated one starts
    auto out = voices.process({{3000, 0.5}});
    CHECK(out.states == Frame{kStolen});
    CHECK(out.freqs == Frame{3000});

    out = voices.process({{3000, 0.5}});
    CHECK(out.states == Frame{kSustain});
    CHECK(out.freqs == Frame{3000});
  }

  SECTION("two voices: the new partial takes the free one")
  {
    VoiceAllocatorHarness voices(2);
    for (int frame = 0; frame < 3; ++frame) voices.process({{300, 0.5}});

    auto out = voices.process({{3000, 0.5}});
    CHECK(out.states == Frame{kRelease, kAttack});
    CHECK(out.freqs == Frame{300, 3000});

    out = voices.process({{3000, 0.5}, {600, 0.5}});
    CHECK(out.states == Frame{kAttack, kSustain});
    CHECK(out.freqs == Frame{600, 3000});

    out = voices.process({{600, 0.5}});
    CHECK(out.states == Frame{kSustain, kRelease});
    CHECK(out.freqs == Frame{600, 3000});

    out = voices.process({{0, 0}});
    CHECK(out.states == Frame{kRelease, kFree});
    CHECK(out.freqs == Frame{600, 3000});
  }
}

TEST_CASE("VoiceAllocator waits minTrackLen frames before voicing a partial, "
          "and never voices shorter ones",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2);
  CHECK(voices.client().latency() == 0);
  voices.set<va::kMinTrackLen>(3);
  // the delay below, in frames, which BufVoiceAllocator compensates for
  CHECK(voices.client().latency() == 2);

  auto glide = [](int frame) { return 500.0 + 10 * frame; };

  for (int frame = 0; frame < 8; ++frame)
  {
    std::vector<Peak> peaks{{glide(frame), 0.5}};
    if (frame == 2 || frame == 3) peaks.push_back({2000, 0.5}); // too short
    auto out = voices.process(peaks);

    INFO("frame " << frame);
    if (frame < 2) { CHECK(out.states == Frame{kFree, kFree}); }
    else
    {
      // voices report the partial as it was minTrackLen - 1 frames ago
      CHECK(out.states == Frame{frame == 2 ? kAttack : kSustain, kFree});
      CHECK(out.freqs[0] == glide(frame - 2));
    }
  }
}

TEST_CASE("VoiceAllocator resizes its outputs when numVoices changes, up to "
          "its maximum",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2, 4);
  voices.process({{220, 0.5}, {440, 0.5}});
  auto out = voices.process({{220, 0.5}, {440, 0.5}});
  CHECK(out.states == Frame{kSustain, kSustain});

  voices.setNumVoices(4);
  out = voices.process({{220, 0.5}, {440, 0.5}});
  CHECK(voices.client().controlChannelsOut().count == 3);
  CHECK(voices.client().controlChannelsOut().size == 4);
  CHECK(voices.client().maxControlChannelsOut() == 4);
  // allocation starts over with the new number of voices
  CHECK(out.states == Frame{kAttack, kAttack, kFree, kFree});
  CHECK(out.freqs == Frame{220, 440, 0, 0});

  voices.setNumVoices(6);
  CHECK(voices.get<va::kNVoices>() == 4);
}

TEST_CASE("VoiceAllocator frees and zeroes every voice on clear",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(3);
  voices.process({{220, 0.5}, {440, 0.5}});
  voices.process({{220, 0.5}, {440, 0.5}});

  voices.clear();
  auto out = voices.process({});
  CHECK(out.states == Frame{kFree, kFree, kFree});
  CHECK(out.freqs == Frame{0, 0, 0});
  CHECK(out.mags == Frame{0, 0, 0});
}

TEST_CASE("VoiceAllocator starts tracking over on clear, as a new one would",
          "[VoiceAllocator]")
{
  VoiceAllocatorHarness voices(2);
  voices.set<va::kMinTrackLen>(3);
  for (int frame = 0; frame < 5; ++frame)
    voices.process({{220, 0.5}, {440, 0.5}});
  REQUIRE(voices.process({{220, 0.5}, {440, 0.5}}).states ==
          Frame{kSustain, kSustain});

  voices.clear();

  VoiceAllocatorHarness fresh(2);
  fresh.set<va::kMinTrackLen>(3);

  for (int frame = 0; frame < 10; ++frame)
  {
    std::vector<Peak> peaks{{220, 0.5}, {440, 0.5}};
    if (frame >= 4 && frame < 8) peaks.push_back({110, 0.5});
    auto out = voices.process(peaks);
    auto expected = fresh.process(peaks);

    INFO("frame " << frame);
    // the partials still sounding are new tracks again, so they wait
    // minTrackLen - 1 frames for a voice instead of re-attacking at once
    if (frame < 2) CHECK(out.states == Frame{kFree, kFree});
    if (frame == 2) CHECK(out.states == Frame{kAttack, kAttack});
    CHECK(out.states == expected.states);
    CHECK(out.freqs == expected.freqs);
    CHECK(out.mags == expected.mags);
  }
}
