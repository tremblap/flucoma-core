#include <catch2/catch_all.hpp>
#include <SharedObjectHarness.hpp>
#include <flucoma/clients/common/MemoryBufferAdaptor.hpp>
#include <atomic>
#include <chrono>
#include <thread>

namespace fluid::client {

using namespace test;
using Catch::Matchers::ContainsSubstring;

namespace {

using SetAdaptor = NRTSharedInstanceAdaptor<dataset::DataSetClient>;
using SeriesAdaptor = NRTSharedInstanceAdaptor<dataseries::DataSeriesClient>;

rt::string key(const char* n) { return rt::string(n, FluidDefaultAllocator()); }

// two series; pooled, column 0 spans 0..10 and column 1 spans 0..40
RealMatrix seriesA() { return matrix({{0, 10}, {5, 20}}); }
RealMatrix seriesB() { return matrix({{10, 0}, {2, 40}, {4, 8}}); }

DSeries sampleSeries()
{
  DSeries s(2);
  s.addSeries("a", seriesA());
  s.addSeries("b", seriesB());
  return s;
}

// the same five rows as sampleSeries, as one DataSet
DSet sampleDataSet()
{
  RealMatrix m(5, 2);
  m(Slice(0, 2), Slice(0, 2)) <<= seriesA();
  m(Slice(2, 3), Slice(0, 2)) <<= seriesB();
  return makeDataSet(m);
}

void requireSame(RealMatrix const& a, RealMatrix const& b, double tol = 1e-12)
{
  REQUIRE(a.rows() == b.rows());
  REQUIRE(a.cols() == b.cols());
  for (index r = 0; r < a.rows(); ++r)
    for (index c = 0; c < a.cols(); ++c)
      REQUIRE(a(r, c) == Catch::Approx(b(r, c)).margin(tol));
}

RealMatrix seriesOf(DataSeriesObj& obj, const char* id)
{
  return RealMatrix(obj.client()->getDataSeries().getSeries(id));
}

RealMatrix dataOf(DataSetObj& obj)
{
  return RealMatrix(obj.client()->getDataSet().getData());
}

MessageResult<void> fit(NormalizeObj& n, const char* src)
{
  return n.call([&](auto& c) { return c.fit(InputFluidDataRef(src)); });
}

MessageResult<void> transform(NormalizeObj& n, const char* src, const char* dst)
{
  return n.call([&](auto& c) {
    return c.transform(InputFluidDataRef(src), FluidDataRef(dst));
  });
}

MessageResult<void> fitTransform(NormalizeObj& n, const char* src,
                                 const char* dst)
{
  return n.call([&](auto& c) {
    return c.fitTransform(InputFluidDataRef(src), FluidDataRef(dst));
  });
}

MessageResult<void> inverse(NormalizeObj& n, const char* src, const char* dst)
{
  return n.call([&](auto& c) {
    return c.inverseTransform(InputFluidDataRef(src), FluidDataRef(dst));
  });
}

// parameter indices in NormalizeParams (name, min, max, axis)
constexpr size_t kMin = 1, kMax = 2, kAxis = 3;

} // namespace

// What the host wrappers rely on
static_assert(IsSharedClient<FluidDataRef>::value);
static_assert(IsSharedClient<InputFluidDataRef>::value);
static_assert(IsSharedClientRef<FluidDataRef>::value);
static_assert(IsSharedClientRef<InputFluidDataRef>::value);
static_assert(std::is_default_constructible_v<FluidDataRef>);
static_assert(std::is_default_constructible_v<InputFluidDataRef>);
static_assert(std::is_constructible_v<FluidDataRef, const char*>);
static_assert(std::is_constructible_v<InputFluidDataRef, const char*>);

// ---------------------------------------------------------------------------
// the registry
// ---------------------------------------------------------------------------

TEST_CASE("Registry: objects are found by name while they exist",
          "[SharedRegistry]")
{
  CHECK_FALSE(SetAdaptor::lookup(key("reg-nothing")));
  {
    DataSetObj a("reg-a");
    REQUIRE(SetAdaptor::lookup(key("reg-a")));
    CHECK(a.client() == SetAdaptor::lookup(key("reg-a")));
  }
  CHECK_FALSE(SetAdaptor::lookup(key("reg-a"))); // gone with its owner
}

TEST_CASE("Registry: owners of one name share one instance until the last "
          "goes",
          "[SharedRegistry]")
{
  DataSetObj a("reg-shared");
  DataSetObj b("reg-shared");
  CHECK(a.client() == b.client());
  a.release();
  CHECK(b.client());
  b.release();
  CHECK_FALSE(SetAdaptor::lookup(key("reg-shared")));
}

TEST_CASE("Registry: a name whose owner went while a message still held it "
          "is not a trap",
          "[SharedRegistry]")
{
  // e.g. a fit running on a worker thread while the user deletes the dataset.
  // The entry used to be left empty, and the next lookup() of the name, or the
  // next object created with it, dereferenced a null pointer.
  DataSetObj a("reg-stale");
  auto       handler = a.client();
  a.release();
  CHECK(SetAdaptor::lookup(key("reg-stale")) == handler); // alive via handler
  handler.reset();                                        // message finishes

  CHECK_FALSE(SetAdaptor::lookup(key("reg-stale")));
  CHECK_FALSE(SetAdaptor::lookup(key("reg-stale"))); // repeatable

  DataSetObj again("reg-stale");
  auto       fresh = again.client();
  REQUIRE(fresh);
  CHECK(SetAdaptor::lookup(key("reg-stale")) == fresh);
  again.release();
  CHECK(SetAdaptor::lookup(key("reg-stale")) == fresh); // `fresh` keeps it alive
  fresh.reset();
  CHECK_FALSE(SetAdaptor::lookup(key("reg-stale")));
}

TEST_CASE("Registry: assigning over an adaptor leaves nothing that can crash "
          "a later lookup",
          "[SharedRegistry]")
{
  DataSetObj a("reg-assign-a");
  DataSetObj b("reg-assign-b");
  *a.adaptor() = *b.adaptor(); // a's old client loses its last owner
  CHECK_FALSE(SetAdaptor::lookup(key("reg-assign-a")));
  CHECK(SetAdaptor::lookup(key("reg-assign-b"))); // b is unaffected
  DataSetObj again("reg-assign-a");
  CHECK(again.client()); // the name can be used again
}

TEST_CASE("Registry: a parameter set orphaned by assignment doesn't leave a "
          "trap for the next object of that name",
          "[SharedRegistry]")
{
  // ParamAliasAdaptor keeps its own table, with the same weak entries. Assigning
  // one adaptor over another drops the old shared parameters without running
  // the destructor that removes their entry.
  using Params = SetAdaptor::ParamSetType;
  auto& descriptors = dataset::DataSetClient::getParameterDescriptors();

  Params keeper(descriptors, FluidDefaultAllocator());
  Params victim(descriptors, FluidDefaultAllocator());
  keeper.setFixedParameterValues<NameFetcher>(false, "params-keeper");
  victim.setFixedParameterValues<NameFetcher>(false, "params-victim");
  CHECK(victim.lookup(key("params-victim")).ok());

  victim = keeper; // "params-victim" loses its last owner, entry left behind

  CHECK_FALSE(victim.lookup(key("params-victim")).ok()); // not "found" any more
  Params again(descriptors, FluidDefaultAllocator());
  again.setFixedParameterValues<NameFetcher>(false, "params-victim"); // used to crash
  CHECK(again.lookup(key("params-victim")).ok());
  CHECK(std::string(again.get<0>()) == "params-victim");
}

TEST_CASE("Registry: lookupBoth reports a name in either, both or neither "
          "registry",
          "[SharedRegistry]")
{
  using SetClient = dataset::DataSetClient;
  using SeriesClient = dataseries::DataSeriesClient;
  {
    auto r = lookupBoth<SetClient, SeriesClient>(key("reg-both"));
    CHECK_FALSE(r.first);
    CHECK_FALSE(r.second);
  }
  DataSetObj d("reg-both");
  {
    auto r = lookupBoth<SetClient, SeriesClient>(key("reg-both"));
    CHECK(r.first);
    CHECK_FALSE(r.second);
  }
  DataSeriesObj s("reg-both");
  {
    auto r = lookupBoth<SetClient, SeriesClient>(key("reg-both"));
    CHECK(r.first);
    CHECK(r.second);
  }
  d.release();
  {
    // the order of the type arguments decides the order of the pair
    auto r = lookupBoth<SeriesClient, SetClient>(key("reg-both"));
    CHECK(r.first);
    CHECK_FALSE(r.second);
  }
}

TEST_CASE("Registry: threads creating, finding and destroying one name "
          "together",
          "[SharedRegistry][threads]")
{
  std::atomic<bool> stop{false};
  std::atomic<long> missing{0}, ops{0};

  auto worker = [&] {
    while (!stop)
    {
      DataSetObj mine("reg-hot");
      // we own one, so the name has to resolve, whatever the others do
      if (!mine.client()) ++missing;
      if (!SetAdaptor::lookup(key("reg-hot"))) ++missing;
      if (!InputFluidDataRef("reg-hot").get().lock().dataset) ++missing;
      ++ops;
    }
  };

  std::thread t1(worker), t2(worker), t3(worker);
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  stop = true;
  t1.join();
  t2.join();
  t3.join();
  CHECK(missing.load() == 0);
  CHECK(ops.load() > 0);
  CHECK_FALSE(SetAdaptor::lookup(key("reg-hot"))); // and nothing left behind
}

// ---------------------------------------------------------------------------
// the ref
// ---------------------------------------------------------------------------

TEST_CASE("FluidDataRef: constructed and renamed like any shared client ref",
          "[FluidDataRef]")
{
  FluidDataRef dst;
  CHECK(std::string(dst.name()).empty());
  dst.set("x");
  CHECK(std::string(dst.name()) == "x");
  InputFluidDataRef src("7"); // SuperCollider hands over an integer id
  CHECK(std::string(src.name()) == "7");
}

TEST_CASE("FluidDataRef: lock() says which kinds a name refers to",
          "[FluidDataRef]")
{
  using impl::DataKind;
  InputFluidDataRef ref("ref-kinds");
  CHECK(ref.get().lock().kind() == DataKind::kNone);

  DataSetObj d("ref-kinds");
  {
    auto h = ref.get().lock();
    CHECK(h.kind() == DataKind::kDataSet);
    CHECK(h.dataset);
    CHECK_FALSE(h.dataseries);
  }
  DataSeriesObj s("ref-kinds");
  CHECK(ref.get().lock().kind() == DataKind::kBoth);
  d.release();
  CHECK(ref.get().lock().kind() == DataKind::kDataSeries);
  s.release();
  CHECK(ref.get().lock().kind() == DataKind::kNone);
}

// ---------------------------------------------------------------------------
// snapshots and block transfers
// ---------------------------------------------------------------------------

TEST_CASE("DataSnapshot: a missing or doubly-used name is refused, by name",
          "[DataSnapshot]")
{
  auto none = DataSnapshot::of(InputFluidDataRef("snap-none"));
  CHECK_FALSE(none.ok());
  CHECK_THAT(none.error(), ContainsSubstring("'snap-none'"));

  DataSetObj    d("snap-dup");
  DataSeriesObj s("snap-dup");
  auto          both = DataSnapshot::of(InputFluidDataRef("snap-dup"));
  CHECK_FALSE(both.ok());
  CHECK_THAT(both.error(), ContainsSubstring("'snap-dup'"));
  CHECK_THAT(both.error(), ContainsSubstring("both"));
}

TEST_CASE("DataSnapshot: reads a DataSet as one block and a DataSeries one "
          "block per series",
          "[DataSnapshot]")
{
  DataSetObj    d("snap-set");
  DataSeriesObj s("snap-series");
  d.client()->setDataSet(sampleDataSet());
  s.client()->setDataSeries(sampleSeries());

  auto set = DataSnapshot::of(InputFluidDataRef("snap-set"));
  REQUIRE(set.ok());
  CHECK(set.kind() == impl::DataKind::kDataSet);
  CHECK(set.size() == 5);
  CHECK(set.dims() == 2);
  std::vector<index> setRows;
  set.forEachBlock([&](InputRealMatrixView b) { setRows.push_back(b.rows()); });
  CHECK(setRows == std::vector<index>{5});

  auto series = DataSnapshot::of(InputFluidDataRef("snap-series"));
  REQUIRE(series.ok());
  CHECK(series.kind() == impl::DataKind::kDataSeries);
  CHECK(series.size() == 2);
  CHECK(series.dims() == 2);
  std::vector<index> seriesRows;
  series.forEachBlock(
      [&](InputRealMatrixView b) { seriesRows.push_back(b.rows()); });
  CHECK(seriesRows == std::vector<index>{2, 3}); // in id order
}

TEST_CASE("DataSnapshot: is a copy, unaffected by later changes to the "
          "object",
          "[DataSnapshot]")
{
  DataSeriesObj s("snap-copy");
  s.client()->setDataSeries(sampleSeries());
  auto snap = DataSnapshot::of(InputFluidDataRef("snap-copy"));
  s.client()->setDataSeries(DSeries(2)); // emptied afterwards
  CHECK(snap.size() == 2);
  CHECK(snap.flatten().rows() == 5);
}

TEST_CASE("DataSnapshot: flatten stacks every block into one matrix",
          "[DataSnapshot]")
{
  DataSetObj    d("flat-set");
  DataSeriesObj s("flat-series");
  d.client()->setDataSet(sampleDataSet());
  s.client()->setDataSeries(sampleSeries());

  auto fromSet = DataSnapshot::of(InputFluidDataRef("flat-set")).flatten();
  auto fromSeries = DataSnapshot::of(InputFluidDataRef("flat-series")).flatten();
  REQUIRE(fromSeries.rows() == 5);
  REQUIRE(fromSeries.cols() == 2);
  requireSame(fromSeries, fromSet); // same rows, same order
  CHECK(fromSeries(0, 1) == 10);
  CHECK(fromSeries(2, 0) == 10); // first frame of series "b"
  CHECK(fromSeries(4, 1) == 8);  // last frame of series "b"
}

TEST_CASE("BlockTransfer: source and destination must be the same kind, and "
          "both must exist",
          "[BlockTransfer]")
{
  DataSetObj    d("xfer-set");
  DataSeriesObj s("xfer-series");

  CHECK(BlockTransfer::make(InputFluidDataRef("xfer-set"),
                            FluidDataRef("xfer-set"))
            .ok());
  CHECK(BlockTransfer::make(InputFluidDataRef("xfer-series"),
                            FluidDataRef("xfer-series"))
            .ok());

  auto mismatch = BlockTransfer::make(InputFluidDataRef("xfer-set"),
                                      FluidDataRef("xfer-series"));
  CHECK_FALSE(mismatch.ok());
  CHECK_THAT(mismatch.error(), ContainsSubstring("'xfer-set'"));
  CHECK_THAT(mismatch.error(), ContainsSubstring("'xfer-series'"));

  auto noSource = BlockTransfer::make(InputFluidDataRef("xfer-nothing"),
                                      FluidDataRef("xfer-set"));
  CHECK_FALSE(noSource.ok());
  CHECK_THAT(noSource.error(), ContainsSubstring("'xfer-nothing'"));
  auto noDest = BlockTransfer::make(InputFluidDataRef("xfer-set"),
                                    FluidDataRef("xfer-nothing"));
  CHECK_FALSE(noDest.ok());
  CHECK_THAT(noDest.error(), ContainsSubstring("'xfer-nothing'"));
}

TEST_CASE("BlockTransfer: a name used by both kinds is settled by the other "
          "argument",
          "[BlockTransfer]")
{
  DataSetObj    twinSet("xfer-twin");
  DataSeriesObj twinSeries("xfer-twin");
  DataSetObj    onlySet("xfer-only-set");
  DataSeriesObj onlySeries("xfer-only-series");
  twinSet.client()->setDataSet(sampleDataSet());
  twinSeries.client()->setDataSeries(sampleSeries());

  SECTION("ambiguous source, series destination")
  {
    auto t = BlockTransfer::make(InputFluidDataRef("xfer-twin"),
                                 FluidDataRef("xfer-only-series"));
    REQUIRE(t.ok());
    CHECK(t.source().kind() == impl::DataKind::kDataSeries);
    CHECK(t.source().size() == 2);
  }
  SECTION("ambiguous source, dataset destination")
  {
    auto t = BlockTransfer::make(InputFluidDataRef("xfer-twin"),
                                 FluidDataRef("xfer-only-set"));
    REQUIRE(t.ok());
    CHECK(t.source().kind() == impl::DataKind::kDataSet);
    CHECK(t.source().size() == 5);
  }
  SECTION("ambiguous destination, series source")
  {
    auto t = BlockTransfer::make(InputFluidDataRef("xfer-only-series"),
                                 FluidDataRef("xfer-twin"));
    REQUIRE(t.ok());
    CHECK(t.source().kind() == impl::DataKind::kDataSeries);
  }
  SECTION("both ambiguous cannot be settled")
  {
    auto t = BlockTransfer::make(InputFluidDataRef("xfer-twin"),
                                 FluidDataRef("xfer-twin"));
    CHECK_FALSE(t.ok());
    CHECK_THAT(t.error(), ContainsSubstring("'xfer-twin'"));
    CHECK_THAT(t.error(), ContainsSubstring("both"));
  }
}

TEST_CASE("BlockTransfer: map replaces the destination only if every block "
          "succeeds",
          "[BlockTransfer]")
{
  DataSeriesObj src("map-src"), dst("map-dst");
  src.client()->setDataSeries(sampleSeries());
  DSeries untouched(2);
  untouched.addSeries("keep", seriesA());
  dst.client()->setDataSeries(untouched);

  auto t = BlockTransfer::make(InputFluidDataRef("map-src"),
                               FluidDataRef("map-dst"));
  REQUIRE(t.ok());
  int  seen = 0;
  bool done = t.map(2, [&](InputRealMatrixView, RealMatrixView) {
    return ++seen < 2; // the second block gives up
  });
  CHECK_FALSE(done);
  CHECK(dst.client()->getDataSeries().size() == 1); // still just "keep"

  // and the output can have a different number of columns
  done = t.map(1, [&](InputRealMatrixView in, RealMatrixView out) {
    for (index r = 0; r < in.rows(); ++r) out(r, 0) = in(r, 0) + in(r, 1);
    return true;
  });
  CHECK(done);
  CHECK(dst.client()->getDataSeries().size() == 2);
  CHECK(dst.client()->getDataSeries().dims() == 1);
  CHECK(seriesOf(dst, "b")(1, 0) == 42);
}

TEST_CASE("BlockTransfer: source and destination can be the same object",
          "[BlockTransfer]")
{
  DataSeriesObj s("map-same-series");
  DataSetObj    d("map-same-set");
  s.client()->setDataSeries(sampleSeries());
  d.client()->setDataSet(sampleDataSet());

  auto doubleIt = [](InputRealMatrixView in, RealMatrixView out) {
    for (index r = 0; r < in.rows(); ++r)
      for (index c = 0; c < in.cols(); ++c) out(r, c) = 2 * in(r, c);
    return true;
  };
  REQUIRE(BlockTransfer::make(InputFluidDataRef("map-same-series"),
                              FluidDataRef("map-same-series"))
              .map(2, doubleIt));
  REQUIRE(BlockTransfer::make(InputFluidDataRef("map-same-set"),
                              FluidDataRef("map-same-set"))
              .map(2, doubleIt));
  CHECK(seriesOf(s, "b")(1, 1) == 80);
  CHECK(dataOf(d)(3, 1) == 80);
}

// ---------------------------------------------------------------------------
// Normalize on both kinds
// ---------------------------------------------------------------------------

TEST_CASE("Normalize: fits a DataSeries by pooling every frame of every "
          "series",
          "[Normalize]")
{
  DataSeriesObj src("norm-src"), dst("norm-dst");
  NormalizeObj  n("norm-model");
  src.client()->setDataSeries(sampleSeries());
  dst.client()->setDataSeries(DSeries(2));

  REQUIRE(fit(n, "norm-src").ok());
  REQUIRE(transform(n, "norm-src", "norm-dst").ok());

  requireSame(seriesOf(dst, "a"), matrix({{0, 0.25}, {0.5, 0.5}}));
  requireSame(seriesOf(dst, "b"), matrix({{1, 0}, {0.2, 1}, {0.4, 0.2}}));
  // the destination has the same ids, in the same order. (getDataSeries()
  // returns a copy, so keep it alive while looking at views into it)
  auto copy = dst.client()->getDataSeries();
  auto ids = copy.getIds();
  REQUIRE(ids.size() == 2);
  CHECK(ids(0) == "a");
  CHECK(ids(1) == "b");
}

TEST_CASE("Normalize: a DataSet and a DataSeries holding the same rows give "
          "the same fit and the same output",
          "[Normalize]")
{
  DataSetObj    setSrc("eq-set"), setDst("eq-set-out");
  DataSeriesObj seriesSrc("eq-series"), seriesDst("eq-series-out");
  setSrc.client()->setDataSet(sampleDataSet());
  setDst.client()->setDataSet(DSet(2));
  seriesSrc.client()->setDataSeries(sampleSeries());
  seriesDst.client()->setDataSeries(DSeries(2));

  auto axis = GENERATE(index(0), index(1));
  NormalizeObj onSet("eq-model-set"), onSeries("eq-model-series");
  onSet.setParam<kAxis>(axis);
  onSeries.setParam<kAxis>(axis);
  onSet.setParam<kMin>(-1.0);
  onSeries.setParam<kMin>(-1.0);

  REQUIRE(fitTransform(onSet, "eq-set", "eq-set-out").ok());
  REQUIRE(fitTransform(onSeries, "eq-series", "eq-series-out").ok());

  RealMatrix fromSet = dataOf(setDst);
  RealMatrix a = seriesOf(seriesDst, "a"), b = seriesOf(seriesDst, "b");
  requireSame(RealMatrix(fromSet(Slice(0, 2), Slice(0, 2))), a);
  requireSame(RealMatrix(fromSet(Slice(2, 3), Slice(0, 2))), b);
}

TEST_CASE("Normalize: the all axis scales every column by one global range",
          "[Normalize]")
{
  DataSeriesObj src("all-src"), dst("all-dst");
  NormalizeObj  n("all-model");
  src.client()->setDataSeries(sampleSeries());
  dst.client()->setDataSeries(DSeries(2));
  n.setParam<kAxis>(index(1));

  REQUIRE(fit(n, "all-src").ok());
  REQUIRE(transform(n, "all-src", "all-dst").ok());
  // global min 0 and max 40
  requireSame(seriesOf(dst, "a"), matrix({{0, 0.25}, {0.125, 0.5}}));
  requireSame(seriesOf(dst, "b"), matrix({{0.25, 0}, {0.05, 1}, {0.1, 0.2}}));
}

TEST_CASE("Normalize: inverse transform restores the data", "[Normalize]")
{
  DataSeriesObj s("inv-series"), sOut("inv-series-out"), sBack("inv-series-back");
  DataSetObj    d("inv-set"), dOut("inv-set-out"), dBack("inv-set-back");
  s.client()->setDataSeries(sampleSeries());
  sOut.client()->setDataSeries(DSeries(2));
  sBack.client()->setDataSeries(DSeries(2));
  d.client()->setDataSet(sampleDataSet());
  dOut.client()->setDataSet(DSet(2));
  dBack.client()->setDataSet(DSet(2));

  NormalizeObj n("inv-model");
  n.setParam<kMin>(-3.0);
  n.setParam<kMax>(7.0);
  REQUIRE(fit(n, "inv-series").ok());
  REQUIRE(transform(n, "inv-series", "inv-series-out").ok());
  REQUIRE(inverse(n, "inv-series-out", "inv-series-back").ok());
  requireSame(seriesOf(sBack, "a"), seriesA(), 1e-9);
  requireSame(seriesOf(sBack, "b"), seriesB(), 1e-9);

  REQUIRE(fit(n, "inv-set").ok());
  REQUIRE(transform(n, "inv-set", "inv-set-out").ok());
  REQUIRE(inverse(n, "inv-set-out", "inv-set-back").ok());
  requireSame(dataOf(dBack), dataOf(d), 1e-9);
}

TEST_CASE("Normalize: transforming in place works for both kinds",
          "[Normalize]")
{
  DataSeriesObj s("place-series");
  DataSetObj    d("place-set");
  NormalizeObj  n("place-model");
  s.client()->setDataSeries(sampleSeries());
  d.client()->setDataSet(sampleDataSet());

  REQUIRE(fit(n, "place-series").ok());
  REQUIRE(transform(n, "place-series", "place-series").ok());
  requireSame(seriesOf(s, "b"), matrix({{1, 0}, {0.2, 1}, {0.4, 0.2}}));

  REQUIRE(fitTransform(n, "place-set", "place-set").ok());
  CHECK(dataOf(d)(3, 0) == Catch::Approx(0.2));
}

TEST_CASE("Normalize: fitTransform equals fit then transform, and asks for a "
          "usable destination before fitting",
          "[Normalize]")
{
  DataSeriesObj src("ft-src"), dst1("ft-dst1"), dst2("ft-dst2");
  NormalizeObj  a("ft-a"), b("ft-b");
  src.client()->setDataSeries(sampleSeries());
  dst1.client()->setDataSeries(DSeries(2));
  dst2.client()->setDataSeries(DSeries(2));

  REQUIRE(fitTransform(a, "ft-src", "ft-dst1").ok());
  REQUIRE(fit(b, "ft-src").ok());
  REQUIRE(transform(b, "ft-src", "ft-dst2").ok());
  requireSame(seriesOf(dst1, "b"), seriesOf(dst2, "b"));

  // a bad destination must not change the model
  auto before = a.client()->algorithm().model();
  auto r = fitTransform(a, "ft-src", "ft-no-such-destination");
  CHECK_FALSE(r.ok());
  CHECK(a.client()->algorithm().model() == before);
}

TEST_CASE("Normalize: a fit that fails leaves the previous fit in place",
          "[Normalize]")
{
  DataSeriesObj good("keep-good"), out("keep-out");
  DataSeriesObj empty("keep-empty-series");
  DataSetObj    emptySet("keep-empty-set");
  NormalizeObj  n("keep-model");
  good.client()->setDataSeries(sampleSeries());
  out.client()->setDataSeries(DSeries(2));
  REQUIRE(fit(n, "keep-good").ok());
  auto before = n.client()->algorithm().model();

  auto r1 = fit(n, "keep-empty-series");
  CHECK_FALSE(r1.ok());
  CHECK_THAT(r1.message(), ContainsSubstring("empty"));
  auto r2 = fit(n, "keep-empty-set");
  CHECK_FALSE(r2.ok());
  CHECK(n.client()->algorithm().model() == before);

  REQUIRE(transform(n, "keep-good", "keep-out").ok());
  requireSame(seriesOf(out, "b"), matrix({{1, 0}, {0.2, 1}, {0.4, 0.2}}));
}

TEST_CASE("Normalize: sources that can't be used are refused and leave the "
          "destination alone",
          "[Normalize]")
{
  DataSeriesObj three("bad-three"), out("bad-out");
  DataSetObj    set("bad-set");
  NormalizeObj  n("bad-model");
  DSeries       wide(3);
  RealMatrix    w = matrix({{1, 2, 3}, {4, 5, 6}});
  wide.addSeries("w", w);
  three.client()->setDataSeries(wide);
  DSeries keep(2);
  keep.addSeries("keep", seriesA());
  out.client()->setDataSeries(keep);
  set.client()->setDataSet(sampleDataSet());

  // not fitted yet
  auto unfitted = transform(n, "bad-three", "bad-out");
  CHECK_FALSE(unfitted.ok());
  CHECK_THAT(unfitted.message(), ContainsSubstring("fitted"));

  REQUIRE(fit(n, "bad-set").ok()); // two columns
  auto wrongSize = transform(n, "bad-three", "bad-out");
  CHECK_FALSE(wrongSize.ok());
  CHECK(out.client()->getDataSeries().size() == 1); // untouched

  // kinds that differ
  auto mismatch = transform(n, "bad-set", "bad-out");
  CHECK_FALSE(mismatch.ok());
  CHECK_THAT(mismatch.message(), ContainsSubstring("same kind"));
}

TEST_CASE("Normalize: a name used by both kinds is an error for fit, and is "
          "settled by the other argument for transform",
          "[Normalize]")
{
  DataSetObj    twinSet("amb-twin");
  DataSeriesObj twinSeries("amb-twin");
  DataSeriesObj out("amb-out");
  NormalizeObj  n("amb-model");
  twinSet.client()->setDataSet(sampleDataSet());
  twinSeries.client()->setDataSeries(sampleSeries());
  out.client()->setDataSeries(DSeries(2));

  auto ambiguous = fit(n, "amb-twin");
  CHECK_FALSE(ambiguous.ok());
  CHECK_THAT(ambiguous.message(), ContainsSubstring("'amb-twin'"));

  CHECK_FALSE(fit(n, "amb-nothing").ok()); // a missing source is not "ambiguous"

  // fit from the unambiguous series, then transform the ambiguous name into a
  // series destination: it must be read as the series
  DataSeriesObj plain("amb-plain");
  plain.client()->setDataSeries(sampleSeries());
  REQUIRE(fit(n, "amb-plain").ok());
  REQUIRE(transform(n, "amb-twin", "amb-out").ok());
  CHECK(out.client()->getDataSeries().size() == 2);
}

TEST_CASE("Normalize: a model survives dump and load, for both axes",
          "[Normalize]")
{
  auto axis = GENERATE(index(0), index(1));
  DataSeriesObj src("dump-src"), outA("dump-out-a"), outB("dump-out-b");
  src.client()->setDataSeries(sampleSeries());
  outA.client()->setDataSeries(DSeries(2));
  outB.client()->setDataSeries(DSeries(2));

  NormalizeObj original("dump-model-a"), copy("dump-model-b");
  original.setParam<kAxis>(axis);
  REQUIRE(fit(original, "dump-src").ok());
  auto dumped = original.call([](auto& c) { return c.dump(); });
  REQUIRE(dumped.ok());
  auto loaded = copy.call([&](auto& c) { return c.load(dumped.value()); });
  REQUIRE(loaded.ok());

  REQUIRE(transform(original, "dump-src", "dump-out-a").ok());
  REQUIRE(transform(copy, "dump-src", "dump-out-b").ok());
  requireSame(seriesOf(outA, "b"), seriesOf(outB, "b"));
}

TEST_CASE("Normalize: points through buffers use one model for the whole call",
          "[Normalize]")
{
  DataSeriesObj src("pt-src");
  NormalizeObj  n("pt-model");
  src.client()->setDataSeries(sampleSeries());
  REQUIRE(fit(n, "pt-src").ok());

  auto in = std::make_shared<MemoryBufferAdaptor>(1, 2, 44100.0);
  auto out = std::make_shared<MemoryBufferAdaptor>(1, 2, 44100.0);
  {
    BufferAdaptor::Access w(in.get());
    w.samps(0)(0) = 5;
    w.samps(0)(1) = 20;
  }
  std::shared_ptr<const BufferAdaptor> constIn = in;
  std::shared_ptr<BufferAdaptor>       mutOut = out;

  auto r = n.call([&](auto& c) { return c.transformPoint(constIn, mutOut); });
  REQUIRE(r.ok());
  {
    BufferAdaptor::ReadAccess rd(out.get());
    CHECK(rd.samps(0)(0) == Catch::Approx(0.5));
    CHECK(rd.samps(0)(1) == Catch::Approx(0.5));
  }
  std::shared_ptr<const BufferAdaptor> constOut = out;
  auto                                 back = std::make_shared<MemoryBufferAdaptor>(1, 2, 44100.0);
  std::shared_ptr<BufferAdaptor>       mutBack = back;
  REQUIRE(n.call([&](auto& c) {
               return c.inverseTransformPoint(constOut, mutBack);
             }).ok());
  {
    BufferAdaptor::ReadAccess rd(back.get());
    CHECK(rd.samps(0)(0) == Catch::Approx(5));
    CHECK(rd.samps(0)(1) == Catch::Approx(20));
  }
}

TEST_CASE("Normalize: a refit on one thread while another reads the model "
          "(as the realtime query does)",
          "[Normalize][threads]")
{
  DataSeriesObj narrow("race-narrow"), wide("race-wide");
  DSeries       n3(3), n5(5);
  RealMatrix    m3 = matrix({{0, 1, 2}, {10, 11, 12}});
  RealMatrix    m5 = matrix({{100, 101, 102, 103, 104}, {500, 501, 502, 503, 504}});
  n3.addSeries("s", m3);
  n5.addSeries("s", m5);
  narrow.client()->setDataSeries(n3);
  wide.client()->setDataSeries(n5);
  NormalizeObj model("race-model");
  REQUIRE(fit(model, "race-narrow").ok());

  std::atomic<bool> stop{false};
  std::atomic<long> wrong{0}, reads{0};
  auto              reader = [&] {
    while (!stop)
    {
      auto c = model.client(); // what the query's get().lock() does
      auto m = c->algorithm().model();
      if (!m->initialized()) continue;
      index      d = m->dims();
      RealVector lo(d), out(d);
      m->dataMin(lo);
      if (!m->processFrame(lo, out) || std::abs(out(0)) > 1e-9) ++wrong;
      ++reads;
    }
  };
  std::thread r1(reader), r2(reader);
  auto        until =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
  bool flip = false;
  while (std::chrono::steady_clock::now() < until)
  {
    // the writer runs the real message, as an NRT thread would
    fit(model, flip ? "race-narrow" : "race-wide");
    flip = !flip;
  }
  stop = true;
  r1.join();
  r2.join();
  CHECK(wrong.load() == 0);
  CHECK(reads.load() > 0);
}

} // namespace fluid::client
