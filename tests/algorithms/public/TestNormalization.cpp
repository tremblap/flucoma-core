#include <catch2/catch_all.hpp>
#include <flucoma/algorithms/public/Normalization.hpp>
#include <flucoma/data/FluidJSON.hpp>
#include <atomic>
#include <chrono>
#include <random>
#include <thread>

namespace fluid::algorithm {

namespace {

RealMatrix randomMatrix(index rows, index cols, unsigned seed, double lo = -5,
                        double hi = 5)
{
  std::mt19937                           gen(seed);
  std::uniform_real_distribution<double> dist(lo, hi);
  RealMatrix                             m(rows, cols);
  for (index r = 0; r < rows; ++r)
    for (index c = 0; c < cols; ++c) m(r, c) = dist(gen);
  return m;
}

RealMatrix stack(std::vector<RealMatrix> const& parts)
{
  index rows = 0;
  for (auto const& p : parts) rows += p.rows();
  RealMatrix out(rows, parts.front().cols());
  index      at = 0;
  for (auto const& p : parts)
  {
    out(Slice(at, p.rows()), Slice(0, p.cols())) <<= p;
    at += p.rows();
  }
  return out;
}

void requireSame(RealMatrix const& a, RealMatrix const& b, double tol = 1e-12)
{
  REQUIRE(a.rows() == b.rows());
  REQUIRE(a.cols() == b.cols());
  for (index r = 0; r < a.rows(); ++r)
    for (index c = 0; c < a.cols(); ++c)
      REQUIRE(a(r, c) == Catch::Approx(b(r, c)).margin(tol));
}

RealMatrix applyTo(Normalization const& n, RealMatrix const& in,
                 bool inverse = false)
{
  RealMatrix out(in.rows(), in.cols());
  REQUIRE(n.process(in, out, inverse));
  return out;
}

Normalization fitBlocks(std::vector<RealMatrix> const& blocks, double min,
                        double max, NormalizationAxis axis)
{
  Normalization n;
  n.beginFit(min, max, axis);
  for (auto const& b : blocks) REQUIRE(n.accumulate(b));
  REQUIRE(n.endFit());
  return n;
}

} // namespace

TEST_CASE("Normalization: fitting block by block matches fitting the pooled "
          "data",
          "[Normalization]")
{
  std::vector<RealMatrix> blocks{randomMatrix(7, 3, 1), randomMatrix(4, 3, 2),
                                 randomMatrix(1, 3, 3)};
  RealMatrix              pooled = stack(blocks);

  Normalization batch;
  batch.init(-1, 2, pooled);
  auto blockwise = fitBlocks(blocks, -1, 2, NormalizationAxis::kColumn);

  REQUIRE(blockwise.dims() == 3);
  RealMatrix probe = randomMatrix(9, 3, 4, -8, 8);
  requireSame(applyTo(blockwise, probe), applyTo(batch, probe));
  requireSame(applyTo(blockwise, probe, true), applyTo(batch, probe, true));
}

TEST_CASE("Normalization: the order and blocking of the data doesn't change a "
          "fit",
          "[Normalization]")
{
  auto axis = GENERATE(NormalizationAxis::kColumn, NormalizationAxis::kAll);
  std::vector<RealMatrix> blocks{randomMatrix(5, 4, 11), randomMatrix(2, 4, 12),
                                 randomMatrix(6, 4, 13)};
  std::vector<RealMatrix> shuffled{blocks[2], blocks[0], blocks[1]};
  std::vector<RealMatrix> whole{stack(blocks)};

  RealMatrix probe = randomMatrix(5, 4, 14);
  auto       a = applyTo(fitBlocks(blocks, 0, 1, axis), probe);
  requireSame(a, applyTo(fitBlocks(shuffled, 0, 1, axis), probe));
  requireSame(a, applyTo(fitBlocks(whole, 0, 1, axis), probe));
}

TEST_CASE("Normalization: column axis scales each column by its own range",
          "[Normalization]")
{
  RealMatrix m = {{0, 10}, {5, 20}, {-4, 8}};
  auto       n = fitBlocks({m}, 0, 1, NormalizationAxis::kColumn);
  RealVector lo(2), hi(2);
  n.getDataMin(lo);
  n.getDataMax(hi);
  CHECK(lo(0) == -4);
  CHECK(hi(0) == 5);
  CHECK(lo(1) == 8);
  CHECK(hi(1) == 20);
  auto out = applyTo(n, m);
  CHECK(out(0, 0) == Catch::Approx(4.0 / 9));
  CHECK(out(1, 0) == Catch::Approx(1.0));
  CHECK(out(2, 0) == Catch::Approx(0.0));
  CHECK(out(1, 1) == Catch::Approx(1.0));
  CHECK(out(2, 1) == Catch::Approx(0.0));
}

TEST_CASE("Normalization: all axis uses one min and max for every column, "
          "stored as constant vectors",
          "[Normalization]")
{
  RealMatrix m = {{0, 10}, {5, 20}, {-4, 8}};
  // pooled over two blocks, to make sure the extremes are found across them
  RealMatrix first(m(Slice(0, 1), Slice(0, 2)));
  RealMatrix rest(m(Slice(1, 2), Slice(0, 2)));
  auto       n = fitBlocks({first, rest}, 0, 1, NormalizationAxis::kAll);
  RealVector lo(2), hi(2);
  n.getDataMin(lo);
  n.getDataMax(hi);
  CHECK(lo(0) == -4);
  CHECK(lo(1) == -4);
  CHECK(hi(0) == 20);
  CHECK(hi(1) == 20);
  auto out = applyTo(n, m);
  CHECK(out(0, 1) == Catch::Approx(14.0 / 24));
  CHECK(out(1, 1) == Catch::Approx(1.0));
  CHECK(out(2, 0) == Catch::Approx(0.0));
}

TEST_CASE("Normalization: inverse undoes the transform", "[Normalization]")
{
  auto axis = GENERATE(NormalizationAxis::kColumn, NormalizationAxis::kAll);
  RealMatrix m = randomMatrix(8, 3, 21, -3, 9);
  auto       n = fitBlocks({m}, -2, 6, axis);
  requireSame(applyTo(n, applyTo(n, m), true), m, 1e-9);

  RealVector in(3), mid(3), back(3);
  in <<= m.row(2);
  REQUIRE(n.processFrame(in, mid, false));
  REQUIRE(n.processFrame(mid, back, true));
  for (index i = 0; i < 3; ++i) CHECK(back(i) == Catch::Approx(in(i)));
}

TEST_CASE("Normalization: a constant column maps to the minimum instead of "
          "dividing by zero",
          "[Normalization]")
{
  RealMatrix m = {{3, 1}, {3, 2}, {3, 5}};
  auto       n = fitBlocks({m}, 0.25, 1, NormalizationAxis::kColumn);
  auto       out = applyTo(n, m);
  for (index r = 0; r < 3; ++r) CHECK(out(r, 0) == Catch::Approx(0.25));
}

TEST_CASE("Normalization: empty blocks are ignored, and fitting nothing "
          "fails without disturbing the previous fit",
          "[Normalization]")
{
  RealMatrix m = randomMatrix(4, 2, 31);
  auto       n = fitBlocks({m}, 0, 1, NormalizationAxis::kColumn);
  auto       before = applyTo(n, m);

  Normalization fresh;
  fresh.beginFit(0, 1);
  CHECK(fresh.accumulate(RealMatrix(0, 5))); // no rows: nothing to learn
  CHECK(fresh.accumulate(RealMatrix(3, 0))); // no columns: ditto
  CHECK_FALSE(fresh.endFit());
  CHECK_FALSE(fresh.initialized());

  // fitting scratch objects never touches `n`
  requireSame(applyTo(n, m), before);

  // empty blocks between real ones change nothing
  Normalization withGaps;
  withGaps.beginFit(0, 1);
  CHECK(withGaps.accumulate(RealMatrix(0, 2)));
  CHECK(withGaps.accumulate(m));
  CHECK(withGaps.accumulate(RealMatrix(0, 2)));
  REQUIRE(withGaps.endFit());
  requireSame(applyTo(withGaps, m), before);
}

TEST_CASE("Normalization: blocks with different column counts are refused",
          "[Normalization]")
{
  Normalization n;
  n.beginFit(0, 1);
  CHECK(n.accumulate(randomMatrix(3, 4, 41)));
  CHECK_FALSE(n.accumulate(randomMatrix(3, 5, 42)));
  // the refused block left the statistics so far intact
  REQUIRE(n.endFit());
  CHECK(n.dims() == 4);
}

TEST_CASE("Normalization: sizes are checked against the model that does the "
          "work",
          "[Normalization]")
{
  Normalization unfitted;
  RealVector    v(3), w(3);
  CHECK_FALSE(unfitted.processFrame(v, w));
  RealMatrix a(2, 3), b(2, 3);
  CHECK_FALSE(unfitted.process(a, b));

  auto n = fitBlocks({randomMatrix(4, 3, 51)}, 0, 1, NormalizationAxis::kColumn);
  RealVector small(2), out(2);
  CHECK_FALSE(n.processFrame(small, out)); // wrong number of columns
  RealMatrix wide(2, 4), wideOut(2, 4);
  CHECK_FALSE(n.process(wide, wideOut));
  RealMatrix mismatched(2, 3), wrongOut(3, 3);
  CHECK_FALSE(n.process(mismatched, wrongOut));
  CHECK(n.processFrame(v, w));
}

TEST_CASE("Normalization: a model survives a round trip through JSON",
          "[Normalization]")
{
  auto axis = GENERATE(NormalizationAxis::kColumn, NormalizationAxis::kAll);
  RealMatrix m = randomMatrix(9, 4, 61, -7, 3);
  auto       n = fitBlocks({m}, -1, 1, axis);

  nlohmann::json j = n;
  REQUIRE(check_json(j, n));
  Normalization restored = j.get<Normalization>();

  REQUIRE(restored.initialized());
  CHECK(restored.dims() == 4);
  CHECK(restored.getMin() == -1);
  CHECK(restored.getMax() == 1);
  RealMatrix probe = randomMatrix(5, 4, 62, -10, 10);
  requireSame(applyTo(restored, probe), applyTo(n, probe));
  requireSame(applyTo(restored, probe, true), applyTo(n, probe, true));
}

TEST_CASE("Normalization: JSON written before the axis existed still loads",
          "[Normalization]")
{
  // the layout the original (column-only) implementation wrote
  nlohmann::json j = {{"cols", 2},
                      {"data_min", {0.0, 10.0}},
                      {"data_max", {4.0, 30.0}},
                      {"min", 0.0},
                      {"max", 1.0}};
  Normalization  n = j.get<Normalization>();
  REQUIRE(n.initialized());
  RealMatrix in = {{2, 20}};
  auto       out = applyTo(n, in);
  CHECK(out(0, 0) == Catch::Approx(0.5));
  CHECK(out(0, 1) == Catch::Approx(0.5));
}

TEST_CASE("Normalization: clear unfits the model but keeps its column count",
          "[Normalization]")
{
  auto n = fitBlocks({randomMatrix(4, 3, 71)}, 0, 1, NormalizationAxis::kColumn);
  n.clear();
  CHECK_FALSE(n.initialized());
  CHECK(n.dims() == 3);
  RealVector v(3), w(3);
  CHECK_FALSE(n.processFrame(v, w));
  n.clear(); // clearing twice is harmless
  CHECK_FALSE(n.initialized());
}

TEST_CASE("Normalization: setMin and setMax rescale the output range",
          "[Normalization]")
{
  RealMatrix m = {{0}, {10}};
  auto       n = fitBlocks({m}, 0, 1, NormalizationAxis::kColumn);
  n.setMin(-1);
  n.setMax(3);
  auto out = applyTo(n, m);
  CHECK(out(0, 0) == Catch::Approx(-1));
  CHECK(out(1, 0) == Catch::Approx(3));
}

TEST_CASE("Normalization: a model taken before a refit is not changed by it",
          "[Normalization][threads]")
{
  auto n = fitBlocks({randomMatrix(4, 3, 81)}, 0, 1, NormalizationAxis::kColumn);
  auto held = n.model();
  REQUIRE(held->dims() == 3);

  n = fitBlocks({randomMatrix(4, 5, 82)}, 0, 1, NormalizationAxis::kColumn);
  CHECK(n.dims() == 5);
  CHECK(held->dims() == 3); // still what it was
  RealVector in(3), out(3);
  CHECK(held->processFrame(in, out));

  n.clear();
  CHECK(held->initialized());
  CHECK(held->processFrame(in, out));
}

TEST_CASE("Normalization: copying shares the fit, assigning publishes it",
          "[Normalization]")
{
  RealMatrix m = randomMatrix(4, 3, 91);
  auto       a = fitBlocks({m}, 0, 1, NormalizationAxis::kColumn);
  Normalization copy(a);
  requireSame(applyTo(copy, m), applyTo(a, m));

  Normalization b;
  CHECK_FALSE(b.initialized());
  b = a;
  CHECK(b.initialized());
  Normalization c;
  c = std::move(b);
  requireSame(applyTo(c, m), applyTo(a, m));
}

TEST_CASE("Normalization: readers see a whole, consistent model while it is "
          "refitted, loaded and cleared on another thread",
          "[Normalization][threads]")
{
  // Two fits with very different column counts and value ranges. A reader that
  // mixed statistics from both (or used a freed one) would get a wrong answer
  // or crash; run under ThreadSanitizer to also catch the races themselves.
  RealMatrix     small = randomMatrix(6, 3, 101, 0, 10);
  RealMatrix     large = randomMatrix(6, 5, 102, 100, 500);
  Normalization  shared;
  nlohmann::json asJson;
  {
    auto n = fitBlocks({large}, 0, 1, NormalizationAxis::kColumn);
    asJson = n;
  }

  std::atomic<bool> stop{false};
  std::atomic<long> wrong{0}, reads{0};

  auto reader = [&] {
    while (!stop)
    {
      auto m = shared.model();
      if (!m->initialized()) continue;
      index      d = m->dims();
      RealVector lo(d), hi(d), out(d);
      m->dataMin(lo);
      m->dataMax(hi);
      // at the fitted minimum the output is the output minimum, at the maximum
      // the output maximum; only true if the pieces belong to one model
      bool ok = m->processFrame(lo, out);
      for (index i = 0; ok && i < d; ++i) ok = std::abs(out(i)) < 1e-9;
      ok = ok && m->processFrame(hi, out);
      for (index i = 0; ok && i < d; ++i) ok = std::abs(out(i) - 1) < 1e-9;
      if (!ok) ++wrong;
      ++reads;
    }
  };

  std::thread r1(reader), r2(reader);
  auto        until = std::chrono::steady_clock::now() +
               std::chrono::milliseconds(300);
  int step = 0;
  while (std::chrono::steady_clock::now() < until)
  {
    switch (step++ % 4)
    {
    case 0:
      shared = fitBlocks({small}, 0, 1, NormalizationAxis::kColumn);
      break;
    case 1:
      shared = fitBlocks({large}, 0, 1, NormalizationAxis::kAll);
      break;
    case 2: shared = asJson.get<Normalization>(); break; // what load/read do
    default: shared.clear(); break;
    }
  }
  stop = true;
  r1.join();
  r2.join();
  CHECK(wrong.load() == 0);
  CHECK(reads.load() > 0);
}

} // namespace fluid::algorithm
