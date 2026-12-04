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

// FluidData: a shared-client reference that can point at *either* a DataSet or
// a DataSeries, so that one message signature works for both in every host.
//
// It is a real specialisation of SharedClientRef, so the host wrappers (which
// test IsSharedClient, construct the argument from a name or an id, and call
// .name()) treat it like any other shared object ref.
//
// It is NOT a drop-in for the single-kind idiom `if (auto p = ref.get().lock())`:
// the two kinds have separate registries (NRTSharedInstanceAdaptor<T> keeps a
// table per T), so one name can belong to a DataSet and a DataSeries at once,
// and lock() has to be able to say "neither", "one of them" or "both". Clients
// use the helpers at the bottom of this file instead of testing the pointer:
//
//   DataSnapshot::of(ref)             one consistent copy of a source
//   BlockTransfer::make(src, dst)     a source and a destination of the same
//                                     kind, and the code to map one onto the other
//   DataSnapshot::forEachBlock/flatten  read it per block, or all at once
//
// A name used by both kinds is an error for a single argument, but when a call
// has two arguments the other one decides.

#include "CommonResults.hpp"
#include "DataSeriesClient.hpp"
#include "DataSetClient.hpp"
#include "../common/SharedClientUtils.hpp"
#include "../../data/TensorTypes.hpp"
#include <memory>
#include <string>
#include <type_traits>
#include <utility>

namespace fluid {
namespace client {

struct FluidDataTag
{};

namespace impl {

enum class DataKind { kNone, kDataSet, kDataSeries, kBoth }; // the word kind was used by me in my request but maybe we should use type? it might be ambiguous

// What a name resolved to. Both pointers set means the name is used by a
// DataSet and by a DataSeries.
template <bool Const>
struct FluidDataHandle
{
  template <typename T>
  using MaybeConst = std::conditional_t<Const, const T, T>;

  using DataSetPtr = std::shared_ptr<MaybeConst<dataset::DataSetClient>>;
  using DataSeriesPtr =
      std::shared_ptr<MaybeConst<dataseries::DataSeriesClient>>;

  DataSetPtr    dataset;
  DataSeriesPtr dataseries;

  DataKind kind() const
  {
    if (dataset && dataseries) return DataKind::kBoth;
    if (dataset) return DataKind::kDataSet;
    if (dataseries) return DataKind::kDataSeries;
    return DataKind::kNone;
  }
};

template <bool Const>
class FluidDataRefBase
{
public:
  using Handle = FluidDataHandle<Const>;
  using DataSetPtr = typename Handle::DataSetPtr;
  using DataSeriesPtr = typename Handle::DataSeriesPtr;

  // what get() returns, so that `ref.get().lock()` still reads as it does for
  // SharedClientRef<T>; here the lookup happens when it is lock()ed
  class Weak
  {
  public:
    explicit Weak(rt::string name) : mName(std::move(name)) {}

    // Looks in both registries under one lock, so the answer is a consistent
    // pair, and never dereferences a stale entry
    Handle lock() const
    {
      auto found = lookupBoth<dataset::DataSetClient,
                              dataseries::DataSeriesClient>(mName);
      Handle h;
      h.dataset = std::move(found.first);
      h.dataseries = std::move(found.second);
      return h;
    }

  private:
    rt::string mName;
  };

  FluidDataRefBase() {}
  FluidDataRefBase(const char* name) : mName{name, FluidDefaultAllocator()} {}

  Weak        get() const { return Weak(mName); }
  void        set(const char* name) { mName = std::string(name); }
  const char* name() const { return mName.c_str(); }

protected:
  rt::string mName;
};

} // namespace impl

// read-only flavour: used for sources
template <>
class SharedClientRef<const FluidDataTag> : public impl::FluidDataRefBase<true>
{
public:
  SharedClientRef() {}
  SharedClientRef(const char* name) : impl::FluidDataRefBase<true>(name) {}

  struct ParamType : ParamTypeBase
  {
    using type = SharedClientRef;
    constexpr ParamType(const char* name, const char* displayName)
        : ParamTypeBase(name, displayName)
    {}
    const index fixedSize = 1;
  };

  template <typename IsFixed = Fixed<false>>
  static constexpr ParamSpec<ParamType, IsFixed>
  makeParam(const char* name, const char* displayName)
  {
    return {ParamType(name, displayName), std::make_tuple(), IsFixed{}};
  }
};

// writable flavour: used for destinations
template <>
class SharedClientRef<FluidDataTag> : public impl::FluidDataRefBase<false>
{
public:
  SharedClientRef() {}
  SharedClientRef(const char* name) : impl::FluidDataRefBase<false>(name) {}

  struct ParamType : ParamTypeBase
  {
    using type = SharedClientRef;
    constexpr ParamType(const char* name, const char* displayName)
        : ParamTypeBase(name, displayName)
    {}
    const index fixedSize = 1;
  };

  template <typename IsFixed = Fixed<false>>
  static constexpr ParamSpec<ParamType, IsFixed>
  makeParam(const char* name, const char* displayName)
  {
    return {ParamType(name, displayName), std::make_tuple(), IsFixed{}};
  }
};

using FluidDataRef = SharedClientRef<FluidDataTag>;
using InputFluidDataRef = SharedClientRef<const FluidDataTag>;

namespace impl {

inline std::string quoted(const char* name)
{
  return std::string("'") + name + "'";
}

inline std::string notFoundMessage(const char* role, const char* name)
{
  return std::string(role) + " " + quoted(name) +
         " is not an existing DataSet or DataSeries";
}

inline std::string ambiguousMessage(const char* name)
{
  return quoted(name) +
         " is used by both a DataSet and a DataSeries: rename either so "
         "the intended one is not ambiguous.";
}

} // namespace impl

// A private copy of the object a source ref names, taken in one go. Reading
// from the copy means the checks a client makes (is it empty, how many columns)
// and the work it then does see the same data.
//
// The copy is one pass over the payload, which is what every DataSet consumer
// already pays (they call getDataSet()); it is not synchronised against another
// thread changing the object *while* it is copied. DataSet and DataSeries
// clients don't lock internally, so, as ever, don't modify one while another
// object is reading it.
class DataSnapshot
{
public:
  using DataSet = dataset::DataSetClient::DataSet;
  using DataSeries = dataseries::DataSeriesClient::DataSeries;
  using Kind = impl::DataKind;

  // ok() is false, with error() saying why, if the name doesn't exist or is
  // used by both kinds (a single argument can't be resolved: see BlockTransfer
  // for calls with two)
  static DataSnapshot of(InputFluidDataRef const& ref)
  {
    auto h = ref.get().lock();
    switch (h.kind())
    {
    case Kind::kDataSet: return DataSnapshot(h.dataset);
    case Kind::kDataSeries: return DataSnapshot(h.dataseries);
    case Kind::kBoth: return failed(impl::ambiguousMessage(ref.name()));
    default: return failed(impl::notFoundMessage("Source", ref.name()));
    }
  }

  bool               ok() const { return mError.empty(); }
  const std::string& error() const { return mError; }

  Kind kind() const
  {
    if (mSet) return Kind::kDataSet;
    if (mSeries) return Kind::kDataSeries;
    return Kind::kNone;
  }

  // points in a DataSet, series in a DataSeries
  index size() const
  {
    return mSet ? mSet->size() : (mSeries ? mSeries->size() : 0);
  }

  // columns
  index dims() const
  {
    return mSet ? mSet->pointSize() : (mSeries ? mSeries->pointSize() : 0);
  }

  // the right "is empty" message for whichever kind this is
  const std::string& emptyMessage() const
  {
    return mSeries ? EmptyDataSeries : EmptyDataSet;
  }

  // Calls f(InputRealMatrixView) once for a DataSet (all points), or once per
  // series for a DataSeries (that series' frames, in id order). For statistics
  // that can be pooled block by block (min, max, mean, covariance).
  template <typename F>
  void forEachBlock(F&& f) const
  {
    if (mSet) f(InputRealMatrixView(mSet->getData()));
    else if (mSeries)
      for (auto const& block : mSeries->getData()) f(InputRealMatrixView(block));
  }

  // Every block stacked into one matrix (series in id order, frames in time
  // order). For algorithms that need all the data at once (quantiles,
  // clustering, UMAP, MDS) and so can't be done block by block.
  RealMatrix flatten() const
  {
    index rows = 0;
    forEachBlock([&](InputRealMatrixView b) { rows += b.rows(); });
    RealMatrix out(rows, dims());
    index      at = 0;
    forEachBlock([&](InputRealMatrixView b) {
      if (b.rows() == 0) return;
      out(Slice(at, b.rows()), Slice(0, b.cols())) <<= b;
      at += b.rows();
    });
    return out;
  }

private:
  friend class BlockTransfer;

  DataSnapshot() = default;
  // one copy, straight from the live object
  explicit DataSnapshot(std::shared_ptr<const dataset::DataSetClient> c)
      : mSet(std::make_shared<const DataSet>(c->algorithm()))
  {}
  explicit DataSnapshot(std::shared_ptr<const dataseries::DataSeriesClient> c)
      : mSeries(std::make_shared<const DataSeries>(c->algorithm()))
  {}

  static DataSnapshot failed(std::string message)
  {
    DataSnapshot s;
    s.mError = std::move(message);
    return s;
  }

  std::shared_ptr<const DataSet>    mSet;
  std::shared_ptr<const DataSeries> mSeries;
  std::string                       mError;
};

// A source and a destination of the same kind, and the means to write a
// block-by-block transformation of one into the other.
//
// Resolution: both must exist and be the same kind. A name used by both kinds
// is settled by the other argument (a series destination makes an ambiguous
// source a series); if both are ambiguous, or the kinds differ, ok() is false
// and error() names the objects.
//
// map() builds the complete result before it touches the destination, so
// source and destination may be the same object.
class BlockTransfer
{
public:
  static BlockTransfer make(InputFluidDataRef const& srcRef,
                            FluidDataRef const&      dstRef)
  {
    BlockTransfer t;
    auto          src = srcRef.get().lock();
    auto          dst = dstRef.get().lock();
    using Kind = impl::DataKind;

    if (src.kind() == Kind::kNone)
    {
      t.mError = impl::notFoundMessage("Source", srcRef.name());
      return t;
    }
    if (dst.kind() == Kind::kNone)
    {
      t.mError = impl::notFoundMessage("Destination", dstRef.name());
      return t;
    }

    const bool asSet = src.dataset && dst.dataset;
    const bool asSeries = src.dataseries && dst.dataseries;

    if (asSet && asSeries)
    {
      t.mError = std::string("Source ") + impl::quoted(srcRef.name()) +
                 " and destination " + impl::quoted(dstRef.name()) +
                 " are each used by both a DataSet and a DataSeries: rename "
                 "one so that the type is clear";
    }
    else if (asSet)
    {
      t.mSource = DataSnapshot(src.dataset);
      t.mDestSet = dst.dataset;
    }
    else if (asSeries)
    {
      t.mSource = DataSnapshot(src.dataseries);
      t.mDestSeries = dst.dataseries;
    }
    else
    {
      auto describe = [](Kind k) {
        return k == Kind::kDataSet ? "a DataSet" : "a DataSeries";
      };
      t.mError = std::string("Source ") + impl::quoted(srcRef.name()) +
                 " is " + describe(src.kind()) + " but destination " +
                 impl::quoted(dstRef.name()) + " is " +
                 describe(dst.kind()) + ": they must be the same kind";
    }
    return t;
  }

  bool               ok() const { return mError.empty(); }
  const std::string& error() const { return mError; }

  // the consistent copy of the source that map() reads
  DataSnapshot const& source() const { return mSource; }

  // Calls f(in, out) for each block of the source, with `out` already sized
  // (in.rows() x outDims); f returns false to give up. Only if every block
  // succeeds is the destination replaced (and then in one step); false is
  // returned, and the destination left alone, otherwise.
  template <typename F>
  bool map(index outDims, F&& f) const
  {
    if (mDestSet)
    {
      auto const& ds = *mSource.mSet;
      RealMatrix  data(ds.size(), outDims);
      if (!f(InputRealMatrixView(ds.getData()), RealMatrixView(data)))
        return false;
      FluidTensor<std::string, 1> ids{ds.getIds()};
      mDestSet->setDataSet(DataSnapshot::DataSet(ids, data));
      return true;
    }
    if (mDestSeries)
    {
      auto const&                 series = *mSource.mSeries;
      DataSnapshot::DataSeries    result(outDims);
      auto                        ids = series.getIds();
      for (index i = 0; i < series.size(); ++i)
      {
        InputRealMatrixView block = series.getSeries(ids(i));
        RealMatrix          data(block.rows(), outDims);
        if (!f(block, RealMatrixView(data))) return false;
        result.addSeries(ids(i), data);
      }
      mDestSeries->setDataSeries(std::move(result));
      return true;
    }
    return false;
  }

private:
  BlockTransfer() = default;

  DataSnapshot                     mSource;
  FluidDataRef::DataSetPtr         mDestSet;
  FluidDataRef::DataSeriesPtr      mDestSeries;
  std::string                      mError;
};

} // namespace client
} // namespace fluid
