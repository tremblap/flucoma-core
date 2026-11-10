// Helpers for testing clients that live in the shared-object registry: create
// and destroy named objects the way a host wrapper does, and call messages on
// them directly.
#pragma once

#include <flucoma/clients/nrt/DataSetClient.hpp>
#include <flucoma/clients/nrt/DataSeriesClient.hpp>
#include <flucoma/clients/nrt/NormalizeClient.hpp>
#include <initializer_list>
#include <memory>
#include <string>

namespace fluid {
namespace client {
namespace test {

// Fetcher for setFixedParameterValues: the only fixed parameter is the name
template <size_t N, typename T>
struct NameFetcher;

template <size_t N>
struct NameFetcher<N, StringT>
{
  rt::string operator()(const char* n) const
  {
    return rt::string(n, FluidDefaultAllocator());
  }
};

// One registered shared object, owned like a wrapper's instance of it
template <typename Client>
class SharedObject
{
public:
  using Adaptor = NRTSharedInstanceAdaptor<Client>;
  using ProcParams = typename ClientWrapper<Client>::ParamSetType;

  explicit SharedObject(const char* name)
      : mName(name),
        mParams(Client::getParameterDescriptors(), FluidDefaultAllocator()),
        mProc(Client::getParameterDescriptors(), FluidDefaultAllocator())
  {
    mParams.template setFixedParameterValues<NameFetcher>(false, name);
    mAdaptor = std::make_unique<Adaptor>(mParams, FluidContext{});
  }

  // a strong reference to the registered instance, like a message handler holds
  typename Adaptor::ClientPointer client() const
  {
    return Adaptor::lookup(rt::string(mName.c_str(), FluidDefaultAllocator()));
  }

  // set a mutable parameter (by its index in the descriptor)
  template <size_t N, typename V>
  void setParam(V v)
  {
    mProc.template set<N>(std::move(v), nullptr);
  }

  // run a message on the shared client with the parameters set so far
  template <typename F>
  decltype(auto) call(F&& f)
  {
    auto c = client();
    c->setParams(mProc);
    return f(*c);
  }

  // drop this owner, as deleting the host object does
  void release() { mAdaptor.reset(); }

  Adaptor* adaptor() const { return mAdaptor.get(); }

  std::string const& name() const { return mName; }

private:
  std::string                    mName;
  typename Adaptor::ParamSetType mParams;
  ProcParams                     mProc;
  std::unique_ptr<Adaptor>       mAdaptor;
};

using DataSetObj = SharedObject<dataset::DataSetClient>;
using DataSeriesObj = SharedObject<dataseries::DataSeriesClient>;
using NormalizeObj = SharedObject<normalize::NormalizeClient>;

using DSet = dataset::DataSetClient::DataSet;
using DSeries = dataseries::DataSeriesClient::DataSeries;

inline RealMatrix
matrix(std::initializer_list<std::initializer_list<double>> rows)
{
  index      r = static_cast<index>(rows.size());
  index      c = static_cast<index>(rows.begin()->size());
  RealMatrix m(r, c);
  index      i = 0;
  for (auto const& row : rows)
  {
    index j = 0;
    for (double v : row) m(i, j++) = v;
    ++i;
  }
  return m;
}

// a DataSet whose points are the rows of m, named p0, p1, ...
inline DSet makeDataSet(RealMatrix const& m)
{
  DSet ds(m.cols());
  for (index r = 0; r < m.rows(); ++r)
  {
    RealVector p(m.cols());
    p <<= m.row(r);
    ds.add("p" + std::to_string(r), p);
  }
  return ds;
}

} // namespace test
} // namespace client
} // namespace fluid
