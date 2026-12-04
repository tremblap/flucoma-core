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

#include "../util/ScalerUtils.hpp"
#include "../util/FluidEigenMappings.hpp"
#include "../../data/TensorTypes.hpp"
#include <Eigen/Core>
#include <cassert>
#include <cmath>
#include <memory>

namespace fluid {
namespace algorithm {

// What a fit measures. For kAll and kColumn, there is one min and one max per
// column, so the fitted model (and its JSON) has the same shape for both, and
// nothing about the mode needs to be remembered afterwards.
// for kPoint and kSeries, fit and transform each item individually. both void the 'init' flag to avoid reuse
//  kAll:    one min and one max over every value, stored as constant vectors
//  kColumn: each column (feature) gets its own min and max, pooled over every
//           row (DataSet) or every frame of every series (DataSeries)
//  kPoint: each point is normalised by itself in a dataset // OWEN: and ??? for dataseries (independant points per series, or across all 0th, 1st, 2nd points (what happenes at the other end of diff lengh)
//  kSeries: OWEN: each series is normalised by itself?
enum class NormalizationAxis { kAll = -1, kColumn, kPoint, kSeries };

class Normalization
{
public:
  using ArrayXd = Eigen::ArrayXd;
  using ArrayXXd = Eigen::ArrayXXd;

  // The fitted state. Immutable once published, so a reader that has taken a
  // Model (see model()) can keep using it however long it likes: a refit, load
  // or clear on another thread replaces the *published* model but never
  // changes or frees one that is in use.
  class Model
  {
  public:
    bool   initialized() const { return mInitialized; }
    index  dims() const { return mDataMin.size(); }
    double min() const { return mMin; }
    double max() const { return mMax; }

    void dataMin(RealVectorView out) const
    {
      using namespace _impl;
      out <<= asFluid(mDataMin);
    }

    void dataMax(RealVectorView out) const
    {
      using namespace _impl;
      out <<= asFluid(mDataMax);
    }

    // Both return false, leaving `out` alone, unless the model is fitted and
    // the sizes match its columns. Checking here, on the same model that does
    // the work, is what makes check-then-use safe.
    bool processFrame(const RealVectorView in, RealVectorView out,
                      bool inverse = false) const
    {
      using namespace Eigen;
      using namespace _impl;
      if (!mInitialized || in.size() != dims() || out.size() != dims())
        return false;
      FluidEigenMap<Array> input = asEigen<Array>(in);
      FluidEigenMap<Array> result = asEigen<Array>(out);
      if (!inverse)
      {
        result = (input - mDataMin) / mDataRange;
        result = mMin + (result * mRange);
      }
      else
      {
        result = (input - mMin) / mRange;
        result = mDataMin + (result * mDataRange);
      }
      return true;
    }

    bool process(InputRealMatrixView in, RealMatrixView out,
                 bool inverse = false) const
    {
      using namespace Eigen;
      using namespace _impl;
      if (!mInitialized || in.cols() != dims() || out.rows() != in.rows() ||
          out.cols() != in.cols())
        return false;
      if (in.rows() == 0) return true;
      ArrayXXd input = asEigen<Array>(in);
      ArrayXXd result;
      if (!inverse)
      {
        result = (input.rowwise() - mDataMin.transpose());
        result = result.rowwise() / mDataRange.transpose();
        result = mMin + (result * mRange);
      }
      else
      {
        result = input - mMin;
        result = result / mRange;
        result = (result.rowwise() * mDataRange.transpose());
        result = (result.rowwise() + mDataMin.transpose());
      }
      out <<= asFluid(result);
      return true;
    }

  private:
    friend class Normalization;
    double  mMin{0.0};
    double  mMax{1.0};
    double  mRange{1.0};
    ArrayXd mDataMin;
    ArrayXd mDataMax;
    ArrayXd mDataRange;
    bool    mInitialized{false};
  };

  using ModelPtr = std::shared_ptr<const Model>;

  Normalization() : mModel(emptyModel()) {}

  // Copying or moving shares the (immutable) model. Assignment publishes it
  // atomically, so it is safe against a reader on another thread; this is the
  // path DataClient::load and ::read take.
  Normalization(const Normalization& other) : mModel(other.model()) {}
  Normalization(Normalization&& other) noexcept : mModel(other.model()) {}
  Normalization& operator=(const Normalization& other)
  {
    publish(other.model());
    return *this;
  }
  Normalization& operator=(Normalization&& other) noexcept
  {
    publish(other.model());
    return *this;
  }

  ModelPtr model() const { return std::atomic_load(&mModel); }

  // Fit to one matrix, one min/max per column
  void init(double min, double max, RealMatrixView in)
  {
    beginFit(min, max);
    accumulate(in);
    endFit();
  }

  // Restore from stored statistics (JSON load)
  void init(double min, double max, RealVectorView dataMin,
            RealVectorView dataMax)
  {
    using namespace Eigen;
    using namespace _impl;
    auto m = std::make_shared<Model>();
    if (dataMin.size() == dataMax.size())
    {
      m->mMin = min;
      m->mMax = max;
      m->mRange = rangeOf(min, max);
      m->mDataMin = asEigen<Array>(dataMin);
      m->mDataMax = asEigen<Array>(dataMax);
      m->mDataRange = m->mDataMax - m->mDataMin;
      handleZerosInScale(m->mDataRange);
      m->mInitialized = true;
    }
    publish(std::move(m));
  }

  // Incremental fitting, so data held as several blocks (e.g. the series of a
  // DataSeries) can be fitted without concatenating them:
  //   beginFit(); accumulate(block) for every block; endFit();
  // The statistics gathered along the way are private to the object doing the
  // fitting. Nothing becomes visible to readers until endFit() publishes the
  // finished model, so fit into a scratch Normalization and assign it, and a
  // failed fit leaves the previous model untouched.
  void beginFit(double min, double max,
                NormalizationAxis axis = NormalizationAxis::kColumn)
  {
    mFitMin = min;
    mFitMax = max;
    mFitAxis = axis;
    mFitDims = 0;
    mFitStarted = false;
  }

  bool accumulate(InputRealMatrixView in)
  {
    using namespace Eigen;
    using namespace _impl;
    if (in.rows() == 0 || in.cols() == 0) return true; // nothing to learn
    if (mFitStarted && in.cols() != mFitDims) return false;// false if this block's column count disagrees with earlier blocks
    auto    input = asEigen<Array>(in); // a map onto the block: no copy
    ArrayXd lo, hi;
    if (mFitAxis == NormalizationAxis::kColumn)
    {
      lo = input.colwise().minCoeff().transpose();
      hi = input.colwise().maxCoeff().transpose();
    }
    else
    {
      lo = ArrayXd::Constant(in.cols(), input.minCoeff());
      hi = ArrayXd::Constant(in.cols(), input.maxCoeff());
    }
    if (!mFitStarted)
    {
      mFitLo = lo;
      mFitHi = hi;
      mFitDims = in.cols();
    }
    else
    {
      mFitLo = mFitLo.min(lo);
      mFitHi = mFitHi.max(hi);
    }
    mFitStarted = true;
    return true;
  }

  // false if no non-empty data was accumulated
  bool endFit()
  {
    if (!mFitStarted) return false;
    auto m = std::make_shared<Model>();
    m->mMin = mFitMin;
    m->mMax = mFitMax;
    m->mRange = rangeOf(mFitMin, mFitMax);
    m->mDataMin = mFitLo;
    m->mDataMax = mFitHi;
    m->mDataRange = m->mDataMax - m->mDataMin;
    handleZerosInScale(m->mDataRange);
    m->mInitialized = true;
    publish(std::move(m));
    mFitStarted = false;
    mFitLo = ArrayXd();
    mFitHi = ArrayXd();
    return true;
  }

  void setMin(double min)
  {
    auto m = std::make_shared<Model>(*model());
    m->mMin = min;
    m->mRange = rangeOf(m->mMin, m->mMax);
    publish(std::move(m));
  }

  void setMax(double max)
  {
    auto m = std::make_shared<Model>(*model());
    m->mMax = max;
    m->mRange = rangeOf(m->mMin, m->mMax);
    publish(std::move(m));
  }

  // The rest forward to whichever model is published at the moment of the
  // call. Fine for one-off use; for several consistent calls take model().
  bool   initialized() const { return model()->initialized(); }
  index  dims() const { return model()->dims(); }
  index  size() const { return 1; }
  double getMin() const { return model()->min(); }
  double getMax() const { return model()->max(); }
  void   getDataMin(RealVectorView out) const { model()->dataMin(out); }
  void   getDataMax(RealVectorView out) const { model()->dataMax(out); }

  bool processFrame(const RealVectorView in, RealVectorView out,
                    bool inverse = false) const
  {
    return model()->processFrame(in, out, inverse);
  }

  bool process(InputRealMatrixView in, RealMatrixView out,
               bool inverse = false) const
  {
    return model()->process(in, out, inverse);
  }

  // Back to unfitted, as before keeping the number of columns
  void clear()
  {
    auto cols = model()->dims();
    auto m = std::make_shared<Model>();
    m->mDataMin = ArrayXd::Zero(cols);
    m->mDataMax = ArrayXd::Zero(cols);
    m->mDataRange = ArrayXd::Zero(cols);
    publish(std::move(m));
    mFitStarted = false;
  }

private:
  static double rangeOf(double min, double max)
  {
    double range = max - min;
    handleZerosInScale(range);
    return range;
  }

  static const ModelPtr& emptyModel()
  {
    static const ModelPtr empty = std::make_shared<const Model>();
    return empty;
  }

  void publish(ModelPtr m) { std::atomic_store(&mModel, std::move(m)); }

  ModelPtr mModel; // never null; read and written only via model()/publish()

  // scratch for beginFit/accumulate/endFit, never seen by readers
  double            mFitMin{0.0};
  double            mFitMax{1.0};
  NormalizationAxis mFitAxis{NormalizationAxis::kColumn};
  ArrayXd           mFitLo;
  ArrayXd           mFitHi;
  index             mFitDims{0};
  bool              mFitStarted{false};
};
} // namespace algorithm
} // namespace fluid
