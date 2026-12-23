#pragma once

#include "FluidIndex.hpp"
#include "FluidTensor.hpp"
#include "TensorTypes.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>


// TODO:: REMOVE TEMPLATE THINGY AND TURN IT INTO CONSISTNE ALLOCATION OF MATRIX
namespace fluid {

template <typename idType, typename dataType, index N>
class FluidDataSeries
{

public:
  using FrameType = FluidTensor<dataType, N>;

  explicit FluidDataSeries() = default;
  ~FluidDataSeries() = default;

  // Construct from list of dimensions for each data point,
  // e.g. FluidDataSet(2, 3) is a dataset of 2x3 tensors
  template <typename... Dims,
            typename = std::enable_if_t<isIndexSequence<Dims...>()>>
  FluidDataSeries(Dims... dims)
      : mData(0, FluidTensor<dataType, N + 1>(0, dims...)), mDim(dims...)
  {
    static_assert(sizeof...(dims) == N, "Number of dimensions doesn't match");
  }

  // Construct from existing tensors of ids and data points
  FluidDataSeries(FluidTensorView<const idType, 1>                   ids,
                  rt::vector<FluidTensorView<const dataType, N + 1>> points)
      : mData(points.begin(), points.end()), mIds(ids)
  {
    initFromData();
  }

  // Construct from existing tensors of ids and data points
  // (from convertible type for data, typically float -> double)
  template <typename U, typename T = dataType>
  FluidDataSeries(FluidTensorView<const idType, 1>            ids,
                  rt::vector<FluidTensorView<const U, N + 1>> points,
                  std::enable_if_t<std::is_convertible<U, T>::value>* = nullptr)
      : mData(points.begin(), points.end()), mIds(ids)
  {
    initFromData();
  }

  // Resize data point layout (if empty)
  template <typename... Dims,
            typename = std::enable_if_t<isIndexSequence<Dims...>()>>
  bool resize(Dims... dims)
  {
    static_assert(sizeof...(dims) == N, "Number of dimensions doesn't match");
    if (size() == 0)
    {
      mData = rt::vector<FluidTensor<dataType, N + 1>>();
      mDim = FluidTensorSlice<N>(dims...);
      return true;
    }
    else { return false; }
  }

  bool addFrames(idType const& id, FluidTensorView<const dataType, N> frame)
  {
    assert(sameExtents(mDim, frame.descriptor()));

    auto pos = mIndex.find(id);
    if (pos == mIndex.end())
    {
      FluidTensorView<const dataType, N + 1> newPoint(frame);
      return addSeries(id, newPoint);
    }

    mData[pos->second].resizeDim(0, 1);
    mData[pos->second].row(mData[pos->second].rows() - 1) <<= frame;

    return true;
  }

  bool addSeries(idType const&                          id,
                 FluidTensorView<const dataType, N + 1> series)
  {
    if (series.rows() == 0) return false; // every series has frames
    assert(sameExtents(mDim, series.row(0).descriptor()));

    auto result = mIndex.insert({id, mData.size()});
    if (!result.second) return false;

    mData.emplace_back(series);

    mIds.resizeDim(0, 1);
    mIds(mIds.rows() - 1) = id;

    return true;
  }

  bool getFrames(idType const& id, index startFrame, index numFrames,
                FluidTensorView<dataType, N + 1> frames) const
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return false;

    // compute negative indices as end-start
    startFrame += startFrame < 0 ? mData[pos->second].rows() : 0;
      
    // check boundaries
    if (startFrame < 0 || startFrame + numFrames > mData[pos->second].rows()) return false;

    // if all ok, copies - frames is [dims x nFrames]: frame i goes into column i
    for (index i = 0; i < numFrames; ++i)
      frames.col(i) <<= mData[pos->second].row(startFrame + i);

    return true;
  }

  /// View over numFrames consecutive frames from time (negative times count
  /// from the end), as an [nFrames x dims] view into the series' own storage.
  /// (The bool overload above fills a caller's [dims x nFrames] matrix instead,
  /// to match the buffer layout.)
  FluidTensorView<const dataType, N + 1> getFrames(idType const& id,
                                                   index         time,
                                                   index         numFrames) const
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return FluidTensorView<const dataType, N + 1>{nullptr, 0, 0, 0};

    // the whole block must fit in the series
    index rows = mData[pos->second].rows();
    assert(time < rows && time >= -rows);
    time += time < 0 ? rows : 0;
    assert(numFrames > 0 && time + numFrames <= rows);

    return mData[pos->second](Slice(time, numFrames), Slice(0, mData[pos->second].cols()));
  }

  bool getSeries(idType const&                    id,
                 FluidTensorView<dataType, N + 1> series) const
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return false;

    series <<= mData[pos->second];

    return true;
  }

  FluidTensorView<const dataType, N + 1> getSeries(idType const& id) const
  {
    auto pos = mIndex.find(id);
    return pos != mIndex.end()
               ? mData[pos->second]
               : FluidTensorView<const dataType, N + 1>{nullptr, 0, 0, 0};
  }

  bool updateFrames(idType const& id, index time,
                   FluidTensorView<const dataType, N> frame)
  {
    assert(sameExtents(mDim, frame.descriptor()));

    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return false;

    if (time >= mData[pos->second].rows()) return false;
    if (time < -mData[pos->second].rows()) return false;

    time += time < 0 ? mData[pos->second].rows() : 0;
    mData[pos->second].row(time) <<= frame;

    return true;
  }

  bool updateSeries(idType const&                          id,
                    FluidTensorView<const dataType, N + 1> series)
  {
    // every series has frames: refuse to empty one (removeSeries() does that)
    if (series.rows() == 0) return false;

    auto pos = mIndex.find(id);
    if (pos == mIndex.end())
      return false;
    else
    {
      assert(sameExtents(mDim, series.row(0).descriptor()));
      mData[pos->second].resizeDim(0,
                                   series.rows() - mData[pos->second].rows());
      mData[pos->second] <<= series;
    }

    return true;
  }

  bool removeFrame(idType const& id, index time)
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return false;

    if (time >= mData[pos->second].rows()) return false;
    if (time < -mData[pos->second].rows()) return false;

    time += time < 0 ? mData[pos->second].rows() : 0;

    if (mData[pos->second].rows() == 1)
      return removeSeries(id);
    else
      mData[pos->second].deleteRow(time);

    return true;
  }

  bool removeSeries(idType const& id)
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end()) return false;

    auto current = pos->second; // pos is invalidated by the erase below
    mData.erase(mData.begin() + current);
    mIds.deleteRow(current);
    mIndex.erase(id);

    for (auto& point : mIndex)
    {
      if (point.second > current) point.second--;
    }

    return true;
  }

  index getIndex(idType const& id) const
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end())
      return -1;
    else
      return pos->second;
  }

  index getNumFrames(idType const& id) const
  {
    auto pos = mIndex.find(id);
    if (pos == mIndex.end())
      return -1;
    else
      return mData[pos->second].rows();
  }

  // One view per series, each referring to the corresponding tensor in mData
  // (made by FluidTensor's conversion operator, so no data is copied).
  rt::vector<FluidTensorView<dataType, N + 1>> getData()
  {
    return {mData.begin(), mData.end()};
  }

  const rt::vector<FluidTensorView<const dataType, N + 1>> getData() const
  {
    return {mData.begin(), mData.end()};
  }

  FluidTensorView<idType, 1>       getIds() { return mIds; }
  FluidTensorView<const idType, 1> getIds() const { return mIds; }

  index pointSize() const { return mDim.size; }
  index dims() const { return mDim.size; }
  index size() const { return mIds.size(); }
  bool  initialized() const { return (size() > 0); }

  std::string printFrame(FluidTensorView<const dataType, N> frame,
                         index                              maxCols) const
  {
    using namespace std;
    ostringstream result;

    if (frame.size() < maxCols)
    {
      for (index c = 0; c < frame.size(); c++)
        result << setw(10) << setprecision(5) << frame(c);
    }
    else
    {
      for (index c = 0; c < maxCols / 2; c++)
        result << setw(10) << setprecision(5) << frame(c);

      result << setw(10) << "...";

      for (index c = maxCols / 2; c > 0; c--)
        result << setw(10) << setprecision(5) << frame(frame.size() - c);
    }

    return result.str();
  }

  std::string printSeries(FluidTensorView<const dataType, N + 1> series,
                          index maxFrames, index maxCols) const
  {
    using namespace std;
    ostringstream result;

    if (series.rows() < maxFrames)
    {
      for (index t = 0; t < series.rows(); t++)
        result << setw(10) << t << ": "
               << printFrame(series.row(t), maxCols) << endl;
    }
    else
    {
      for (index t = 0; t < maxFrames / 2; t++)
        result << setw(10) << t << ": "
               << printFrame(series.row(t), maxCols) << endl;

      result << setw(10) << "..." << std::endl;

      for (index t = maxFrames / 2; t > 0; t--)
      {
        index rownum = series.rows() - t;
        result << setw(10) << (rownum) << ": "
               << printFrame(series.row(rownum), maxCols) << endl;
      }
    }

    return result.str();
  }

  std::string print(index maxRows = 6, index maxFrames = 6,
                    index maxCols = 6) const
  {
    using namespace std;
    ostringstream result;

    if (size() == 0) return "{}";
    result << endl
           << "series: " << size() << endl
           << "cols: " << pointSize() << endl;

    if (size() < maxRows)
    {
      for (index r = 0; r < size(); r++)
        result << mIds(r) << ":" << endl
               << printSeries(mData[r], maxFrames, maxCols) << endl;
    }
    else
    {
      for (index r = 0; r < maxRows / 2; r++)
        result << mIds(r) << ":" << endl
               << printSeries(mData[r], maxFrames, maxCols) << endl;

      result << setw(10) << "⋮" << endl;

      for (index r = maxRows / 2; r > 0; r--)
        result << mIds(size() - r) << ":" << endl
               << printSeries(mData[size() - r], maxFrames, maxCols) << endl;
    }

    return result.str();
  }

private:
  void initFromData()
  {
    assert(mIds.rows() == asSigned(mData.size()));
    assert(std::all_of(mData.begin(), mData.end(),
                       [](auto const& series) { return series.rows() > 0; }));
    if (!mData.empty()) mDim = mData[0].cols();
    assert(std::all_of(mData.begin(), mData.end(), [this](auto const& series) {
      return sameExtents(mDim, series.row(0).descriptor());
    }));
    for (index i = 0; i < mIds.size(); i++) mIndex.insert({mIds[i], i});
  }

  rt::vector<FluidTensor<dataType, N + 1>> mData;
  rt::unordered_map<idType, index>         mIndex;
  FluidTensor<idType, 1>                   mIds;
  FluidTensorSlice<N>                      mDim; // dimensions for one frame
};
} // namespace fluid
