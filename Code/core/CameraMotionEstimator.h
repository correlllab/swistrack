#ifndef HEADER_CameraMotionEstimator
#define HEADER_CameraMotionEstimator

#include <opencv2/core.hpp>
#include <vector>

//! Estimates the motion of a moving camera (pan, tilt, zoom, roll) between consecutive frames.
/*!
	Corner features of the previous frame are followed into the current frame with pyramidal Lucas-Kanade optical
	flow, and a similarity transform (rotation, uniform scale, translation) is fitted to them with RANSAC, so that
	features on moving animals are rejected as outliers. Features inside the given regions (e.g. the bounding boxes
	of the detected animals) are not used, unless too few features remain elsewhere.

	The returned transform maps image coordinates of the previous frame to the current frame. A tracker applies it to
	its tracks before predicting them (camera-motion compensation, as in BoT-SORT).
*/
class CameraMotionEstimator {
public:
	struct Parameters {
		int maxFeatures;			//!< Max. number of corner features.
		int maxWidth;				//!< Images are scaled down to at most this width [px] for the estimation.
		double ransacThreshold;		//!< Max. residual of an inlier [px, at full resolution].
		int minInliers;				//!< Min. number of inliers for a valid estimate.
		Parameters();
	};

	CameraMotionEstimator();

	void SetParameters(const Parameters & parameters) { mParameters = parameters; }
	const Parameters & GetParameters() const { return mParameters; }

	//! Forgets the previous frame.
	void Reset();

	//! Processes the next frame (any type: gray, BGR or BGRA).
	/*!
		Sets motion to the transform from the previous frame to this frame, and returns true if it could be estimated.
		Otherwise (first frame, too few features, size change), motion is the identity and false is returned.
		exclude: regions of this frame whose features are not used when this frame is the previous frame.
	*/
	bool Process(const cv::Mat & image, const std::vector<cv::Rect2f> & exclude, cv::Matx23d & motion);

	//! Fits a similarity transform (rotation, uniform scale, translation) mapping from to to by least squares.
	static bool FitSimilarity(const std::vector<cv::Point2f> & from, const std::vector<cv::Point2f> & to, cv::Matx23d & transform);

	//! Fits a similarity transform with RANSAC; returns the number of inliers (residual <= threshold).
	static int FitSimilarityRANSAC(const std::vector<cv::Point2f> & from, const std::vector<cv::Point2f> & to, double threshold,
								   cv::Matx23d & transform, unsigned int seed = 1);

private:
	Parameters mParameters;
	cv::Mat mPrevious;					//!< Previous frame (gray, scaled).
	double mScale;						//!< Scale of mPrevious relative to the input image.
	std::vector<cv::Rect2f> mExclude;	//!< Regions of the previous frame (input image coordinates).
};

#endif
