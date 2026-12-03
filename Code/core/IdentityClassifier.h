#ifndef HEADER_IdentityClassifier
#define HEADER_IdentityClassifier

#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "ObjectDetectorDNN.h"	// SWISTRACK_HAVE_DNN

//! Recognizes individual animals with a network trained by Code/tools/train_identity.py (ONNX, run by OpenCV dnn).
/*!
	The network sees a crop of the animal, rotated so that the animal points to the right (along its major axis, in
	its direction of motion), and returns the log-probability of each identity. These log-probabilities serve as the
	appearance for IdentityRecovery. The crop size is read from MODEL.json, written by the training tool.
	No GUI or SwisTrack core dependencies.
*/
class IdentityClassifier {
public:
	IdentityClassifier();
	~IdentityClassifier();

	//! Loads an ONNX model and its description (MODEL.json). Returns false and an error message on failure.
	bool Load(const std::string & modelPath, std::string & error);
	bool IsLoaded() const { return mLoaded; }
	void Unload();

	//! Crop size [px].
	cv::Size GetCropSize() const { return mCropSize; }
	//! Number of identities.
	int GetIdentities() const { return mIdentities; }
	//! Whether the training tool's self-check found the network reliable, and the fraction of self-check runs passed.
	bool IsReliable() const { return mReliable; }
	double GetConsistency() const { return mConsistency; }

	//! Returns the log-probabilities of the identities for an animal at center, oriented along angle [rad] (pointing
	//! to the right after rotation), in an 8-bit gray image. Empty if no model is loaded.
	std::vector<float> Classify(const cv::Mat & gray, cv::Point2f center, float angle);

	//! Returns the crop of size around center, rotated by angle [rad] so that this direction points to the right.
	//! Code/tools/train_identity.py computes the same crops.
	static cv::Mat Crop(const cv::Mat & gray, cv::Point2f center, float angle, cv::Size size);
	//! Normalizes a crop to zero mean and unit standard deviation (float).
	static cv::Mat Normalize(const cv::Mat & crop);

private:
	struct Impl;
	std::unique_ptr<Impl> mImpl;
	bool mLoaded;
	cv::Size mCropSize;
	int mIdentities;
	bool mReliable;
	double mConsistency;
};

#endif
