#include "IdentityClassifier.h"
#define THISCLASS IdentityClassifier

#include <algorithm>
#include <cmath>
#include <fstream>
#include <opencv2/imgproc.hpp>
#if SWISTRACK_HAVE_DNN
#include <opencv2/dnn.hpp>
#endif

struct THISCLASS::Impl {
#if SWISTRACK_HAVE_DNN
	cv::dnn::Net net;
#endif
};

THISCLASS::IdentityClassifier(): mImpl(new Impl()), mLoaded(false), mCropSize(0, 0), mIdentities(0), mReliable(false), mConsistency(0) {
}

THISCLASS::~IdentityClassifier() {
}

void THISCLASS::Unload() {
	mImpl.reset(new Impl());
	mLoaded = false;
	mCropSize = cv::Size(0, 0);
	mIdentities = 0;
	mReliable = false;
	mConsistency = 0;
}

bool THISCLASS::Load(const std::string & modelPath, std::string & error) {
	Unload();
#if SWISTRACK_HAVE_DNN
	if (! std::ifstream(modelPath + ".json").good() || ! std::ifstream(modelPath).good()) {
		error = "Cannot find '" + modelPath + "' and its description '" + modelPath + ".json' (written by train_identity.py).";
		return false;
	}
	try {
		cv::FileStorage description(modelPath + ".json", cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
		if (! description.isOpened()) {
			error = "Cannot read '" + modelPath + ".json' (written by train_identity.py next to the model).";
			return false;
		}
		mCropSize = cv::Size((int)description["cropWidth"], (int)description["cropHeight"]);
		mIdentities = (int)description["animals"];
		mReliable = (int)description["reliable"] != 0;
		mConsistency = (double)description["consistency"];
		if (mCropSize.width < 8 || mCropSize.height < 8 || mIdentities < 2) {
			error = "Invalid model description in '" + modelPath + ".json'.";
			return false;
		}
		mImpl->net = cv::dnn::readNetFromONNX(modelPath);
	} catch (const cv::Exception & e) {
		error = "Cannot load the identity model '" + modelPath + "': " + e.what();
		return false;
	}
	if (mImpl->net.empty()) {
		error = "Cannot load the identity model '" + modelPath + "'.";
		return false;
	}
	mLoaded = true;
	return true;
#else
	error = "Identity models need OpenCV's dnn module, which is not available in this build.";
	(void)modelPath;
	return false;
#endif
}

cv::Mat THISCLASS::Crop(const cv::Mat & gray, cv::Point2f center, float angle, cv::Size size) {
	// Same matrix as cv::getRotationMatrix2D(center, angle in degrees, 1) (in the geometry module of OpenCV 5), then
	// shifted so that the center maps to the middle of the crop
	const double a = std::cos((double)angle), b = std::sin((double)angle);
	cv::Mat rotation(2, 3, CV_64F);
	double * m = rotation.ptr<double>();
	m[0] = a;
	m[1] = b;
	m[2] = (1 - a) * center.x - b * center.y + size.width / 2.0 - center.x;
	m[3] = -b;
	m[4] = a;
	m[5] = b * center.x + (1 - a) * center.y + size.height / 2.0 - center.y;
	cv::Mat crop;
	cv::warpAffine(gray, crop, rotation, size, cv::INTER_LINEAR, cv::BORDER_REPLICATE);
	return crop;
}

cv::Mat THISCLASS::Normalize(const cv::Mat & crop) {
	cv::Mat f;
	crop.convertTo(f, CV_32F);
	cv::Scalar mean, stddev;
	cv::meanStdDev(f, mean, stddev);
	f = (f - mean[0]) / (stddev[0] + 1e-6);
	return f;
}

std::vector<float> THISCLASS::Classify(const cv::Mat & gray, cv::Point2f center, float angle) {
	std::vector<float> result;
#if SWISTRACK_HAVE_DNN
	if (! mLoaded || gray.empty() || gray.type() != CV_8UC1) return result;
	cv::Mat input = Normalize(Crop(gray, center, angle, mCropSize));
	int shape[4] = {1, 1, input.rows, input.cols};
	cv::Mat blob(4, shape, CV_32F, input.ptr<float>());
	mImpl->net.setInput(blob);
	cv::Mat scores = mImpl->net.forward().reshape(1, 1);
	if ((int)scores.total() != mIdentities) return result;

	// Log-softmax
	double maximum;
	cv::minMaxLoc(scores, nullptr, &maximum);
	double sum = 0;
	for (int k = 0; k < mIdentities; k++) sum += std::exp(scores.at<float>(k) - maximum);
	const double logSum = maximum + std::log(sum);
	for (int k = 0; k < mIdentities; k++) result.push_back((float)std::max(-10.0, scores.at<float>(k) - logSum));	// bounded, as in train_identity.py
#else
	(void)gray; (void)center; (void)angle;
#endif
	return result;
}
