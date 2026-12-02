#include "CameraMotionEstimator.h"
#define THISCLASS CameraMotionEstimator

#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>
#include <algorithm>
#include <cmath>
#include <random>

THISCLASS::Parameters::Parameters():
	maxFeatures(400), maxWidth(960), ransacThreshold(3.0), minInliers(20) {
}

THISCLASS::CameraMotionEstimator():
	mParameters(), mPrevious(), mScale(1), mExclude() {
}

void THISCLASS::Reset() {
	mPrevious.release();
	mExclude.clear();
}

bool THISCLASS::FitSimilarity(const std::vector<cv::Point2f> & from, const std::vector<cv::Point2f> & to, cv::Matx23d & transform) {
	// Closed-form least squares (Umeyama) for x' = [a -b; b a] x + t
	const size_t n = std::min(from.size(), to.size());
	if (n < 2) return false;
	double mx = 0, my = 0, nx = 0, ny = 0;
	for (size_t i = 0; i < n; i++) {
		mx += from[i].x; my += from[i].y;
		nx += to[i].x; ny += to[i].y;
	}
	mx /= n; my /= n; nx /= n; ny /= n;
	double sxx = 0, sab = 0, sba = 0;
	for (size_t i = 0; i < n; i++) {
		const double x = from[i].x - mx, y = from[i].y - my, u = to[i].x - nx, v = to[i].y - ny;
		sxx += x * x + y * y;
		sab += x * u + y * v;
		sba += x * v - y * u;
	}
	if (sxx <= 1e-12) return false;
	const double a = sab / sxx, b = sba / sxx;
	transform = cv::Matx23d(a, -b, nx - (a * mx - b * my),
							b, a, ny - (b * mx + a * my));
	return true;
}

int THISCLASS::FitSimilarityRANSAC(const std::vector<cv::Point2f> & from, const std::vector<cv::Point2f> & to, double threshold,
								   cv::Matx23d & transform, unsigned int seed) {
	const int n = (int)std::min(from.size(), to.size());
	transform = cv::Matx23d(1, 0, 0, 0, 1, 0);
	if (n < 2) return 0;
	const double t2 = threshold * threshold;
	auto inliersOf = [&](const cv::Matx23d & m, std::vector<int> * indices) {
		int count = 0;
		for (int i = 0; i < n; i++) {
			const double u = m(0, 0) * from[i].x + m(0, 1) * from[i].y + m(0, 2) - to[i].x;
			const double v = m(1, 0) * from[i].x + m(1, 1) * from[i].y + m(1, 2) - to[i].y;
			if (u * u + v * v <= t2) {
				count++;
				if (indices) indices->push_back(i);
			}
		}
		return count;
	};

	std::mt19937 random(seed);
	std::uniform_int_distribution<int> pick(0, n - 1);
	int best = -1;
	cv::Matx23d bestModel = transform;
	for (int iteration = 0; iteration < 200; iteration++) {
		int i = pick(random), j = pick(random);
		if (i == j) continue;
		cv::Matx23d model;
		if (! FitSimilarity({from[i], from[j]}, {to[i], to[j]}, model)) continue;
		const int count = inliersOf(model, nullptr);
		if (count > best) {
			best = count;
			bestModel = model;
		}
	}
	if (best < 2) return 0;

	// Refine on the inliers (twice: the refined model may gain inliers)
	for (int k = 0; k < 2; k++) {
		std::vector<int> indices;
		inliersOf(bestModel, &indices);
		std::vector<cv::Point2f> a, b;
		for (int i : indices) {
			a.push_back(from[i]);
			b.push_back(to[i]);
		}
		cv::Matx23d refined;
		if (! FitSimilarity(a, b, refined)) break;
		bestModel = refined;
	}
	transform = bestModel;
	return inliersOf(bestModel, nullptr);
}

// Strongest corners (Shi-Tomasi minimum eigenvalue), at least minDistance apart; like cv::goodFeaturesToTrack, which
// moved from imgproc to the features module in OpenCV 5
static std::vector<cv::Point2f> SelectCorners(const cv::Mat & gray, int maxCorners, int minDistance, const cv::Mat & mask) {
	cv::Mat eigen, dilated;
	cv::cornerMinEigenVal(gray, eigen, 3);
	double maxValue = 0;
	cv::minMaxLoc(eigen, nullptr, &maxValue, nullptr, nullptr, mask);
	std::vector<cv::Point2f> corners;
	if (maxValue <= 0) return corners;
	cv::dilate(eigen, dilated, cv::Mat());
	std::vector<std::pair<float, cv::Point>> candidates;
	const float threshold = (float)(0.01 * maxValue);
	for (int y = 1; y < eigen.rows - 1; y++) {
		const float * e = eigen.ptr<float>(y), * d = dilated.ptr<float>(y);
		const unsigned char * m = mask.empty() ? nullptr : mask.ptr<unsigned char>(y);
		for (int x = 1; x < eigen.cols - 1; x++)
			if (e[x] > threshold && e[x] == d[x] && (! m || m[x])) candidates.push_back({e[x], cv::Point(x, y)});
	}
	std::sort(candidates.begin(), candidates.end(), [](const std::pair<float, cv::Point> & a, const std::pair<float, cv::Point> & b) { return a.first > b.first; });
	// Minimum distance with a grid of cells of size minDistance
	const int cell = std::max(1, minDistance);
	const int cols = (gray.cols + cell - 1) / cell, rows = (gray.rows + cell - 1) / cell;
	std::vector<std::vector<cv::Point2f>> grid((size_t)cols * rows);
	for (auto & c : candidates) {
		const int cx = c.second.x / cell, cy = c.second.y / cell;
		bool free = true;
		for (int y = std::max(0, cy - 1); y <= std::min(rows - 1, cy + 1) && free; y++)
			for (int x = std::max(0, cx - 1); x <= std::min(cols - 1, cx + 1) && free; x++)
				for (auto & q : grid[(size_t)y * cols + x])
					if ((q.x - c.second.x) * (q.x - c.second.x) + (q.y - c.second.y) * (q.y - c.second.y) < minDistance * minDistance) {
						free = false;
						break;
					}
		if (! free) continue;
		grid[(size_t)cy * cols + cx].push_back(cv::Point2f((float)c.second.x, (float)c.second.y));
		corners.push_back(cv::Point2f((float)c.second.x, (float)c.second.y));
		if ((int)corners.size() >= maxCorners) break;
	}
	return corners;
}

bool THISCLASS::Process(const cv::Mat & image, const std::vector<cv::Rect2f> & exclude, cv::Matx23d & motion) {
	motion = cv::Matx23d(1, 0, 0, 0, 1, 0);
	if (image.empty()) {
		Reset();
		return false;
	}

	// Gray, scaled image
	cv::Mat gray;
	if (image.channels() == 3) cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
	else if (image.channels() == 4) cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
	else image.convertTo(gray, CV_8U);
	const double scale = std::min(1.0, (double)mParameters.maxWidth / std::max(1, gray.cols));
	if (scale < 1) cv::resize(gray, gray, cv::Size(), scale, scale, cv::INTER_AREA);

	bool ok = false;
	if (! mPrevious.empty() && mPrevious.size() == gray.size()) {
		// Features of the previous frame, outside the excluded regions if enough remain there
		cv::Mat mask(mPrevious.size(), CV_8U, cv::Scalar(255));
		for (auto & r : mExclude) {
			cv::Rect s((int)std::floor(r.x * mScale), (int)std::floor(r.y * mScale), (int)std::ceil(r.width * mScale) + 1, (int)std::ceil(r.height * mScale) + 1);
			s &= cv::Rect(0, 0, mask.cols, mask.rows);
			if (s.area() > 0) mask(s).setTo(0);
		}
		std::vector<cv::Point2f> previous = SelectCorners(mPrevious, mParameters.maxFeatures, 8, mask);
		if ((int)previous.size() < 2 * mParameters.minInliers)
			previous = SelectCorners(mPrevious, mParameters.maxFeatures, 8, cv::Mat());

		if ((int)previous.size() >= mParameters.minInliers) {
			std::vector<cv::Point2f> current;
			std::vector<unsigned char> status;
			std::vector<float> error;
			cv::calcOpticalFlowPyrLK(mPrevious, gray, previous, current, status, error, cv::Size(21, 21), 3);
			std::vector<cv::Point2f> from, to;
			for (size_t i = 0; i < status.size(); i++) {
				if (! status[i]) continue;
				from.push_back(previous[i] * (1.0 / scale));	// full-resolution coordinates
				to.push_back(current[i] * (1.0 / scale));
			}
			cv::Matx23d m;
			if (FitSimilarityRANSAC(from, to, mParameters.ransacThreshold, m) >= mParameters.minInliers) {
				motion = m;
				ok = true;
			}
		}
	}

	mPrevious = gray;
	mScale = scale;
	mExclude = exclude;
	return ok;
}
