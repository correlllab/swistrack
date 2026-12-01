// Tests BlobSplitter: touching ellipses must be split into the right number of detections at the right places.
#include "BlobSplitter.h"
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>

static int sFailures = 0;
#define CHECK(condition, ...) do { if (! (condition)) { sFailures++; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static void DrawFish(cv::Mat & image, cv::Point2f center, double angleDeg) {
	cv::ellipse(image, cv::RotatedRect(center, cv::Size2f(30, 10), (float)angleDeg), cv::Scalar(255), cv::FILLED);
}

static bool HasDetectionNear(const std::vector<BlobSplitter::Blob> & blobs, cv::Point2f p, double tolerance) {
	for (auto & b : blobs) if (cv::norm(b.center - p) < tolerance) return true;
	return false;
}

int main() {
	BlobSplitter splitter;

	// Learn the object area from frames with isolated objects
	for (int f = 0; f < 10; f++) {
		cv::Mat image = cv::Mat::zeros(240, 320, CV_8UC1);
		for (int k = 0; k < 4; k++) DrawFish(image, cv::Point2f(40.0f + 70 * k, 60.0f + f), 20.0 * k);
		auto blobs = splitter.Detect(image);
		CHECK(blobs.size() == 4, "isolated: %zu blobs", blobs.size());
		for (auto & b : blobs) CHECK(b.splitCount == 1 && b.score == 1.0f, "isolated blob was split");
	}
	// Appearance of an isolated fish (30 x 10 ellipse): log area, length, width, and intensity statistics
	{
		cv::Mat image = cv::Mat::zeros(240, 320, CV_8UC1), intensity(240, 320, CV_8UC1, cv::Scalar(100));
		DrawFish(image, cv::Point2f(100, 100), 30);
		auto blobs = splitter.Detect(image, intensity);
		CHECK(blobs.size() == 1 && blobs[0].appearance.size() == 5, "appearance with intensity: %zu values", blobs.empty() ? 0 : blobs[0].appearance.size());
		if (blobs.size() == 1 && blobs[0].appearance.size() == 5) {
			auto & a = blobs[0].appearance;
			CHECK(std::abs(a[0] - std::log(blobs[0].area)) < 1e-3, "log area %.3f", a[0]);
			CHECK(a[1] > 27 && a[1] < 33 && a[2] > 8 && a[2] < 12, "length %.1f, width %.1f (expected ~30, ~10)", a[1], a[2]);
			CHECK(std::abs(a[3] - 100) < 1e-3 && a[4] < 1e-3, "intensity mean %.1f, std %.2f", a[3], a[4]);
		}
		blobs = splitter.Detect(image);
		CHECK(blobs.size() == 1 && blobs[0].appearance.size() == 3, "appearance without intensity");
	}
	double area = splitter.GetObjectArea();
	CHECK(area > 230 && area < 300, "learned object area %.1f (expected ~270 incl. boundary pixels)", area);

	// Two fish side by side, touching; three fish in a row; plus one isolated fish
	cv::Mat image = cv::Mat::zeros(240, 320, CV_8UC1);
	DrawFish(image, cv::Point2f(60, 60), 0);
	DrawFish(image, cv::Point2f(60, 68), 0);
	DrawFish(image, cv::Point2f(150, 150), 0);
	DrawFish(image, cv::Point2f(178, 150), 0);
	DrawFish(image, cv::Point2f(206, 150), 0);
	DrawFish(image, cv::Point2f(270, 40), 45);
	auto blobs = splitter.Detect(image);
	CHECK(blobs.size() == 6, "touching: %zu detections (expected 6)", blobs.size());
	CHECK(HasDetectionNear(blobs, cv::Point2f(60, 60), 3) && HasDetectionNear(blobs, cv::Point2f(60, 68), 3), "pair not split at the right places");
	CHECK(HasDetectionNear(blobs, cv::Point2f(150, 150), 5) && HasDetectionNear(blobs, cv::Point2f(178, 150), 5) && HasDetectionNear(blobs, cv::Point2f(206, 150), 5), "triple not split at the right places");
	int split = 0;
	for (auto & b : blobs) if (b.splitCount > 1) { split++; CHECK(b.score < 1.0f, "split detection has full score"); CHECK(b.appearance.empty(), "split detection has an appearance"); }
	CHECK(split == 5, "%d split detections (expected 5)", split);

	// Fixed object area and the max. objects per blob limit
	BlobSplitter::Parameters p;
	p.objectArea = 235;
	p.maxObjectsPerBlob = 2;
	splitter.SetParameters(p);
	blobs = splitter.Detect(image);
	CHECK(blobs.size() == 5, "limit: %zu detections (expected 5)", blobs.size());

	std::printf("BlobSplitter: %d failures\n", sFailures);
	return sFailures == 0 ? 0 : 1;
}
