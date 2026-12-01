// Tests IdentityClassifier: crops must show the animal horizontally, centered, pointing to the right.
#include "IdentityClassifier.h"
#include <cmath>
#include <cstdio>
#include <opencv2/imgproc.hpp>

static int sFailures = 0;

// Centroid and second moments of the pixels above a threshold
struct Spread { double n, cx, cy, xx, yy; };
static Spread Measure(const cv::Mat & image, int threshold) {
	Spread s{0, 0, 0, 0, 0};
	for (int y = 0; y < image.rows; y++)
		for (int x = 0; x < image.cols; x++)
			if (image.at<uchar>(y, x) > threshold) { s.n++; s.cx += x; s.cy += y; s.xx += x * x; s.yy += y * y; }
	if (s.n == 0) return s;
	s.cx /= s.n; s.cy /= s.n;
	s.xx = s.xx / s.n - s.cx * s.cx; s.yy = s.yy / s.n - s.cy * s.cy;
	return s;
}
#define CHECK(condition, ...) do { if (! (condition)) { sFailures++; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

int main() {
	for (double degrees : {0.0, 30.0, 135.0, -100.0}) {
		// A fish (ellipse) with a bright head, pointing along the angle
		const double angle = degrees * CV_PI / 180;
		const cv::Point2f center(160, 120), direction((float)std::cos(angle), (float)std::sin(angle));
		cv::Mat image(240, 320, CV_8UC1, cv::Scalar(0));
		cv::ellipse(image, cv::RotatedRect(center, cv::Size2f(40, 10), (float)degrees), cv::Scalar(100), cv::FILLED);
		cv::circle(image, center + 15 * direction, 3, cv::Scalar(255), cv::FILLED);

		cv::Mat crop = IdentityClassifier::Crop(image, center, (float)angle, cv::Size(64, 24));
		CHECK(crop.cols == 64 && crop.rows == 24, "crop size %d x %d", crop.cols, crop.rows);
		Spread body = Measure(crop, 50), head = Measure(crop, 200);
		CHECK(std::abs(body.cx - 31.5) < 2 && std::abs(body.cy - 11.5) < 1.5, "%.0f deg: body center (%.1f, %.1f)", degrees, body.cx, body.cy);
		CHECK(body.xx > 4 * body.yy, "%.0f deg: body not horizontal", degrees);
		CHECK(head.n > 0 && head.cx > 40, "%.0f deg: head not on the right (%.1f)", degrees, head.cx);
	}

	cv::Mat crop(10, 10, CV_8UC1);
	cv::randu(crop, 0, 255);
	cv::Scalar mean, stddev;
	cv::meanStdDev(IdentityClassifier::Normalize(crop), mean, stddev);
	CHECK(std::abs(mean[0]) < 1e-4 && std::abs(stddev[0] - 1) < 1e-3, "normalized mean %.4f, std %.4f", mean[0], stddev[0]);

	IdentityClassifier classifier;
	std::string error;
	CHECK(! classifier.Load("does-not-exist.onnx", error) && ! error.empty() && ! classifier.IsLoaded(), "loading a missing model");
	CHECK(classifier.Classify(cv::Mat(10, 10, CV_8UC1, cv::Scalar(0)), cv::Point2f(5, 5), 0).empty(), "classification without a model");

	std::printf("IdentityClassifier: %d failures\n", sFailures);
	return sFailures == 0 ? 0 : 1;
}
