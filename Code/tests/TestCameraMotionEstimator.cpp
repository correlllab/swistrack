// Tests for CameraMotionEstimator (camera-motion compensation) and MultiObjectTracker::ApplyCameraMotion.
#include "CameraMotionEstimator.h"
#include "MultiObjectTracker.h"
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <cstdio>
#include <random>
#include <set>

static int sFailures = 0;
#define CHECK(condition, ...) do { if (! (condition)) { sFailures++; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

static cv::Matx23d Similarity(double angleDegrees, double scale, double tx, double ty) {
	const double a = angleDegrees * CV_PI / 180;
	return cv::Matx23d(scale * std::cos(a), -scale * std::sin(a), tx, scale * std::sin(a), scale * std::cos(a), ty);
}

static cv::Point2f Apply(const cv::Matx23d & m, cv::Point2f p) {
	return cv::Point2f((float)(m(0, 0) * p.x + m(0, 1) * p.y + m(0, 2)), (float)(m(1, 0) * p.x + m(1, 1) * p.y + m(1, 2)));
}

// Max. displacement error of the corners of a w x h image between two transforms
static double CornerError(const cv::Matx23d & a, const cv::Matx23d & b, float w, float h) {
	double e = 0;
	for (cv::Point2f p : {cv::Point2f(0, 0), cv::Point2f(w, 0), cv::Point2f(0, h), cv::Point2f(w, h)})
		e = std::max(e, (double)cv::norm(Apply(a, p) - Apply(b, p)));
	return e;
}

static void TestFit() {
	std::mt19937 random(3);
	std::uniform_real_distribution<float> coordinate(0, 1000);
	const cv::Matx23d truth = Similarity(4, 1.05, 30, -12);
	std::vector<cv::Point2f> from, to;
	for (int i = 0; i < 100; i++) {
		cv::Point2f p(coordinate(random), coordinate(random));
		from.push_back(p);
		to.push_back(Apply(truth, p));
	}
	cv::Matx23d m;
	CHECK(CameraMotionEstimator::FitSimilarity(from, to, m) && CornerError(m, truth, 1000, 1000) < 1e-2, "least-squares fit");

	// 30% outliers (moving animals)
	for (int i = 0; i < 30; i++) to[i] += cv::Point2f(coordinate(random) * 0.1f + 20, 15);
	const int inliers = CameraMotionEstimator::FitSimilarityRANSAC(from, to, 1.0, m);
	CHECK(inliers == 70, "RANSAC: %d inliers, expected 70", inliers);
	CHECK(CornerError(m, truth, 1000, 1000) < 1e-2, "RANSAC fit: corner error %.3f", CornerError(m, truth, 1000, 1000));
}

// A textured background moved by a known camera motion, with a large moving object that must be ignored
static void TestProcess() {
	std::mt19937 random(5);
	cv::Mat texture(1400, 2000, CV_8U);
	cv::randu(texture, 0, 255);
	cv::GaussianBlur(texture, texture, cv::Size(0, 0), 3);
	cv::normalize(texture, texture, 0, 255, cv::NORM_MINMAX);

	CameraMotionEstimator estimator;
	cv::Matx23d camera = Similarity(0, 1, -100, -100);	// world (texture) -> image of the current frame
	const cv::Size size(1600, 1000);
	for (int f = 0; f < 6; f++) {
		// Camera motion of this frame: pan, slight roll and zoom
		const cv::Matx23d step = Similarity(0.3 * f, 1 + 0.004 * f, -25.0 + 8 * f, 10.0 - 4 * f);
		cv::Matx33d c(camera(0, 0), camera(0, 1), camera(0, 2), camera(1, 0), camera(1, 1), camera(1, 2), 0, 0, 1);
		cv::Matx33d s(step(0, 0), step(0, 1), step(0, 2), step(1, 0), step(1, 1), step(1, 2), 0, 0, 1);
		cv::Matx33d n = s * c;
		camera = cv::Matx23d(n(0, 0), n(0, 1), n(0, 2), n(1, 0), n(1, 1), n(1, 2));

		cv::Mat image;
		cv::warpAffine(texture, image, cv::Mat(camera), size);
		// A large object that moves differently from the background
		const cv::Rect object(200 + 60 * f, 300, 400, 300);
		cv::rectangle(image, object, cv::Scalar(40), cv::FILLED);
		cv::circle(image, (object.tl() + object.br()) / 2, 60, cv::Scalar(220), cv::FILLED);

		cv::Matx23d motion;
		const bool ok = estimator.Process(image, {cv::Rect2f(object)}, motion);
		if (f == 0) {
			CHECK(! ok, "first frame: no motion expected");
		} else {
			CHECK(ok, "frame %d: motion not estimated", f);
			CHECK(CornerError(motion, step, (float)size.width, (float)size.height) < 1.5, "frame %d: corner error %.2f px",
				  f, CornerError(motion, step, (float)size.width, (float)size.height));
		}
	}

	// A frame of a different size restarts the estimation
	cv::Matx23d motion;
	CHECK(! estimator.Process(cv::Mat(480, 640, CV_8U, cv::Scalar(0)), {}, motion), "size change: no motion expected");
}

// Static objects filmed by a camera that pans fast and reverses its direction. Returns the fraction of object-frames
// with the object's first confirmed ID (identity kept), and the number of distinct IDs.
static double TrackedFraction(bool compensate, int & numberOfIDs) {
	MultiObjectTracker tracker;
	std::vector<cv::Point2f> world = {{100, 100}, {400, 120}, {250, 300}, {600, 350}};
	std::set<int> ids;
	std::vector<int> first(world.size(), -1);
	int kept = 0, total = 0;
	double offset = 0;
	for (int f = 0; f < 120; f++) {
		const double speed = ((f / 15) % 2 == 0) ? 40 : -40;	// pan of 40 px/frame, reversed every 15 frames
		if (f > 0) offset += speed;
		if (compensate && f > 0) tracker.ApplyCameraMotion(cv::Matx23d(1, 0, -speed, 0, 1, 0));
		std::vector<MultiObjectTracker::Detection> detections;
		for (auto & p : world) detections.push_back(MultiObjectTracker::Detection(cv::Point2f(p.x - (float)offset + 3000, p.y)));
		std::vector<int> result = tracker.Update(f, detections);
		for (size_t i = 0; i < world.size(); i++) {
			if (result[i] >= 0) {
				ids.insert(result[i]);
				if (first[i] < 0) first[i] = result[i];
			}
			if (f >= 5) {
				total++;
				if (result[i] >= 0 && result[i] == first[i]) kept++;
			}
		}
	}
	numberOfIDs = (int)ids.size();
	return (double)kept / total;
}

static void TestTrackerCompensation() {
	int idsWith = 0, idsWithout = 0;
	const double with = TrackedFraction(true, idsWith), without = TrackedFraction(false, idsWithout);
	CHECK(idsWith == 4 && with > 0.99, "with compensation: %d IDs for 4 objects, identity kept in %.0f%% of the frames", idsWith, 100 * with);
	CHECK(without < 0.5, "without compensation, the scenario should break tracks (identity kept in %.0f%% of the frames)", 100 * without);
}

// Zoom: the apparent size of the tracks follows the camera
static void TestZoomSize() {
	MultiObjectTracker tracker;
	MultiObjectTracker::Parameters p;
	p.sizeWeight = 1;
	tracker.SetParameters(p);
	for (int f = 0; f < 5; f++) tracker.Update(f, {MultiObjectTracker::Detection(cv::Point2f(100, 100), 1, -1, 20)});
	tracker.ApplyCameraMotion(Similarity(0, 2, -100, -100));
	tracker.Update(5, {MultiObjectTracker::Detection(cv::Point2f(100, 100), 1, -1, 40)});
	const auto & tracks = tracker.GetTracks();
	CHECK(tracks.size() == 1 && std::abs(tracks[0].position.x - 100) < 1 && tracks[0].detectionIndex == 0,
		  "zoom: track not continued (%zu tracks)", tracks.size());
}

int main() {
	TestFit();
	TestProcess();
	TestTrackerCompensation();
	TestZoomSize();
	if (sFailures) std::printf("%d failure(s)\n", sFailures);
	else std::printf("All camera motion tests passed.\n");
	return sFailures ? 1 : 0;
}
