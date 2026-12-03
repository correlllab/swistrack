// Tests of CameraModel and MultiViewTriangulator with synthetic cameras (a top and a front camera, as in a
// typical fish tank setup).

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <opencv2/calib3d.hpp>
#include "MultiViewGeometry.h"

static int sFailures = 0;
#define CHECK(condition, ...) do { if (! (condition)) { sFailures++; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Camera at center C looking at target, with lens distortion
static CameraModel MakeCamera(cv::Point3d C, cv::Point3d target, cv::Vec3d up) {
	CameraModel camera;
	camera.K = cv::Matx33d(1400, 0, 1350, 0, 1400, 760, 0, 0, 1);
	camera.distortion = {-0.1, 0.05, 0.001, -0.001, 0.0};
	cv::Vec3d z(target.x - C.x, target.y - C.y, target.z - C.z);
	z /= cv::norm(z);
	cv::Vec3d x = up.cross(z);
	x /= cv::norm(x);
	cv::Vec3d y = z.cross(x);
	camera.R = cv::Matx33d(x[0], x[1], x[2], y[0], y[1], y[2], z[0], z[1], z[2]);
	camera.t = -(camera.R * cv::Vec3d(C.x, C.y, C.z));
	return camera;
}

static void TestProjectAndRay() {
	CameraModel camera = MakeCamera(cv::Point3d(15, 15, -40), cv::Point3d(15, 15, 0), cv::Vec3d(0, -1, 0));
	camera.imageScale = 0.5;
	cv::Point3d X(10, 20, 7);
	cv::Point2f p = camera.Project(X);
	cv::Point3d o;
	cv::Vec3d d;
	camera.Ray(p, o, d);
	cv::Vec3d w(X.x - o.x, X.y - o.y, X.z - o.z);
	double distance = cv::norm(w - d * w.dot(d));
	CHECK(distance < 1e-3, "ray: point is %.5f away from its own ray", distance);
	cv::Point3d c = camera.Center();
	CHECK(std::abs(c.x - 15) < 1e-9 && std::abs(c.z + 40) < 1e-9, "center (%.3f, %.3f, %.3f)", c.x, c.y, c.z);
}

static void TestPoseFromReferences() {
	// The 4 corners of a 29 x 29 tank at z = 0 (coplanar) determine the pose
	CameraModel truth = MakeCamera(cv::Point3d(20, 14, -31), cv::Point3d(14.5, 14.5, 5), cv::Vec3d(0, -1, 0));
	std::vector<cv::Point3d> world = {{0, 0, 0}, {29, 0, 0}, {29, 29, 0}, {0, 29, 0}};
	std::vector<cv::Point2d> image;
	for (auto & w : world) {
		cv::Point2f p = truth.Project(w);
		image.push_back(cv::Point2d(p.x, p.y));
	}
	CameraModel camera;
	camera.K = truth.K;
	camera.distortion = truth.distortion;
	CHECK(camera.SetPoseFromReferences(world, image), "references: solvePnP failed");
	cv::Point3d c = camera.Center(), ct = truth.Center();
	CHECK(cv::norm(c - ct) < 1e-3, "references: center (%.4f, %.4f, %.4f), expected (%.4f, %.4f, %.4f)", c.x, c.y, c.z, ct.x, ct.y, ct.z);
}

static void TestTriangulation() {
	// Top camera and front camera; 6 objects, plus one detection seen by one camera only
	std::vector<CameraModel> cameras = {
		MakeCamera(cv::Point3d(15, 15, -40), cv::Point3d(15, 15, 0), cv::Vec3d(0, -1, 0)),
		MakeCamera(cv::Point3d(15, 60, 7), cv::Point3d(15, 15, 7), cv::Vec3d(0, 0, -1))};
	std::mt19937 rng(3);
	std::uniform_real_distribution<double> u(2, 27), uz(1, 14);
	std::vector<cv::Point3d> objects;
	for (int i = 0; i < 6; i++) objects.push_back(cv::Point3d(u(rng), u(rng), uz(rng)));
	std::vector<std::vector<cv::Point2f>> detections(2);
	std::normal_distribution<double> noise(0, 0.5);
	for (int v = 0; v < 2; v++) {
		for (auto & X : objects) {
			cv::Point2f p = cameras[v].Project(X);
			detections[v].push_back(p + cv::Point2f((float)noise(rng), (float)noise(rng)));
		}
		std::reverse(detections[v].begin(), detections[v].end());	// different order in each view
	}
	detections[0].push_back(cameras[0].Project(cv::Point3d(5, 5, 3)));	// only seen from the top

	MultiViewTriangulator triangulator;
	triangulator.mParameters.maxRayGap = 0.5;
	auto points = triangulator.Triangulate(cameras, detections);
	CHECK(points.size() == objects.size(), "triangulation: %zu points, expected %zu", points.size(), objects.size());
	for (auto & point : points) {
		double best = 1e9;
		for (auto & X : objects) best = std::min(best, cv::norm(point.position - X));
		CHECK(best < 0.1, "triangulation: point (%.2f, %.2f, %.2f) is %.3f from the nearest object", point.position.x, point.position.y, point.position.z, best);
		CHECK(point.Views() == 2, "triangulation: %d views", point.Views());
	}

	// A bounding volume rejects points outside the tank
	triangulator.mParameters.useVolume = true;
	triangulator.mParameters.volumeMin = cv::Point3d(0, 0, 0);
	triangulator.mParameters.volumeMax = cv::Point3d(29, 29, 15);
	triangulator.mParameters.volumeMargin = 0.5;
	CHECK(triangulator.Triangulate(cameras, detections).size() == objects.size(), "volume: objects inside were rejected");
}

static void TestLoad() {
	const char * filename = "TestMultiViewGeometry_camera.json";
	std::ofstream f(filename);
	f << "{\n  \"K\": [[1400, 0, 1350], [0, 1400, 760], [0, 0, 1]],\n  \"distortion\": [0, 0, 0, 0, 0],\n  \"imageScale\": 0.5,\n"
	  << "  \"references\": [\n"
	  << "    {\"world\": [0, 0, 0], \"image\": [600, 100]},\n"
	  << "    {\"world\": [29, 0, 0], \"image\": [2000, 110]},\n"
	  << "    {\"world\": [29, 29, 0], \"image\": [1990, 1480]},\n"
	  << "    {\"world\": [0, 29, 0], \"image\": [610, 1470]}\n  ]\n}\n";
	f.close();
	CameraModel camera;
	std::string error;
	CHECK(camera.Load(filename, error), "load: %s", error.c_str());
	CHECK(camera.imageScale == 0.5, "load: imageScale %.2f", camera.imageScale);
	CHECK(camera.Center().z < 0, "load: camera should be above the tank (z < 0), got %.2f", camera.Center().z);
	std::remove(filename);
}

// Two objects at the same x: the top camera sees (x, y), the front camera (x, z), so both pairings of the
// detections intersect exactly (one of them is a pair of ghosts). Predictions resolve the ambiguity.
static void TestGuidedTriangulation() {
	std::vector<CameraModel> cameras = {
		MakeCamera(cv::Point3d(15, 15, -40), cv::Point3d(15, 15, 0), cv::Vec3d(0, -1, 0)),
		MakeCamera(cv::Point3d(15, 60, 7), cv::Point3d(15, 15, 7), cv::Vec3d(0, 0, -1))};
	cv::Point3d A(15, 10, 4), B(15, 20, 11);
	MultiViewTriangulator triangulator;
	triangulator.mParameters.maxRayGap = 0.5;
	for (int order = 0; order < 2; order++) {
		std::vector<std::vector<cv::Point2f>> detections = {{cameras[0].Project(A), cameras[0].Project(B)}, {cameras[1].Project(A), cameras[1].Project(B)}};
		if (order) std::swap(detections[1][0], detections[1][1]);
		std::vector<cv::Point3d> predictions = {A + cv::Point3d(0.3, -0.2, 0.4), B + cv::Point3d(-0.3, 0.2, -0.4)};
		auto points = triangulator.TriangulateGuided(cameras, detections, predictions, 3.0);
		CHECK(points.size() == 2, "guided: %zu points", points.size());
		for (auto & point : points) {
			const cv::Point3d & truth = point.prediction == 0 ? A : B;
			CHECK(point.prediction >= 0 && cv::norm(point.position - truth) < 0.05, "guided (order %d): prediction %d at (%.2f, %.2f, %.2f)", order, point.prediction, point.position.x, point.position.y, point.position.z);
		}
	}

	// Single-view update: B is hidden in the front view; it becomes the point on its top-view ray closest to the prediction
	std::vector<std::vector<cv::Point2f>> detections = {{cameras[0].Project(A), cameras[0].Project(B)}, {cameras[1].Project(A)}};
	std::vector<cv::Point3d> predictions = {A, B + cv::Point3d(0, 0, 1)};
	auto points = triangulator.TriangulateGuided(cameras, detections, predictions, 3.0);
	CHECK(points.size() == 2, "single view: %zu points", points.size());
	cv::Point3d C = cameras[0].Center();
	cv::Vec3d ray(B.x - C.x, B.y - C.y, B.z - C.z);
	ray /= cv::norm(ray);
	for (auto & point : points) {
		if (point.prediction != 1) continue;
		cv::Vec3d w(point.position.x - C.x, point.position.y - C.y, point.position.z - C.z);
		double offRay = cv::norm(w - ray * w.dot(ray));
		CHECK(point.Views() == 1 && offRay < 0.01 && std::abs(point.position.z - 12) < 0.05,
			"single view: (%.2f, %.2f, %.2f), %.3f off the ray of B, %d views", point.position.x, point.position.y, point.position.z, offRay, point.Views());
	}
}

int main() {
	TestProjectAndRay();
	TestPoseFromReferences();
	TestTriangulation();
	TestGuidedTriangulation();
	TestLoad();
	std::printf("MultiViewGeometry: %d failures\n", sFailures);
	return sFailures == 0 ? 0 : 1;
}
