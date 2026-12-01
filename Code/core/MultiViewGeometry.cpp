#include "MultiViewGeometry.h"

#include <cmath>
#include <limits>
#include <opencv2/calib3d.hpp>
#include "LinearAssignment.h"

static const double sInfinity = std::numeric_limits<double>::infinity();

// --- CameraModel ---------------------------------------------------------------

CameraModel::CameraModel():
	K(cv::Matx33d::eye()), distortion(), R(cv::Matx33d::eye()), t(0, 0, 0), imageScale(1.0) {
}

static bool ReadNumbers(const cv::FileNode & node, std::vector<double> & values) {
	// Accepts flat and nested sequences, e.g. [1, 2, 3] or [[1, 2], [3, 4]]
	if (node.empty()) return false;
	if (node.isSeq()) {
		for (auto it = node.begin(); it != node.end(); ++it)
			if (! ReadNumbers(*it, values)) return false;
		return true;
	}
	if (! node.isReal() && ! node.isInt()) return false;
	values.push_back((double)node);
	return true;
}

bool CameraModel::Load(const std::string & filename, std::string & error) {
	cv::FileStorage fs;
	try {
		if (! fs.open(filename, cv::FileStorage::READ)) {
			error = filename + ": cannot open";
			return false;
		}
	} catch (const cv::Exception & e) {
		error = filename + ": " + e.what();
		return false;
	}

	std::vector<double> k;
	if (! ReadNumbers(fs["K"], k) || k.size() != 9) {
		error = filename + ": 'K' must be a 3x3 matrix";
		return false;
	}
	K = cv::Matx33d(k.data());
	distortion.clear();
	if (! fs["distortion"].empty() && ! ReadNumbers(fs["distortion"], distortion)) {
		error = filename + ": invalid 'distortion'";
		return false;
	}
	while (! distortion.empty() && distortion.back() == 0 && distortion.size() > 4) distortion.pop_back();
	if (! distortion.empty() && distortion.size() != 4 && distortion.size() != 5 && distortion.size() != 8 && distortion.size() != 12 && distortion.size() != 14) distortion.resize(distortion.size() < 8 ? 5 : (distortion.size() < 12 ? 8 : 14), 0.0);
	imageScale = fs["imageScale"].empty() ? 1.0 : (double)fs["imageScale"];
	if (! (imageScale > 0)) {
		error = filename + ": 'imageScale' must be positive";
		return false;
	}

	std::vector<double> rvec, tvec;
	if (ReadNumbers(fs["rvec"], rvec) && ReadNumbers(fs["tvec"], tvec) && rvec.size() == 3 && tvec.size() == 3) {
		cv::Rodrigues(cv::Vec3d(rvec[0], rvec[1], rvec[2]), R);
		t = cv::Vec3d(tvec[0], tvec[1], tvec[2]);
		return true;
	}

	cv::FileNode references = fs["references"];
	if (references.empty() || ! references.isSeq()) {
		error = filename + ": needs either 'rvec' and 'tvec', or 'references'";
		return false;
	}
	std::vector<cv::Point3d> world;
	std::vector<cv::Point2d> image;
	for (auto it = references.begin(); it != references.end(); ++it) {
		std::vector<double> w, i;
		if (! ReadNumbers((*it)["world"], w) || ! ReadNumbers((*it)["image"], i) || w.size() != 3 || i.size() != 2) {
			error = filename + ": each reference needs 'world' [X, Y, Z] and 'image' [x, y]";
			return false;
		}
		world.push_back(cv::Point3d(w[0], w[1], w[2]));
		image.push_back(cv::Point2d(i[0], i[1]));
	}
	if (! SetPoseFromReferences(world, image)) {
		error = filename + ": cannot estimate the camera pose from the references (at least 4 are needed)";
		return false;
	}
	return true;
}

bool CameraModel::SetPoseFromReferences(const std::vector<cv::Point3d> & world, const std::vector<cv::Point2d> & image) {
	if (world.size() < 4 || world.size() != image.size()) return false;

	// Coplanar reference points (e.g. the 4 corners of an arena) need a planar solver
	cv::Mat centered(cv::Mat(world, true).reshape(1));
	cv::Mat mean;
	cv::reduce(centered, mean, 0, cv::REDUCE_AVG);
	for (int r = 0; r < centered.rows; r++) centered.row(r) -= mean;
	cv::Mat w, u, vt;
	cv::SVD::compute(centered, w, u, vt);
	bool planar = w.at<double>(2) < 1e-6 * std::max(1.0, w.at<double>(0));

	cv::Vec3d rvec, tvec;
	bool ok;
	try {
		ok = cv::solvePnP(world, image, K, distortion, rvec, tvec, false, planar ? cv::SOLVEPNP_IPPE : (world.size() >= 6 ? cv::SOLVEPNP_ITERATIVE : cv::SOLVEPNP_SQPNP));
	} catch (const cv::Exception &) {
		return false;
	}
	if (! ok) return false;
	cv::Rodrigues(rvec, R);
	t = tvec;
	return true;
}

cv::Point3d CameraModel::Center() const {
	cv::Vec3d c = -(R.t() * t);
	return cv::Point3d(c[0], c[1], c[2]);
}

void CameraModel::Ray(cv::Point2f detection, cv::Point3d & origin, cv::Vec3d & direction) const {
	std::vector<cv::Point2d> in(1, cv::Point2d(detection.x / imageScale, detection.y / imageScale)), out;
	cv::undistortPoints(in, out, K, distortion);
	cv::Vec3d d = R.t() * cv::Vec3d(out[0].x, out[0].y, 1.0);
	direction = d / cv::norm(d);
	origin = Center();
}

cv::Point2f CameraModel::Project(const cv::Point3d & world) const {
	std::vector<cv::Point3d> in(1, world);
	std::vector<cv::Point2d> out;
	cv::Vec3d rvec;
	cv::Rodrigues(R, rvec);
	cv::projectPoints(in, rvec, t, K, distortion, out);
	return cv::Point2f((float)(out[0].x * imageScale), (float)(out[0].y * imageScale));
}

// --- MultiViewTriangulator ---------------------------------------------------------

int MultiViewTriangulator::Point::Views() const {
	int n = 0;
	for (int d : detection) n += d >= 0;
	return n;
}

double MultiViewTriangulator::RayGap(const cv::Point3d & o1, const cv::Vec3d & d1, const cv::Point3d & o2, const cv::Vec3d & d2, cv::Point3d & midpoint, double & s1, double & s2) {
	cv::Vec3d w0(o1.x - o2.x, o1.y - o2.y, o1.z - o2.z);
	double a = d1.dot(d1), b = d1.dot(d2), c = d2.dot(d2), d = d1.dot(w0), e = d2.dot(w0);
	double denominator = a * c - b * b;
	if (std::abs(denominator) < 1e-12) {	// parallel rays
		s1 = 0;
		s2 = e / c;
	} else {
		s1 = (b * e - c * d) / denominator;
		s2 = (a * e - b * d) / denominator;
	}
	cv::Vec3d p1 = cv::Vec3d(o1.x, o1.y, o1.z) + s1 * d1, p2 = cv::Vec3d(o2.x, o2.y, o2.z) + s2 * d2;
	cv::Vec3d m = (p1 + p2) * 0.5;
	midpoint = cv::Point3d(m[0], m[1], m[2]);
	return cv::norm(p1 - p2);
}

cv::Point3d MultiViewTriangulator::Intersect(const std::vector<cv::Point3d> & origins, const std::vector<cv::Vec3d> & directions, double & residual) {
	// Minimizes the sum of squared distances to the rays: sum (I - d d^T) (X - o) = 0
	cv::Matx33d A = cv::Matx33d::zeros();
	cv::Vec3d b(0, 0, 0);
	for (size_t i = 0; i < origins.size(); i++) {
		const cv::Vec3d & d = directions[i];
		cv::Matx33d M = cv::Matx33d::eye() - d * d.t();
		A += M;
		b += M * cv::Vec3d(origins[i].x, origins[i].y, origins[i].z);
	}
	cv::Vec3d X = A.solve(b, cv::DECOMP_SVD);
	double sum = 0;
	for (size_t i = 0; i < origins.size(); i++) {
		cv::Vec3d v = X - cv::Vec3d(origins[i].x, origins[i].y, origins[i].z);
		cv::Vec3d perpendicular = v - directions[i] * v.dot(directions[i]);
		sum += perpendicular.dot(perpendicular);
	}
	residual = origins.empty() ? 0 : std::sqrt(sum / origins.size());
	return cv::Point3d(X[0], X[1], X[2]);
}

bool MultiViewTriangulator::InVolume(const cv::Point3d & p) const {
	if (! mParameters.useVolume) return true;
	const double m = mParameters.volumeMargin;
	return p.x >= mParameters.volumeMin.x - m && p.x <= mParameters.volumeMax.x + m &&
		p.y >= mParameters.volumeMin.y - m && p.y <= mParameters.volumeMax.y + m &&
		p.z >= mParameters.volumeMin.z - m && p.z <= mParameters.volumeMax.z + m;
}

std::vector<MultiViewTriangulator::Point> MultiViewTriangulator::Triangulate(const std::vector<CameraModel> & cameras, const std::vector<std::vector<cv::Point2f>> & detections) const {
	const int views = (int)cameras.size();
	std::vector<Point> points;
	if (views < 2 || (int)detections.size() != views) return points;

	// Viewing rays of all detections
	std::vector<std::vector<cv::Point3d>> origins(views);
	std::vector<std::vector<cv::Vec3d>> directions(views);
	std::vector<std::vector<bool>> used(views);
	for (int v = 0; v < views; v++) {
		origins[v].resize(detections[v].size());
		directions[v].resize(detections[v].size());
		used[v].assign(detections[v].size(), false);
		for (size_t i = 0; i < detections[v].size(); i++) cameras[v].Ray(detections[v][i], origins[v][i], directions[v][i]);
	}

	auto refine = [&](Point & point) {
		std::vector<cv::Point3d> o;
		std::vector<cv::Vec3d> d;
		for (int v = 0; v < views; v++)
			if (point.detection[v] >= 0) {
				o.push_back(origins[v][point.detection[v]]);
				d.push_back(directions[v][point.detection[v]]);
			}
		point.position = Intersect(o, d, point.residual);
	};

	for (int a = 0; a < views; a++) {
		for (int b = a + 1; b < views; b++) {
			// Optimal pairwise assignment on the ray gap
			std::vector<int> rows, cols;
			for (int i = 0; i < (int)detections[a].size(); i++) if (! used[a][i]) rows.push_back(i);
			for (int j = 0; j < (int)detections[b].size(); j++) if (! used[b][j]) cols.push_back(j);
			if (rows.empty() || cols.empty()) continue;
			LinearAssignment::tCostMatrix cost(rows.size() * cols.size());
			for (size_t r = 0; r < rows.size(); r++) {
				for (size_t c = 0; c < cols.size(); c++) {
					cv::Point3d midpoint;
					double s1, s2;
					double gap = RayGap(origins[a][rows[r]], directions[a][rows[r]], origins[b][cols[c]], directions[b][cols[c]], midpoint, s1, s2);
					bool valid = gap <= mParameters.maxRayGap && s1 > 0 && s2 > 0 && InVolume(midpoint);
					cost[r * cols.size() + c] = valid ? gap : sInfinity;
				}
			}
			std::vector<int> unassignedRows, unassignedCols;
			auto pairs = LinearAssignment::Solve(cost, (int)rows.size(), (int)cols.size(), sInfinity, unassignedRows, unassignedCols);
			size_t first = points.size();
			for (auto & pair : pairs) {
				Point point;
				point.detection.assign(views, -1);
				point.detection[a] = rows[pair.first];
				point.detection[b] = cols[pair.second];
				used[a][rows[pair.first]] = true;
				used[b][cols[pair.second]] = true;
				refine(point);
				points.push_back(point);
			}

			// Add the remaining views to the new points
			for (int v = 0; v < views; v++) {
				if (v == a || v == b || first == points.size()) continue;
				std::vector<int> candidates;
				for (int j = 0; j < (int)detections[v].size(); j++) if (! used[v][j]) candidates.push_back(j);
				if (candidates.empty()) continue;
				const size_t n = points.size() - first;
				LinearAssignment::tCostMatrix extend(n * candidates.size());
				for (size_t r = 0; r < n; r++) {
					const cv::Point3d & p = points[first + r].position;
					for (size_t c = 0; c < candidates.size(); c++) {
						const cv::Point3d & o = origins[v][candidates[c]];
						const cv::Vec3d & d = directions[v][candidates[c]];
						cv::Vec3d w(p.x - o.x, p.y - o.y, p.z - o.z);
						double distance = cv::norm(w - d * w.dot(d));
						extend[r * candidates.size() + c] = (w.dot(d) > 0 && distance <= mParameters.maxRayGap) ? distance : sInfinity;
					}
				}
				std::vector<int> ur, uc;
				for (auto & pair : LinearAssignment::Solve(extend, (int)n, (int)candidates.size(), sInfinity, ur, uc)) {
					Point & point = points[first + pair.first];
					point.detection[v] = candidates[pair.second];
					used[v][candidates[pair.second]] = true;
					refine(point);
				}
			}
		}
	}
	return points;
}
