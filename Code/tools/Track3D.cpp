// swistrack-3d: multi-camera 3D tracking.
//
// Each camera runs its own SwisTrack pipeline that ends with OutputParticlesToFile (or any CSV with the columns
// frame, x, y and optionally area). This tool matches the detections across the calibrated cameras, triangulates
// them, and tracks the 3D points with MultiObjectTracker3D.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "MultiObjectTracker.h"
#include "MultiViewGeometry.h"

namespace {

struct Detection2D {
	cv::Point2f position;
	double area;
};

typedef std::map<int, std::vector<Detection2D>> tDetectionsByFrame;

std::vector<std::string> Split(const std::string & line, char separator) {
	std::vector<std::string> fields;
	std::string field;
	std::istringstream ss(line);
	while (std::getline(ss, field, separator)) {
		size_t a = field.find_first_not_of(" \t\r\""), b = field.find_last_not_of(" \t\r\"");
		fields.push_back(a == std::string::npos ? std::string() : field.substr(a, b - a + 1));
	}
	return fields;
}

// Reads OutputParticlesToFile output (tab-separated, header lines starting with %: frame, time, x, y, ...,
// area at column 6), or a CSV file with a header containing frame, x, y and optionally area.
bool ReadDetections(const std::string & filename, double minArea, tDetectionsByFrame & frames, std::string & error) {
	std::ifstream file(filename);
	if (! file) {
		error = filename + ": cannot open";
		return false;
	}
	std::string line;
	int columnFrame = 0, columnX = 2, columnY = 3, columnArea = 6;
	char separator = '\t';
	bool header = false;
	int lineNumber = 0;
	while (std::getline(file, line)) {
		lineNumber++;
		if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
		if (line[0] == '%') continue;
		if (! header) {
			header = true;
			if (line.find(',') != std::string::npos && line.find_first_of("abcdefghijklmnopqrstuvwxyz") != std::string::npos) {
				separator = ',';
				auto names = Split(line, ',');
				columnFrame = columnX = columnY = columnArea = -1;
				for (int c = 0; c < (int)names.size(); c++) {
					if (names[c] == "frame") columnFrame = c;
					else if (names[c] == "x") columnX = c;
					else if (names[c] == "y") columnY = c;
					else if (names[c] == "area") columnArea = c;
				}
				if (columnFrame < 0 || columnX < 0 || columnY < 0) {
					error = filename + ": the header needs the columns frame, x, y";
					return false;
				}
				continue;
			}
		}
		auto fields = Split(line, separator);
		try {
			int maxColumn = std::max(columnFrame, std::max(columnX, columnY));
			if ((int)fields.size() <= maxColumn) throw std::invalid_argument("missing field");
			Detection2D d;
			int frame = std::stoi(fields[columnFrame]);
			d.position = cv::Point2f(std::stof(fields[columnX]), std::stof(fields[columnY]));
			d.area = (columnArea >= 0 && columnArea < (int)fields.size()) ? std::stod(fields[columnArea]) : 0;
			if (columnArea >= 0 && d.area < minArea) continue;
			frames[frame].push_back(d);
		} catch (const std::exception &) {
			error = filename + ": invalid line " + std::to_string(lineNumber);
			return false;
		}
	}
	return true;
}

void Usage() {
	std::printf(
		"Usage: swistrack-3d --camera CALIBRATION DETECTIONS --camera CALIBRATION DETECTIONS [...] --out TRACKS.csv [options]\n"
		"\n"
		"Matches the detections of two or more calibrated cameras, triangulates them and tracks the objects in 3D.\n"
		"DETECTIONS: the particles file written by OutputParticlesToFile, or a CSV file with frame, x, y [, area].\n"
		"CALIBRATION: JSON/YAML with K, distortion, imageScale and either rvec/tvec or world/image references\n"
		"(see Code/core/MultiViewGeometry.h).\n"
		"\n"
		"Options (distances in world units, e.g. cm; times in frames):\n"
		"  --objects N             known number of objects (only IDs 0..N-1 are used)\n"
		"  --max-ray-gap G         max. distance between the viewing rays of matching detections (default 1)\n"
		"  --volume X0 Y0 Z0 X1 Y1 Z1   only accept points inside this box (plus --volume-margin, default 1)\n"
		"  --min-area A            ignore detections smaller than A [px^2]\n"
		"  --max-distance D        tracker gate: max. distance between prediction and point (default 3)\n"
		"  --measurement-noise R   standard deviation of a triangulated position (default 0.3)\n"
		"  --process-noise Q       standard deviation of the acceleration [per frame^2] (default 0.05)\n"
		"  --initial-velocity V    standard deviation of the velocity of a new track (default 0.5)\n"
		"  --max-age F             frames a track may stay lost (default 30)\n"
		"  --no-guided             match views geometrically only (by default, tracks claim the detections near\n"
		"                          their predicted position in every view first, which resolves ambiguous pairings)\n"
		"  --no-single-view        do not update a track that is seen in one view only (by default, it is updated\n"
		"                          with the point on that viewing ray closest to its prediction)\n"
		"  --points FILE           also write the triangulated points (frame, x, y, z, residual, views)\n");
}

}	// namespace

int main(int argc, char ** argv) {
	std::vector<std::string> calibrationFiles, detectionFiles;
	std::string outputFile, pointsFile;
	MultiViewTriangulator triangulator;
	MultiObjectTracker3D::Parameters p;
	p.maxDistance = 3.0;
	p.measurementNoise = 0.3;
	p.processNoise = 0.05;
	p.initialVelocityStd = 0.5;
	double minArea = 0;
	bool guided = true;

	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		auto need = [&](int n) {
			if (i + n >= argc) {
				std::fprintf(stderr, "%s needs %d argument(s)\n", a.c_str(), n);
				std::exit(2);
			}
		};
		if (a == "--camera") { need(2); calibrationFiles.push_back(argv[++i]); detectionFiles.push_back(argv[++i]); }
		else if (a == "--out") { need(1); outputFile = argv[++i]; }
		else if (a == "--points") { need(1); pointsFile = argv[++i]; }
		else if (a == "--objects") { need(1); p.maxTracks = std::atoi(argv[++i]); p.fixedNumberOfObjects = p.maxTracks > 0; }
		else if (a == "--max-ray-gap") { need(1); triangulator.mParameters.maxRayGap = std::atof(argv[++i]); }
		else if (a == "--volume") {
			need(6);
			double v[6];
			for (int k = 0; k < 6; k++) v[k] = std::atof(argv[++i]);
			triangulator.mParameters.useVolume = true;
			triangulator.mParameters.volumeMin = cv::Point3d(std::min(v[0], v[3]), std::min(v[1], v[4]), std::min(v[2], v[5]));
			triangulator.mParameters.volumeMax = cv::Point3d(std::max(v[0], v[3]), std::max(v[1], v[4]), std::max(v[2], v[5]));
		}
		else if (a == "--volume-margin") { need(1); triangulator.mParameters.volumeMargin = std::atof(argv[++i]); }
		else if (a == "--min-area") { need(1); minArea = std::atof(argv[++i]); }
		else if (a == "--max-distance") { need(1); p.maxDistance = std::atof(argv[++i]); }
		else if (a == "--measurement-noise") { need(1); p.measurementNoise = std::atof(argv[++i]); }
		else if (a == "--process-noise") { need(1); p.processNoise = std::atof(argv[++i]); }
		else if (a == "--initial-velocity") { need(1); p.initialVelocityStd = std::atof(argv[++i]); }
		else if (a == "--max-age") { need(1); p.maxAge = std::atoi(argv[++i]); }
		else if (a == "--no-guided") guided = false;
		else if (a == "--no-single-view") triangulator.mParameters.singleViewUpdates = false;
		else if (a == "-h" || a == "--help") { Usage(); return 0; }
		else { std::fprintf(stderr, "Unknown option %s\n\n", a.c_str()); Usage(); return 2; }
	}
	if (calibrationFiles.size() < 2 || outputFile.empty()) {
		Usage();
		return 2;
	}

	// Cameras and detections
	const int views = (int)calibrationFiles.size();
	std::vector<CameraModel> cameras(views);
	std::vector<tDetectionsByFrame> detections(views);
	int firstFrame = -1, lastFrame = -1;
	for (int v = 0; v < views; v++) {
		std::string error;
		if (! cameras[v].Load(calibrationFiles[v], error) || ! ReadDetections(detectionFiles[v], minArea, detections[v], error)) {
			std::fprintf(stderr, "%s\n", error.c_str());
			return 1;
		}
		cv::Point3d c = cameras[v].Center();
		std::printf("camera %d: %s, center (%.2f, %.2f, %.2f), %zu frames with detections\n", v, calibrationFiles[v].c_str(), c.x, c.y, c.z, detections[v].size());
		if (! detections[v].empty()) {
			int f0 = detections[v].begin()->first, f1 = detections[v].rbegin()->first;
			firstFrame = firstFrame < 0 ? f0 : std::min(firstFrame, f0);
			lastFrame = std::max(lastFrame, f1);
		}
	}

	std::ofstream out(outputFile);
	if (! out) {
		std::fprintf(stderr, "%s: cannot write\n", outputFile.c_str());
		return 1;
	}
	out.precision(7);
	out << "frame,id,x,y,z,vx,vy,vz\n";
	std::ofstream points;
	if (! pointsFile.empty()) {
		points.open(pointsFile);
		points.precision(7);
		points << "frame,x,y,z,residual,views\n";
	}

	MultiObjectTracker3D tracker;
	tracker.SetParameters(p);
	long triangulated = 0, tracked = 0;
	for (int frame = firstFrame; frame <= lastFrame && firstFrame >= 0; frame++) {
		std::vector<std::vector<cv::Point2f>> positions(views);
		for (int v = 0; v < views; v++) {
			auto it = detections[v].find(frame);
			if (it != detections[v].end())
				for (auto & d : it->second) positions[v].push_back(d.position);
		}
		// Tracking-guided matching: confirmed tracks claim the detections near their predicted position in every view,
		// and the resulting points carry the track ID (so they bypass the tracker's own association)
		std::vector<cv::Point3d> predictions;
		std::vector<int> predictionIDs;
		if (guided) {
			for (auto & track : tracker.GetTracks()) {
				if (track.state == MultiObjectTracker3D::sTentative) continue;
				predictions.push_back(cv::Point3d(track.position.x + track.velocity.x, track.position.y + track.velocity.y, track.position.z + track.velocity.z));
				predictionIDs.push_back(track.id);
			}
		}
		auto matched = triangulator.TriangulateGuided(cameras, positions, predictions, p.maxDistance);
		triangulated += matched.size();

		std::vector<MultiObjectTracker3D::Detection> input;
		for (auto & m : matched) {
			int id = m.prediction >= 0 ? predictionIDs[m.prediction] : -1;
			input.push_back(MultiObjectTracker3D::Detection(cv::Point3f((float)m.position.x, (float)m.position.y, (float)m.position.z), 1.0f, id));
			if (points.is_open()) points << frame << ',' << m.position.x << ',' << m.position.y << ',' << m.position.z << ',' << m.residual << ',' << m.Views() << '\n';
		}
		tracker.Update(frame, input);
		for (auto & track : tracker.GetTracks()) {
			if (track.state != MultiObjectTracker3D::sTracked) continue;
			out << frame << ',' << track.id << ',' << track.position.x << ',' << track.position.y << ',' << track.position.z << ','
				<< track.velocity.x << ',' << track.velocity.y << ',' << track.velocity.z << '\n';
			tracked++;
		}
	}
	std::printf("frames %d..%d: %ld triangulated points, %ld tracked positions -> %s\n", firstFrame, lastFrame, triangulated, tracked, outputFile.c_str());
	return 0;
}
