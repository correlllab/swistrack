// swistrack-reid: recovers identities swapped by the tracker during close encounters, from the animals' appearance.
//
// Input: the particles file written by OutputParticlesToFile after MultiObjectTracking (track IDs and appearance
// features of each detection), and the tracks file written by OutputTracksCSV. Output: the tracks file with corrected
// IDs. By default, the identities are corrected from the end of each encounter (offline); with --online, from the
// frame in which the correction was decided, as MultiObjectTracking does during live tracking.

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "IdentityRecovery.h"

namespace {

std::vector<std::string> Split(const std::string & line, char separator) {
	std::vector<std::string> fields;
	std::string field;
	std::istringstream ss(line);
	while (std::getline(ss, field, separator)) {
		size_t a = field.find_first_not_of(" \t\r%"), b = field.find_last_not_of(" \t\r");
		fields.push_back(a == std::string::npos ? std::string() : field.substr(a, b - a + 1));
	}
	return fields;
}

typedef std::map<int, std::vector<IdentityRecovery::Observation>> tObservationsByFrame;

bool ReadParticles(const std::string & filename, tObservationsByFrame & frames, std::string & error) {
	std::ifstream file(filename);
	if (! file) {
		error = filename + ": cannot open";
		return false;
	}
	int columnFrame = 0, columnX = 2, columnY = 3, columnID = 9, columnAppearance = 10;
	std::string line;
	int lineNumber = 0;
	while (std::getline(file, line)) {
		lineNumber++;
		if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
		if (line[0] == '%') {
			auto names = Split(line, '\t');
			for (int c = 0; c < (int)names.size(); c++) {
				if (names[c] == "Frame number") columnFrame = c;
				else if (names[c] == "X (image)") columnX = c;
				else if (names[c] == "Y (image)") columnY = c;
				else if (names[c] == "ID") columnID = c;
				else if (names[c] == "Appearance") columnAppearance = c;
			}
			continue;
		}
		auto fields = Split(line, '\t');
		if ((int)fields.size() <= std::max(std::max(columnFrame, columnX), std::max(columnY, columnID))) {
			error = filename + ":" + std::to_string(lineNumber) + ": too few columns (write the particles with OutputParticlesToFile after MultiObjectTracking)";
			return false;
		}
		IdentityRecovery::Observation o;
		o.track = std::atoi(fields[columnID].c_str());
		if (o.track < 0) continue;
		o.position = cv::Point2f((float)std::atof(fields[columnX].c_str()), (float)std::atof(fields[columnY].c_str()));
		if (columnAppearance < (int)fields.size() && ! fields[columnAppearance].empty())
			for (auto & v : Split(fields[columnAppearance], ',')) o.appearance.push_back((float)std::atof(v.c_str()));
		frames[std::atoi(fields[columnFrame].c_str())].push_back(o);
	}
	return true;
}

void Usage() {
	std::fprintf(stderr,
		"Usage: swistrack-reid PARTICLES TRACKS [options]\n"
		"  PARTICLES    particles file of OutputParticlesToFile (after MultiObjectTracking)\n"
		"  TRACKS       tracks file of OutputTracksCSV (frame,id,...)\n"
		"Options:\n"
		"  --out FILE           corrected tracks (default: standard output)\n"
		"  --distance D         tracks closer than D pixels are in an encounter (default 40)\n"
		"  --lag N              frames of appearance after an encounter used to decide (default 120)\n"
		"  --margin M           minimum cost reduction for changing identities (default 5)\n"
		"  --ratio R            maximum ratio of new to old cost for changing identities (default 0.5)\n"
		"  --penalty P          cost of changing the identity of one track (default 3)\n"
		"  --online             correct from the frame of the decision, not from the end of the encounter\n"
		"  --verbose            print the corrections\n");
}

}

int main(int argc, char ** argv) {
	std::vector<std::string> files;
	std::string out;
	bool online = false, verbose = false;
	IdentityRecovery::Parameters p;
	for (int i = 1; i < argc; i++) {
		std::string a = argv[i];
		auto value = [&]() -> double {
			if (i + 1 >= argc) { Usage(); std::exit(1); }
			return std::atof(argv[++i]);
		};
		if (a == "--out" && i + 1 < argc) out = argv[++i];
		else if (a == "--distance") p.encounterDistance = value();
		else if (a == "--lag") p.lag = (int)value();
		else if (a == "--margin") p.margin = value();
		else if (a == "--ratio") p.ratio = value();
		else if (a == "--penalty") p.changePenalty = value();
		else if (a == "--online") online = true;
		else if (a == "--verbose") verbose = true;
		else if (a == "-h" || a == "--help") { Usage(); return 0; }
		else if (! a.empty() && a[0] == '-') { Usage(); return 1; }
		else files.push_back(a);
	}
	if (files.size() != 2) {
		Usage();
		return 1;
	}

	tObservationsByFrame frames;
	std::string error;
	if (! ReadParticles(files[0], frames, error)) {
		std::fprintf(stderr, "%s\n", error.c_str());
		return 1;
	}
	IdentityRecovery recovery;
	recovery.SetParameters(p);
	for (auto & f : frames) recovery.Add(f.first, f.second);
	recovery.Finish();

	// Identity of each track from each frame on
	std::map<int, std::map<int, int>> changes;	// track -> frame -> identity
	for (auto & c : recovery.Corrections()) {
		changes[c.track][online ? c.decided : c.frame] = c.identity;
		if (verbose) std::fprintf(stderr, "frame %d (decided in frame %d): track %d is identity %d\n", c.frame, c.decided, c.track, c.identity);
	}
	std::fprintf(stderr, "%d encounters, identities changed in %d\n", recovery.Encounters(), recovery.Changes());

	std::ifstream in(files[1]);
	if (! in) {
		std::fprintf(stderr, "%s: cannot open\n", files[1].c_str());
		return 1;
	}
	std::ofstream outFile;
	if (! out.empty()) {
		outFile.open(out);
		if (! outFile) {
			std::fprintf(stderr, "%s: cannot write\n", out.c_str());
			return 1;
		}
	}
	std::ostream & o = out.empty() ? std::cout : outFile;
	std::string line;
	int columnFrame = 0, columnID = 1;
	bool header = true;
	while (std::getline(in, line)) {
		if (! line.empty() && line.back() == '\r') line.pop_back();
		auto fields = Split(line, ',');
		if (header) {
			header = false;
			for (int c = 0; c < (int)fields.size(); c++) {
				if (fields[c] == "frame") columnFrame = c;
				else if (fields[c] == "id") columnID = c;
			}
			o << line << '\n';
			continue;
		}
		if ((int)fields.size() <= std::max(columnFrame, columnID)) continue;
		int frame = std::atoi(fields[columnFrame].c_str()), track = std::atoi(fields[columnID].c_str()), identity = track;
		auto it = changes.find(track);
		if (it != changes.end()) {
			auto change = it->second.upper_bound(frame);
			if (change != it->second.begin()) identity = std::prev(change)->second;
		}
		fields[columnID] = std::to_string(identity);
		for (size_t c = 0; c < fields.size(); c++) o << (c ? "," : "") << fields[c];
		o << '\n';
	}
	return 0;
}
