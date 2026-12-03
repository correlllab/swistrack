#include "IdentityRecovery.h"
#define THISCLASS IdentityRecovery

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include "LinearAssignment.h"

THISCLASS::Parameters::Parameters():
	encounterDistance(40), encounterGap(5), lag(120), minSamples(5), margin(5), ratio(0.5), changePenalty(3), regularization(0.05) {
}

THISCLASS::IdentityRecovery(): mParameters() {
	Reset();
}

void THISCLASS::Reset() {
	mFrame = std::numeric_limits<int>::min();
	mDimension = -1;
	mIdentity.clear();
	mBuffer.clear();
	mModels.clear();
	mEncounters.clear();
	mCount = 0;
	mSum.clear();
	mSquares.clear();
	mCorrections.clear();
	mEncounterCount = 0;
	mChangeCount = 0;
}

int THISCLASS::Identity(int track) const {
	auto it = mIdentity.find(track);
	return it == mIdentity.end() ? track : it->second;
}

void THISCLASS::AddToModel(int identity, const std::vector<float> & value) {
	const int d = mDimension;
	Model & model = mModels[identity];
	if (model.sum.empty()) {
		model.n = 0;
		model.sum.assign(d, 0);
		model.outer.assign(d * d, 0);
	}
	model.n++;
	for (int i = 0; i < d; i++) {
		model.sum[i] += value[i];
		for (int j = 0; j < d; j++) model.outer[i * d + j] += (double)value[i] * value[j];
	}
}

bool THISCLASS::Pending(int track) const {
	for (auto & e : mEncounters)
		if (e.tracks.count(track)) return true;
	return false;
}

void THISCLASS::Flush(int track) {
	auto & buffer = mBuffer[track];
	for (auto & s : buffer) AddToModel(Identity(track), s.value);
	buffer.clear();
}

void THISCLASS::Add(int frame, const std::vector<Observation> & observations) {
	const Parameters & p = mParameters;
	mFrame = frame;
	for (auto & o : observations)
		if (! mIdentity.count(o.track)) mIdentity[o.track] = o.track;

	// Groups of tracks that are close to each other in this frame
	const int n = (int)observations.size();
	std::vector<int> group(n);
	for (int i = 0; i < n; i++) group[i] = i;
	std::function<int(int)> root = [&](int i) { return group[i] == i ? i : group[i] = root(group[i]); };
	std::vector<bool> close(n, false);
	for (int i = 0; i < n; i++)
		for (int j = i + 1; j < n; j++) {
			cv::Point2f d = observations[i].position - observations[j].position;
			if (std::hypot(d.x, d.y) >= p.encounterDistance) continue;
			close[i] = close[j] = true;
			group[root(i)] = root(j);
		}
	std::map<int, std::set<int>> groups;
	for (int i = 0; i < n; i++)
		if (close[i]) groups[root(i)].insert(observations[i].track);

	// Appearance samples of tracks that are alone
	for (int i = 0; i < n; i++) {
		const auto & a = observations[i].appearance;
		if (close[i] || a.empty()) continue;
		if (mDimension < 0) {
			mDimension = (int)a.size();
			mSum.assign(mDimension, 0);
			mSquares.assign(mDimension, 0);
		}
		if ((int)a.size() != mDimension) continue;
		mCount++;
		for (int k = 0; k < mDimension; k++) {
			mSum[k] += a[k];
			mSquares[k] += (double)a[k] * a[k];
		}
		mBuffer[observations[i].track].push_back(Sample{frame, a});
	}

	// Extend or merge open encounters, or start new ones
	for (auto & g : groups) {
		const std::set<int> & tracks = g.second;
		int target = -1;
		for (int k = 0; k < (int)mEncounters.size(); k++) {
			Encounter & e = mEncounters[k];
			if (e.closed || e.end < frame - p.encounterGap) continue;
			bool shared = false;
			for (int t : tracks) shared = shared || e.tracks.count(t);
			if (! shared) continue;
			if (target < 0) {
				target = k;
				e.end = frame;
				e.tracks.insert(tracks.begin(), tracks.end());
			} else {
				Encounter & into = mEncounters[target];
				into.start = std::min(into.start, e.start);
				into.tracks.insert(e.tracks.begin(), e.tracks.end());
				mEncounters.erase(mEncounters.begin() + k);
				if (k < target) target--;
				k--;
			}
		}
		if (target < 0) {
			Encounter e;
			e.start = e.end = frame;
			e.tracks = tracks;
			e.closed = false;
			mEncounters.push_back(e);
			target = (int)mEncounters.size() - 1;
		}
		// The appearance window of earlier encounters ends where a track enters this one
		const Encounter & current = mEncounters[target];
		for (auto & e : mEncounters) {
			if (! e.closed) continue;
			for (int t : current.tracks)
				if (e.tracks.count(t) && e.end < current.start) e.windowEnd[t] = std::min(e.windowEnd[t], current.start);
		}
	}

	// Close encounters whose tracks have been apart for longer than the gap
	for (auto & e : mEncounters) {
		if (e.closed || e.end >= frame - p.encounterGap) continue;
		e.closed = true;
		for (int t : e.tracks) e.windowEnd[t] = e.end + 1 + p.lag;
	}

	Decide(false);

	// Tracks that are not involved in any undecided encounter keep their identity: learn their appearance
	for (auto & b : mBuffer)
		if (! b.second.empty() && ! Pending(b.first)) Flush(b.first);
}

void THISCLASS::Finish() {
	for (auto & e : mEncounters) {
		if (e.closed) continue;
		e.closed = true;
		for (int t : e.tracks) e.windowEnd[t] = e.end + 1 + mParameters.lag;
	}
	Decide(true);
	for (auto & b : mBuffer) Flush(b.first);
}

void THISCLASS::Decide(bool force) {
	// Closed encounters, in the order of their end (all open encounters end later)
	while (true) {
		int next = -1;
		for (int k = 0; k < (int)mEncounters.size(); k++)
			if (mEncounters[k].closed && (next < 0 || mEncounters[k].end < mEncounters[next].end)) next = k;
		if (next < 0) return;
		Encounter & e = mEncounters[next];
		if (! force)
			for (auto & w : e.windowEnd)
				if (mFrame < w.second - 1) return;
		Encounter encounter = e;
		mEncounters.erase(mEncounters.begin() + next);
		Decide(encounter);
	}
}

void THISCLASS::Decide(Encounter & e) {
	const Parameters & p = mParameters;
	const std::vector<int> tracks(e.tracks.begin(), e.tracks.end());
	const int m = (int)tracks.size();
	mEncounterCount++;

	// Samples before the encounter belong to the identities that entered it; samples during the encounter are dropped
	std::vector<std::vector<std::vector<float>>> after(m);
	for (int i = 0; i < m; i++) {
		auto & buffer = mBuffer[tracks[i]];
		std::deque<Sample> rest;
		for (auto & s : buffer) {
			if (s.frame < e.start) AddToModel(Identity(tracks[i]), s.value);
			else if (s.frame > e.end) {
				rest.push_back(s);
				if (s.frame < e.windowEnd[tracks[i]]) after[i].push_back(s.value);
			}
		}
		buffer.swap(rest);
	}

	std::vector<int> identities(m);
	for (int i = 0; i < m; i++) identities[i] = Identity(tracks[i]);
	const int d = mDimension;
	bool decidable = d > 0 && mCount > 1;
	for (int i = 0; i < m && decidable; i++) {
		auto model = mModels.find(identities[i]);
		decidable = (int)after[i].size() >= p.minSamples && model != mModels.end() && model->second.n >= p.minSamples;
	}

	if (decidable) {
		// Normalization by the spread of all samples
		std::vector<double> scale(d);
		for (int k = 0; k < d; k++) {
			double mean = mSum[k] / mCount;
			scale[k] = std::sqrt(std::max(1e-12, mSquares[k] / mCount - mean * mean));
		}

		// Model means, and the pooled covariance of the identities in this encounter (normalized)
		std::vector<std::vector<double>> mean(m, std::vector<double>(d));
		cv::Mat covariance = cv::Mat::zeros(d, d, CV_64F);
		double total = 0;
		for (int i = 0; i < m; i++) {
			const Model & model = mModels[identities[i]];
			for (int a = 0; a < d; a++) mean[i][a] = model.sum[a] / model.n;
			for (int a = 0; a < d; a++)
				for (int b = 0; b < d; b++)
					covariance.at<double>(a, b) += (model.outer[a * d + b] - model.n * mean[i][a] * mean[i][b]) / (scale[a] * scale[b]);
			total += model.n;
		}
		covariance /= std::max(1.0, total - 1);
		covariance += cv::Mat::eye(d, d, CV_64F) * p.regularization;
		cv::Mat inverse;
		cv::invert(covariance, inverse, cv::DECOMP_SVD);

		// Cost of each track (appearance after the encounter) carrying each identity
		std::vector<std::vector<double>> cost(m, std::vector<double>(m));
		for (int i = 0; i < m; i++) {
			std::vector<double> average(d, 0);
			for (auto & v : after[i])
				for (int a = 0; a < d; a++) average[a] += v[a];
			for (int a = 0; a < d; a++) average[a] /= after[i].size();
			for (int k = 0; k < m; k++) {
				cv::Mat diff(d, 1, CV_64F);
				for (int a = 0; a < d; a++) diff.at<double>(a) = (average[a] - mean[k][a]) / scale[a];
				cost[i][k] = cv::Mat(diff.t() * inverse * diff).at<double>(0);
			}
		}

		// Best permutation, with a penalty for each changed identity
		LinearAssignment::tCostMatrix penalized(m * m);
		for (int i = 0; i < m; i++)
			for (int k = 0; k < m; k++) penalized[i * m + k] = cost[i][k] + (k == i ? 0 : p.changePenalty);
		std::vector<int> permutation(m);
		for (int i = 0; i < m; i++) permutation[i] = i;
		for (auto & pair : LinearAssignment::Solve(penalized, m, m)) permutation[pair.first] = pair.second;
		double keep = 0, best = 0;
		bool changed = false;
		for (int i = 0; i < m; i++) {
			keep += cost[i][i];
			best += cost[i][permutation[i]];
			changed = changed || permutation[i] != i;
		}

		if (changed && keep - best > p.margin && best < p.ratio * keep) {
			mChangeCount++;
			for (int i = 0; i < m; i++) {
				mIdentity[tracks[i]] = identities[permutation[i]];
				mCorrections.push_back(Correction{e.end + 1, mFrame, tracks[i], identities[permutation[i]]});
			}
		}
	}

	for (int t : tracks)
		if (! Pending(t)) Flush(t);
}
