#include "MultiObjectTracker.h"
#define THISCLASS MultiObjectTrackerT<D>

#include <algorithm>
#include <cmath>
#include <limits>
#include "LinearAssignment.h"

static const double sInfinity = std::numeric_limits<double>::infinity();

template <int D>
THISCLASS::Parameters::Parameters():
	processNoise(1.0), measurementNoise(2.0), initialVelocityStd(10.0),
	maxDistance(30.0), useMahalanobis(true), mahalanobisGate(D == 2 ? 13.8 : 16.27),
	highScoreThreshold(0.5f), lowScoreThreshold(0.1f), newTrackScoreThreshold(0.6f),
	minHits(3), maxAge(30),
	directionWeight(0.2), directionDeltaFrames(3),
	observationCentricRecovery(true), observationCentricReupdate(true),
	useDetectionIDs(true), maxTracks(0), fixedNumberOfObjects(false), reidentificationDistance(0),
	sizeWeight(0.0), sizeNoise(0.15), sizeProcessNoise(0.01) {
}

template <int D>
THISCLASS::MultiObjectTrackerT():
	mParameters(), mTracks(), mNextID(0), mFrameCount(0), mLastFrameNumber(0) {
}

template <int D>
void THISCLASS::SetParameters(const Parameters & parameters) {
	mParameters = parameters;
}

template <int D>
void THISCLASS::Reset() {
	mTracks.clear();
	mNextID = 0;
	mFrameCount = 0;
	mLastFrameNumber = 0;
}

template <int D>
void THISCLASS::ApplyCameraMotion(const cv::Matx23d & m) {
	if (D != 2) return;
	// T applies the linear part to position and velocity; the translation moves positions only
	tCovariance T = tCovariance::eye();
	for (int b = 0; b < 2; b++)
		for (int i = 0; i < 2; i++)
			for (int j = 0; j < 2; j++) T(b * D + i, b * D + j) = m(i, j);
	auto moveState = [&](tState & x, tCovariance & P) {
		x = T * x;
		x(0) += m(0, 2);
		x(1) += m(1, 2);
		P = T * P * T.t();
	};
	const double det = m(0, 0) * m(1, 1) - m(0, 1) * m(1, 0);
	const double logScale = det > 0 ? 0.5 * std::log(det) : 0;
	for (auto & entry : mTracks) {
		Track & track = entry.second;
		moveState(track.x, track.P);
		moveState(track.xAtLastObservation, track.PAtLastObservation);
		for (auto & observation : track.observations) {
			const double x = P::Get(observation.position, 0), y = P::Get(observation.position, 1);
			double v[D];
			for (int i = 0; i < D; i++) v[i] = P::Get(observation.position, i);
			v[0] = m(0, 0) * x + m(0, 1) * y + m(0, 2);
			v[1] = m(1, 0) * x + m(1, 1) * y + m(1, 2);
			observation.position = P::Make(v);
		}
		if (track.logSizeVariance > 0) {
			track.logSize += logScale;
			track.minLogSize += logScale;
		}
	}
}

// --- Kalman filter (constant velocity, white acceleration noise) ------------

template <int D>
typename THISCLASS::tCovariance THISCLASS::ProcessNoise(double dt) const {
	const double q = mParameters.processNoise * mParameters.processNoise;
	const double a = dt * dt * dt * dt / 4.0 * q;
	const double b = dt * dt * dt / 2.0 * q;
	const double c = dt * dt * q;
	tCovariance Q = tCovariance::zeros();
	for (int i = 0; i < D; i++) {
		Q(i, i) = a;
		Q(i, i + D) = b;
		Q(i + D, i) = b;
		Q(i + D, i + D) = c;
	}
	return Q;
}

template <int D>
typename THISCLASS::tPoint THISCLASS::StatePoint(const tState & x, int offset) {
	double v[D];
	for (int i = 0; i < D; i++) v[i] = x(offset + i);
	return P::Make(v);
}

template <int D>
void THISCLASS::Initiate(Track & track, tPoint z, int frameNumber) const {
	const double r2 = mParameters.measurementNoise * mParameters.measurementNoise;
	const double v2 = mParameters.initialVelocityStd * mParameters.initialVelocityStd;
	track.x = tState::zeros();
	track.P = tCovariance::zeros();
	for (int i = 0; i < D; i++) {
		track.x(i) = P::Get(z, i);
		track.P(i, i) = r2;
		track.P(i + D, i + D) = v2;
	}
	track.lastFrame = frameNumber;
	track.xAtLastObservation = track.x;
	track.PAtLastObservation = track.P;
	ResetSize(track);
}

// --- Apparent size (log scale, random walk) -----------------------------------

template <int D>
void THISCLASS::ResetSize(Track & track) {
	track.logSize = 0;
	track.logSizeVariance = 0;
	track.minLogSize = sInfinity;
}

template <int D>
void THISCLASS::CorrectSize(Track & track, float size) const {
	if (! (size > 0)) return;
	const double r = mParameters.sizeNoise * mParameters.sizeNoise;
	const double z = std::log((double)size);
	if (track.logSizeVariance <= 0) {
		track.logSize = z;
		track.logSizeVariance = std::max(r, 1e-12);
	} else {
		const double k = track.logSizeVariance / (track.logSizeVariance + r);
		track.logSize += k * (z - track.logSize);
		track.logSizeVariance *= 1 - k;
	}
	track.minLogSize = std::min(track.minLogSize, track.logSize);
}

template <int D>
double THISCLASS::SizeDistance2(const Track & track, float size) const {
	if (! (size > 0) || track.logSizeVariance <= 0) return 0;
	const double d = std::log((double)size) - track.logSize;
	return d * d / (track.logSizeVariance + mParameters.sizeNoise * mParameters.sizeNoise);
}

template <int D>
void THISCLASS::Predict(Track & track, int frameNumber) const {
	const double dt = frameNumber - track.lastFrame;
	if (dt <= 0) return;
	tCovariance F = tCovariance::eye();
	for (int i = 0; i < D; i++) F(i, i + D) = dt;
	track.x = F * track.x;
	track.P = F * track.P * F.t() + ProcessNoise(dt);
	track.lastFrame = frameNumber;
	if (track.logSizeVariance > 0) track.logSizeVariance += dt * mParameters.sizeProcessNoise * mParameters.sizeProcessNoise;
}

template <int D>
void THISCLASS::Correct(Track & track, tPoint z) const {
	const double r2 = mParameters.measurementNoise * mParameters.measurementNoise;
	cv::Matx<double, D, 2 * D> H = cv::Matx<double, D, 2 * D>::zeros();
	cv::Matx<double, D, 1> y;
	for (int i = 0; i < D; i++) {
		H(i, i) = 1;
		y(i) = P::Get(z, i) - track.x(i);
	}
	const cv::Matx<double, D, D> Rm = cv::Matx<double, D, D>::eye() * r2;
	cv::Matx<double, D, D> S = H * track.P * H.t() + Rm;
	cv::Matx<double, 2 * D, D> K = track.P * H.t() * S.inv();
	track.x = track.x + K * y;
	// Joseph form keeps P symmetric positive definite
	tCovariance IKH = tCovariance::eye() - K * H;
	track.P = IKH * track.P * IKH.t() + K * Rm * K.t();
}

// --- Association -------------------------------------------------------------

template <int D>
double THISCLASS::SizeCost(const Track & track, float size) const {
	// Capped at 3 standard deviations: merged or partially visible blobs have unreliable sizes, so a size
	// mismatch makes an association less likely, but never impossible.
	if (mParameters.sizeWeight <= 0) return 0;
	return mParameters.sizeWeight * std::min(SizeDistance2(track, size), 9.0) / 9.0;
}

template <int D>
bool THISCLASS::ReliableSize(const Detection & detection) const {
	// Split or low-confidence detections (e.g. parts of a merged blob) only cover part of the object
	return detection.size > 0 && detection.score >= mParameters.newTrackScoreThreshold;
}

template <int D>
double THISCLASS::Cost(const Track & track, const Detection & detection, CostMode mode) const {
	const Parameters & p = mParameters;

	if (mode == sCostLastObservation) {
		if (track.observations.empty()) return sInfinity;
		double d = cv::norm(detection.position - track.observations.back().position);
		if (d > p.maxDistance) return sInfinity;
		return d * d / (p.maxDistance * p.maxDistance) + (ReliableSize(detection) ? SizeCost(track, detection.size) : 0);
	}

	// Distance to the prediction
	const double r2 = p.measurementNoise * p.measurementNoise;
	cv::Matx<double, D, 1> y;
	double euclidean2 = 0;
	for (int i = 0; i < D; i++) {
		y(i) = P::Get(detection.position, i) - track.x(i);
		euclidean2 += y(i) * y(i);
	}
	if (euclidean2 > p.maxDistance * p.maxDistance) return sInfinity;

	double cost;
	if (p.useMahalanobis) {
		cv::Matx<double, D, D> S;
		for (int i = 0; i < D; i++)
			for (int j = 0; j < D; j++) S(i, j) = track.P(i, j) + (i == j ? r2 : 0);
		double d2 = (y.t() * S.inv() * y)(0, 0);
		if (d2 > p.mahalanobisGate) return sInfinity;
		cost = d2 / p.mahalanobisGate;
	} else {
		cost = euclidean2 / (p.maxDistance * p.maxDistance);
	}

	// Apparent-size consistency (height above the ground and individual size)
	if (ReliableSize(detection)) cost += SizeCost(track, detection.size);

	// Velocity-direction consistency (OC-SORT observation-centric momentum)
	if (p.directionWeight > 0 && track.observations.size() >= 2) {
		const Observation & last = track.observations.back();
		const Observation * previous = &track.observations.front();
		for (auto it = track.observations.rbegin() + 1; it != track.observations.rend(); it++) {
			previous = &*it;
			if (last.frameNumber - it->frameNumber >= p.directionDeltaFrames) break;
		}
		tPoint trackDirection = last.position - previous->position;
		tPoint candidateDirection = detection.position - last.position;
		const double minNorm = 2.0 * p.measurementNoise;	// below this, directions are dominated by noise
		double n1 = cv::norm(trackDirection), n2 = cv::norm(candidateDirection);
		if (n1 > minNorm && n2 > minNorm) {
			double c = trackDirection.dot(candidateDirection) / (n1 * n2);
			c = std::max(-1.0, std::min(1.0, c));
			cost += p.directionWeight * std::acos(c) / CV_PI;
		}
	}

	return cost;
}

template <int D>
void THISCLASS::Associate(std::vector<int> & trackIDs, std::vector<int> & detectionIndices, const std::vector<Detection> & detections, CostMode mode, int frameNumber) {
	if (trackIDs.empty() || detectionIndices.empty()) return;

	const int rows = (int)trackIDs.size(), cols = (int)detectionIndices.size();
	LinearAssignment::tCostMatrix cost((size_t)rows * cols);
	for (int r = 0; r < rows; r++) {
		const Track & track = mTracks[trackIDs[r]];
		for (int c = 0; c < cols; c++)
			cost[(size_t)r * cols + c] = Cost(track, detections[detectionIndices[c]], mode);
	}

	std::vector<int> unassignedRows, unassignedCols;
	auto pairs = LinearAssignment::Solve(cost, rows, cols, sInfinity, unassignedRows, unassignedCols);
	for (auto & pair : pairs) {
		int detectionIndex = detectionIndices[pair.second];
		Assign(mTracks[trackIDs[pair.first]], detectionIndex, detections[detectionIndex], frameNumber);
	}

	std::vector<int> remainingTracks, remainingDetections;
	for (int r : unassignedRows) remainingTracks.push_back(trackIDs[r]);
	for (int c : unassignedCols) remainingDetections.push_back(detectionIndices[c]);
	trackIDs.swap(remainingTracks);
	detectionIndices.swap(remainingDetections);
}

template <int D>
void THISCLASS::Assign(Track & track, int detectionIndex, const Detection & detection, int frameNumber) {
	// Observation-centric re-update (OC-SORT): after missed frames, the filter coasted on its own prediction and
	// accumulated error. Rewind to the state at the last observation, and re-run the filter along a virtual
	// trajectory that linearly interpolates between the last and the new observation.
	const int missedFrames = track.framesSinceUpdate - 1;
	if (mParameters.observationCentricReupdate && missedFrames > 0 && ! track.observations.empty()) {
		const Observation last = track.observations.back();
		const int span = frameNumber - last.frameNumber;
		if (span > 1) {
			track.x = track.xAtLastObservation;
			track.P = track.PAtLastObservation;
			track.lastFrame = last.frameNumber;
			for (int f = last.frameNumber + 1; f < frameNumber; f++) {
				float t = (float)(f - last.frameNumber) / (float)span;
				Predict(track, f);
				Correct(track, last.position + (detection.position - last.position) * t);
			}
			Predict(track, frameNumber);
		}
	}

	Correct(track, detection.position);
	if (ReliableSize(detection)) CorrectSize(track, detection.size);

	track.hits++;
	track.framesSinceUpdate = 0;
	track.detectionIndex = detectionIndex;
	track.observations.push_back(Observation{frameNumber, detection.position});
	while ((int)track.observations.size() > std::max(2, mParameters.directionDeltaFrames + 1))
		track.observations.pop_front();
	track.xAtLastObservation = track.x;
	track.PAtLastObservation = track.P;

	if (track.state == sLost) track.state = sTracked;
	else if (track.state == sTentative && (track.hits >= mParameters.minHits || mFrameCount == 1)) track.state = sTracked;
}

template <int D>
int THISCLASS::NumberOfIdentities() const {
	return (int)mTracks.size();
}

template <int D>
bool THISCLASS::FixedMode() const {
	return mParameters.fixedNumberOfObjects && mParameters.maxTracks > 0;
}

template <int D>
int THISCLASS::AllocateID() {
	// With a known number of objects, new tracks get a temporary ID until they are confirmed
	if (FixedMode()) {
		if (mNextID < sTemporaryIDBase) mNextID = sTemporaryIDBase;
		while (mTracks.find(mNextID) != mTracks.end()) mNextID++;
		return mNextID++;
	}
	while (mTracks.find(mNextID) != mTracks.end()) mNextID++;
	return mNextID++;
}

template <int D>
void THISCLASS::PromoteConfirmedTracks() {
	// Known number of objects: a newly confirmed track (temporary ID) inherits the identity of a lost object,
	// or takes a free identity. If all N objects are being tracked, it is spurious and dropped.
	// Re-identifying only confirmed tracks (instead of single detections) keeps noise from stealing identities.
	const Parameters & p = mParameters;
	std::vector<int> candidates, lostSlots, freeSlots;
	for (auto & entry : mTracks)
		if (entry.first >= sTemporaryIDBase && entry.second.state != sTentative) candidates.push_back(entry.first);
	if (candidates.empty()) return;
	for (int id = 0; id < p.maxTracks; id++) {
		auto it = mTracks.find(id);
		if (it == mTracks.end()) freeSlots.push_back(id);
		else if (it->second.state == sLost) lostSlots.push_back(id);
	}

	// Optimal re-identification: candidates vs. lost objects, by distance from the last observation
	const int rows = (int)candidates.size(), cols = (int)lostSlots.size();
	LinearAssignment::tCostMatrix cost((size_t)rows * cols);
	for (int r = 0; r < rows; r++) {
		const Track & candidate = mTracks[candidates[r]];
		tPoint origin = candidate.observations.front().position;
		for (int c = 0; c < cols; c++) {
			const Track & lost = mTracks[lostSlots[c]];
			tPoint last = lost.observations.empty() ? StatePoint(lost.x, 0) : lost.observations.back().position;
			double d = cv::norm(origin - last);
			double value = d;
			if (p.sizeWeight > 0 && candidate.logSizeVariance > 0 && lost.logSizeVariance > 0) {
				// Individuals differ in size: prefer the lost object with the most similar size
				double ds = candidate.logSize - lost.logSize;
				double d2 = ds * ds / (candidate.logSizeVariance + lost.logSizeVariance + p.sizeNoise * p.sizeNoise);
				value = d / std::max(p.maxDistance, 1.0) + p.sizeWeight * std::min(d2, 9.0) / 9.0;
			}
			cost[(size_t)r * cols + c] = (p.reidentificationDistance > 0 && d > p.reidentificationDistance) ? sInfinity : value;
		}
	}

	// Free identities are used first (objects that were never seen), then lost ones are re-identified
	std::vector<int> unassignedRows, unassignedCols;
	std::vector<std::pair<int, int>> renames;	// (temporary ID, slot)
	size_t nextFree = 0;
	std::vector<int> remaining;
	for (int r = 0; r < rows; r++) {
		if (nextFree < freeSlots.size()) renames.push_back(std::make_pair(candidates[r], freeSlots[nextFree++]));
		else remaining.push_back(r);
	}
	if (! remaining.empty() && cols > 0) {
		LinearAssignment::tCostMatrix subCost;
		for (int r : remaining)
			for (int c = 0; c < cols; c++) subCost.push_back(cost[(size_t)r * cols + c]);
		auto pairs = LinearAssignment::Solve(subCost, (int)remaining.size(), cols, sInfinity, unassignedRows, unassignedCols);
		for (auto & pair : pairs) renames.push_back(std::make_pair(candidates[remaining[pair.first]], lostSlots[pair.second]));
		std::vector<int> stillRemaining;
		for (int r : unassignedRows) stillRemaining.push_back(remaining[r]);
		remaining.swap(stillRemaining);
	}

	for (auto & rename : renames) {
		Track track = mTracks[rename.first];
		mTracks.erase(rename.first);
		track.id = rename.second;
		track.state = sTracked;
		mTracks[rename.second] = track;
	}
	for (int r : remaining) mTracks.erase(candidates[r]);
}

// --- Main update ---------------------------------------------------------------

template <int D>
std::vector<int> THISCLASS::Update(int frameNumber, const std::vector<Detection> & detections) {
	const Parameters & p = mParameters;
	mFrameCount++;
	mLastFrameNumber = frameNumber;

	// Predict all tracks to the current frame
	for (auto & entry : mTracks) {
		Predict(entry.second, frameNumber);
		entry.second.framesSinceUpdate++;
		entry.second.detectionIndex = -1;
	}

	// Detections with a known identity bypass data association
	std::vector<int> high, low;
	for (int i = 0; i < (int)detections.size(); i++) {
		const Detection & detection = detections[i];
		if (p.useDetectionIDs && detection.id >= 0) {
			auto it = mTracks.find(detection.id);
			if (it == mTracks.end()) {
				Track track;
				track.id = detection.id;
				track.state = sTracked;
				track.hits = 0;
				track.framesSinceUpdate = 1;
				track.detectionIndex = -1;
				Initiate(track, detection.position, frameNumber);
				it = mTracks.insert(std::make_pair(detection.id, track)).first;
			}
			if (it->second.detectionIndex < 0) {	// ignore duplicate IDs in the same frame
				Assign(it->second, i, detection, frameNumber);
				it->second.state = sTracked;
			}
		} else if (detection.score >= p.highScoreThreshold) {
			high.push_back(i);
		} else if (detection.score >= p.lowScoreThreshold) {
			low.push_back(i);
		}
	}

	// Candidate tracks: confirmed tracks (tracked or lost) that were not associated by ID
	std::vector<int> confirmed, tentative;
	for (auto & entry : mTracks) {
		if (entry.second.detectionIndex >= 0) continue;
		if (entry.second.state == sTentative) tentative.push_back(entry.first);
		else confirmed.push_back(entry.first);
	}

	// Stage 1 (ByteTrack): confirmed tracks vs. high-confidence detections
	Associate(confirmed, high, detections, sCostPrediction, frameNumber);

	// Stage 2 (ByteTrack): tracks that were tracked in the previous frame vs. low-confidence detections
	std::vector<int> recentlyTracked, others;
	for (int id : confirmed) (mTracks[id].state == sTracked ? recentlyTracked : others).push_back(id);
	Associate(recentlyTracked, low, detections, sCostPrediction, frameNumber);
	confirmed = others;
	confirmed.insert(confirmed.end(), recentlyTracked.begin(), recentlyTracked.end());

	// Stage 3 (OC-SORT recovery): remaining tracks vs. remaining high detections, using the last observation
	if (p.observationCentricRecovery)
		Associate(confirmed, high, detections, sCostLastObservation, frameNumber);

	// Stage 4: tentative tracks vs. remaining high detections
	Associate(tentative, high, detections, sCostPrediction, frameNumber);

	// Unmatched tentative tracks are dropped, unmatched confirmed tracks are lost
	for (int id : tentative) mTracks.erase(id);
	for (int id : confirmed) {
		Track & track = mTracks[id];
		track.state = sLost;
		if (! FixedMode() && track.framesSinceUpdate > p.maxAge) mTracks.erase(id);
	}

	// New tracks from unmatched high-confidence detections (most confident first)
	std::sort(high.begin(), high.end(), [&](int a, int b) { return detections[a].score > detections[b].score; });
	for (int i : high) {
		const Detection & detection = detections[i];
		if (detection.score < p.newTrackScoreThreshold) continue;
		if (! FixedMode() && p.maxTracks > 0 && NumberOfIdentities() >= p.maxTracks) break;
		int id = AllocateID();
		if (id < 0) break;

		Track track;
		track.id = id;
		track.state = sTentative;
		track.hits = 0;
		track.framesSinceUpdate = 1;
		track.detectionIndex = -1;
		Initiate(track, detection.position, frameNumber);
		Track & inserted = mTracks.insert(std::make_pair(id, track)).first->second;
		inserted.hits = 1;
		inserted.framesSinceUpdate = 0;
		inserted.detectionIndex = i;
		inserted.observations.push_back(Observation{frameNumber, detection.position});
		CorrectSize(inserted, detection.size);
		if (p.minHits <= 1 || mFrameCount == 1) inserted.state = sTracked;
	}

	if (FixedMode()) PromoteConfirmedTracks();

	// Result: detection -> confirmed track ID
	std::vector<int> result(detections.size(), -1);
	for (auto & entry : mTracks) {
		const Track & track = entry.second;
		if (track.detectionIndex >= 0 && track.state != sTentative)
			result[track.detectionIndex] = track.id;
	}
	return result;
}

template <int D>
std::vector<typename THISCLASS::TrackInfo> THISCLASS::GetTracks() const {
	std::vector<TrackInfo> result;
	result.reserve(mTracks.size());
	for (auto & entry : mTracks) {
		const Track & track = entry.second;
		TrackInfo info;
		info.id = track.id;
		info.state = track.state;
		info.position = StatePoint(track.x, 0);
		info.velocity = StatePoint(track.x, D);
		info.observation = track.observations.empty() ? info.position : track.observations.back().position;
		for (int i = 0; i < D; i++)
			for (int j = 0; j < D; j++) info.positionCovariance(i, j) = track.P(i, j);
		// Apparent size s ~ 1 / (distance to the camera), so (h - h_lowest) / (D - h_lowest) = 1 - s_lowest / s
		info.size = track.logSizeVariance > 0 ? (float)std::exp(track.logSize) : 0.0f;
		info.relativeHeight = track.logSizeVariance > 0 ? (float)(1.0 - std::exp(track.minLogSize - track.logSize)) : 0.0f;
		info.hits = track.hits;
		info.framesSinceUpdate = track.framesSinceUpdate;
		info.detectionIndex = track.detectionIndex;
		result.push_back(info);
	}
	return result;
}

// The two instantiations used by SwisTrack
template class MultiObjectTrackerT<2>;
template class MultiObjectTrackerT<3>;
