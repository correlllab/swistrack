#ifndef HEADER_MultiObjectTracker
#define HEADER_MultiObjectTracker

#include <deque>
#include <map>
#include <set>
#include <vector>
#include <opencv2/core.hpp>

//! Online multi-object tracker for point-like objects (tracking-by-detection).
/*!
	Combines the current best practice of the SORT family of trackers:
	 - a constant-velocity Kalman filter per track (SORT), with frame-gap aware prediction,
	 - optimal (Hungarian) association with Mahalanobis + Euclidean gating,
	 - two-stage association that also uses low-confidence detections to keep tracks alive (ByteTrack),
	 - observation-centric momentum (velocity-direction consistency) in the association cost,
	   observation-centric recovery (second association against the last observation) and
	   observation-centric re-update of the filter after occlusions (OC-SORT),
	 - tentative/confirmed/lost track life cycle,
	 - detections that already carry an identity (e.g. fiducial markers) bypass data association,
	 - an optional "known number of objects" mode that never creates more than N identities and
	   re-identifies lost objects instead (typical for animal experiments with a fixed group size),
	 - an optional apparent-size cue ("2.5D" mode for a single top-down camera): each track filters the
	   logarithm of its apparent size. With a camera above the arena, an object that is closer to the camera
	   (higher up) looks larger, and individuals differ in size, so a size mismatch makes an association less
	   likely. This separates objects that cross at different heights. The filtered size also gives a
	   relative height estimate.

	The tracker works in D dimensions: MultiObjectTracker (D = 2) tracks image positions [px],
	MultiObjectTracker3D (D = 3) tracks world positions, e.g. triangulated from several cameras.

	This class has no GUI or SwisTrack core dependencies, so it can be unit-tested and reused.
*/
template <int D> struct MultiObjectTrackerPoint;

template <> struct MultiObjectTrackerPoint<2> {
	typedef cv::Point2f type;
	static double Get(const type & p, int i) { return i == 0 ? p.x : p.y; }
	static type Make(const double * v) { return type((float)v[0], (float)v[1]); }
};

template <> struct MultiObjectTrackerPoint<3> {
	typedef cv::Point3f type;
	static double Get(const type & p, int i) { return i == 0 ? p.x : (i == 1 ? p.y : p.z); }
	static type Make(const double * v) { return type((float)v[0], (float)v[1], (float)v[2]); }
};

template <int D> class MultiObjectTrackerT {
public:
	typedef typename MultiObjectTrackerPoint<D>::type tPoint;	//!< cv::Point2f or cv::Point3f


	//! Configuration.
	struct Parameters {
		double processNoise;				//!< Standard deviation of the (white) acceleration noise [px/frame^2].
		double measurementNoise;			//!< Standard deviation of the position measurement noise [px].
		double initialVelocityStd;			//!< Standard deviation of the velocity of a new track [px/frame].
		double maxDistance;					//!< Euclidean gate: max. distance between prediction and detection [px].
		bool useMahalanobis;				//!< Gate and score with the Mahalanobis distance of the Kalman innovation (otherwise Euclidean only).
		double mahalanobisGate;				//!< Chi-square (D DOF) gate on the squared Mahalanobis distance (99.9%: 13.8 for 2D, 16.3 for 3D).
		float highScoreThreshold;			//!< Detections with score >= this are "high" (ByteTrack first stage).
		float lowScoreThreshold;			//!< Detections with score < this are ignored; [low, high) are used in the second stage.
		float newTrackScoreThreshold;		//!< Min. score of an unmatched detection to start a new track.
		int minHits;						//!< Number of associated detections before a track is confirmed.
		int maxAge;							//!< Number of frames a track may stay lost before it is deleted.
		double directionWeight;				//!< Weight of the velocity-direction consistency cost (OC-SORT OCM), 0 to disable.
		int directionDeltaFrames;			//!< Time span used to estimate a track's direction from its observations [frames].
		bool observationCentricRecovery;	//!< Second association of remaining tracks against their last observation (OC-SORT OCR).
		bool observationCentricReupdate;	//!< Re-run the filter along a virtual trajectory after an occlusion (OC-SORT ORU).
		bool useDetectionIDs;				//!< Detections with an ID (>= 0) are assigned to the track with that ID.
		int maxTracks;						//!< Max. number of simultaneous tracks (0 = unlimited).
		bool fixedNumberOfObjects;			//!< Known number of objects: only IDs 0..maxTracks-1 are used; newly confirmed tracks inherit the ID of a lost object.
		double reidentificationDistance;	//!< (fixed number of objects) Max. distance for re-identifying a lost track, 0 = unlimited [px].
		double sizeWeight;					//!< Weight of the apparent-size consistency cost, 0 to disable (see class description).
		double sizeNoise;					//!< Relative standard deviation of a size measurement (0.15 = 15%).
		double sizeProcessNoise;			//!< Relative change of the apparent size per frame (standard deviation).

		Parameters();
	};

	//! A detection fed into the tracker.
	struct Detection {
		tPoint position;			//!< Position [px, or world units].
		float score;				//!< Confidence in [0, 1].
		int id;						//!< Known identity (>= 0), or -1.
		float size;					//!< Apparent size (e.g. square root of the area) [px], or 0 if unknown.
		Detection(): position(), score(1.0f), id(-1), size(0.0f) {}
		Detection(tPoint position, float score = 1.0f, int id = -1, float size = 0.0f): position(position), score(score), id(id), size(size) {}
	};

	//! Track life cycle state.
	enum TrackState {
		sTentative,		//!< New track, not yet confirmed.
		sTracked,		//!< Confirmed and associated in the current frame.
		sLost			//!< Confirmed, but not associated in the current frame.
	};

	//! Public view of a track.
	struct TrackInfo {
		int id;
		TrackState state;
		tPoint position;			//!< Filtered position.
		tPoint velocity;			//!< Filtered velocity [per frame].
		tPoint observation;			//!< Last associated detection.
		cv::Matx<double, D, D> positionCovariance;
		float size;					//!< Filtered apparent size [px], or 0 if unknown.
		float relativeHeight;		//!< Height above the lowest level this object was seen at, as a fraction of its distance to the camera (0 if unknown).
		int hits;					//!< Number of associated detections.
		int framesSinceUpdate;		//!< 0 if associated in the current frame.
		int detectionIndex;			//!< Index of the detection associated in the current frame, or -1.
	};

	MultiObjectTrackerT();

	//! Sets the configuration (can be called at any time).
	void SetParameters(const Parameters & parameters);
	//! Returns the configuration.
	const Parameters & GetParameters() const { return mParameters; }

	//! Removes all tracks and restarts ID numbering.
	void Reset();

	//! Moves all tracks with the camera (camera-motion compensation; 2D only, ignored in 3D).
	/*!
		motion maps image coordinates of the previous frame to the current frame (e.g. from CameraMotionEstimator).
		Call it before Update() for the current frame. Positions, velocities, their covariances, the recent
		observations and the apparent sizes (zoom) are transformed.
	*/
	void ApplyCameraMotion(const cv::Matx23d & motion);

	//! Processes the detections of one frame. Frame numbers must increase (gaps are allowed).
	/*!
		Returns, for each detection, the ID of the confirmed track it was associated with, or -1.
	*/
	std::vector<int> Update(int frameNumber, const std::vector<Detection> & detections);

	//! Returns all tracks (tentative, tracked and lost) after the last update.
	std::vector<TrackInfo> GetTracks() const;

	//! Returns the number of frames processed since the last reset.
	int GetFrameCount() const { return mFrameCount; }

private:
	typedef cv::Matx<double, 2 * D, 1> tState;
	typedef cv::Matx<double, 2 * D, 2 * D> tCovariance;
	typedef MultiObjectTrackerPoint<D> P;

	struct Observation {
		int frameNumber;
		tPoint position;
	};

	struct Track {
		int id;
		TrackState state;
		tState x;							//!< [position (D), velocity (D)]
		tCovariance P;
		int lastFrame;						//!< Frame the filter state refers to.
		int hits;
		int framesSinceUpdate;
		int detectionIndex;
		std::deque<Observation> observations;	//!< Recent associated observations (newest last).
		tState xAtLastObservation;			//!< Filter state right after the last update (for re-update).
		tCovariance PAtLastObservation;
		double logSize;						//!< Filtered log of the apparent size (random walk).
		double logSizeVariance;				//!< Variance of logSize, 0 = no size measured yet.
		double minLogSize;					//!< Smallest filtered log size so far (lowest level seen).
	};

	Parameters mParameters;
	std::map<int, Track> mTracks;			//!< Tracks by ID.
	int mNextID;
	int mFrameCount;
	int mLastFrameNumber;

	// Kalman filter
	void Predict(Track & track, int frameNumber) const;
	void Correct(Track & track, tPoint z) const;
	void Initiate(Track & track, tPoint z, int frameNumber) const;
	static tPoint StatePoint(const tState & x, int offset);	//!< Position (offset 0) or velocity (offset D) from a state.
	tCovariance ProcessNoise(double dt) const;
	void CorrectSize(Track & track, float size) const;
	double SizeDistance2(const Track & track, float size) const;	//!< Squared normalized size innovation (0 if unknown).
	static void ResetSize(Track & track);

	// Association
	enum CostMode {
		sCostPrediction,		//!< Distance to the predicted position (gated, with direction term).
		sCostLastObservation	//!< Distance to the last observation (OC-SORT recovery).
	};
	double Cost(const Track & track, const Detection & detection, CostMode mode) const;
	double SizeCost(const Track & track, float size) const;
	bool ReliableSize(const Detection & detection) const;
	void Associate(std::vector<int> & trackIDs, std::vector<int> & detectionIndices, const std::vector<Detection> & detections, CostMode mode, int frameNumber);
	void Assign(Track & track, int detectionIndex, const Detection & detection, int frameNumber);
	int AllocateID();
	bool FixedMode() const;
	void PromoteConfirmedTracks();
	static const int sTemporaryIDBase = 1 << 28;	//!< Temporary IDs of unconfirmed tracks (known number of objects).
	int NumberOfIdentities() const;
};

typedef MultiObjectTrackerT<2> MultiObjectTracker;		//!< Tracks image positions.
typedef MultiObjectTrackerT<3> MultiObjectTracker3D;	//!< Tracks 3D (world) positions.

#endif
