#ifndef HEADER_IdentityRecovery
#define HEADER_IdentityRecovery

#include <map>
#include <set>
#include <deque>
#include <vector>
#include <opencv2/core.hpp>

//! Recovers identities that a tracker swapped when animals came close to each other, from their appearance.
/*!
	Trackers that rely on motion swap identities when animals touch or cross. Every swap is permanent, and in long
	videos a few swaps ruin most of the identities. This class watches the tracks and, after each close encounter,
	decides whether the tracks leaving the encounter should carry the identities they had when they entered it, or a
	permutation of them.

	Each identity has an appearance model (mean and covariance of appearance features such as size, length, width and
	intensity) learned from the frames in which its track is alone. When the tracks of an encounter have been apart
	again for a while (the lag), their appearance after the encounter is compared with the models of the identities that
	entered it. The identities are permuted if this explains the appearance much better than keeping them (by a margin,
	a ratio and a penalty for each changed identity). Encounters are decided in chronological order, so the models of
	later encounters are learned with the corrected identities.

	The tracker's track numbers are mapped to identities: Identity() gives the current mapping (for online use, where
	a correction applies from the moment it is decided), and Corrections() the frame from which each correction applies
	(for offline use, where the tracks can be rewritten from the end of the encounter).
	No GUI or SwisTrack core dependencies.
*/
class IdentityRecovery {
public:
	struct Parameters {
		double encounterDistance;	//!< Tracks closer than this are in an encounter (and give no appearance samples).
		int encounterGap;			//!< Encounters of the same tracks separated by at most this many frames are merged.
		int lag;					//!< Number of frames after an encounter whose appearance is used to decide.
		int minSamples;				//!< Minimum number of appearance samples (per track after the encounter, and per identity model).
		double margin;				//!< Minimum reduction of the appearance cost for changing identities.
		double ratio;				//!< Maximum ratio of the new to the old appearance cost for changing identities.
		double changePenalty;		//!< Cost added for each track whose identity is changed.
		double regularization;		//!< Added to the diagonal of the normalized appearance covariance.
		Parameters();
	};

	//! One track in one frame.
	struct Observation {
		int track;
		cv::Point2f position;
		std::vector<float> appearance;	//!< Appearance features of the detection assigned to the track (empty if none).
	};

	//! From this frame on, the track carries this identity.
	struct Correction {
		int frame;		//!< First frame after the encounter.
		int decided;	//!< Frame in which the correction was decided (from which Identity() returns it).
		int track;
		int identity;
	};

	IdentityRecovery();
	void SetParameters(const Parameters & parameters) { mParameters = parameters; }
	const Parameters & GetParameters() const { return mParameters; }
	void Reset();

	//! Adds the tracks of one frame (frames in increasing order) and decides the encounters whose lag has passed.
	void Add(int frame, const std::vector<Observation> & observations);
	//! Decides all remaining encounters with the frames seen so far (at the end of a video).
	void Finish();

	//! Returns the identity currently carried by a track (the track number for tracks without a correction).
	int Identity(int track) const;
	//! Returns all corrections, in the order in which they were decided.
	const std::vector<Correction> & Corrections() const { return mCorrections; }

	int Encounters() const { return mEncounterCount; }		//!< Number of encounters decided so far.
	int Changes() const { return mChangeCount; }			//!< Number of encounters in which identities were changed.

private:
	struct Sample {
		int frame;
		std::vector<float> value;
	};
	struct Model {
		double n;
		std::vector<double> sum;
		std::vector<double> outer;	//!< Sum of outer products (row-major).
	};
	struct Encounter {
		int start, end;
		std::set<int> tracks;
		bool closed;
		std::map<int, int> windowEnd;	//!< First frame after the appearance window of each track.
	};

	Parameters mParameters;
	int mFrame;
	int mDimension;
	std::map<int, int> mIdentity;					//!< Track -> identity.
	std::map<int, std::deque<Sample>> mBuffer;		//!< Track -> samples not yet added to a model.
	std::map<int, Model> mModels;					//!< Identity -> appearance model.
	std::vector<Encounter> mEncounters;			//!< Open, or closed and not yet decided.
	double mCount;									//!< Statistics of all samples (for normalization).
	std::vector<double> mSum, mSquares;
	std::vector<Correction> mCorrections;
	int mEncounterCount, mChangeCount;

	void AddToModel(int identity, const std::vector<float> & value);
	bool Pending(int track) const;
	void Flush(int track);
	void Decide(bool force);
	void Decide(Encounter & encounter);
};

#endif
