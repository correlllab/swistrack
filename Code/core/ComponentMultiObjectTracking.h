#ifndef HEADER_ComponentMultiObjectTracking
#define HEADER_ComponentMultiObjectTracking

#include <opencv2/core.hpp>
#include "Component.h"
#include "DataStructureParticles.h"
#include "DataStructureTracks.h"
#include "MultiObjectTracker.h"
#include "IdentityRecovery.h"
#include "IdentityClassifier.h"
#include "CameraMotionEstimator.h"

//! Multi-object tracking with a Kalman filter, optimal association, ByteTrack two-stage association and OC-SORT occlusion handling.
class ComponentMultiObjectTracking: public Component {

public:
	//! Constructor.
	ComponentMultiObjectTracking(SwisTrackCore * stc);
	//! Destructor.
	~ComponentMultiObjectTracking();

	// Overwritten Component methods
	void OnStart();
	void OnReloadConfiguration();
	void OnStep();
	void OnStepCleanup();
	void OnStop();

	Component * Create() {
		return new ComponentMultiObjectTracking(mCore);
	}

private:
	MultiObjectTracker mTracker;				//!< The tracker.
	unsigned int mMaxNumberOfPoints;			//!< (configuration) The maximum number of points per track to keep in memory.
	bool mOutputFilteredPositions;				//!< (configuration) Whether trajectories contain filtered positions (instead of raw detections).
	IdentityRecovery mRecovery;					//!< Restores identities swapped during encounters, from the particle appearance.
	bool mRecoverIdentities;					//!< (configuration) Whether identity recovery is enabled.
	bool mCompensateCameraMotion;				//!< (configuration) Whether tracks are moved with the camera.
	CameraMotionEstimator mCameraMotion;		//!< Measures the camera motion between frames.
	IdentityClassifier mClassifier;				//!< Optional network that recognizes the animals (appearance for identity recovery).
	wxString mClassifierPath;					//!< Path of the loaded identity model.

	DataStructureTracks::tTrackMap mTracks;		//!< Confirmed tracks (published to the core).
	DataStructureTracks::tTrackMap mTentativeTracks;	//!< Trajectories of tentative tracks (published once confirmed).
	Display mDisplayOutput;						//!< The Display showing the tracks.
};

#endif
