#ifndef HEADER_MultiViewGeometry
#define HEADER_MultiViewGeometry

#include <string>
#include <vector>
#include <opencv2/core.hpp>

//! A calibrated camera (pinhole model with OpenCV lens distortion).
/*!
	World points X map to image points by x = K * distort(R * X + t). The pose (R, t) can be given directly, or
	estimated from at least 4 world/image reference points (e.g. the corners of an arena).

	Calibration files are JSON or YAML (read with cv::FileStorage):

		{
			"K": [[fx, 0, cx], [0, fy, cy], [0, 0, 1]],
			"distortion": [k1, k2, p1, p2, k3, ...],		(optional, OpenCV order)
			"imageScale": 0.5,								(optional: detections come from an image scaled by this factor)
			"rvec": [rx, ry, rz], "tvec": [tx, ty, tz],		(either the pose,
			"references": [{"world": [X, Y, Z], "image": [x, y]}, ...]	 or reference points)
		}

	Reference image points are in the calibration image (not scaled).
*/
class CameraModel {
public:
	cv::Matx33d K;
	std::vector<double> distortion;
	cv::Matx33d R;
	cv::Vec3d t;
	double imageScale;		//!< Size of the detection image relative to the calibration image.

	CameraModel();

	//! Loads a calibration file. Returns false and sets error on failure.
	bool Load(const std::string & filename, std::string & error);

	//! Estimates the pose from world/image correspondences (image points in the calibration image).
	bool SetPoseFromReferences(const std::vector<cv::Point3d> & world, const std::vector<cv::Point2d> & image);

	//! Camera center in world coordinates.
	cv::Point3d Center() const;

	//! Viewing ray of a detection (in the detection image): origin (the camera center) and unit direction.
	void Ray(cv::Point2f detection, cv::Point3d & origin, cv::Vec3d & direction) const;

	//! Projects a world point into the detection image.
	cv::Point2f Project(const cv::Point3d & world) const;
};

//! Matches detections across calibrated views and triangulates them.
/*!
	Views are matched pairwise with an optimal assignment on the distance between viewing rays (closest approach),
	gated by maxRayGap and an optional bounding volume. Further views are added to each point if one of their rays
	passes within maxRayGap. The 3D position is the least-squares intersection of all rays.
*/
class MultiViewTriangulator {
public:
	struct Parameters {
		double maxRayGap;			//!< Max. distance between the rays of matching detections [world units].
		bool useVolume;				//!< Reject points outside [volumeMin, volumeMax].
		cv::Point3d volumeMin;
		cv::Point3d volumeMax;
		double volumeMargin;		//!< Tolerance around the volume [world units].
		Parameters(): maxRayGap(1.0), useVolume(false), volumeMin(), volumeMax(), volumeMargin(1.0) {}
	};

	struct Point {
		cv::Point3d position;
		double residual;			//!< RMS distance between the point and its rays [world units].
		std::vector<int> detection;	//!< Per view: index of the detection, or -1.
		int Views() const;
	};

	Parameters mParameters;

	std::vector<Point> Triangulate(const std::vector<CameraModel> & cameras, const std::vector<std::vector<cv::Point2f>> & detections) const;

	//! Least-squares intersection of rays; residual is the RMS distance of the point to the rays.
	static cv::Point3d Intersect(const std::vector<cv::Point3d> & origins, const std::vector<cv::Vec3d> & directions, double & residual);

	//! Closest approach of two rays: returns the gap, and the midpoint and ray parameters (distances along the rays).
	static double RayGap(const cv::Point3d & o1, const cv::Vec3d & d1, const cv::Point3d & o2, const cv::Vec3d & d2, cv::Point3d & midpoint, double & s1, double & s2);

private:
	bool InVolume(const cv::Point3d & p) const;
};

#endif
