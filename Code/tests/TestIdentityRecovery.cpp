// Tests IdentityRecovery: identities swapped during an encounter must be restored from the appearance after it,
// and identities must be kept when the appearance gives no clear evidence.
#include "IdentityRecovery.h"
#include <cstdio>

static int sFailures = 0;
#define CHECK(condition, ...) do { if (! (condition)) { sFailures++; std::printf("FAIL %s:%d: ", __FILE__, __LINE__); std::printf(__VA_ARGS__); std::printf("\n"); } } while (0)

// Animals with a typical appearance (log area, length, width) and a home position; they meet at (200, 0)
struct Animal {
	std::vector<float> appearance;
	cv::Point2f home;
};

// Runs 400 frames in which animals 0 and 1 meet in frames 190-210. If swapTracks, the tracker swaps their tracks
// during the encounter: afterwards, track 0 follows animal 1 and vice versa.
static IdentityRecovery Run(const std::vector<Animal> & animals, bool swapTracks, unsigned seed) {
	cv::RNG rng(seed);
	IdentityRecovery recovery;
	for (int f = 0; f < 400; f++) {
		std::vector<IdentityRecovery::Observation> observations;
		for (int track = 0; track < (int)animals.size(); track++) {
			int animal = (swapTracks && f > 200 && track < 2) ? 1 - track : track;
			IdentityRecovery::Observation o;
			o.track = track;
			o.position = (f >= 190 && f <= 210 && animal < 2) ? cv::Point2f(200.0f + 5 * animal, 0) : animals[animal].home;
			o.position += cv::Point2f((float)rng.gaussian(2), (float)rng.gaussian(2));
			const float noise[3] = {0.1f, 2.0f, 1.0f};
			for (int k = 0; k < 3; k++) o.appearance.push_back(animals[animal].appearance[k] + (float)rng.gaussian(noise[k]));
			observations.push_back(o);
		}
		recovery.Add(f, observations);
	}
	recovery.Finish();
	return recovery;
}

int main() {
	const Animal small{{5.0f, 30, 8}, cv::Point2f(100, 0)}, large{{5.6f, 40, 11}, cv::Point2f(300, 0)}, other{{5.3f, 35, 9}, cv::Point2f(200, 300)};

	// Swapped by the tracker: restored at the end of the encounter, decided when the lag has passed
	IdentityRecovery swapped = Run({small, large, other}, true, 1);
	CHECK(swapped.Encounters() == 1, "%d encounters (expected 1)", swapped.Encounters());
	CHECK(swapped.Changes() == 1, "swap not restored");
	CHECK(swapped.Identity(0) == 1 && swapped.Identity(1) == 0 && swapped.Identity(2) == 2, "identities %d %d %d (expected 1 0 2)", swapped.Identity(0), swapped.Identity(1), swapped.Identity(2));
	for (auto & c : swapped.Corrections()) {
		CHECK(c.frame == 211, "correction from frame %d (expected 211)", c.frame);
		CHECK(c.decided == 211 + swapped.GetParameters().lag - 1, "decided in frame %d", c.decided);
		CHECK(c.track != 2, "uninvolved track corrected");
	}

	// Not swapped: identities kept
	IdentityRecovery kept = Run({small, large, other}, false, 2);
	CHECK(kept.Changes() == 0 && kept.Identity(0) == 0 && kept.Identity(1) == 1, "correct identities changed");

	// Indistinguishable animals: no evidence, identities kept even though the tracker swapped them
	IdentityRecovery similar = Run({small, Animal{small.appearance, large.home}, other}, true, 3);
	CHECK(similar.Changes() == 0, "identities changed without evidence");

	// No appearance at all: nothing happens
	IdentityRecovery recovery;
	for (int f = 0; f < 50; f++)
		recovery.Add(f, {IdentityRecovery::Observation{0, cv::Point2f(0, 0), {}}, IdentityRecovery::Observation{1, cv::Point2f(1, 0), {}}});
	recovery.Finish();
	CHECK(recovery.Changes() == 0 && recovery.Identity(0) == 0 && recovery.Identity(7) == 7, "identities without appearance");

	std::printf("IdentityRecovery: %d failures\n", sFailures);
	return sFailures == 0 ? 0 : 1;
}
