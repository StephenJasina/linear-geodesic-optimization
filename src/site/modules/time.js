/**
 * Fraction of each interval between keyframes that the animation rests on a
 * keyframe, split evenly between the two ends: 0 eases continuously, and 1
 * jumps from one keyframe to the next halfway between them.
 */
let keyframeHold = 0.5;

/**
 * @param {number} hold
 */
export function setKeyframeHold(hold) {
	keyframeHold = Math.min(Math.max(hold, 0.), 1.);
}

/**
 * Reshape a fraction of an interval between keyframes so that it rests at
 * the keyframes for the hold and eases between them with a smoothstep. The
 * result is point-symmetric about 1/2 and has zero speed at the keyframes.
 *
 * @param {number} lambda
 * @returns {number}
 */
export function easeKeyframe(lambda) {
	if (keyframeHold >= 1.) {
		return lambda < 0.5 ? 0. : 1.;
	}
	let x = (lambda - keyframeHold / 2.) / (1. - keyframeHold);
	if (x <= 0.) {
		return 0.;
	}
	if (x >= 1.) {
		return 1.;
	}
	return x * x * (3. - 2. * x);
}

/**
 * Locate a time within a sorted list of times.
 *
 * Returns the index of the last time at or before t, along with how far
 * the animation is towards the next time (0 when t is exactly one of the
 * times). The latter is eased by `easeKeyframe`, so it can be exactly 0 or 1
 * near the keyframes. Times outside the range are clamped to its ends.
 *
 * @param {number} t
 * @param {Array<number>} ts
 * @returns {{index: number, lambda: number}}
 */
export function locateTime(t, ts) {
	if (t <= ts[0]) {
		return { index: 0, lambda: 0. };
	}

	if (t >= ts[ts.length - 1]) {
		return { index: ts.length - 1, lambda: 0. };
	}

	// Binary search so that ts[low] <= t < ts[high]
	let low = 0;
	let high = ts.length - 1;
	while (high - low > 1) {
		let middle = Math.floor((low + high) / 2);
		if (ts[middle] <= t) {
			low = middle;
		} else {
			high = middle;
		}
	}

	return { index: low, lambda: easeKeyframe((t - ts[low]) / (ts[high] - ts[low])) };
}
