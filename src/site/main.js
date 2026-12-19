// Three.js
import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";

// Styling
import { getWeightedColor } from "./modules/colors.js";

// Utilities
import { locateTime, setKeyframeHold } from "./modules/time.js";

// Layers
import { addContourShader, getContourSpacing, setContours } from "./modules/layers/contours.js";
import { addHatchingShader, getHatchingScale, setHatching, updateCurvatureFrames } from "./modules/layers/hatching.js";
import { createOLMap, destroyOLMap, updateOLMap, getCanvasOLMap, makeTextureOLMap } from "./modules/layers/map.js";
import { default as drawGrid } from "./modules/layers/grid.js";
import {
	getRouteHops, canonicalizeGeodesic, canonicalizeRoute, blendPolylines
} from "./modules/path_interpolation.js";
import { resetPlaneHeights, setPlaneHeightsWithInterpolation } from "./modules/layers/heights.js";
import { default as drawHeightChanges } from "./modules/layers/height_changes.js";
import { clearHoverArcs, drawHoverArcs } from "./modules/layers/hover_arcs.js";
import { clearHoveringGraph, drawHoveringGraph } from "./modules/layers/hover_graph.js";
import { updateOutageList } from "./modules/layers/outages.js";
import {
	makeSurfaceLines, disposeSurfaceLines, updateSurfaceLines, offsetSurfaceMaterial
} from "./modules/layers/surface_lines.js";

// Colors
const COLOR_BACKGROUND = "#f3f3f3";
const COLOR_PLANE = "#ffffff";
const COLOR_LIGHT_SKY = "#ffffff";
const COLOR_LIGHT_GROUND = "#888888";

// Lights. A white surface lit head-on by a directional light of intensity I
// has brightness I / pi (in linear color), so these are chosen to keep the
// flat plane a light gray and leave headroom for slopes facing the light.
const LIGHT_KEY_INTENSITY = 1.5;
const LIGHT_HEMISPHERE_INTENSITY = 0.5;
// Direction the key light comes from, relative to the camera's azimuth (back
// left of the view) and above the ground plane
const LIGHT_KEY_AZIMUTH = -3. * Math.PI / 4.;
const LIGHT_KEY_ELEVATION = 40. * Math.PI / 180.;

// World map view of a tab without an animation
const MAP_CENTER_DEFAULT = [0.0, 0.0];
const MAP_ZOOM_FACTOR_DEFAULT = 1.6;

let canvasResolution = 1000;

// Size of the plane
let planeSideLength = 20.;

let spacingBetweenPlanes = 0.45;

// Number of points per side of a tab without an animation
const DIVISIONS_DEFAULT = 5;

// Globals tracking the animation state. The slider, and so the time, is
// shared by every tab.
let isPlaying = false;
let timeInitial = null;
let dateTimeInitial = null;
let animationDuration = null;
// Multiplier on the playback speed (1 plays each frame in 2 seconds)
let playbackSpeed = 1.;
// Whether the slider runs from 0 to 1 across each tab's own time range
// (true), or through absolute time (false)
let normalizeTime = false;

// Dataset and frame the outage list currently shows
let outageListDataset = null;
let outageListIndex = null;

// Scene setup
let scene = new THREE.Scene();
scene.background = new THREE.Color(COLOR_BACKGROUND);

// Camera setup
let frustumScale = 2.5 * planeSideLength / Math.max(window.innerWidth, window.innerHeight);
let camera = new THREE.OrthographicCamera(
	-window.innerWidth / 2. * frustumScale, window.innerWidth / 2. * frustumScale,
	window.innerHeight / 2. * frustumScale, -window.innerHeight / 2. * frustumScale,
	1, 1000
);
camera.position.x = -15.;  // North
camera.position.y = 15.;   // Up
camera.position.z = 20;    // East

// Renderer setup
let canvasMain = document.createElement("canvas");
canvasMain.style.zIndex = 50;
let renderer = new THREE.WebGLRenderer({
	canvas: canvasMain,
	preserveDrawingBuffer: true,
	antialias: true,
	// The faint copies of hidden lines use the stencil buffer to blend each
	// pixel once (see modules/layers/surface_lines.js)
	stencil: true,
});
renderer.setSize(window.innerWidth, window.innerHeight);
renderer.setPixelRatio(window.devicePixelRatio);
document.body.appendChild(renderer.domElement);

// Lighting setup
// The key light turns with the camera's azimuth but keeps a fixed elevation
// above the ground, like a hillshade, so slopes facing away from the light
// are darker from every viewing angle. The hemisphere light keeps those
// slopes from going black.
let lightKey = new THREE.DirectionalLight(0xffffff, LIGHT_KEY_INTENSITY);
scene.add(lightKey);
function updateLightKey() {
	let offset = camera.position.clone().sub(controls.target);
	let azimuth = Math.atan2(offset.x, offset.z) + LIGHT_KEY_AZIMUTH;
	lightKey.position.set(
		Math.sin(azimuth) * Math.cos(LIGHT_KEY_ELEVATION),
		Math.sin(LIGHT_KEY_ELEVATION),
		Math.cos(azimuth) * Math.cos(LIGHT_KEY_ELEVATION)
	);
}
let lightHemisphere = new THREE.HemisphereLight(COLOR_LIGHT_SKY, COLOR_LIGHT_GROUND, LIGHT_HEMISPHERE_INTENSITY);
scene.add(lightHemisphere);

// Objects drawn above the planes
const hoverGraphObjects = [];
const hoverArcObjects = [];

// Controls setup
let controls = new OrbitControls(camera, renderer.domElement);
controls.enablePan = true;
controls.panSpeed = 1;
controls.enableRotate = true;
controls.enableZoom = true;
controls.minZoom = 1;
// controls.target = new THREE.Vector3(0., 0., camera.position.z);
// controls.update();

// Interactivity with DOM elements

// let divDropOutput = document.getElementById("div-drop-output");
let divDropOutput = document.body;
divDropOutput.addEventListener("dragover", dragOver, false);
divDropOutput.addEventListener("drop", dropOutput, false);

let rangeAnimation = document.getElementById("range-animation");
/**
 * The slider's value as a number (the slider stores it as a string). This is
 * an absolute time, or a fraction of each tab's time range if the time is
 * normalized.
 */
function getCurrentTime() {
	return parseFloat(rangeAnimation.value);
}
/**
 * The time a tab shows (null if it has no animation).
 */
function getTabTime(options) {
	let dataset = options.dataset;
	if (dataset === null) {
		return null;
	}
	let times = dataset.times;
	if (times.length == 1) {
		return times[0];
	}
	if (normalizeTime) {
		return times[0] + getCurrentTime() * (times[times.length - 1] - times[0]);
	}
	return getCurrentTime();
}
/**
 * The (fractional) frame a tab shows (null if it has no animation).
 */
function getTabNetworkIndex(options) {
	if (options.dataset === null) {
		return null;
	}
	let { index, lambda } = locateTime(getTabTime(options), options.dataset.times);
	return index + lambda;
}
/**
 * The heights, geodesics, and traffic paths a tab shows: the original
 * (unprocessed) surface's if the tab asks for it and its animation has one,
 * and the default surface's otherwise.
 */
function useOriginal(options) {
	return options.useOriginal && options.dataset !== null && options.dataset.heightsOriginal !== null;
}
function getTabHeights(options) {
	return useOriginal(options) ? options.dataset.heightsOriginal : options.dataset.heights;
}
function getTabGeodesics(options) {
	return useOriginal(options) ? options.dataset.geodesicsOriginal : options.dataset.geodesics;
}
function getTabTrafficPaths(options) {
	return useOriginal(options) ? options.dataset.trafficPathsOriginal : options.dataset.trafficPaths;
}
/**
 * The geodesics of frame `frame`, resampled onto their routes' canonical
 * grids (`null` for empty geodesics or degenerate routes).
 */
function getTabGeodesicsCanonical(options, frame) {
	let dataset = options.dataset;
	let cache = useOriginal(options) ? dataset.geodesicsOriginalCanonical : dataset.geodesicsCanonical;
	if (cache[frame] == null) {
		let geodesicsFrame = getTabGeodesics(options)[frame];
		cache[frame] = dataset.routeHops.map((hops, k) =>
			hops === null || k >= geodesicsFrame.length ? null : canonicalizeGeodesic(geodesicsFrame[k], hops)
		);
	}
	return cache[frame];
}
/**
 * Geodesic `k` at the (fractional) frame `networkIndex`, interpolated
 * between the neighboring keyframes and pulled toward its route by the
 * tab's magnetism. Return an empty path if there is nothing to draw.
 */
function getInterpolatedGeodesic(options, k, networkIndex) {
	let dataset = options.dataset;
	let frameLast = dataset.times.length - 1;
	let frame = Math.min(Math.max(Math.floor(networkIndex), 0), frameLast);
	let frameNext = Math.min(frame + 1, frameLast);
	let lambda = Math.min(Math.max(networkIndex - frame, 0.), 1.);

	if (dataset.routeHops[k] === null) {
		// No canonical grid, so fall back to the nearest keyframe
		let geodesicsFrame = getTabGeodesics(options)[Math.round(networkIndex)];
		return k < geodesicsFrame.length ? geodesicsFrame[k] : [];
	}

	let a = getTabGeodesicsCanonical(options, frame)[k];
	let b = getTabGeodesicsCanonical(options, frameNext)[k];
	let path = null;
	if (a !== null && b !== null) {
		path = blendPolylines(a, b, lambda);
	} else {
		// One side is missing, so snap to the nearer keyframe
		path = lambda < 0.5 ? a : b;
	}
	if (path === null) {
		return [];
	}
	return blendPolylines(path, dataset.routesCanonical[k], options.magnetize);
}

/**
 * Label of node `i` (its index if the animation has no labels).
 */
function getNodeLabel(dataset, i) {
	let label = dataset.vertices[i].label;
	return label == null || label === "" ? String(i) : String(label);
}
/**
 * A short form of a node label: clustered nodes have `/`-joined labels, so
 * keep the first part and count the rest, then truncate to `maxLength`.
 */
function shortenLabel(label, maxLength = 10) {
	let parts = label.split("/");
	let suffix = parts.length > 1 ? `+${parts.length - 1}` : "";
	let head = parts[0];
	if (head.length + suffix.length > maxLength) {
		head = head.substring(0, Math.max(maxLength - suffix.length - 1, 1)) + "…";
	}
	return head + suffix;
}
/**
 * Traffic from node `i` to node `j` at the (fractional) frame
 * `networkIndex`, interpolated between keyframes (0 without traffic).
 */
function getTrafficAt(dataset, i, j, networkIndex) {
	if (!dataset.hasValidTraffic) {
		return 0.;
	}
	let frameLast = dataset.times.length - 1;
	let index = Math.min(Math.max(networkIndex, 0), frameLast);
	let indexPrevious = Math.floor(index);
	let indexNext = Math.ceil(index);
	let alpha = index - indexPrevious;
	return alpha * dataset.traffic[indexNext][i][j] + (1 - alpha) * dataset.traffic[indexPrevious][i][j];
}
/**
 * Traffic carried by geodesic `k` at the (fractional) frame `networkIndex`:
 * that of its source-destination pair, plus the reverse direction's if no
 * other geodesic covers it (endpoint geodesics stand for unordered pairs).
 */
function getGeodesicTraffic(dataset, k, networkIndex) {
	let [s, d] = dataset.routeEndpoints[k];
	if (s === d) {
		return 0.;
	}
	let traffic = getTrafficAt(dataset, s, d, networkIndex);
	if (!dataset.routePairs.has(`${d},${s}`)) {
		traffic += getTrafficAt(dataset, d, s, networkIndex);
	}
	return traffic;
}
/**
 * Whether geodesic `k` passes the tab's source and destination filters.
 */
function geodesicMatchesEndpoints(options, k) {
	let [s, d] = options.dataset.routeEndpoints[k];
	let source = options.geodesicSource;
	let destination = options.geodesicDestination;
	let matches = (a, b) => (source === null || source === a) && (destination === null || destination === b);
	return matches(s, d) || (options.geodesicEitherDirection && matches(d, s));
}
/**
 * Indices of the geodesics the tab draws at the (fractional) frame
 * `networkIndex`, after its source/destination, zero-traffic, and top-N
 * filters, ordered by decreasing traffic (by index without traffic). Return
 * null if the animation can't be filtered (it has no geodesic routes).
 */
function getVisibleGeodesics(options, networkIndex) {
	let dataset = options.dataset;
	if (dataset === null || dataset.routeEndpoints === null) {
		return null;
	}
	let candidates = [];
	for (let k = 0; k < dataset.routeEndpoints.length; ++k) {
		if (geodesicMatchesEndpoints(options, k)) {
			candidates.push({ k: k, traffic: getGeodesicTraffic(dataset, k, networkIndex) });
		}
	}
	if (dataset.hasValidTraffic) {
		if (options.geodesicHideZero) {
			candidates = candidates.filter((candidate) => candidate.traffic > 0.);
		}
		// Stable, so ties keep the collation's order
		candidates.sort((a, b) => b.traffic - a.traffic);
		if (options.geodesicTopN !== null) {
			candidates = candidates.slice(0, options.geodesicTopN);
		}
	}
	return candidates;
}

function getCurrentTab() {
	return elementsByTab[indexTabCurrent];
}
function markCanvasesForUpdate() {
	for (let i = 0; i < elementsByTab.length; ++i) {
		elementsByTab[i].canvasNeedsUpdate = true;
	}
}

let checkboxShowHeights = document.getElementById("show-heights");
function setTabHeights(options) {
	if (options.dataset !== null && options.showHeights) {
		setPlaneHeightsWithInterpolation(options.plane, getTabHeights(options), getTabTime(options), options.dataset.times);
	} else {
		resetPlaneHeights(options.plane);
	}
}
function setHeights() {
	for (let i = 0; i < elementsByTab.length; ++i) {
		setTabHeights(elementsByTab[i]);
	}
}
let spanTime = document.getElementById("span-time");
/**
 * Show the current tab's time and its nearest keyframe (counting from 1),
 * which is the one whose graph is drawn.
 */
function updateTimeLabel() {
	let options = getCurrentTab();
	if (options.dataset === null) {
		spanTime.innerText = "";
		return;
	}

	let times = options.dataset.times;
	let n = times.length;
	let timeFirst = times[0];
	let timeLast = times[n - 1];
	// The tab holds its first or last frame outside of its time range
	let time = Math.min(Math.max(getTabTime(options), timeFirst), timeLast);
	// Resolve about a hundredth of the spacing between keyframes
	let digits = 2;
	if (timeLast > timeFirst) {
		digits = 2 - Math.floor(Math.log10((timeLast - timeFirst) / (n - 1)));
		digits = Math.min(Math.max(digits, 0), 10);
	}
	let keyframe = Math.round(getTabNetworkIndex(options)) + 1;
	spanTime.innerText = `Keyframe ${keyframe}/${n}, time ${time.toFixed(digits)}`;
}
/**
 * Refresh the parts of the GUI that follow the current tab's time.
 */
function updateTimeDisplays() {
	updateTimeLabel();
	updateOutages();
	updateTrafficTable();
	updateGeodesicLegend();
}
rangeAnimation.oninput = function() {
	timeInitial = getCurrentTime();
	dateTimeInitial = Date.now() / 1000;
	setHeights();
	markCanvasesForUpdate();
	updateTimeDisplays();
}
checkboxShowHeights.onchange = function() {
	getCurrentTab().showHeights = checkboxShowHeights.checked;
	setTabHeights(getCurrentTab());
	// The lines on the surface follow its heights
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxNormalizeTime = document.getElementById("normalize-time");
checkboxNormalizeTime.onchange = function() {
	// Keep the slider at the same relative position
	let min = parseFloat(rangeAnimation.min);
	let max = parseFloat(rangeAnimation.max);
	let fraction = max > min ? (getCurrentTime() - min) / (max - min) : 0.;
	normalizeTime = checkboxNormalizeTime.checked;
	updateSliderRange(fraction);
	rangeAnimation.dispatchEvent(new Event("input"));
}

let rangeSpeed = document.getElementById("range-speed");
let spanSpeed = document.getElementById("span-speed");
rangeSpeed.oninput = function() {
	// The slider is on a log2 scale
	playbackSpeed = Math.pow(2., parseFloat(rangeSpeed.value));
	spanSpeed.innerText = (playbackSpeed < 1. ? playbackSpeed.toPrecision(2) : String(Math.round(playbackSpeed * 100) / 100)) + "×";
	// Restart the clock from the current time so the animation doesn't jump
	if (isPlaying) {
		timeInitial = getCurrentTime();
		dateTimeInitial = Date.now() / 1000;
	}
}
rangeSpeed.dispatchEvent(new Event("input"));

let rangeKeyframeHold = document.getElementById("range-keyframe-hold");
let spanKeyframeHold = document.getElementById("span-keyframe-hold");
/**
 * Set how long the animation rests on each keyframe (see `easeKeyframe`).
 */
function updateKeyframeHold() {
	let hold = parseFloat(rangeKeyframeHold.value);
	setKeyframeHold(hold);
	spanKeyframeHold.innerText = `${Math.round(hold * 100)}%`;
}
rangeKeyframeHold.oninput = function() {
	updateKeyframeHold();
	// Redraw the current time with the new easing
	rangeAnimation.dispatchEvent(new Event("input"));
}
// The browser may restore the slider's value on reload
updateKeyframeHold();

let spanShowOriginal = document.getElementById("span-show-original");
let checkboxShowOriginal = document.getElementById("show-original");
checkboxShowOriginal.onchange = function() {
	getCurrentTab().useOriginal = checkboxShowOriginal.checked;
	setTabHeights(getCurrentTab());
	updateHatching(getCurrentTab());
	getCurrentTab().canvasNeedsUpdate = true;
	drawWeightArcs();
}

let checkboxShowCurvatureChanges = document.getElementById("show-curvature-changes");
checkboxShowCurvatureChanges.onchange = function() {
	getCurrentTab().showCurvatureChanges = checkboxShowCurvatureChanges.checked;
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxShowMap = document.getElementById("show-map");
checkboxShowMap.onchange = function() {
	getCurrentTab().showMap = checkboxShowMap.checked;
	setCanvasResolution(getCurrentTab());
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxShowGraph = document.getElementById("show-graph");
checkboxShowGraph.onchange = function() {
	getCurrentTab().showGraph = checkboxShowGraph.checked;
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxShowOutages = document.getElementById("show-outages");
let divOutages = document.getElementById("div-outages");
let ulOutages = document.getElementById("ul-outages");
if (checkboxShowOutages.checked) {
	divOutages.style.display = "block";
} else {
	divOutages.style.display = "none";
}
checkboxShowOutages.onchange = function() {
	// TODO: show the div if _any_ of the tabs have this selected
	if (checkboxShowOutages.checked) {
		divOutages.style.display = "block";
	} else {
		divOutages.style.display = "none";
	}

	getCurrentTab().showOutages = checkboxShowOutages.checked;
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxShowHoveringGraph = document.getElementById("show-hover-graph");
/**
 * Draw (or clear) the hovering graph of the current tab's animation.
 */
function drawHoverGraph() {
	let options = getCurrentTab();
	if (checkboxShowHoveringGraph.checked && options.dataset !== null) {
		drawHoveringGraph(
			scene, hoverGraphObjects, options.dataset.vertices,
			options.dataset.edges[Math.round(getTabNetworkIndex(options))], planeSideLength
		);
	} else {
		clearHoveringGraph(scene, hoverGraphObjects);
	}
}
checkboxShowHoveringGraph.onchange = function() {
	drawHoverGraph();
	getCurrentTab().showHoveringGraph = checkboxShowHoveringGraph.checked;
}

let checkboxShowWeightArcs = document.getElementById("show-weight-arcs");
/**
 * Draw (or clear) the weight arcs of the current tab's animation.
 */
function drawWeightArcs() {
	let options = getCurrentTab();
	if (checkboxShowWeightArcs.checked && options.dataset !== null) {
		drawHoverArcs(
			scene, hoverArcObjects, options.dataset.vertices, options.dataset.edges,
			getTabTime(options), options.dataset.times, getTabHeights(options), planeSideLength
		);
	} else {
		clearHoverArcs(scene, hoverArcObjects);
	}
}
checkboxShowWeightArcs.onchange = function() {
	drawWeightArcs();
	getCurrentTab().showWeightArcs = checkboxShowWeightArcs.checked;
}

let checkboxShowGeodesics = document.getElementById("show-geodesics");
checkboxShowGeodesics.onchange = function() {
	getCurrentTab().showGeodesics = checkboxShowGeodesics.checked;
	getCurrentTab().canvasNeedsUpdate = true;
	syncGeodesicFilterControls();
}

// Filtering the geodesics by source, destination, and traffic. The filter is
// per tab; these controls show the current tab's.
let divGeodesicFilter = document.getElementById("div-geodesic-filter");
let selectGeodesicSource = document.getElementById("geodesic-source");
let selectGeodesicDestination = document.getElementById("geodesic-destination");
let checkboxGeodesicEitherDirection = document.getElementById("geodesic-either-direction");
let rangeGeodesicTopN = document.getElementById("geodesic-top-n");
let spanGeodesicTopN = document.getElementById("span-geodesic-top-n");
let checkboxGeodesicHideZero = document.getElementById("geodesic-hide-zero");
let divGeodesicLegend = document.getElementById("div-geodesic-legend");
// Dataset the source and destination menus were built for
let geodesicFilterDataset = null;
// Indices of the geodesics highlighted by hovering over the legend
let geodesicHover = new Set();
// What the legend shows, to rebuild it only when that changes
let geodesicLegendKey = null;
let geodesicLegendTrafficSpans = [];

/**
 * Reset a tab's geodesic filter (for a newly loaded animation).
 */
function resetGeodesicFilter(options) {
	options.geodesicSource = null;
	options.geodesicDestination = null;
	options.geodesicTopN = null;
}
function buildGeodesicFilterMenus(dataset) {
	if (dataset === geodesicFilterDataset) {
		return;
	}
	geodesicFilterDataset = dataset;
	for (let select of [selectGeodesicSource, selectGeodesicDestination]) {
		select.replaceChildren();
		let optionAny = document.createElement("option");
		optionAny.value = "";
		optionAny.text = "Any";
		select.appendChild(optionAny);
		if (dataset === null) {
			continue;
		}
		let order = dataset.vertices.map((_, i) => i);
		order.sort((a, b) => getNodeLabel(dataset, a).localeCompare(getNodeLabel(dataset, b)));
		for (let i of order) {
			let option = document.createElement("option");
			option.value = String(i);
			option.text = shortenLabel(getNodeLabel(dataset, i), 24);
			option.title = getNodeLabel(dataset, i);
			select.appendChild(option);
		}
	}
}
/**
 * Show the current tab's geodesic filter in the controls.
 */
function syncGeodesicFilterControls() {
	let options = getCurrentTab();
	let dataset = options.dataset;
	let canFilter = dataset !== null && dataset.routeEndpoints !== null;
	divGeodesicFilter.style.display = canFilter && options.showGeodesics ? "block" : "none";
	buildGeodesicFilterMenus(dataset);
	if (canFilter) {
		selectGeodesicSource.value = options.geodesicSource === null ? "" : String(options.geodesicSource);
		selectGeodesicDestination.value = options.geodesicDestination === null ? "" : String(options.geodesicDestination);
		checkboxGeodesicEitherDirection.checked = options.geodesicEitherDirection;
		checkboxGeodesicHideZero.checked = options.geodesicHideZero;
		checkboxGeodesicHideZero.disabled = !dataset.hasValidTraffic;
		let count = dataset.routeEndpoints.length;
		rangeGeodesicTopN.max = String(Math.max(count, 1));
		rangeGeodesicTopN.value = String(options.geodesicTopN === null ? count : options.geodesicTopN);
		rangeGeodesicTopN.disabled = !dataset.hasValidTraffic;
		spanGeodesicTopN.innerText = options.geodesicTopN === null ? `all ${count}` : `${options.geodesicTopN} / ${count}`;
	}
	updateGeodesicLegend();
}
function onGeodesicFilterChange() {
	getCurrentTab().canvasNeedsUpdate = true;
	syncGeodesicFilterControls();
	updateTrafficTable();
}
selectGeodesicSource.onchange = function() {
	let value = selectGeodesicSource.value;
	getCurrentTab().geodesicSource = value === "" ? null : Number(value);
	onGeodesicFilterChange();
}
selectGeodesicDestination.onchange = function() {
	let value = selectGeodesicDestination.value;
	getCurrentTab().geodesicDestination = value === "" ? null : Number(value);
	onGeodesicFilterChange();
}
checkboxGeodesicEitherDirection.onchange = function() {
	getCurrentTab().geodesicEitherDirection = checkboxGeodesicEitherDirection.checked;
	onGeodesicFilterChange();
}
checkboxGeodesicHideZero.onchange = function() {
	getCurrentTab().geodesicHideZero = checkboxGeodesicHideZero.checked;
	onGeodesicFilterChange();
}
rangeGeodesicTopN.oninput = function() {
	let value = Number(rangeGeodesicTopN.value);
	getCurrentTab().geodesicTopN = value >= Number(rangeGeodesicTopN.max) ? null : value;
	onGeodesicFilterChange();
}
/**
 * Toggle the current tab's source and/or destination filter (from a click
 * on the traffic matrix; null leaves that end unchanged), and show the
 * geodesics.
 */
function toggleGeodesicEndpoints(source, destination) {
	let options = getCurrentTab();
	if (source !== null && destination !== null) {
		let same = options.geodesicSource === source && options.geodesicDestination === destination;
		options.geodesicSource = same ? null : source;
		options.geodesicDestination = same ? null : destination;
	} else if (source !== null) {
		options.geodesicSource = options.geodesicSource === source ? null : source;
	} else if (destination !== null) {
		options.geodesicDestination = options.geodesicDestination === destination ? null : destination;
	}
	if (!checkboxShowGeodesics.checked) {
		checkboxShowGeodesics.checked = true;
		checkboxShowGeodesics.dispatchEvent(new Event("change"));
	}
	onGeodesicFilterChange();
}

function formatTraffic(value) {
	if (value === 0.) {
		return "0";
	}
	let magnitude = Math.abs(value);
	if (magnitude >= 1e5 || magnitude < 1e-2) {
		return value.toExponential(2);
	}
	return String(Number(value.toPrecision(3)));
}
function colorToCSS(color) {
	if (Array.isArray(color)) {
		return `rgb(${color[0]}, ${color[1]}, ${color[2]})`;
	}
	return color == null ? "#000000" : String(color);
}
/**
 * List the current tab's visible geodesics (color, endpoints, traffic). The
 * list is rebuilt only when the set or its order changes; otherwise only
 * the traffic numbers are updated.
 */
function updateGeodesicLegend() {
	let options = getCurrentTab();
	let dataset = options.dataset;
	let networkIndex = getTabNetworkIndex(options);
	let visible = options.showGeodesics ? getVisibleGeodesics(options, networkIndex) : null;
	if (visible === null) {
		if (geodesicLegendKey !== null) {
			divGeodesicLegend.replaceChildren();
			geodesicLegendKey = null;
			geodesicLegendTrafficSpans = [];
		}
		if (geodesicHover.size != 0) {
			geodesicHover.clear();
			markCanvasesForUpdate();
		}
		return;
	}

	let key = visible.map((candidate) => candidate.k).join(",");
	if (key !== geodesicLegendKey || divGeodesicLegend.dataset.owner !== String(options.buttonTab.id)) {
		geodesicLegendKey = key;
		divGeodesicLegend.dataset.owner = String(options.buttonTab.id);
		divGeodesicLegend.replaceChildren();
		geodesicLegendTrafficSpans = [];
		// Rows under the pointer may be gone
		if (geodesicHover.size != 0) {
			geodesicHover.clear();
			markCanvasesForUpdate();
		}

		let header = document.createElement("div");
		header.className = "legend-header";
		header.innerText = visible.length == 0
			? "No geodesics match"
			: `${visible.length} geodesic${visible.length == 1 ? "" : "s"} shown${dataset.hasValidTraffic ? " (traffic)" : ""}`;
		divGeodesicLegend.appendChild(header);

		let colors = dataset.edgeColors[0];
		for (let { k } of visible) {
			let [s, d] = dataset.routeEndpoints[k];
			let row = document.createElement("div");
			row.className = "legend-row";
			let swatch = document.createElement("span");
			swatch.className = "legend-swatch";
			swatch.style.backgroundColor = colorToCSS(colors == null ? null : colors[k]);
			let text = document.createElement("span");
			text.className = "legend-text";
			let arrow = dataset.routePairs.has(`${d},${s}`) ? "->" : "<->";
			text.innerText = `${shortenLabel(getNodeLabel(dataset, s))} ${arrow} ${shortenLabel(getNodeLabel(dataset, d))}`;
			row.title = `${getNodeLabel(dataset, s)} ${arrow} ${getNodeLabel(dataset, d)}`;
			let traffic = document.createElement("span");
			traffic.className = "legend-traffic";
			row.append(swatch, text, traffic);
			row.addEventListener("mouseenter", function() {
				geodesicHover.add(k);
				markCanvasesForUpdate();
			});
			row.addEventListener("mouseleave", function() {
				geodesicHover.delete(k);
				markCanvasesForUpdate();
			});
			divGeodesicLegend.appendChild(row);
			geodesicLegendTrafficSpans.push(traffic);
		}
	}
	if (dataset.hasValidTraffic) {
		visible.forEach((candidate, index) => {
			geodesicLegendTrafficSpans[index].innerText = formatTraffic(candidate.traffic);
		});
	}
}

let rangeMagnetize = document.getElementById("range-magnetize");
rangeMagnetize.oninput = function() {
	getCurrentTab().magnetize = parseFloat(rangeMagnetize.value);
	getCurrentTab().canvasNeedsUpdate = true;
}

let checkboxShowGrid = document.getElementById("show-grid");
checkboxShowGrid.onchange = function() {
	getCurrentTab().showGrid = checkboxShowGrid.checked;
	getCurrentTab().canvasNeedsUpdate = true;
}

// Height difference between adjacent contour lines (0 if the surfaces are
// flat). This is shared by every tab so that the same line density means
// the same height everywhere.
let contourSpacing = 0.;
function updateContours(options) {
	setContours(options.plane, options.showContours, contourSpacing);
}
let checkboxShowContours = document.getElementById("show-contours");
checkboxShowContours.onchange = function() {
	getCurrentTab().showContours = checkboxShowContours.checked;
	updateContours(getCurrentTab());
}

// Approximate number of hatch lines across the plane
const HATCHING_COUNT = 60;
// Anisotropy at which hatch lines are fully opaque (0 if the surfaces are
// flat), for the postprocessed and original heights. Each is shared by every
// tab. They are kept separate because postprocessing can change the
// curvature scale by an order of magnitude, which would otherwise wash out
// the less curved surfaces.
let hatchingScale = 0.;
let hatchingScaleOriginal = 0.;
function updateHatching(options) {
	let scale = useOriginal(options) ? hatchingScaleOriginal : hatchingScale;
	setHatching(options.plane, options.showHatching, options.hatchingMode, planeSideLength / HATCHING_COUNT, scale);
}
let checkboxShowHatching = document.getElementById("show-hatching");
let selectHatchingMode = document.getElementById("hatching-mode");
checkboxShowHatching.onchange = function() {
	getCurrentTab().showHatching = checkboxShowHatching.checked;
	selectHatchingMode.disabled = !checkboxShowHatching.checked;
	updateHatching(getCurrentTab());
}
selectHatchingMode.onchange = function() {
	getCurrentTab().hatchingMode = selectHatchingMode.value;
	updateHatching(getCurrentTab());
}

let checkboxShowTrafficMatrix = document.getElementById("show-traffic-matrix");
let labelShowTrafficMatrix = document.querySelector('label[for="show-traffic-matrix"]');
function updateTrafficMatrixVisibility() {
	let dataset = getCurrentTab().dataset;
	let hasTraffic = dataset !== null && dataset.hasValidTraffic;
	checkboxShowTrafficMatrix.style.display = hasTraffic ? "inline" : "none";
	labelShowTrafficMatrix.style.display = hasTraffic ? "inline-block" : "none";
	divTraffic.style.display = hasTraffic && checkboxShowTrafficMatrix.checked ? "grid" : "none";
}
checkboxShowTrafficMatrix.onchange = updateTrafficMatrixVisibility;

let buttonHelp = document.getElementById("button-help");
buttonHelp.onclick = helpClick;

let divAnimationControls = document.getElementById("div-animation-controls");
let buttonPlay = document.getElementById("button-play");
function stopPlaying() {
	isPlaying = false;
	timeInitial = null;
	dateTimeInitial = null;
	buttonPlay.innerText = "Play";
}
buttonPlay.onclick = function() {
	if (!isPlaying && !isAnimated()) {
		return;
	}

	if (isPlaying) {
		stopPlaying();
	} else {
		buttonPlay.innerText = "Pause";
		timeInitial = getCurrentTime();
		dateTimeInitial = Date.now() / 1000;
		isPlaying = true;
	}
}

/**
 * Move the slider to the current tab's previous (`direction` -1) or next
 * (`direction` 1) keyframe, pausing playback. If the current tab has no
 * animation, use the first tab that does.
 */
function jumpToKeyframe(direction) {
	let options = getCurrentTab();
	if (options.dataset === null || options.dataset.times.length <= 1) {
		options = elementsByTab.find((o) => o.dataset !== null && o.dataset.times.length > 1);
		if (options === undefined) {
			return;
		}
	}
	stopPlaying();

	let times = options.dataset.times;
	let timeFirst = times[0];
	let timeLast = times[times.length - 1];
	let scale = normalizeTime ? timeLast - timeFirst : 1.;
	// The slider snaps to its step, so a keyframe it landed on may be off by
	// up to half a step
	let tolerance = parseFloat(rangeAnimation.step) * scale;
	let time = getTabTime(options);
	let target = null;
	if (direction < 0) {
		target = times.findLast((t) => t < time - tolerance);
		target = target === undefined ? timeFirst : target;
	} else {
		target = times.find((t) => t > time + tolerance);
		target = target === undefined ? timeLast : target;
	}

	rangeAnimation.value = normalizeTime ? (target - timeFirst) / (timeLast - timeFirst) : target;
	rangeAnimation.dispatchEvent(new Event("input"));
}
document.getElementById("button-keyframe-previous").onclick = () => jumpToKeyframe(-1);
document.getElementById("button-keyframe-next").onclick = () => jumpToKeyframe(1);

/**
 * The distinct animations shown by the tabs.
 */
function getDatasets() {
	let datasets = [];
	for (let options of elementsByTab) {
		if (options.dataset !== null && !datasets.includes(options.dataset)) {
			datasets.push(options.dataset);
		}
	}
	return datasets;
}
/**
 * Whether any tab's animation has more than one frame.
 */
function isAnimated() {
	return getDatasets().some((dataset) => dataset.times.length > 1);
}
/**
 * Set the slider's range to cover every tab's animation: [0, 1] if the time
 * is normalized, and the union of the time ranges otherwise. If `fraction`
 * is given, move the slider that far along the new range; otherwise the
 * slider keeps its value (clamped to the range).
 */
function updateSliderRange(fraction = null) {
	let datasets = getDatasets();
	let frames = Math.max(0, ...datasets.map((dataset) => dataset.times.length));
	if (frames <= 1) {
		stopPlaying();
		divAnimationControls.style.display = "none";
		return;
	}
	divAnimationControls.style.display = "block";
	animationDuration = (frames - 1) * 2.;

	let min = 0.;
	let max = 1.;
	if (!normalizeTime) {
		min = Math.min(...datasets.map((dataset) => dataset.times[0]));
		max = Math.max(...datasets.map((dataset) => dataset.times[dataset.times.length - 1]));
		if (!(max > min)) {
			max = min + 1.;
		}
	}
	rangeAnimation.min = min;
	rangeAnimation.max = max;
	rangeAnimation.step = (max - min) / Math.max(frames * 24, 100);
	if (fraction !== null) {
		rangeAnimation.value = min + fraction * (max - min);
	}

	if (isPlaying) {
		timeInitial = getCurrentTime();
		dateTimeInitial = Date.now() / 1000;
	}
}

// Datasets the shared scales and slider range were last computed from
let datasetsInUse = [];
/**
 * Recompute what depends on the whole set of animations shown (the contour
 * spacing, the hatching scales, and the slider range) if that set changed.
 * If `resetSlider`, move the slider back to the start.
 */
function updateSharedState(resetSlider = false) {
	let datasets = getDatasets();
	let unchanged = datasets.length == datasetsInUse.length
		&& datasets.every((dataset) => datasetsInUse.includes(dataset));
	if (!unchanged) {
		datasetsInUse = datasets;
		contourSpacing = getContourSpacing(
			datasets.flatMap((dataset) => [dataset.heights, dataset.heightsOriginal]), planeSideLength
		);
		hatchingScale = getHatchingScale(datasets.map((dataset) => dataset.heights), planeSideLength);
		hatchingScaleOriginal = getHatchingScale(datasets.map((dataset) => dataset.heightsOriginal), planeSideLength);
		for (let i = 0; i < elementsByTab.length; ++i) {
			updateContours(elementsByTab[i]);
			updateHatching(elementsByTab[i]);
		}
	}
	if (!unchanged || resetSlider) {
		updateSliderRange(resetSlider ? 0. : null);
	}
}

let divTabs = document.getElementById("div-tabs");
let elementsByTab = [];
let indexTabCurrent = 0;
/**
 * Refresh the parts of the GUI that show the current tab's animation.
 */
function updateCurrentTabControls() {
	let dataset = getCurrentTab().dataset;
	spanShowOriginal.style.display = dataset !== null && dataset.heightsOriginal !== null ? "inline" : "none";
	rangeMagnetize.disabled = dataset === null || dataset.routeHops === null;
	buildTrafficTable(dataset);
	updateTrafficMatrixVisibility();
	syncGeodesicFilterControls();
	updateTimeDisplays();
}
function swapToTab(event) {
	// TODO: Make this safer against spamming click
	let buttonClicked = event.currentTarget;
	let indexNew = Number(buttonClicked.id.substring(11));

	// Reset the style of the previous button
	let buttonPrevious = getCurrentTab().buttonTab;
	let indexPrevious = Number(buttonPrevious.id.substring(11));
	while (buttonPrevious.hasChildNodes()) {
		buttonPrevious.removeChild(buttonPrevious.lastChild);
	}
	buttonPrevious.appendChild(document.createTextNode(String(indexPrevious + 1)));

	// Determine the current tab index
	for (let indexTab = 0; indexTab < elementsByTab.length; ++indexTab) {
		if (buttonClicked.id == elementsByTab[indexTab].buttonTab.id) {
			indexTabCurrent = indexTab;
			break;
		}
	}

	// Update the style of the next button
	let buttonNew = getCurrentTab().buttonTab;
	while (buttonNew.hasChildNodes()) {
		buttonNew.removeChild(buttonNew.lastChild);
	}
	let bNode = document.createElement("b");
	let emNode = document.createElement("em");
	bNode.appendChild(document.createTextNode(String(indexNew + 1)));
	emNode.appendChild(bNode);
	buttonNew.appendChild(emNode);

	updateCurrentTabControls();

	// Load the state of the checkboxes
	// TODO: Is this the best way to do this, or should separate copies
	// of each DOM element be stored per-tab?
	let options = getCurrentTab();
	checkboxShowHeights.checked = options.showHeights;
	checkboxShowHeights.dispatchEvent(new Event("change"));
	checkboxShowOriginal.checked = options.useOriginal;
	checkboxShowOriginal.dispatchEvent(new Event("change"));
	checkboxShowCurvatureChanges.checked = options.showCurvatureChanges;
	checkboxShowCurvatureChanges.dispatchEvent(new Event("change"));
	checkboxShowMap.checked = options.showMap;
	checkboxShowMap.dispatchEvent(new Event("change"));
	checkboxShowGraph.checked = options.showGraph;
	checkboxShowGraph.dispatchEvent(new Event("change"));
	checkboxShowOutages.checked = options.showOutages;
	checkboxShowOutages.dispatchEvent(new Event("change"));
	checkboxShowHoveringGraph.checked = options.showHoveringGraph;
	checkboxShowHoveringGraph.dispatchEvent(new Event("change"));
	checkboxShowWeightArcs.checked = options.showWeightArcs;
	checkboxShowWeightArcs.dispatchEvent(new Event("change"));
	checkboxShowGeodesics.checked = options.showGeodesics;
	checkboxShowGeodesics.dispatchEvent(new Event("change"));
	rangeMagnetize.value = options.magnetize;
	rangeMagnetize.dispatchEvent(new Event("input"));
	checkboxShowGrid.checked = options.showGrid;
	checkboxShowGrid.dispatchEvent(new Event("change"));
	checkboxShowContours.checked = options.showContours;
	checkboxShowContours.dispatchEvent(new Event("change"));
	selectHatchingMode.value = options.hatchingMode;
	selectHatchingMode.dispatchEvent(new Event("change"));
	checkboxShowHatching.checked = options.showHatching;
	checkboxShowHatching.dispatchEvent(new Event("change"));
}
let buttonAddTab = document.getElementById("button-add-tab");
let buttonRemoveTab = document.getElementById("button-remove-tab");
/**
 * Add a tab showing `dataset`, by default the current tab's animation.
 */
function addTab(dataset = undefined) {
	if (dataset === undefined) {
		dataset = elementsByTab.length == 0 ? null : getCurrentTab().dataset;
	}

	buttonRemoveTab.style.display = "inline-block";

	let indexNew = 0;
	if (elementsByTab.length != 0) {
		indexNew = Number(elementsByTab[elementsByTab.length - 1].buttonTab.id.substring(11)) + 1;
	}
	let buttonNew = document.createElement("button");
	buttonNew.type = "button";
	buttonNew.id = "button-tab-" + String(indexNew);
	buttonNew.classList.add("button-tab");
	buttonNew.appendChild(document.createTextNode(String(indexNew + 1)));
	buttonNew.onclick = swapToTab;
	divTabs.insertBefore(buttonNew, buttonAddTab);

	let plane = makePlane(dataset === null ? DIVISIONS_DEFAULT : dataset.divisions);
	scene.add(plane);

	let contextBlank = document.createElement("canvas").getContext("2d");
	contextBlank.canvas.width = canvasResolution;
	contextBlank.canvas.height = canvasResolution;
	contextBlank.fillStyle = COLOR_PLANE;
	contextBlank.fillRect(0, 0, contextBlank.canvas.width, contextBlank.canvas.height);
	let textureBlank = makeTextureBlank(contextBlank);
	plane.material.map = textureBlank;

	// Edges, geodesics, and vertices lying on the surface
	let surfaceLines = makeSurfaceLines();
	plane.add(surfaceLines);

	let olMap = createOLMap(canvasResolution, getMapCenter(dataset), getMapZoomFactor(dataset));

	let options = {
		// The animation this tab shows (null if none has been loaded)
		"dataset": dataset,

		"plane": plane,
		"surfaceLines": surfaceLines,
		"contextBlank": contextBlank,
		"textureBlank": textureBlank,
		"contextMap": null,
		"textureMap": null,
		"olMap": olMap,

		// Current side lengths of the two canvases, in pixels
		"resolutionBlank": canvasResolution,
		"resolutionMap": canvasResolution,

		"buttonTab": buttonNew,

		"showHeights": true,
		"useOriginal": false,
		"showCurvatureChanges": false,
		"showMap": false,
		"showGraph": true,
		"showOutages": false,
		"showHoveringGraph": false,
		"showWeightArcs": false,
		"showGeodesics": false,
		// Geodesic filter: node indices of the source and destination (null
		// for any), whether a geodesic may match in reverse, how many of the
		// highest-traffic geodesics to show (null for all), and whether to
		// hide geodesics without traffic
		"geodesicSource": null,
		"geodesicDestination": null,
		"geodesicEitherDirection": true,
		"geodesicTopN": null,
		"geodesicHideZero": false,
		"magnetize": 0.,
		"showGrid": false,
		"showContours": false,
		"showHatching": false,
		"hatchingMode": "both",

		"canvasNeedsUpdate": true,
	};
	elementsByTab.push(options);

	olMap.once("postrender", function(event) {
		options.contextMap = getCanvasOLMap(olMap).getContext("2d");
		options.textureMap = makeTextureOLMap(olMap, renderer.capabilities.getMaxAnisotropy());
	});
	// Update the map texture whenever the map changes
	olMap.on("postrender", function(event) {
		options.canvasNeedsUpdate = true;
	});

	setPlaneCenters(true);
	updateContours(options);
	updateHatching(options);
	setTabHeights(options);
	updateSharedState();

	buttonNew.dispatchEvent(new Event("click"));
}
buttonAddTab.onclick = () => addTab();
function removeTab() {
	getCurrentTab().buttonTab.remove();

	let options = getCurrentTab();
	scene.remove(options.plane);
	options.plane.geometry.dispose();
	options.plane.material.dispose();
	disposeSurfaceLines(options.surfaceLines);
	options.textureBlank.dispose();
	if (options.textureMap !== null) {
		options.textureMap.dispose();
	}
	destroyOLMap(options.olMap);

	elementsByTab.splice(indexTabCurrent, 1);

	if (elementsByTab.length == 0) {
		// Keep showing the same animation
		addTab(options.dataset);
	} else {
		if (indexTabCurrent >= elementsByTab.length) {
			indexTabCurrent = elementsByTab.length - 1;
		}
		getCurrentTab().buttonTab.dispatchEvent(new Event("click"));
		setPlaneCenters(true);
		updateSharedState();

		// The slider may have been clamped to a smaller range
		setHeights();
		markCanvasesForUpdate();
		updateTimeDisplays();
	}
}
buttonRemoveTab.onclick = removeTab;

let divTraffic = document.getElementById("div-traffic");
let tableTraffic = document.getElementById("table-traffic");
let divTrafficReadout = document.getElementById("div-traffic-readout");
let tableTrafficCells = new Array(0);
// Header cells labeling the rows (sources) and columns (destinations)
let tableTrafficRowHeaders = new Array(0);
let tableTrafficColumnHeaders = new Array(0);
// Dataset the traffic table was built for
let tableTrafficDataset = null;
// [i, j] pairs of the hovered cells. Every tab whose animation has traffic
// highlights these pairs.
let tableTrafficHover = new Set();
/**
 * Rebuild the traffic table for `dataset`, unless it is already showing it.
 * Its rows are sources and its columns destinations, labeled by node.
 */
function buildTrafficTable(dataset) {
	if (dataset === tableTrafficDataset) {
		return;
	}
	tableTrafficDataset = dataset;

	tableTraffic.replaceChildren();
	if (tableTrafficHover.size != 0) {
		markCanvasesForUpdate();
	}
	tableTrafficHover = new Set();
	tableTrafficCells = new Array(0);
	tableTrafficRowHeaders = new Array(0);
	tableTrafficColumnHeaders = new Array(0);
	divTrafficReadout.innerHTML = "&nbsp;";
	if (dataset === null || !dataset.hasValidTraffic) {
		return;
	}

	let n = dataset.vertices.length;
	let canFilter = dataset.routeEndpoints !== null;

	let headerRow = document.createElement("tr");
	let corner = document.createElement("th");
	corner.className = "traffic-corner";
	corner.innerText = "src \\ dst";
	headerRow.appendChild(corner);
	tableTrafficColumnHeaders = new Array(n);
	for (let j = 0; j < n; ++j) {
		let header = document.createElement("th");
		header.className = "traffic-column-header";
		let text = document.createElement("span");
		text.innerText = shortenLabel(getNodeLabel(dataset, j));
		header.appendChild(text);
		header.title = `To ${getNodeLabel(dataset, j)}` + (canFilter ? " (click to filter geodesics)" : "");
		if (canFilter) {
			header.addEventListener("click", () => toggleGeodesicEndpoints(null, j));
		}
		headerRow.appendChild(header);
		tableTrafficColumnHeaders[j] = header;
	}
	tableTraffic.appendChild(headerRow);

	tableTrafficCells = new Array(n);
	tableTrafficRowHeaders = new Array(n);
	for (let i = 0; i < n; ++i) {
		let tableRow = document.createElement("tr");
		let header = document.createElement("th");
		header.className = "traffic-row-header";
		header.innerText = shortenLabel(getNodeLabel(dataset, i));
		header.title = `From ${getNodeLabel(dataset, i)}` + (canFilter ? " (click to filter geodesics)" : "");
		if (canFilter) {
			header.addEventListener("click", () => toggleGeodesicEndpoints(i, null));
		}
		tableRow.appendChild(header);
		tableTrafficRowHeaders[i] = header;

		let tableTrafficCellsRow = new Array(n);
		for (let j = 0; j < n; ++j) {
			let cell = document.createElement("td");
			if (i == j) {
				cell.classList.add("traffic-cell-ignored");
				cell.title = "Traffic within this node or cluster: ignored (not colored, not in the scale's max)";
			}
			let pair = [i, j];
			cell.addEventListener("mouseenter", function(event) {
				tableTrafficHover.add(pair);
				markCanvasesForUpdate();
				updateTrafficTable();
			});
			cell.addEventListener("mouseleave", function(event) {
				tableTrafficHover.delete(pair);
				markCanvasesForUpdate();
				updateTrafficTable();
			});
			if (canFilter) {
				cell.addEventListener("click", () => toggleGeodesicEndpoints(i, j));
			}
			tableRow.appendChild(cell);
			tableTrafficCellsRow[j] = cell;
		}
		tableTraffic.appendChild(tableRow);
		tableTrafficCells[i] = tableTrafficCellsRow;
	}
}
/**
 * Color the traffic table by the current tab's traffic at its current time,
 * mark the hovered cell's row and column and the tab's geodesic filter, and
 * show the hovered cell's traffic.
 */
function updateTrafficTable() {
	let options = getCurrentTab();
	let dataset = options.dataset;
	if (dataset === null || !dataset.hasValidTraffic || dataset !== tableTrafficDataset) {
		return;
	}

	let currentNetworkIndex = getTabNetworkIndex(options);
	let n = dataset.vertices.length;
	for (let i = 0; i < n; ++i) {
		for (let j = 0; j < n; ++j) {
			let cell = tableTrafficCells[i][j];
			if (i == j) {
				// Ignored (hatched by the traffic-cell-ignored class)
				continue;
			}
			let trafficAtCell = getTrafficAt(dataset, i, j, currentNetworkIndex);
			if (dataset.trafficMax != 0.) {
				trafficAtCell /= dataset.trafficMax;
			}
			let color = getWeightedColor(1. - trafficAtCell);
			cell.style.backgroundColor = color;
		}
	}

	let hoveredRows = new Set();
	let hoveredColumns = new Set();
	let readout = [];
	for (let [i, j] of tableTrafficHover) {
		hoveredRows.add(i);
		hoveredColumns.add(j);
		let traffic = getTrafficAt(dataset, i, j, currentNetworkIndex);
		let share = i == j
			? " (diagonal: ignored, not in the scale)"
			: dataset.trafficMax != 0. ? ` (${(100 * traffic / dataset.trafficMax).toFixed(1)}% of max)` : "";
		readout.push(`${getNodeLabel(dataset, i)} -> ${getNodeLabel(dataset, j)}: ${formatTraffic(traffic)}${share}`);
	}
	for (let i = 0; i < n; ++i) {
		tableTrafficRowHeaders[i].classList.toggle("traffic-header-hover", hoveredRows.has(i));
		tableTrafficRowHeaders[i].classList.toggle("traffic-header-selected", options.geodesicSource === i);
		tableTrafficColumnHeaders[i].classList.toggle("traffic-header-hover", hoveredColumns.has(i));
		tableTrafficColumnHeaders[i].classList.toggle("traffic-header-selected", options.geodesicDestination === i);
	}
	if (readout.length == 0) {
		divTrafficReadout.innerHTML = "&nbsp;";
	} else {
		divTrafficReadout.innerText = readout.join("\n");
	}
}

/**
 * Show the outages of the current tab's network at its current time,
 * refreshing the list only when the network graph changes.
 */
function updateOutages() {
	let options = getCurrentTab();
	let dataset = options.dataset;
	if (dataset === null) {
		while (ulOutages.firstChild) {
			ulOutages.removeChild(ulOutages.firstChild);
		}
		outageListDataset = null;
		outageListIndex = null;
		return;
	}

	let index = Math.floor(getTabNetworkIndex(options));
	if (dataset !== outageListDataset || index !== outageListIndex) {
		outageListDataset = dataset;
		outageListIndex = index;
		updateOutageList(ulOutages, dataset.vertices, dataset.edges[index], dataset.edgesAll);
	}
}

function getPlaneScaleFactor(n) {
	return 1 / (n + (n - 1) * spacingBetweenPlanes);
}
function setPlaneCenters(setScales = false) {
	let n = elementsByTab.length;
	let scaleFactor = getPlaneScaleFactor(n);
	for (let i = 0; i < n; ++i) {
		// Location of the center from left to right
		let r = (- 1 / 2 + scaleFactor / 2 + i * (1 + spacingBetweenPlanes) * scaleFactor) * planeSideLength;
		// Current direction of looking
		let d = (new THREE.Vector3()).subVectors(controls.target, camera.position);
		let theta = Math.atan2(d.x, d.z);

		elementsByTab[i].plane.position.set(-r * Math.cos(theta), 0, r * Math.sin(theta));

		if (setScales) {
			elementsByTab[i].plane.scale.set(scaleFactor, scaleFactor, scaleFactor);
		}
	}
	setCanvasResolutions();
}

controls.addEventListener("change", function() {
	setPlaneCenters();
});

/**
 * Draw every layer above the base layer (i.e., excluding the map)
 */
function drawLayers(options) {
	let dataset = options.dataset;

	// Figure out which canvas we're using
	let context = null;
	if (options.showMap && options.textureMap !== null) {
		context = options.contextMap;
	} else {
		context = options.contextBlank;
	}

	// Draw grid lines
	if (options.showGrid) {
		drawGrid(context, getPlaneDivisions(options.plane));
	}

	// The graph, geodesics, traffic paths, outages, and vertices are 3D lines
	// and points on the surface rather than painted onto the canvas, so that
	// they keep their width on steep slopes
	let layers = {
		vertices: null,
		edges: null,
		geodesics: null,
		geodesicColors: null,
		traffic: null,
		outages: null,
	};
	if (dataset !== null) {
		layers.vertices = dataset.vertices;
	}
	if (
		dataset !== null && dataset.edges.length > 0
		&& (options.showGraph || options.showGeodesics || options.showOutages || dataset.hasValidTraffic)
	) {
		// First, figure out the current timing and indexing information
		let currentNetworkIndex = getTabNetworkIndex(options);
		let currentNetworkIndexInt = Math.round(currentNetworkIndex);

		if (options.showGraph) {
			layers.edges = dataset.edges[currentNetworkIndexInt];
		}

		if (options.showGeodesics) {
			let geodesicsToDraw = getTabGeodesics(options)[currentNetworkIndexInt];
			let visible = getVisibleGeodesics(options, currentNetworkIndex);
			let isVisible = visible === null ? null : new Set(visible.map((candidate) => candidate.k));
			if (dataset.routeHops !== null) {
				geodesicsToDraw = dataset.routeHops.map((_, k) =>
					isVisible !== null && !isVisible.has(k) ? [] : getInterpolatedGeodesic(options, k, currentNetworkIndex)
				);
			}
			layers.geodesics = geodesicsToDraw;
			layers.geodesicColors = dataset.edgeColors[currentNetworkIndexInt];
		}

		if (dataset.hasValidTraffic) {
			let trafficPathsCurrent = getTabTrafficPaths(options)[currentNetworkIndexInt];
			let trafficPathsToDraw = new Array();
			for (let [i, j] of tableTrafficHover) {
				let k = dataset.trafficRouteIndex === null ? undefined : dataset.trafficRouteIndex.get(`${i},${j}`);
				if (k !== undefined) {
					trafficPathsToDraw.push(getInterpolatedGeodesic(options, k, currentNetworkIndex));
				} else if (trafficPathsCurrent != null && trafficPathsCurrent[i] != null && trafficPathsCurrent[i][j] != null) {
					trafficPathsToDraw.push(trafficPathsCurrent[i][j]);
				}
			}
			layers.traffic = trafficPathsToDraw;
		}

		// Geodesics hovered over in the legend, which lists the current
		// tab's geodesics (so only tabs showing the same animation)
		if (geodesicHover.size != 0 && dataset === getCurrentTab().dataset && dataset.routeHops !== null) {
			if (layers.traffic === null) {
				layers.traffic = [];
			}
			for (let k of geodesicHover) {
				layers.traffic.push(getInterpolatedGeodesic(options, k, currentNetworkIndex));
			}
		}

		if (options.showOutages && dataset.times.length > 1) {
			layers.outages = {
				added: dataset.edgesAdded[Math.floor(currentNetworkIndex)],
				removed: dataset.edgesRemoved[Math.floor(currentNetworkIndex)],
				lambda: currentNetworkIndex % 1.,
			};
		}
	}
	updateSurfaceLines(options.surfaceLines, options.plane, layers);

	if (dataset === null) {
		return;
	}

	if (options.showCurvatureChanges) {
		drawHeightChanges(context, dataset.curvatures, dataset.curvaturesEWMA, getTabTime(options), dataset.times, .2);
	}
}

function animate() {
	// Update the slider if necessary
	if (isPlaying) {
		let timeMin = parseFloat(rangeAnimation.min);
		let timeMax = parseFloat(rangeAnimation.max);
		let timeRange = timeMax - timeMin;

		let dateTimeNow = Date.now() / 1000;
		let duration = animationDuration / playbackSpeed;
		let alpha = ((dateTimeNow - dateTimeInitial) % duration) / duration;
		let timeNow = (timeInitial - timeMin + alpha * timeRange) % timeRange + timeMin;
		// The slider snaps the time to its step, so every layer reads the
		// time back from it
		rangeAnimation.value = timeNow;

		// Update the heights if necessary
		for (let i = 0; i < elementsByTab.length; ++i) {
			if (elementsByTab[i].showHeights) {
				setTabHeights(elementsByTab[i]);
			}
		}

		markCanvasesForUpdate();
		updateTimeDisplays();
	}

	// Update the canvases if needed
	for (let i = 0; i < elementsByTab.length; ++i) {
		let options = elementsByTab[i];
		let plane = options.plane;
		if (options.canvasNeedsUpdate) {
			options.canvasNeedsUpdate = false;

			// Figure out which canvas we're using
			let useMap = options.showMap && options.textureMap !== null;
			let context = null;
			let texture = null;
			if (useMap) {
				context = options.contextMap;
				texture = options.textureMap;
			} else {
				context = options.contextBlank;
				texture = options.textureBlank;
			}
			if (plane.material.map !== texture) {
				plane.material.map = texture;
				plane.material.needsUpdate = true;
			}

			// Draw the bottommost layer
			if (useMap) {
				options.olMap.renderSync();
				options.canvasNeedsUpdate = false;  // Hack to avoid endlessly rendering
			} else {
				context.fillStyle = COLOR_PLANE;
				context.fillRect(0, 0, context.canvas.width, context.canvas.height);
			}

			drawLayers(options);

			texture.needsUpdate = true;
		}
	}

	// Render
	updateLightKey();
	renderer.render(scene, camera);
}
renderer.setAnimationLoop(animate);

window.addEventListener("resize", function() {
	frustumScale = 2.5 * planeSideLength / Math.max(window.innerWidth, window.innerHeight);
	camera.left = -window.innerWidth / 2. * frustumScale;
	camera.right = window.innerWidth / 2. * frustumScale;
	camera.top = window.innerHeight / 2. * frustumScale;
	camera.bottom = -window.innerHeight / 2. * frustumScale;
	camera.updateProjectionMatrix();

	renderer.setSize(window.innerWidth, window.innerHeight);
}, false);

function resetView() {
	// Reset the panning
	controls.reset();

	// Overhead view
	camera.position.set(-Number.EPSILON, 15., 0.);
	camera.zoom = 1.4;

	// Front view
	// camera.position.set(-15., 10., 0.);
	// camera.zoom = 1.7;

	// Diagonal View
	// camera.position.set(-15., 10., -5.);
	// camera.zoom = 1.6;

	// Left view
	// camera.position.set(0., 10., -15.);
	// camera.zoom = 1.7;

	controls.update();
	camera.updateProjectionMatrix();

	setCanvasResolutions();
}

document.addEventListener("keydown", function(event) {
	// Arrow keys move a focused slider rather than switching tabs
	let isSlider = event.target === rangeAnimation || event.target === rangeSpeed || event.target === rangeMagnetize;
	if (isSlider && (event.key == "ArrowLeft" || event.key == "ArrowRight")) {
		return;
	}

	if (event.key == "Escape") {
		resetView();
	} else if (event.key == "h") {
		let elementIDs = ["div-gui", "button-help"];
		for (let i = 0; i < elementIDs.length; ++i) {
			let element = document.getElementById(elementIDs[i]);
			if (element.style.display != "none") {
				element.style.display = "none";
			} else {
				element.style.display = "block";
			}
		}

		document.getElementById("div-help").style.display = "none";
	} else if (event.key == "s") {
		let anchor = document.createElement("a");
		anchor.href = canvasMain.toDataURL();
		anchor.download = "manifold.png";
		anchor.click();
	} else if (event.key == "g") {
		buttonPlay.click();
	} else if (event.key == ",") {
		jumpToKeyframe(-1);
	} else if (event.key == ".") {
		jumpToKeyframe(1);
	} else if (event.key == "-") {
		removeTab();
	} else if (event.key == "=" || event.key == "+") {
		addTab();
	} else if (event.key == "ArrowLeft") {
		if (indexTabCurrent > 0) {
			elementsByTab[indexTabCurrent - 1].buttonTab.dispatchEvent(new Event("click"));
		}
	} else if (event.key == "ArrowRight") {
		if (indexTabCurrent < elementsByTab.length - 1) {
			elementsByTab[indexTabCurrent + 1].buttonTab.dispatchEvent(new Event("click"));
		}
	}
});

function helpClick(event) {
	let helpDiv = document.getElementById("div-help");
	if (helpDiv.style.display === "none") {
		helpDiv.style.display = "block";
	} else {
		helpDiv.style.display = "none";
	}
}

function makeTextureBlank(contextBlank) {
	let texture = new THREE.CanvasTexture(contextBlank.canvas);
	texture.colorSpace = THREE.SRGBColorSpace;
	// Mipmaps plus anisotropic filtering keep the edges and geodesics drawn
	// on this canvas from aliasing where the surface is seen at a grazing angle
	texture.minFilter = THREE.LinearMipmapLinearFilter;
	texture.anisotropy = renderer.capabilities.getMaxAnisotropy();
	texture.center = new THREE.Vector2(0.5, 0.5);
	texture.rotation = -Math.PI / 2;
	return texture;
}

function getCurrentResolution() {
	let planeScaleFactor = getPlaneScaleFactor(elementsByTab.length);
	let resolution = canvasResolution * Math.min(camera.zoom * planeScaleFactor, 4.);
	return Math.round(Math.min(resolution, renderer.capabilities.maxTextureSize));
}

function getMapCenter(dataset) {
	return dataset === null ? MAP_CENTER_DEFAULT : dataset.mapCenter;
}
function getMapZoomFactor(dataset) {
	return dataset === null ? MAP_ZOOM_FACTOR_DEFAULT : dataset.mapZoomFactor;
}

/**
 * Resize the canvas a tab is currently showing, if the zoom level calls for
 * a different resolution. The textures are kept, but their GPU storage has to
 * be reallocated at the new size.
 */
function setCanvasResolution(options) {
	let resolution = getCurrentResolution();
	if (options.showMap) {
		if (resolution != options.resolutionMap) {
			options.resolutionMap = resolution;
			updateOLMap(options.olMap, resolution, getMapCenter(options.dataset), getMapZoomFactor(options.dataset));
			if (options.textureMap !== null) {
				options.textureMap.dispose();
			}
			options.canvasNeedsUpdate = true;
		}
	} else if (resolution != options.resolutionBlank) {
		options.resolutionBlank = resolution;
		options.contextBlank.canvas.width = resolution;
		options.contextBlank.canvas.height = resolution;
		options.textureBlank.dispose();
		options.canvasNeedsUpdate = true;
	}
}
function setCanvasResolutions() {
	for (let i = 0; i < elementsByTab.length; ++i) {
		setCanvasResolution(elementsByTab[i]);
	}
}

function makePlane(divisions) {
	let geometry = new THREE.PlaneGeometry(
		planeSideLength, planeSideLength,
		divisions - 1, divisions - 1
	);
	let material = new THREE.MeshStandardMaterial({
		side: THREE.DoubleSide,
		transparent: true,
		opacity: 1.0,
	});
	offsetSurfaceMaterial(material);
	addContourShader(material);
	addHatchingShader(material);
	let plane = new THREE.Mesh(geometry, material);
	updateCurvatureFrames(plane);
	plane.rotation.set(-Math.PI / 2, 0, 0);
	return plane;
}

/**
 * Number of points per side of a plane.
 */
function getPlaneDivisions(plane) {
	return plane.geometry.parameters.widthSegments + 1;
}

/**
 * Parse an animation file into everything a tab needs to show it. Several
 * tabs can share the result.
 */
function loadDataset(data) {
	let animationData = data.animation;
	if (!Array.isArray(animationData) || animationData.length == 0) {
		throw new Error("The animation has no frames");
	}
	let n = animationData.length;
	let vertices = data.nodes;

	let hasOriginal = animationData.every((frame) => frame.original != null);
	let dataset = {
		"vertices": vertices,
		"times": new Array(n),
		"heights": new Array(n),
		"curvatures": new Array(n),
		"curvaturesEWMA": null,
		"edges": new Array(n),
		// For each vertex, the targets of its edges in any frame
		"edgesAll": null,
		// Edges added and removed between consecutive frames (null if there
		// is only one frame)
		"edgesAdded": null,
		"edgesRemoved": null,
		"geodesics": new Array(n),
		"edgeColors": new Array(n),
		"traffic": new Array(n),
		"trafficMax": 0.,
		"trafficPaths": new Array(n),
		"hasValidTraffic": true,

		// The unprocessed surface, if the animation has one (null otherwise)
		"heightsOriginal": hasOriginal ? new Array(n) : null,
		"geodesicsOriginal": hasOriginal ? new Array(n) : null,
		"trafficPathsOriginal": hasOriginal ? new Array(n) : null,

		// Hop coordinates of the route of each geodesic, the routes and the
		// geodesics resampled onto their canonical grids (filled lazily per
		// frame), and the index of the route between each pair of nodes. All
		// are null if the animation doesn't carry routes.
		"routeHops": null,
		"routesCanonical": null,
		"geodesicsCanonical": null,
		"geodesicsOriginalCanonical": null,
		"trafficRouteIndex": null,
		// Source and destination node of each geodesic, and the set of
		// "source,destination" keys they cover (null without routes)
		"routeEndpoints": null,
		"routePairs": null,

		"divisions": animationData[0].height.length,
		"mapCenter": data.map.center,
		"mapZoomFactor": data.map.zoomFactor,
	};

	for (let i = 0; i < n; ++i) {
		dataset.times[i] = animationData[i].time;
		dataset.heights[i] = animationData[i].height;
		dataset.curvatures[i] = animationData[i].curvature;
		dataset.edges[i] = animationData[i].edges;
		dataset.geodesics[i] = animationData[i].geodesics;
		dataset.edgeColors[i] = animationData[i].edgeColors;
		if (hasOriginal) {
			dataset.heightsOriginal[i] = animationData[i].original.height;
			dataset.geodesicsOriginal[i] = animationData[i].original.geodesics;
			dataset.trafficPathsOriginal[i] = animationData[i].original.trafficPaths;
		}
		if (dataset.hasValidTraffic && 'traffic' in animationData[i] && animationData[i].traffic !== null) {
			dataset.traffic[i] = animationData[i].traffic;
			dataset.trafficPaths[i] = animationData[i].trafficPaths;
		} else {
			dataset.traffic[i] = null;
			dataset.trafficPaths[i] = null;
			dataset.hasValidTraffic = false;
		}
	}

	if (dataset.hasValidTraffic) {
		// Skip the diagonal: traffic within one node (or cluster) doesn't
		// cross the network, and it would dominate the scale
		for (let trafficMatrix of dataset.traffic) {
			trafficMatrix.forEach((trafficMatrixRow, i) => {
				trafficMatrixRow.forEach((trafficMatrixCell, j) => {
					if (i != j && trafficMatrixCell > dataset.trafficMax) {
						dataset.trafficMax = trafficMatrixCell;
					}
				});
			});
		}
	}

	// Routes of the geodesics, for interpolating them across keyframes and
	// toward the routes
	if (Array.isArray(data.geodesicRoutes)) {
		dataset.routeHops = data.geodesicRoutes.map((route) => getRouteHops(route, vertices));
		dataset.routesCanonical = dataset.routeHops.map((hops) => hops === null ? null : canonicalizeRoute(hops));
		dataset.geodesicsCanonical = new Array(n).fill(null);
		dataset.geodesicsOriginalCanonical = hasOriginal ? new Array(n).fill(null) : null;
		// Later routes overwrite earlier ones, as in collation's traffic paths
		dataset.trafficRouteIndex = new Map();
		dataset.routeEndpoints = data.geodesicRoutes.map((route) =>
			route.length == 0 ? [null, null] : [route[0], route[route.length - 1]]
		);
		dataset.routePairs = new Set(dataset.routeEndpoints.map(([s, d]) => `${s},${d}`));
		data.geodesicRoutes.forEach((route, k) => {
			if (route.length >= 2) {
				dataset.trafficRouteIndex.set(`${route[0]},${route[route.length - 1]}`, k);
			}
		});
	}

	// Exponentially weighted moving average of the curvatures, over the
	// animation's own playback duration
	let duration = (n - 1) * 2.;
	let times = dataset.times;
	let curvatures = dataset.curvatures;
	let curvaturesEWMA = [curvatures[0]];
	let tRange = times[n - 1] - times[0];
	for (let i = 1; i < n; ++i) {
		let realtimePassed = duration * (times[i] - times[i - 1]) / tRange;
		let alpha = 1 - Math.exp(-0.5 * realtimePassed);  // TODO: tune this
		let curvatureEWMA = new Array();
		for (let j = 0; j < curvaturesEWMA[i - 1].length; ++j) {
			let curvatureEWMARow = new Array();
			for (let k = 0; k < curvaturesEWMA[i - 1][j].length; ++k) {
				curvatureEWMARow.push(alpha * curvatures[i][j][k] + (1 - alpha) * curvaturesEWMA[i - 1][j][k]);
			}
			curvatureEWMA.push(curvatureEWMARow);
		}
		curvaturesEWMA.push(curvatureEWMA);
	}
	dataset.curvaturesEWMA = curvaturesEWMA;

	dataset.edgesAll = new Array(vertices.length);
	for (let i = 0; i < vertices.length; ++i) {
		dataset.edgesAll[i] = new Set();
	}
	for (let i = 0; i < n; ++i) {
		for (let edge of dataset.edges[i]) {
			dataset.edgesAll[edge.source].add(edge.target);
		}
	}

	if (n > 1) {
		// Make sets of edges for each network graph
		let edgesSets = new Array(n);
		for (let i = 0; i < n; ++i) {
			edgesSets[i] = new Array(vertices.length);
			for (let j = 0; j < vertices.length; ++j) {
				edgesSets[i][j] = new Set();
			}
			for (let edge of dataset.edges[i]) {
				edgesSets[i][edge.source].add(edge.target);
			}
		}

		// Figure out the diff between consecutive pairs of network graphs
		dataset.edgesAdded = new Array(n - 1);
		dataset.edgesRemoved = new Array(n - 1);
		for (let i = 0; i < n - 1; ++i) {
			dataset.edgesAdded[i] = new Array(vertices.length);
			dataset.edgesRemoved[i] = new Array(vertices.length);
			for (let j = 0; j < vertices.length; ++j) {
				dataset.edgesAdded[i][j] = new Set();
				dataset.edgesRemoved[i][j] = new Set();
			}
			for (let edge of dataset.edges[i + 1]) {
				if (!edgesSets[i][edge.source].has(edge.target)) {
					dataset.edgesAdded[i][edge.source].add(edge.target);
				}
			}
			for (let edge of dataset.edges[i]) {
				if (!edgesSets[i + 1][edge.source].has(edge.target)) {
					dataset.edgesRemoved[i][edge.source].add(edge.target);
				}
			}
		}
	}

	return dataset;
}

/**
 * Show `dataset` in a tab, rebuilding its plane if the mesh size changed.
 */
function setTabDataset(options, dataset) {
	options.dataset = dataset;
	resetGeodesicFilter(options);

	if (getPlaneDivisions(options.plane) != dataset.divisions) {
		let planeOld = options.plane;
		let planeNew = makePlane(dataset.divisions);
		planeNew.material.map = planeOld.material.map;
		planeNew.add(options.surfaceLines);
		scene.remove(planeOld);
		planeOld.geometry.dispose();
		planeOld.material.dispose();
		scene.add(planeNew);
		options.plane = planeNew;
		setPlaneCenters(true);
	}
	updateContours(options);
	updateHatching(options);

	// Force the map to pick up the new center and zoom the next time it is
	// shown
	options.resolutionMap = null;
	setCanvasResolution(options);
	options.canvasNeedsUpdate = true;
}

// Counts drops, so that a file that finishes reading after a later drop is
// ignored
let dropCount = 0;
function dropOutput(evt) {
	evt.stopPropagation();
	evt.preventDefault();

	if (evt.dataTransfer.files.length == 0) {
		return;
	}

	stopPlaying();

	// The file goes into the tab that was current when it was dropped
	let options = getCurrentTab();
	let dropIndex = ++dropCount;
	evt.dataTransfer.files[0].text().then(function(text) {
		if (dropIndex !== dropCount || !elementsByTab.includes(options)) {
			return;
		}

		let dataset = loadDataset(JSON.parse(text));
		setTabDataset(options, dataset);
		updateSharedState(true);
		setHeights();
		markCanvasesForUpdate();
		if (options === getCurrentTab()) {
			updateCurrentTabControls();
			drawHoverGraph();
			drawWeightArcs();
		} else {
			updateTimeDisplays();
		}
	}).catch(function(e) {
		console.error("Failed to read JSON");
		console.error(e);
	});
}

function dragOver(evt) {
	evt.stopPropagation();
	evt.preventDefault();
	evt.dataTransfer.dropEffect = "copy"; // Explicitly show this is a copy.
}

// Start with one empty tab. This comes last because adding a tab touches
// most of the state above.
addTab();
