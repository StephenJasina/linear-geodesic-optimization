import * as THREE from "three";
import { LineMaterial } from "three/addons/lines/LineMaterial.js";
import { LineSegments2 } from "three/addons/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/addons/lines/LineSegmentsGeometry.js";

import { getCurvatureColor } from "../colors.js";

// The network graph, geodesics, traffic paths, outages, and vertices, drawn as
// 3D objects lying on the surface instead of painted onto its texture. A line
// painted onto the texture is projected straight down onto the surface, so on
// a wall of slope θ it is 1 / cos θ times as wide; these keep a fixed width in
// screen pixels at any slope.
//
// Everything lives in a THREE.Group that is a child of the plane, so it is in
// the plane's local coordinates (x, y across the plane, z the height) and
// follows the plane's position and scale.

// Widths in CSS pixels
const WIDTH_EDGE = 2.5;
const WIDTH_EDGE_BORDER = 6.5;
const WIDTH_GEODESIC = 2.5;
const WIDTH_TRAFFIC = 9;
const WIDTH_OUTAGE = 5;
const WIDTH_OUTAGE_BORDER = 9;
// Vertex sprites: diameter in CSS pixels, and the fraction of it that is the
// inner (colored) disk
const SIZE_VERTEX = 13;
const FRACTION_VERTEX_INNER = 0.5;
const COLOR_VERTEX = "#4caf50";
// Opacity of the parts of lines and vertices hidden behind the surface
const GHOST_OPACITY = 0.125;

// Layers are drawn in this order, after the surface: every material here is
// marked transparent, as the surface's is, so that renderOrder applies (opaque
// objects are drawn before all transparent ones).
//
// Each layer has a ghost: a faint copy drawn only where the layer is behind the
// surface (depthFunc GreaterDepth), so that a line passing behind a hill fades
// instead of disappearing. Whether a line just behind an outline is hidden
// depends on the zoom (the surface's polygon offset is a number of pixels'
// worth of depth), so without ghosts, zooming in can cut a line that showed
// when zoomed out. The ghosts are drawn before every visible layer, while the
// depth buffer holds only the surface, and write no depth.
//
// Borders are drawn first and
// don't write depth, so they are still hidden behind the surface but never
// hide a fill (as on the canvas, where every border was painted before every
// fill). Without this, on a jagged crest the wider border of one short piece
// of an edge covers the fill of the next.
const LAYERS = [
	// name, width, color (null: per-segment colors), border
	["edgeBorders", WIDTH_EDGE_BORDER, "#000000", true],
	["outageBordersAdded", WIDTH_OUTAGE_BORDER, "#000000", true],
	["outageBordersRemoved", WIDTH_OUTAGE_BORDER, "#000000", true],
	["edges", WIDTH_EDGE, null, false],
	["outagesAdded", WIDTH_OUTAGE, "#00ff00", false],
	["outagesRemoved", WIDTH_OUTAGE, "#ff0000", false],
	["geodesics", WIDTH_GEODESIC, null, false],
	["traffic", WIDTH_TRAFFIC, "#000000", false],
];

/**
 * Push the surface back in the depth buffer by a few pixels' worth of its
 * own depth slope, so lines lying exactly on it aren't lost to z-fighting
 * (even where the surface is steep and seen edge-on).
 *
 * @param {THREE.Material} material
 */
export function offsetSurfaceMaterial(material) {
	material.polygonOffset = true;
	material.polygonOffsetFactor = 4.;
	material.polygonOffsetUnits = 4.;
}

// How far everything on the surface is drawn toward the camera, in world units
// (the camera is orthographic, with near = 1 and far = 1000, so this is a
// fixed offset in the depth buffer at any zoom). The surface's polygon offset
// alone is left to the GPU's notion of depth slope, which on some GPUs isn't
// enough: lines then z-fight with the surface they lie on, and where a fill
// loses, the border of a neighboring piece of the line shows through as black
// dashes.
const DEPTH_BIAS = 0.03;
const DEPTH_BIAS_NDC = 2. * DEPTH_BIAS / (1000. - 1.);

/**
 * Move a material's fragments DEPTH_BIAS toward the camera by editing its
 * vertex shader right after `marker`, where gl_Position is set.
 *
 * @param {THREE.Material} material
 * @param {string} marker
 */
function addDepthBias(material, marker) {
	material.onBeforeCompile = (shader) => {
		if (!shader.vertexShader.includes(marker)) {
			console.warn(`surface_lines: no "${marker}" in the vertex shader; lines may z-fight with the surface`);
			return;
		}
		shader.vertexShader = shader.vertexShader.replace(
			marker,
			`${marker}\n\tgl_Position.z -= ${DEPTH_BIAS_NDC.toExponential()} * gl_Position.w;`
		);
	};
	material.customProgramCacheKey = () => "surface-lines-depth-bias";
}

let vertexTexture = null;
function getVertexTexture() {
	if (vertexTexture === null) {
		let size = 64;
		let canvas = document.createElement("canvas");
		canvas.width = size;
		canvas.height = size;
		let context = canvas.getContext("2d");
		context.beginPath();
		context.arc(size / 2, size / 2, size / 2 - 1, 0, 2 * Math.PI);
		context.fillStyle = "#000000";
		context.fill();
		context.beginPath();
		context.arc(size / 2, size / 2, FRACTION_VERTEX_INNER * size / 2, 0, 2 * Math.PI);
		context.fillStyle = COLOR_VERTEX;
		context.fill();
		vertexTexture = new THREE.CanvasTexture(canvas);
		vertexTexture.colorSpace = THREE.SRGBColorSpace;
	}
	return vertexTexture;
}

/**
 * Make the (empty) group of surface objects for a plane.
 *
 * @returns {THREE.Group}
 */
export function makeSurfaceLines() {
	let group = new THREE.Group();
	group.userData.layers = {};
	// Render order: ghost layers, ghost vertices, layers, vertices
	let orderVisible = 1 + LAYERS.length + 1;
	LAYERS.forEach(([name, width, color, border], index) => {
		let makeMaterial = (ghost) => {
			let material = new LineMaterial({
				color: color === null ? "#ffffff" : color,
				linewidth: width,
				vertexColors: color === null,
				transparent: true,
				depthWrite: !border && !ghost,
				depthFunc: ghost ? THREE.GreaterDepth : THREE.LessEqualDepth,
				opacity: ghost ? GHOST_OPACITY : 1.,
			});
			if (ghost) {
				// A line is drawn as many short pieces with round ends that
				// overlap, so a translucent line would be darker wherever two
				// overlap. The first fragment of this layer at a pixel marks
				// the pixel in the stencil buffer, and later ones skip it.
				// (The renderer must be created with stencil: true.)
				material.stencilWrite = true;
				material.stencilRef = 1 + index;
				material.stencilFunc = THREE.NotEqualStencilFunc;
				material.stencilZPass = THREE.ReplaceStencilOp;
			}
			addDepthBias(material, "gl_Position = clip;");
			return material;
		};
		let line = new LineSegments2(new LineSegmentsGeometry(), makeMaterial(false));
		line.renderOrder = orderVisible + index;
		line.visible = false;
		let ghost = new LineSegments2(line.geometry, makeMaterial(true));
		ghost.renderOrder = 1 + index;
		ghost.visible = false;
		line.userData.ghost = ghost;
		group.add(ghost);
		group.add(line);
		group.userData.layers[name] = line;
	});

	let makePoints = (ghost) => {
		let points = new THREE.Points(
			new THREE.BufferGeometry(),
			new THREE.PointsMaterial({
				size: SIZE_VERTEX,
				sizeAttenuation: false,
				map: getVertexTexture(),
				// alphaTest applies after the opacity
				alphaTest: 0.5 * (ghost ? GHOST_OPACITY : 1.),
				transparent: true,
				depthWrite: !ghost,
				depthFunc: ghost ? THREE.GreaterDepth : THREE.LessEqualDepth,
				opacity: ghost ? GHOST_OPACITY : 1.,
			})
		);
		addDepthBias(points.material, "#include <project_vertex>");
		points.visible = false;
		return points;
	};
	let points = makePoints(false);
	points.renderOrder = orderVisible + LAYERS.length;
	let pointsGhost = makePoints(true);
	pointsGhost.renderOrder = 1 + LAYERS.length;
	points.userData.ghost = pointsGhost;
	group.add(pointsGhost);
	group.add(points);
	group.userData.vertices = points;

	return group;
}

/**
 * Free the GPU resources of a group made by makeSurfaceLines.
 *
 * @param {THREE.Group} group
 */
export function disposeSurfaceLines(group) {
	for (let object of group.children) {
		object.geometry.dispose();
		object.material.dispose();
	}
}

/**
 * Heights of the plane's surface, as the GPU draws it: linear on each of the
 * PlaneGeometry's triangles.
 *
 * Data coordinates (u, v) in [0, 1]^2 map to grid row i = u (n - 1) and column
 * j = v (n - 1) (the canvas texture is rotated by -π/2 to match), and to plane
 * coordinates x = (v - 1/2) w, y = (1/2 - u) w.
 */
class SurfaceSampler {
	/**
	 * @param {THREE.Mesh<THREE.PlaneGeometry>} plane
	 */
	constructor(plane) {
		this.positions = plane.geometry.getAttribute("position");
		this.n = plane.geometry.parameters.widthSegments + 1;
		this.w = plane.geometry.parameters.width;
	}

	z(i, j) {
		return this.positions.getZ(i * this.n + j);
	}

	/**
	 * Height at grid coordinates (a, b) = (row, column), not necessarily
	 * integers. Each grid square (i, j)-(i + 1, j + 1) is split along the
	 * diagonal from (i + 1, j) to (i, j + 1), as PlaneGeometry does.
	 */
	height(a, b) {
		let m = this.n - 1;
		let i = Math.min(Math.max(Math.floor(a), 0), m - 1);
		let j = Math.min(Math.max(Math.floor(b), 0), m - 1);
		let s = a - i;
		let t = b - j;
		if (s + t <= 1.) {
			let z00 = this.z(i, j);
			return z00 + s * (this.z(i + 1, j) - z00) + t * (this.z(i, j + 1) - z00);
		}
		let z11 = this.z(i + 1, j + 1);
		return z11 + (1. - s) * (this.z(i, j + 1) - z11) + (1. - t) * (this.z(i + 1, j) - z11);
	}

	/**
	 * Lift a polyline in data coordinates onto the surface, splitting it
	 * wherever it crosses a triangle edge so that it lies exactly on the
	 * surface. Appends segment endpoint pairs to `out`.
	 *
	 * @param {Array<Array<number>>} polyline
	 * @param {Array<number>} out
	 * @returns {number} the number of segments appended
	 */
	addPolyline(polyline, out) {
		let m = this.n - 1;
		let toGrid = (p) => [
			Math.min(Math.max(p[0], 0.), 1.) * m,
			Math.min(Math.max(p[1], 0.), 1.) * m,
		];
		let segments = 0;
		let previous = null;
		let pushPoint = (a, b) => {
			let point = [
				(b / m - 0.5) * this.w,
				(0.5 - a / m) * this.w,
				this.height(a, b),
			];
			if (previous !== null) {
				out.push(...previous, ...point);
				++segments;
			}
			previous = point;
		};

		for (let k = 0; k + 1 < polyline.length; ++k) {
			let [a0, b0] = toGrid(polyline[k]);
			let [a1, b1] = toGrid(polyline[k + 1]);
			let da = a1 - a0;
			let db = b1 - b0;

			// Parameters where the segment crosses a grid line (a or b an
			// integer) or a diagonal (a + b an integer)
			let ts = [];
			let addCrossings = (f0, df) => {
				if (df == 0.) {
					return;
				}
				let lo = Math.min(f0, f0 + df);
				let hi = Math.max(f0, f0 + df);
				for (let c = Math.floor(lo) + 1; c < hi; ++c) {
					ts.push((c - f0) / df);
				}
			};
			addCrossings(a0, da);
			addCrossings(b0, db);
			addCrossings(a0 + b0, da + db);
			ts.sort((x, y) => x - y);

			if (k == 0) {
				pushPoint(a0, b0);
			}
			let tPrevious = 0.;
			for (let t of ts) {
				if (t - tPrevious > 1e-9 && 1. - t > 1e-9) {
					pushPoint(a0 + t * da, b0 + t * db);
					tPrevious = t;
				}
			}
			pushPoint(a1, b1);
		}
		return segments;
	}

	/**
	 * A point in data coordinates on the surface, in plane coordinates.
	 */
	point(p) {
		let m = this.n - 1;
		let a = Math.min(Math.max(p[0], 0.), 1.) * m;
		let b = Math.min(Math.max(p[1], 0.), 1.) * m;
		return [(b / m - 0.5) * this.w, (0.5 - a / m) * this.w, this.height(a, b)];
	}
}

/**
 * Replace a layer's segments.
 *
 * @param {LineSegments2} line
 * @param {Array<number>} positions segment endpoint pairs
 * @param {Array<number>} [colors] per-endpoint linear RGB, if the layer has
 *   per-segment colors
 */
function setLayer(line, positions, colors = null) {
	let ghost = line.userData.ghost;
	if (positions.length == 0) {
		line.visible = false;
		ghost.visible = false;
		return;
	}
	// Replacing the geometry (rather than its attributes) frees the old GPU
	// buffers. The ghost shares it.
	line.geometry.dispose();
	let geometry = new LineSegmentsGeometry();
	geometry.setPositions(positions);
	if (colors !== null) {
		geometry.setColors(colors);
	}
	line.geometry = geometry;
	ghost.geometry = geometry;
	line.visible = true;
	ghost.visible = true;
}

/**
 * Set a layer's opacity (and its ghost's, in proportion).
 */
function setOpacity(line, opacity) {
	line.material.opacity = opacity;
	line.userData.ghost.material.opacity = GHOST_OPACITY * opacity;
}

/**
 * @param {string | Array<number>} color a CSS color, or 0-255 sRGB values
 * @returns {THREE.Color} in the working (linear) color space
 */
function toColor(color) {
	if (Array.isArray(color)) {
		return new THREE.Color().setRGB(color[0] / 255, color[1] / 255, color[2] / 255, THREE.SRGBColorSpace);
	}
	return new THREE.Color(color);
}

function pushColor(colors, color, segments) {
	for (let k = 0; k < 2 * segments; ++k) {
		colors.push(color.r, color.g, color.b);
	}
}

/**
 * Redraw everything on the surface. Each argument that is null hides its
 * layer.
 *
 * @param {THREE.Group} group made by makeSurfaceLines (a child of `plane`)
 * @param {THREE.Mesh<THREE.PlaneGeometry>} plane with its current heights
 * @param {{
 *   vertices: Array<{coordinates: Array<number>}> | null,
 *   edges: Array<{source: number, target: number, curvature: number}> | null,
 *   geodesics: Array<Array<Array<number>>> | null,
 *   geodesicColors: Array<Array<number>> | null,
 *   traffic: Array<Array<Array<number>>> | null,
 *   outages: {added: Array<Set<number>>, removed: Array<Set<number>>, lambda: number} | null,
 * }} layers
 */
export function updateSurfaceLines(group, plane, layers) {
	let sampler = new SurfaceSampler(plane);
	let lines = group.userData.layers;
	let vertices = layers.vertices;

	// Network edges, colored by curvature
	let edgePositions = [];
	let edgeColors = [];
	if (layers.edges !== null && vertices !== null) {
		for (let edge of layers.edges) {
			if (edge.curvature === null) {
				continue;
			}
			let segments = sampler.addPolyline(
				[vertices[edge.source].coordinates, vertices[edge.target].coordinates],
				edgePositions
			);
			pushColor(edgeColors, toColor(getCurvatureColor(edge.curvature)), segments);
		}
	}
	setLayer(lines.edgeBorders, edgePositions);
	setLayer(lines.edges, edgePositions, edgeColors);

	// Geodesics
	let geodesicPositions = [];
	let geodesicColors = [];
	if (layers.geodesics !== null) {
		layers.geodesics.forEach((geodesic, index) => {
			if (geodesic.length < 2) {
				return;
			}
			let segments = sampler.addPolyline(geodesic, geodesicPositions);
			let color = layers.geodesicColors == null ? "#000000" : layers.geodesicColors[index];
			pushColor(geodesicColors, toColor(color), segments);
		});
	}
	setLayer(lines.geodesics, geodesicPositions, geodesicColors);

	// Highlighted traffic paths
	let trafficPositions = [];
	if (layers.traffic !== null) {
		for (let path of layers.traffic) {
			if (path.length >= 2) {
				sampler.addPolyline(path, trafficPositions);
			}
		}
	}
	setLayer(lines.traffic, trafficPositions);

	// Outages: edges added fade in, edges removed fade out
	let addedPositions = [];
	let removedPositions = [];
	let outages = layers.outages;
	if (outages !== null && vertices !== null && outages.lambda != 0) {
		for (let source = 0; source < vertices.length; ++source) {
			for (let target of outages.added[source]) {
				sampler.addPolyline([vertices[source].coordinates, vertices[target].coordinates], addedPositions);
			}
			for (let target of outages.removed[source]) {
				sampler.addPolyline([vertices[source].coordinates, vertices[target].coordinates], removedPositions);
			}
		}
		for (let name of ["outageBordersAdded", "outagesAdded"]) {
			setOpacity(lines[name], outages.lambda);
		}
		for (let name of ["outageBordersRemoved", "outagesRemoved"]) {
			setOpacity(lines[name], 1 - outages.lambda);
		}
	}
	setLayer(lines.outageBordersAdded, addedPositions);
	setLayer(lines.outagesAdded, addedPositions);
	setLayer(lines.outageBordersRemoved, removedPositions);
	setLayer(lines.outagesRemoved, removedPositions);

	// Vertices
	let points = group.userData.vertices;
	let pointsGhost = points.userData.ghost;
	if (vertices !== null && vertices.length > 0) {
		let positions = new Float32Array(3 * vertices.length);
		vertices.forEach((vertex, index) => {
			positions.set(sampler.point(vertex.coordinates), 3 * index);
		});
		points.geometry.dispose();
		points.geometry = new THREE.BufferGeometry();
		points.geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
		pointsGhost.geometry = points.geometry;
		points.visible = true;
		pointsGhost.visible = true;
	} else {
		points.visible = false;
		pointsGhost.visible = false;
	}
}
