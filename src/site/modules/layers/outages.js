/**
 * Fill the outage list with every edge that appears at some point in the
 * animation but is missing from the given network graph.
 *
 * @param {HTMLUListElement} ulOutages
 * @param {Array<{label: string}>} networkVertices
 * @param {Array<{source: number, target: number}>} edges
 * @param {Array<Set<number>>} edgesAll
 */
export function updateOutageList(ulOutages, networkVertices, edges, edgesAll) {
	// Clear out the list first
	while (ulOutages.firstChild) {
		ulOutages.removeChild(ulOutages.firstChild);
	}

	// Add the missing edges
	let currentEdges = new Array(networkVertices.length);
	for (let source = 0; source < networkVertices.length; ++source) {
		currentEdges[source] = new Set();
	}
	for (let edge of edges) {
		currentEdges[edge.source].add(edge.target);
	}
	for (let source = 0; source < networkVertices.length; ++source) {
		for (let target of edgesAll[source]) {
			if (!currentEdges[source].has(target)) {
				let li = document.createElement("li");
				li.appendChild(document.createTextNode(networkVertices[source].label + " ↔ " + networkVertices[target].label));
				ulOutages.appendChild(li);
			}
		}
	}
}
