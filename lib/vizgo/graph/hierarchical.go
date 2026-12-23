package graph

import (
	"errors"
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// Direction defines the layout direction.
type Direction int

const (
	TopToBottom Direction = iota
	LeftToRight
	BottomToTop
	RightToLeft
)

// HierarchicalConfig holds configuration.
type HierarchicalConfig struct {
	Width        float64
	Height       float64
	Direction    Direction
	LayerSpacing float64
	NodeSpacing  float64
	Padding      float64
}

// HierarchicalLayout computes Sugiyama-style hierarchical positions for DAGs.
type HierarchicalLayout struct {
	nodes  []string
	edges  [][2]string
	config HierarchicalConfig
	err    error
}

// NewHierarchical creates a hierarchical layout from nodes and directed edges.
// Returns an error if the graph contains cycles.
func NewHierarchical(nodes []string, edges [][2]string) *HierarchicalLayout {
	h := &HierarchicalLayout{
		nodes: nodes,
		edges: edges,
		config: HierarchicalConfig{
			Width:        800,
			Height:       600,
			Direction:    TopToBottom,
			LayerSpacing: 80,
			NodeSpacing:  60,
			Padding:      40,
		},
	}
	return h
}

func (h *HierarchicalLayout) Err() error                              { return h.err }
func (h *HierarchicalLayout) WithWidth(w float64) *HierarchicalLayout { h.config.Width = w; return h }
func (h *HierarchicalLayout) WithHeight(ht float64) *HierarchicalLayout {
	h.config.Height = ht
	return h
}
func (h *HierarchicalLayout) WithDirection(d Direction) *HierarchicalLayout {
	h.config.Direction = d
	return h
}
func (h *HierarchicalLayout) WithLayerSpacing(s float64) *HierarchicalLayout {
	h.config.LayerSpacing = s
	return h
}
func (h *HierarchicalLayout) WithNodeSpacing(s float64) *HierarchicalLayout {
	h.config.NodeSpacing = s
	return h
}

// Compute runs the hierarchical layout algorithm.
func (h *HierarchicalLayout) Compute() (map[string]canvas.Point, error) {
	if len(h.nodes) == 0 {
		return map[string]canvas.Point{}, nil
	}

	// Build adjacency
	children := make(map[string][]string)
	parents := make(map[string][]string)
	nodeSet := make(map[string]bool)
	for _, n := range h.nodes {
		nodeSet[n] = true
	}
	for _, e := range h.edges {
		children[e[0]] = append(children[e[0]], e[1])
		parents[e[1]] = append(parents[e[1]], e[0])
	}

	// Topological sort (Kahn's algorithm) + cycle detection
	inDegree := make(map[string]int)
	for _, n := range h.nodes {
		inDegree[n] = 0
	}
	for _, e := range h.edges {
		inDegree[e[1]]++
	}

	var queue []string
	for _, n := range h.nodes {
		if inDegree[n] == 0 {
			queue = append(queue, n)
		}
	}
	sort.Strings(queue) // deterministic

	var topoOrder []string
	for len(queue) > 0 {
		node := queue[0]
		queue = queue[1:]
		topoOrder = append(topoOrder, node)
		kids := children[node]
		sort.Strings(kids)
		for _, child := range kids {
			inDegree[child]--
			if inDegree[child] == 0 {
				queue = append(queue, child)
				sort.Strings(queue)
			}
		}
	}

	if len(topoOrder) != len(h.nodes) {
		return nil, errors.New("hierarchical layout: graph contains cycle")
	}

	// Layer assignment: longest path from root
	layer := make(map[string]int)
	for _, n := range topoOrder {
		layer[n] = 0
		for _, p := range parents[n] {
			if layer[p]+1 > layer[n] {
				layer[n] = layer[p] + 1
			}
		}
	}

	// Group nodes by layer
	maxLayer := 0
	layers := make(map[int][]string)
	for _, n := range h.nodes {
		l := layer[n]
		layers[l] = append(layers[l], n)
		if l > maxLayer {
			maxLayer = l
		}
	}
	// Sort nodes within layers for determinism
	for l := range layers {
		sort.Strings(layers[l])
	}

	// Barycenter crossing reduction (3 passes)
	for pass := 0; pass < 3; pass++ {
		// Forward sweep
		for l := 1; l <= maxLayer; l++ {
			h.barycenterSort(layers, l, children, parents, true)
		}
		// Backward sweep
		for l := maxLayer - 1; l >= 0; l-- {
			h.barycenterSort(layers, l, children, parents, false)
		}
	}

	// Compute positions
	pad := h.config.Padding
	pos := make(map[string]canvas.Point, len(h.nodes))

	for l := 0; l <= maxLayer; l++ {
		nodesInLayer := layers[l]
		nNodes := len(nodesInLayer)

		for i, n := range nodesInLayer {
			var x, y float64
			switch h.config.Direction {
			case TopToBottom:
				layerY := pad + float64(l)*h.config.LayerSpacing
				totalW := float64(nNodes-1) * h.config.NodeSpacing
				startX := (h.config.Width - totalW) / 2
				x = startX + float64(i)*h.config.NodeSpacing
				y = layerY
			case BottomToTop:
				layerY := h.config.Height - pad - float64(l)*h.config.LayerSpacing
				totalW := float64(nNodes-1) * h.config.NodeSpacing
				startX := (h.config.Width - totalW) / 2
				x = startX + float64(i)*h.config.NodeSpacing
				y = layerY
			case LeftToRight:
				layerX := pad + float64(l)*h.config.LayerSpacing
				totalH := float64(nNodes-1) * h.config.NodeSpacing
				startY := (h.config.Height - totalH) / 2
				x = layerX
				y = startY + float64(i)*h.config.NodeSpacing
			case RightToLeft:
				layerX := h.config.Width - pad - float64(l)*h.config.LayerSpacing
				totalH := float64(nNodes-1) * h.config.NodeSpacing
				startY := (h.config.Height - totalH) / 2
				x = layerX
				y = startY + float64(i)*h.config.NodeSpacing
			}
			pos[n] = canvas.Point{X: x, Y: y}
		}
	}

	return pos, nil
}

func (h *HierarchicalLayout) barycenterSort(layers map[int][]string, l int, children, parents map[string][]string, forward bool) {
	nodesInLayer := layers[l]
	if len(nodesInLayer) <= 1 {
		return
	}

	// Compute position index for adjacent layer
	var adjLayer []string
	if forward {
		adjLayer = layers[l-1]
	} else {
		adjLayer = layers[l+1]
	}
	adjPos := make(map[string]float64)
	for i, n := range adjLayer {
		adjPos[n] = float64(i)
	}

	// Compute barycenter for each node in this layer
	bary := make(map[string]float64)
	for _, n := range nodesInLayer {
		var adj []string
		if forward {
			adj = parents[n]
		} else {
			adj = children[n]
		}
		if len(adj) == 0 {
			bary[n] = math.Inf(1) // keep at end
			continue
		}
		sum := 0.0
		count := 0
		for _, a := range adj {
			if p, ok := adjPos[a]; ok {
				sum += p
				count++
			}
		}
		if count > 0 {
			bary[n] = sum / float64(count)
		} else {
			bary[n] = math.Inf(1)
		}
	}

	sort.SliceStable(nodesInLayer, func(i, j int) bool {
		return bary[nodesInLayer[i]] < bary[nodesInLayer[j]]
	})
	layers[l] = nodesInLayer
}
