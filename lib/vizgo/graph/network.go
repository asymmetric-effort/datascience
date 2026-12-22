package graph

import (
	"math"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
	"github.com/asymmetric-effort/datascience/lib/vizgo/svg"
	"github.com/asymmetric-effort/datascience/lib/vizgo/theme"
)

// NetworkConfig holds configuration for a network graph visualization.
type NetworkConfig struct {
	Title      string
	Theme      theme.Theme
	Width      float64
	Height     float64
	NodeRadius float64
	Labels     bool
	Directed   bool
	EdgeLabels map[[2]string]string // optional label per edge
}

// NetworkGraph renders a graph with nodes and edges.
type NetworkGraph struct {
	nodes     []string
	edges     [][2]string
	positions map[string]canvas.Point
	config    NetworkConfig
}

// NewNetworkGraph creates a network visualization from nodes, edges, and precomputed positions.
func NewNetworkGraph(nodes []string, edges [][2]string, positions map[string]canvas.Point) *NetworkGraph {
	return &NetworkGraph{
		nodes:     nodes,
		edges:     edges,
		positions: positions,
		config: NetworkConfig{
			Theme:      theme.Dark,
			Width:      800,
			Height:     600,
			NodeRadius: 12,
			Labels:     true,
		},
	}
}

func (n *NetworkGraph) WithTitle(t string) *NetworkGraph       { n.config.Title = t; return n }
func (n *NetworkGraph) WithTheme(t theme.Theme) *NetworkGraph  { n.config.Theme = t; return n }
func (n *NetworkGraph) WithWidth(w float64) *NetworkGraph      { n.config.Width = w; return n }
func (n *NetworkGraph) WithHeight(h float64) *NetworkGraph     { n.config.Height = h; return n }
func (n *NetworkGraph) WithNodeRadius(r float64) *NetworkGraph { n.config.NodeRadius = r; return n }
func (n *NetworkGraph) WithLabels(l bool) *NetworkGraph        { n.config.Labels = l; return n }
func (n *NetworkGraph) WithDirected(d bool) *NetworkGraph      { n.config.Directed = d; return n }
func (n *NetworkGraph) WithEdgeLabels(labels map[[2]string]string) *NetworkGraph {
	n.config.EdgeLabels = labels
	return n
}

func (n *NetworkGraph) SVG() string {
	r := svg.New(n.config.Width, n.config.Height)
	n.Render(r)
	return r.SVG()
}

func (n *NetworkGraph) SaveSVG(filename string) error {
	r := svg.New(n.config.Width, n.config.Height)
	n.Render(r)
	return r.SaveSVG(filename)
}

func (n *NetworkGraph) Render(cv canvas.Canvas) {
	th := n.config.Theme

	// Background
	cv.SetColor(th.Background)
	cv.SetFillColor(th.Background)
	cv.SetStrokeWidth(0)
	cv.Rect(0, 0, n.config.Width, n.config.Height)

	// Title
	if n.config.Title != "" {
		cv.SetColor(th.Foreground)
		cv.SetFillColor(nil)
		cv.SetFont(th.FontFamily, th.TitleFontSize, canvas.WeightBold)
		cv.Text(n.config.Width/2, 24, n.config.Title, canvas.AnchorMiddle)
	}

	if len(n.nodes) == 0 {
		return
	}

	// Draw edges first (below nodes)
	cv.SetColor(th.GridColor)
	cv.SetStrokeWidth(1)
	for _, edge := range n.edges {
		pFrom, okFrom := n.positions[edge[0]]
		pTo, okTo := n.positions[edge[1]]
		if !okFrom || !okTo {
			continue
		}

		cv.SetColor(th.GridColor)
		cv.SetFillColor(nil)
		cv.SetStrokeWidth(1)
		cv.Line(pFrom.X, pFrom.Y, pTo.X, pTo.Y)

		// Arrowhead for directed graphs
		if n.config.Directed {
			angle := math.Atan2(pTo.Y-pFrom.Y, pTo.X-pFrom.X)
			// Offset arrowhead to node boundary
			r := n.config.NodeRadius + 2
			ax := pTo.X - r*math.Cos(angle)
			ay := pTo.Y - r*math.Sin(angle)
			hs := 8.0
			cv.SetFillColor(th.GridColor)
			cv.Polygon([]canvas.Point{
				{X: ax, Y: ay},
				{X: ax - hs*math.Cos(angle-math.Pi/6), Y: ay - hs*math.Sin(angle-math.Pi/6)},
				{X: ax - hs*math.Cos(angle+math.Pi/6), Y: ay - hs*math.Sin(angle+math.Pi/6)},
			})
		}

		// Edge label
		if n.config.EdgeLabels != nil {
			if label, ok := n.config.EdgeLabels[edge]; ok && label != "" {
				midX := (pFrom.X + pTo.X) / 2
				midY := (pFrom.Y + pTo.Y) / 2
				cv.SetColor(th.TextMuted)
				cv.SetFillColor(nil)
				cv.SetFont(th.FontFamily, th.FontSize-3, canvas.WeightNormal)
				cv.Text(midX, midY-4, label, canvas.AnchorMiddle)
			}
		}
	}

	// Draw nodes
	nodeColor := th.Palette[0]
	for _, node := range sortedNodes(n.nodes) {
		p, ok := n.positions[node]
		if !ok {
			continue
		}

		cv.SetFillColor(nodeColor)
		cv.SetColor(th.Foreground)
		cv.SetStrokeWidth(1.5)
		cv.Circle(p.X, p.Y, n.config.NodeRadius)

		// Label
		if n.config.Labels {
			cv.SetColor(th.Foreground)
			cv.SetFillColor(nil)
			cv.SetFont(th.FontFamily, th.FontSize-2, canvas.WeightNormal)
			cv.Text(p.X, p.Y-n.config.NodeRadius-4, node, canvas.AnchorMiddle)
		}
	}
}
