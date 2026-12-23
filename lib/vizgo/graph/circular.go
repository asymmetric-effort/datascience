package graph

import (
	"math"
	"sort"

	"github.com/asymmetric-effort/datascience/lib/vizgo/canvas"
)

// CircularConfig holds configuration for circular layout.
type CircularConfig struct {
	Width  float64
	Height float64
	Radius float64 // 0 = auto from dimensions
	SortBy string  // "name" (default), "degree"
}

// CircularLayout places nodes at equal angles on a circle.
type CircularLayout struct {
	nodes  []string
	edges  [][2]string // needed for degree sort
	config CircularConfig
}

// NewCircular creates a circular layout from nodes and edges.
func NewCircular(nodes []string, edges [][2]string) *CircularLayout {
	return &CircularLayout{
		nodes: nodes,
		edges: edges,
		config: CircularConfig{
			Width:  800,
			Height: 600,
			SortBy: "name",
		},
	}
}

func (c *CircularLayout) WithWidth(w float64) *CircularLayout  { c.config.Width = w; return c }
func (c *CircularLayout) WithHeight(h float64) *CircularLayout { c.config.Height = h; return c }
func (c *CircularLayout) WithRadius(r float64) *CircularLayout { c.config.Radius = r; return c }
func (c *CircularLayout) WithSortBy(s string) *CircularLayout  { c.config.SortBy = s; return c }

// Compute returns node positions on a circle.
func (c *CircularLayout) Compute() map[string]canvas.Point {
	n := len(c.nodes)
	if n == 0 {
		return map[string]canvas.Point{}
	}

	cx := c.config.Width / 2
	cy := c.config.Height / 2
	r := c.config.Radius
	if r <= 0 {
		r = math.Min(cx, cy) - 40
		if r < 20 {
			r = 20
		}
	}

	// Sort nodes
	ordered := make([]string, len(c.nodes))
	copy(ordered, c.nodes)

	switch c.config.SortBy {
	case "degree":
		degree := make(map[string]int)
		for _, e := range c.edges {
			degree[e[0]]++
			degree[e[1]]++
		}
		sort.SliceStable(ordered, func(i, j int) bool {
			di, dj := degree[ordered[i]], degree[ordered[j]]
			if di != dj {
				return di > dj // highest degree first
			}
			return ordered[i] < ordered[j]
		})
	default: // "name"
		sort.Strings(ordered)
	}

	pos := make(map[string]canvas.Point, n)
	for i, node := range ordered {
		angle := 2*math.Pi*float64(i)/float64(n) - math.Pi/2 // start at top
		pos[node] = canvas.Point{
			X: cx + r*math.Cos(angle),
			Y: cy + r*math.Sin(angle),
		}
	}
	return pos
}
